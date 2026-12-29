//! Live 40-bit GPU translation into CPU virtual memory. Physical storage is
//! retained only by explicit captures prepared under the process policy guard.

use crate::PhysicalMemory;
use jinnxd_kernel::DeviceMemoryView;
use jinnxd_memory::{
    GuestMemoryError, GuestPhysicalSegment, INVALID_ADDRESS, MemoryRange, MultiRange, PAGE_MASK,
    PAGE_SIZE, copy::SharedBytes,
};
use std::{
    collections::BTreeMap,
    collections::TryReserveError,
    fmt,
    ops::Range,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

mod sparse_blocks;
pub use sparse_blocks::{BackedBlock, SparseBacker};

const ADDRESS_LIMIT: u64 = 1 << 40;
const CPU_ADDRESS_LIMIT: u64 = 1 << 56;

/// Maxwell page-table kind, independent of CPU address contiguity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MappingKind(pub u8);

impl MappingKind {
    pub const PITCH: Self = Self(0);
    pub const PITCH_NO_SWIZZLE: Self = Self(0xfd);

    pub fn is_pitch(self) -> bool {
        matches!(self, Self::PITCH | Self::PITCH_NO_SWIZZLE)
    }
}

/// Host range, mapping or metadata allocation failure; not a guest fault code.
#[derive(Debug)]
pub enum MapError {
    Unaligned,
    OutOfRange,
    Unmapped {
        address: u64,
    },
    /// A single-address access, such as a semaphore or report, to a page of
    /// a sparse reservation that no mapping backs.
    Sparse {
        address: u64,
    },
    Allocation(TryReserveError),
    Backing(GuestMemoryError),
    /// A sparse reservation over a page that is already mapped or reserved.
    Occupied {
        address: u64,
    },
    /// A sparse release that names no reservation exactly.
    NotReserved {
        address: u64,
        size: u64,
    },
}

impl fmt::Display for MapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unaligned => f.write_str("GPU mapping is not 4 KiB aligned"),
            Self::OutOfRange => f.write_str("GPU or CPU virtual range exceeds its address space"),
            Self::Unmapped { address } => write!(f, "unmapped GPU byte at {address:#x}"),
            Self::Sparse { address } => write!(f, "unbacked sparse GPU byte at {address:#x}"),
            Self::Allocation(error) => write!(f, "GPU mapping metadata allocation failed: {error}"),
            Self::Backing(error) => write!(f, "GPU process storage access failed: {error}"),
            Self::Occupied { address } => {
                write!(f, "GPU page at {address:#x} is already mapped or reserved")
            }
            Self::NotReserved { address, size } => write!(
                f,
                "{size:#x} bytes at GPU address {address:#x} are not a sparse reservation"
            ),
        }
    }
}

impl std::error::Error for MapError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Backing(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Mapping {
    start: u64,
    end: u64,
    cpu_address: u64,
    kind: MappingKind,
}

impl Mapping {
    fn cpu_at(self, address: u64) -> u64 {
        self.cpu_address + address - self.start
    }
}

pub(crate) struct CpuRun {
    pub cpu_address: Option<u64>,
    pub size: u64,
    /// Whether the run is a hole of sparse pages, which read zero.
    pub sparse: bool,
}

const TABLE_BITS: u32 = 14;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
/// Bytes one leaf translates.
const LEAF_SPAN: u64 = PAGE_SIZE << TABLE_BITS;
const UNMAPPED: u64 = u64::MAX;
/// A page of a sparse reservation that no mapping backs. GPU reads of it
/// return zero and writes are dropped, as for an NVIDIA page table entry
/// with VALID false and VOL set. Mapped entries hold a page-aligned CPU
/// address, so neither sentinel's low bits can occur in one.
const SPARSE: u64 = u64::MAX - 1;
const CPU_MASK: u64 = CPU_ADDRESS_LIMIT - 1;
/// The pages of a group that one dirty mark covers.
const GROUP_PAGES: usize = 64;
/// The words of a leaf's dirty-group bitmap, kept after its entries.
const DIRTY_GROUP_WORDS: usize = TABLE_SIZE / GROUP_PAGES / 64;
/// A leaf: the entries of its pages, then one bit per group of
/// [`GROUP_PAGES`] pages whose entries changed since the device tables last
/// read them.
type Leaf = [AtomicU64; TABLE_SIZE + DIRTY_GROUP_WORDS];

const _: () = assert!(
    TABLE_SIZE == jinnxd_shader::device_address::LEAF_PAGES
        && TABLE_SIZE == jinnxd_shader::device_address::GPU_DIRECTORY_ENTRIES
);

static NEXT_BUFFER_MAPPING_ID: AtomicU64 = AtomicU64::new(1);

/// Whether a page table's writers mark the entries they change. Only the
/// device tables that Ampere programs translate global addresses through
/// read the marks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DirtyMarks {
    Skipped,
    Written,
}

pub(crate) struct PageTable {
    buffer_mapping_id: Option<u64>,
    buffer_mapping_sequence: AtomicU64,
    leaves: Box<[OnceLock<Box<Leaf>>]>,
    /// Whether writers set the dirty marks below and in each leaf.
    marks: DirtyMarks,
    /// One bit per leaf whose dirty groups have bits set, or whose absent
    /// entry or presence changed. Writers set the marks on their own
    /// threads and the back takes them, so they are atomic; each write
    /// stores its entries first and marks after, so a reader that takes a
    /// mark reads entries at least as new as the write that set it.
    dirty_leaves: Box<[AtomicU64]>,
    /// One bit per leaf: an absent leaf whose bit is set reads as sparse
    /// pages. A reservation of whole leaves then allocates no leaf, so its
    /// host cost does not grow with its size.
    sparse_leaves: Box<[AtomicU64]>,
    revision: AtomicU64,
    blocks: sparse_blocks::SparseBlocks,
    /// Sparse reservations by start, with their ends. Unmapping a page
    /// inside one makes it sparse again. The writer changes them; a read
    /// view asks whether a range lies in one when the texture cache creates
    /// a Switch 2 texture whose size leaves the answer to decide how it
    /// loads, so the lock is taken on no per-draw path. Its holder takes no
    /// other lock and calls nothing that locks or calls back.
    reservations: Mutex<BTreeMap<u64, u64>>,
}

impl Default for PageTable {
    fn default() -> Self {
        Self::new(DirtyMarks::Skipped)
    }
}

impl PageTable {
    fn new(marks: DirtyMarks) -> Self {
        Self {
            buffer_mapping_id: NEXT_BUFFER_MAPPING_ID
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .ok(),
            buffer_mapping_sequence: AtomicU64::new(0),
            leaves: (0..TABLE_SIZE).map(|_| OnceLock::new()).collect(),
            marks,
            sparse_leaves: (0..TABLE_SIZE / 64).map(|_| AtomicU64::new(0)).collect(),
            dirty_leaves: (0..TABLE_SIZE / 64).map(|_| AtomicU64::new(0)).collect(),
            revision: AtomicU64::new(0),
            blocks: Default::default(),
            reservations: Mutex::default(),
        }
    }

    /// The entry of every page of leaf `index` while the leaf is absent.
    fn absent_entry(&self, index: usize) -> u64 {
        let word = self.sparse_leaves[index / 64].load(Ordering::Acquire);
        if word & (1 << (index % 64)) != 0 {
            SPARSE
        } else {
            UNMAPPED
        }
    }

    fn set_absent_entry(&self, index: usize, entry: u64) {
        let bit = 1 << (index % 64);
        let word = &self.sparse_leaves[index / 64];
        if entry == SPARSE {
            word.fetch_or(bit, Ordering::Release);
        } else {
            word.fetch_and(!bit, Ordering::Release);
        }
    }

    /// Marks the groups of the pages of `start..end` dirty, with one atomic
    /// Or per word of group bits and per leaf, after their entries changed.
    fn mark_dirty(&self, start: u64, end: u64) {
        if self.marks == DirtyMarks::Skipped {
            return;
        }
        let mut next = start;
        while next < end {
            let index = (next / LEAF_SPAN) as usize;
            let leaf_end = ((index as u64 + 1) * LEAF_SPAN).min(end);
            if let Some(leaf) = self.leaves[index].get() {
                let first = ((next / PAGE_SIZE) as usize & (TABLE_SIZE - 1)) / GROUP_PAGES;
                let last = (((leaf_end - 1) / PAGE_SIZE) as usize & (TABLE_SIZE - 1)) / GROUP_PAGES;
                for word in first / 64..=last / 64 {
                    let low = (word * 64).max(first) % 64;
                    let high = (word * 64 + 63).min(last) % 64;
                    let bits = (u64::MAX >> (63 - high)) & (u64::MAX << low);
                    leaf[TABLE_SIZE + word].fetch_or(bits, Ordering::Release);
                }
            }
            self.mark_leaf_dirty(index);
            next = leaf_end;
        }
    }

    fn mark_leaf_dirty(&self, index: usize) {
        if self.marks == DirtyMarks::Skipped {
            return;
        }
        self.dirty_leaves[index / 64].fetch_or(1 << (index % 64), Ordering::Release);
    }

    /// Takes the dirty marks of the 64 leaves from `64 * word`: one bit per
    /// leaf.
    pub(crate) fn take_dirty_leaves(&self, word: usize) -> u64 {
        self.dirty_leaves[word].swap(0, Ordering::Acquire)
    }

    /// Whether leaf `index` holds entries; an absent leaf's pages all read
    /// as [`absent_sparse`](Self::absent_sparse) says.
    pub(crate) fn has_leaf(&self, index: usize) -> bool {
        self.leaves[index].get().is_some()
    }

    /// Whether the pages of absent leaf `index` read as sparse.
    pub(crate) fn absent_sparse(&self, index: usize) -> bool {
        self.absent_entry(index) == SPARSE
    }

    /// Takes the dirty marks of the 64 groups of leaf `index` from
    /// `64 * word`; none for an absent leaf.
    pub(crate) fn take_dirty_groups(&self, index: usize, word: usize) -> u64 {
        self.leaves[index]
            .get()
            .map_or(0, |leaf| leaf[TABLE_SIZE + word].swap(0, Ordering::Acquire))
    }

    /// The device table entry of page `page` of leaf `index`: the CPU page
    /// number, or a marker for an unmapped or sparse page. A CPU page past
    /// the 39-bit process space reads as unmapped.
    pub(crate) fn device_entry(&self, index: usize, page: usize) -> u32 {
        use jinnxd_shader::device_address::{
            CPU_ADDRESS_BITS, GPU_PAGE_SPARSE, GPU_PAGE_UNMAPPED, PAGE_BITS,
        };
        let pte = self.leaves[index].get().map_or_else(
            || self.absent_entry(index),
            |leaf| leaf[page].load(Ordering::Acquire),
        );
        match pte {
            UNMAPPED => GPU_PAGE_UNMAPPED,
            SPARSE => GPU_PAGE_SPARSE,
            pte if (pte & CPU_MASK) >> CPU_ADDRESS_BITS == 0 => {
                ((pte & CPU_MASK) >> PAGE_BITS) as u32
            }
            _ => GPU_PAGE_UNMAPPED,
        }
    }

    fn begin_buffer_mapping(&self) -> Option<u64> {
        // Overlapping or interrupted publications poison reuse permanently.
        self.buffer_mapping_sequence
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |sequence| {
                if sequence & 1 == 0 {
                    sequence.checked_add(1)
                } else {
                    Some(u64::MAX)
                }
            })
            .ok()
            .filter(|sequence| sequence & 1 == 0)
    }

    fn finish_buffer_mapping(&self, sequence: u64) {
        let Some(next) = sequence.checked_add(2) else {
            // Exhaustion leaves an odd sequence, disabling reuse permanently.
            return;
        };
        match self.buffer_mapping_sequence.compare_exchange(
            sequence + 1,
            next,
            Ordering::Release,
            Ordering::Relaxed,
        ) {
            Ok(_) => {}
            Err(_) => {
                // An overlapping publication poisons the sequence; keep it so.
            }
        }
    }
}

/// Live two-level GPU page table. Readers share its owner and never hold a
/// mapping lock across process tracking callbacks. Leaf storage stays alive
/// until the final view is released, including after pages are unmapped.
#[derive(Default)]
pub struct GpuAddressSpace {
    table: Arc<PageTable>,
    virtual_ranges: Arc<crate::virtual_range_cache::VirtualRangeCache>,
    /// Process caches notified before mappings change. The default address
    /// space used by a channel before binding has none.
    physical: Option<Arc<PhysicalMemory>>,
}

/// The affected GPU range and actions deferred until its new mapping is visible.
pub(crate) struct UnmapEventArgs {
    pub address: u64,
    pub size: u64,
    remap_actions: Vec<Box<dyn FnOnce() + Send>>,
}
impl UnmapEventArgs {
    fn new(address: u64, size: u64) -> Self {
        Self {
            address,
            size,
            remap_actions: Vec::new(),
        }
    }
    pub(crate) fn add_remap_action(&mut self, action: impl FnOnce() + Send + 'static) {
        self.remap_actions.push(Box::new(action));
    }
    fn run_remap_actions(self) {
        for action in self.remap_actions {
            action();
        }
    }
}

impl GpuAddressSpace {
    /// Creates an address space associated with the process's physical
    /// memory, for the channels of a guest of `architecture`.
    pub(crate) fn new(physical: Arc<PhysicalMemory>, architecture: crate::GpuArchitecture) -> Self {
        let marks = match architecture {
            crate::GpuArchitecture::Maxwell => DirtyMarks::Skipped,
            crate::GpuArchitecture::Ampere => DirtyMarks::Written,
        };
        Self {
            table: Arc::new(PageTable::new(marks)),
            virtual_ranges: Arc::default(),
            physical: Some(physical),
        }
    }

    pub(crate) fn physical(&self) -> Option<&Arc<PhysicalMemory>> {
        self.physical.as_ref()
    }

    /// The page table, which the device tables of global addresses mirror.
    pub(crate) fn page_table(&self) -> &Arc<PageTable> {
        &self.table
    }

    /// Shares live translations without copying mappings or retaining CPU backing.
    pub(crate) fn read_view(&self) -> Self {
        Self {
            table: self.table.clone(),
            virtual_ranges: self.virtual_ranges.clone(),
            physical: self.physical.clone(),
        }
    }

    fn pte(&self, address: u64) -> u64 {
        if address >= ADDRESS_LIMIT {
            return UNMAPPED;
        }
        let page = (address / PAGE_SIZE) as usize;
        let index = page >> TABLE_BITS;
        self.table.leaves[index].get().map_or_else(
            || self.table.absent_entry(index),
            |leaf| leaf[page & (TABLE_SIZE - 1)].load(Ordering::Acquire),
        )
    }

    fn prepare_leaves(&self, start: u64, end: u64) -> Result<(), MapError> {
        for index in (start >> (12 + TABLE_BITS))..=((end - 1) >> (12 + TABLE_BITS)) {
            let slot = &self.table.leaves[index as usize];
            if slot.get().is_none() {
                let mut leaf = Vec::new();
                leaf.try_reserve_exact(TABLE_SIZE + DIRTY_GROUP_WORDS)
                    .map_err(MapError::Allocation)?;
                let entry = self.table.absent_entry(index as usize);
                leaf.extend((0..TABLE_SIZE).map(|_| AtomicU64::new(entry)));
                leaf.extend((0..DIRTY_GROUP_WORDS).map(|_| AtomicU64::new(0)));
                // The writer and GPU writes backing a block can prepare the
                // same leaf at once. Both build it from the reservation the
                // block lies in, which no one changes while the block backs
                // on write, so the leaf that is not set is identical and
                // dropped unused.
                let _ = slot.set(leaf.into_boxed_slice().try_into().unwrap());
                self.table.mark_leaf_dirty(index as usize);
            }
        }
        Ok(())
    }
    /// Advances after each successful nonempty map or unmap publication.
    /// Failed admission leaves the translation revision unchanged.
    pub fn revision(&self) -> u64 {
        self.table.revision.load(Ordering::Acquire)
    }

    /// Complete GPU-map publication, including pre-publication callbacks and
    /// remap actions. Odd or exhausted sequences cannot validate retained ranges.
    /// Buffer ranges, shader code checks and texture lookups hold a value
    /// across their work: an equal value afterwards means no mapping change
    /// began, stored or ran its remap actions meanwhile.
    pub(crate) fn buffer_mapping_generation(&self) -> Option<(u64, u64)> {
        // Finish preceding translation loads before the closing generation read.
        std::sync::atomic::fence(Ordering::Acquire);
        let sequence = self.table.buffer_mapping_sequence.load(Ordering::Acquire);
        self.table
            .buffer_mapping_id
            .filter(|_| sequence & 1 == 0)
            .map(|id| (id, sequence))
    }

    /// Installs NV's CPU virtual address and page kind. Process caches see the
    /// preceding mapping first; remap actions run after publication.
    pub fn map(
        &mut self,
        address: u64,
        cpu_address: u64,
        size: u64,
        kind: MappingKind,
    ) -> Result<(), MapError> {
        aligned(address | cpu_address | size)?;
        let end = checked_end(address, size, ADDRESS_LIMIT)?;
        checked_end(cpu_address, size, CPU_ADDRESS_LIMIT)?;
        if size != 0 {
            self.prepare_leaves(address, end)?;
        }
        self.replace(
            address,
            end,
            Some(Mapping {
                start: address,
                end,
                cpu_address,
                kind,
            }),
        );
        Ok(())
    }

    /// Removes the mappings of the range. Pages inside a sparse reservation
    /// become sparse; the rest become unmapped.
    pub(crate) fn unmap(&mut self, address: u64, size: u64) -> Result<(), MapError> {
        aligned(address | size)?;
        let end = checked_end(address, size, ADDRESS_LIMIT)?;
        self.replace(address, end, None);
        Ok(())
    }

    /// Reserves an unmapped range as sparse pages, which commit no CPU
    /// backing. Later mappings inside it back pages, and unmapping them
    /// makes them sparse again. The host cost is at most the two leaves the
    /// range's ends share with other ranges, whatever its size.
    pub fn reserve_sparse(&mut self, address: u64, size: u64) -> Result<(), MapError> {
        aligned(address | size)?;
        let end = checked_end(address, size, ADDRESS_LIMIT)?;
        if size == 0 {
            return Ok(());
        }
        self.require_unmapped(address, end)?;
        if !address.is_multiple_of(LEAF_SPAN) {
            self.prepare_leaves(address, address + PAGE_SIZE)?;
        }
        if !end.is_multiple_of(LEAF_SPAN) {
            self.prepare_leaves(end - PAGE_SIZE, end)?;
        }
        self.table.reservations.lock().unwrap().insert(address, end);
        self.replace(address, end, None);
        Ok(())
    }

    /// Whether `address..address + size` lies in one sparse reservation:
    /// memory the guest maps and maps again piece by piece.
    pub(crate) fn is_reserved(&self, address: u64, size: u64) -> bool {
        let Some(end) = address.checked_add(size) else {
            return false;
        };
        self.table
            .reservations
            .lock()
            .unwrap()
            .range(..=address)
            .next_back()
            .is_some_and(|(_, &reserved_end)| end <= reserved_end)
    }

    /// Ends the sparse reservation that is exactly the range and unmaps it:
    /// its pages become unmapped.
    pub(crate) fn release_sparse(&mut self, address: u64, size: u64) -> Result<(), MapError> {
        let end = checked_end(address, size, ADDRESS_LIMIT)?;
        {
            let mut reservations = self.table.reservations.lock().unwrap();
            if reservations.get(&address) != Some(&end) {
                return Err(MapError::NotReserved { address, size });
            }
            reservations.remove(&address);
        }
        self.replace(address, end, None);
        Ok(())
    }

    /// Fails at the first page of `start..end` that is mapped or reserved.
    fn require_unmapped(&self, start: u64, end: u64) -> Result<(), MapError> {
        if let Some((from, _)) =
            overlapping(&self.table.reservations.lock().unwrap(), start, end).next()
        {
            return Err(MapError::Occupied {
                address: from.max(start),
            });
        }
        let mut next = start;
        while next < end {
            let index = (next / LEAF_SPAN) as usize;
            let leaf_end = ((index as u64 + 1) * LEAF_SPAN).min(end);
            match self.table.leaves[index].get() {
                None if self.table.absent_entry(index) == UNMAPPED => {}
                None => return Err(MapError::Occupied { address: next }),
                Some(leaf) => {
                    for page in (next..leaf_end).step_by(PAGE_SIZE as usize) {
                        let slot = ((page / PAGE_SIZE) as usize) & (TABLE_SIZE - 1);
                        if leaf[slot].load(Ordering::Acquire) != UNMAPPED {
                            return Err(MapError::Occupied { address: page });
                        }
                    }
                }
            }
            next = leaf_end;
        }
        Ok(())
    }

    fn replace(&mut self, start: u64, end: u64, replacement: Option<Mapping>) {
        self.publish_backings();
        self.notify(start, end, |space| {
            if end > start {
                space.store(start, end, replacement);
            }
        });
    }

    /// Tells the process caches that `start..end` changes, makes the change
    /// with `change`, then runs their remap actions, as one buffer-mapping
    /// publication.
    fn notify(&self, start: u64, end: u64, change: impl FnOnce(&Self)) {
        let publication = (end > start)
            .then(|| self.table.begin_buffer_mapping())
            .flatten();
        let mut e = UnmapEventArgs::new(start, end - start);
        let virtual_ranges = self.virtual_ranges.clone();
        e.add_remap_action(move || virtual_ranges.enqueue_unmap(start, end - start));
        if let Some(physical) = self.physical.clone() {
            physical.memory_unmapped(self, &mut e);
        }
        change(self);
        e.run_remap_actions();
        if let Some(sequence) = publication {
            self.table.finish_buffer_mapping(sequence);
        }
    }

    /// Writes the entries of `start..end` and advances the revision.
    fn store(&self, start: u64, end: u64, replacement: Option<Mapping>) {
        {
            match replacement {
                Some(mapping) => {
                    for address in (start..end).step_by(PAGE_SIZE as usize) {
                        let page = (address / PAGE_SIZE) as usize;
                        if let Some(leaf) = self.table.leaves[page >> TABLE_BITS].get() {
                            let pte = mapping.cpu_at(address) | ((mapping.kind.0 as u64) << 56);
                            leaf[page & (TABLE_SIZE - 1)].store(pte, Ordering::Release);
                        }
                    }
                }
                None => self.write_unmapped(start, end),
            }
            self.table.mark_dirty(start, end);
            self.table.revision.fetch_add(1, Ordering::Release);
        }
    }

    /// Writes the entry of each unbacked page of `start..end`: sparse inside
    /// a reservation, unmapped outside.
    fn write_unmapped(&self, start: u64, end: u64) {
        let mut next = start;
        for (from, to) in overlapping(&self.table.reservations.lock().unwrap(), start, end) {
            let from = from.max(next);
            if from > next {
                self.write_entries(next, from, UNMAPPED);
            }
            let to = to.min(end);
            self.write_entries(from, to, SPARSE);
            next = to;
        }
        if next < end {
            self.write_entries(next, end, UNMAPPED);
        }
    }

    /// Stores a sentinel entry for every page of `start..end`. A whole
    /// absent leaf takes it through its bit and stays absent. A partly
    /// covered absent leaf already reads as the entry: reservations
    /// allocate the leaves their ends share, and a mapped page has a leaf.
    fn write_entries(&self, start: u64, end: u64, entry: u64) {
        let mut next = start;
        while next < end {
            let index = (next / LEAF_SPAN) as usize;
            let leaf_end = ((index as u64 + 1) * LEAF_SPAN).min(end);
            let whole = next.is_multiple_of(LEAF_SPAN) && leaf_end - next == LEAF_SPAN;
            if let Some(leaf) = self.table.leaves[index].get() {
                for page in (next..leaf_end).step_by(PAGE_SIZE as usize) {
                    leaf[((page / PAGE_SIZE) as usize) & (TABLE_SIZE - 1)]
                        .store(entry, Ordering::Release);
                }
            } else {
                debug_assert!(
                    whole || self.table.absent_entry(index) == entry,
                    "absent leaf {index} partly changes to {entry:#x}"
                );
            }
            if whole {
                self.table.set_absent_entry(index, entry);
            }
            next = leaf_end;
        }
    }

    /// The CPU ranges of a GPU range, with holes at `INVALID_ADDRESS`.
    pub(crate) fn physical_regions(&self, address: u64, size: u64) -> Result<MultiRange, MapError> {
        checked_end(address, size, ADDRESS_LIMIT)?;
        if size == 0 {
            let cpu = self.translate(address).unwrap_or(INVALID_ADDRESS);
            return Ok(MultiRange::new(cpu, 0));
        }
        Ok(MultiRange::from_ranges(
            self.physical_ranges(address, size)?,
        ))
    }

    pub(crate) fn cached_buffer_range(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(bool, MultiRange), MapError> {
        checked_end(address, size, ADDRESS_LIMIT)?;
        let (found, range) = self.virtual_ranges.get_or_add(self, address, size)?;
        Ok((found, crate::virtual_range_cache::normalize(range, size)))
    }

    /// Cached physical segments without sparse-buffer alignment normalization.
    pub(crate) fn cached_physical_regions(
        &self,
        address: u64,
        size: u64,
    ) -> Result<MultiRange, MapError> {
        checked_end(address, size, ADDRESS_LIMIT)?;
        self.virtual_ranges
            .get_or_add(self, address, size)
            .map(|(_, range)| range)
    }

    /// The mapping of the page at `address`, or the error a single-address
    /// access to it gets.
    fn single_mapping(&self, address: u64) -> Result<Mapping, MapError> {
        checked_end(address, 1, ADDRESS_LIMIT)?;
        self.mapping_at(address)
            .ok_or(if self.pte(address) == SPARSE {
                MapError::Sparse { address }
            } else {
                MapError::Unmapped { address }
            })
    }

    fn mapping_at(&self, address: u64) -> Option<Mapping> {
        let pte = self.pte(address);
        (pte != UNMAPPED && pte != SPARSE).then(|| Mapping {
            start: address & !PAGE_MASK,
            end: (address | PAGE_MASK) + 1,
            cpu_address: pte & CPU_MASK,
            kind: MappingKind((pte >> 56) as u8),
        })
    }

    pub fn translate(&self, address: u64) -> Result<u64, MapError> {
        self.single_mapping(address)
            .map(|mapping| mapping.cpu_at(address))
    }

    pub fn kind_at(&self, address: u64) -> Result<MappingKind, MapError> {
        self.single_mapping(address).map(|mapping| mapping.kind)
    }

    /// GPU page presence only, independent of current process backing presence.
    pub fn mapped_size(&self, address: u64, max_size: u64) -> Result<u64, MapError> {
        let end = checked_end(address, max_size, ADDRESS_LIMIT)?;
        let mut next = address;
        while next < end {
            let Some(mapping) = self.mapping_at(next) else {
                break;
            };
            next = mapping.end.min(end);
        }
        Ok(next - address)
    }

    /// Shader mirror prefix also stops at a missing current CPU mapping.
    pub fn mapped_copy_size(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        max_size: u64,
    ) -> Result<u64, MapError> {
        let end = checked_end(address, max_size, ADDRESS_LIMIT)?;
        let mut next = address;
        while next < end {
            let Some(mapping) = self.mapping_at(next) else {
                break;
            };
            if !view.is_mapped(mapping.cpu_at(next)) {
                break;
            }
            next = (next | PAGE_MASK).checked_add(1).unwrap().min(end);
        }
        Ok(next - address)
    }

    // CPU-contiguous runs merge across different page kinds. Holes remain
    // separate from mapped runs for texture ranges, and sparse holes from
    // unmapped ones.
    pub(crate) fn cpu_runs(&self, address: u64, end: u64) -> impl Iterator<Item = CpuRun> + '_ {
        let mut next = address;
        std::iter::from_fn(move || {
            if next == end {
                return None;
            }
            let start = next;
            let first = self.pte(start);
            let cpu_address = self.mapping_at(start).map(|mapping| mapping.cpu_at(start));
            next = (start | PAGE_MASK).saturating_add(1).min(end);
            while next < end {
                if let Some(cpu) = cpu_address {
                    let current = self.mapping_at(next).map(|mapping| mapping.cpu_at(next));
                    if current != Some(cpu + next - start) {
                        break;
                    }
                    next = next.saturating_add(PAGE_SIZE).min(end);
                    continue;
                }
                if self.pte(next) != first {
                    break;
                }
                // Skip an absent leaf without walking all of its missing pages.
                if next >= ADDRESS_LIMIT {
                    next = end;
                } else if self.table.leaves[(next >> (12 + TABLE_BITS)) as usize]
                    .get()
                    .is_none()
                {
                    next = ((next >> (12 + TABLE_BITS)) + 1)
                        .checked_shl(12 + TABLE_BITS)
                        .unwrap()
                        .min(end);
                } else {
                    next = next.saturating_add(PAGE_SIZE).min(end);
                }
            }
            Some(CpuRun {
                cpu_address,
                size: next - start,
                sparse: first == SPARSE,
            })
        })
    }
    /// Whether a GPU page of the `size` bytes at `address` maps CPU memory
    /// in `cpu`; an unmapped page maps none.
    pub(crate) fn maps_into(&self, address: u64, size: u64, cpu: &Range<u64>) -> bool {
        let end = address.saturating_add(size).min(ADDRESS_LIMIT);
        address < end
            && self.cpu_runs(address, end).any(|run| {
                run.cpu_address
                    .is_some_and(|start| start < cpu.end && cpu.start < start + run.size)
            })
    }

    /// Selects live GPU translations once and admits their physical owners.
    /// It performs no tracking or copy and publishes no partial capture.
    pub fn capture(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        size: u64,
    ) -> Result<RetainedRange, MapError> {
        let end = checked_end(address, size, ADDRESS_LIMIT)?;
        let capture = view.capture_mappings();
        let mut segments = Vec::new();
        let mut next = address;
        for run in self.cpu_runs(address, end) {
            match run.cpu_address {
                Some(cpu) => {
                    let selected = capture
                        .physical_segments(cpu, run.size)
                        .map_err(MapError::Backing)?;
                    segments.extend(selected.map(RetainedSegment::Mapped));
                }
                None if run.sparse => segments.push(RetainedSegment::Hole(run.size)),
                None => return Err(MapError::Unmapped { address: next }),
            }
            next += run.size;
        }
        Ok(RetainedRange { segments, size })
    }

    /// Ordered CPU virtual ranges, including explicit holes. This selection
    /// records addresses only; process backing remains resolved at access time.
    pub fn physical_ranges(&self, address: u64, size: u64) -> Result<Vec<MemoryRange>, MapError> {
        let end = checked_end(address, size, ADDRESS_LIMIT)?;
        let mut ranges = Vec::new();
        for run in self.cpu_runs(address, end) {
            ranges.push(MemoryRange::new(
                run.cpu_address.unwrap_or(u64::MAX),
                run.size,
            ));
        }
        Ok(ranges)
    }

    pub fn read_untracked(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        output: &mut [u8],
    ) -> Result<(), MapError> {
        self.copy_ranges(address, output.len(), |cpu, offset, size| {
            let bytes = &mut output[offset..offset + size];
            match cpu {
                Some(cpu) => view.read_untracked(cpu, bytes),
                None => {
                    bytes.fill(0);
                    Ok(())
                }
            }
        })
    }

    /// Whether guest memory at `address` holds `expected`, compared in place.
    pub(crate) fn matches_untracked(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        expected: &[u8],
    ) -> Result<bool, MapError> {
        let mut equal = true;
        self.copy_ranges(address, expected.len(), |cpu, offset, size| {
            let expected = &expected[offset..offset + size];
            if equal {
                equal = match cpu {
                    Some(cpu) => view.matches_untracked(cpu, expected)?,
                    None => expected.iter().all(|&byte| byte == 0),
                };
            }
            Ok(())
        })?;
        Ok(equal)
    }

    /// Borrows bytes on one contiguous CPU run while `view` lives, signalling
    /// read tracking first when `tracked`. Returns `None` for an empty range
    /// or one over several runs, which callers copy instead.
    pub(crate) fn contiguous_bytes<'v>(
        &self,
        view: &DeviceMemoryView<'v>,
        address: u64,
        size: usize,
        tracked: bool,
    ) -> Result<Option<SharedBytes<'v>>, MapError> {
        let Some(cpu) = self.contiguous_cpu(address, size)? else {
            return Ok(None);
        };
        let bytes = if tracked {
            view.tracked_bytes(cpu, size)
        } else {
            view.untracked_bytes(cpu, size)
        };
        bytes.map(Some).map_err(MapError::Backing)
    }

    /// Whether a tracked read of the `size` bytes at `address` would signal
    /// tracking, and so wait for the work that holds newer data for them.
    pub(crate) fn read_signals_tracking(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        size: usize,
    ) -> Result<bool, MapError> {
        let mut signals = false;
        self.copy_ranges(address, size, |cpu, _, size| {
            if let Some(cpu) = cpu {
                signals |= view.read_signals_tracking(cpu, size as u64)?;
            }
            Ok(())
        })?;
        Ok(signals)
    }
    pub fn read_tracked(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        output: &mut [u8],
    ) -> Result<(), MapError> {
        self.copy_ranges(address, output.len(), |cpu, offset, size| {
            let bytes = &mut output[offset..offset + size];
            match cpu {
                Some(cpu) => view.read_tracked(cpu, bytes),
                None => {
                    bytes.fill(0);
                    Ok(())
                }
            }
        })
    }

    pub fn write(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        input: &[u8],
    ) -> Result<(), MapError> {
        self.write_ranges(address, input, |cpu, bytes| view.write(cpu, bytes))
    }

    pub fn write_untracked(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        input: &[u8],
    ) -> Result<(), MapError> {
        self.write_ranges(address, input, |cpu, bytes| {
            crate::code_watch::write_flush(view, cpu, bytes)
        })
    }
    pub(crate) fn write_if(
        &self,
        view: &DeviceMemoryView<'_>,
        address: u64,
        input: &[u8],
        valid: impl Fn() -> bool,
    ) -> Result<bool, MapError> {
        let mut written = true;
        self.write_ranges(address, input, |cpu, bytes| {
            written &= view.write_if(cpu, bytes, &valid)?;
            Ok(())
        })?;
        Ok(written)
    }

    pub(crate) fn write_tracked_resource(
        &self,
        writer: &jinnxd_kernel::ResourceWriter,
        address: u64,
        input: &[u8],
        exempt_id: Option<i32>,
    ) -> Result<(), MapError> {
        self.write_ranges(address, input, |cpu, bytes| {
            writer.write_tracked_resource(cpu, bytes, exempt_id)
        })
    }

    /// The CPU address of the `size` bytes at `address` when they lie on one
    /// contiguous CPU run; `None` for an empty or noncontiguous range.
    fn contiguous_cpu(&self, address: u64, size: usize) -> Result<Option<u64>, MapError> {
        checked_end(address, 0, ADDRESS_LIMIT)?;
        // A request crossing the GPU limit is noncontiguous. Its valid pages
        // copy first; translation faults when the next page is reached.
        let end = address
            .checked_add(size as u64)
            .ok_or(MapError::OutOfRange)?;
        if size == 0 {
            return Ok(None);
        }
        // Reject an absent first PTE before walking the remainder of the
        // request; a sparse one is copied page by page.
        if self.translate_page(address)?.is_none() {
            return Ok(None);
        }
        let first = self.cpu_runs(address, end).next().unwrap();
        Ok(first.cpu_address.filter(|_| first.size == size as u64))
    }

    /// The CPU address of the byte at `address`, or `None` on a sparse page.
    fn translate_page(&self, address: u64) -> Result<Option<u64>, MapError> {
        checked_end(address, 1, ADDRESS_LIMIT)?;
        match self.pte(address) {
            UNMAPPED => Err(MapError::Unmapped { address }),
            SPARSE => Ok(None),
            pte => Ok(Some((pte & CPU_MASK) + (address & PAGE_MASK))),
        }
    }

    /// Writes `input` at `address` with `write`, one call per CPU run as
    /// `copy_ranges` makes them. A sparse page takes the write when its
    /// region backs blocks on write; otherwise the write to it is dropped.
    fn write_ranges(
        &self,
        address: u64,
        input: &[u8],
        mut write: impl FnMut(u64, &[u8]) -> Result<(), GuestMemoryError>,
    ) -> Result<(), MapError> {
        self.copy_ranges(address, input.len(), |cpu, offset, size| {
            let bytes = &input[offset..offset + size];
            let page = address + offset as u64;
            match cpu.or_else(|| self.back_write(page, bytes)) {
                Some(cpu) => write(cpu, bytes),
                None => Ok(()),
            }
        })
    }

    // Use one CPU call for contiguous memory, otherwise one per GPU page.
    // Page-sized calls preserve partial writes and tracking before a later
    // fault. A sparse page is passed without a CPU address: reads of it
    // return zero and writes to it are dropped.
    fn copy_ranges(
        &self,
        address: u64,
        size: usize,
        mut copy: impl FnMut(Option<u64>, usize, usize) -> Result<(), GuestMemoryError>,
    ) -> Result<(), MapError> {
        if let Some(cpu) = self.contiguous_cpu(address, size)? {
            return copy(Some(cpu), 0, size).map_err(MapError::Backing);
        }
        let mut offset = 0;
        while offset < size {
            let gpu = address + offset as u64;
            let cpu = self.translate_page(gpu)?;
            let count = (size - offset).min((PAGE_SIZE - (gpu & PAGE_MASK)) as usize);
            copy(cpu, offset, count).map_err(MapError::Backing)?;
            offset += count;
        }
        Ok(())
    }
}

/// Ordered retained storage segments with synchronous copied access.
///
/// Removing the last virtual mapping does not invalidate a retained range.
/// Copies go through the physical view without a lock and are not
/// transactions against other writers. This owner is Send and Sync and exposes
/// no backing pointer or borrowed storage bytes. Native GPU synchronization is
/// separate from this checked-copy contract.
pub struct RetainedRange {
    segments: Vec<RetainedSegment>,
    size: u64,
}

#[derive(Clone)]
enum RetainedSegment {
    Mapped(GuestPhysicalSegment),
    Hole(u64),
}
impl RetainedSegment {
    fn size(&self) -> u64 {
        match self {
            Self::Mapped(segment) => segment.size(),
            Self::Hole(size) => *size,
        }
    }
    fn mapped(&self) -> Option<&GuestPhysicalSegment> {
        match self {
            Self::Mapped(segment) => Some(segment),
            Self::Hole(_) => None,
        }
    }
}

impl RetainedRange {
    /// Join already selected windows without resolving their mappings again.
    pub(crate) fn join(parts: Vec<Self>) -> Result<Self, MapError> {
        let mut segments = Vec::new();
        let mut size = 0u64;
        for part in parts {
            size = size.checked_add(part.size).ok_or(MapError::OutOfRange)?;
            segments.extend(part.segments);
        }
        Ok(Self { segments, size })
    }

    /// Retains only `offset..offset + size`, with offsets from zero. Long-lived
    /// holders keep this rather than a selection that reaches the top of the
    /// GPU address space.
    pub(crate) fn window(&self, offset: u64, size: u64) -> Result<Self, MapError> {
        let end = checked_end(offset, size, self.size)?;
        let mut segments = Vec::new();
        let mut start = 0;
        for segment in &self.segments {
            let segment_end = start + segment.size();
            if start < end && offset < segment_end {
                let from = offset.saturating_sub(start);
                let count = end.min(segment_end) - start - from;
                segments.push(match segment {
                    RetainedSegment::Mapped(mapped) => RetainedSegment::Mapped(
                        mapped.slice(from, count).ok_or(MapError::OutOfRange)?,
                    ),
                    RetainedSegment::Hole(_) => RetainedSegment::Hole(count),
                });
            }
            start = segment_end;
            if start >= end {
                break;
            }
        }
        Ok(Self { segments, size })
    }
    /// Captures current physical owners for already selected CPU ranges.
    /// Texture views use the full storage selection when refreshing a parent.
    pub(crate) fn capture_cpu_ranges(
        view: &DeviceMemoryView<'_>,
        ranges: &[MemoryRange],
    ) -> Result<Self, MapError> {
        let capture = view.capture_mappings();
        let mut size = 0u64;
        let mut segments = Vec::new();
        for range in ranges {
            size = size.checked_add(range.size).ok_or(MapError::OutOfRange)?;
            if range.is_unmapped() {
                if range.size != 0 {
                    segments.push(RetainedSegment::Hole(range.size));
                }
            } else {
                checked_end(range.address, range.size, CPU_ADDRESS_LIMIT)?;
                segments.extend(
                    capture
                        .physical_segments(range.address, range.size)
                        .map_err(MapError::Backing)?
                        .map(RetainedSegment::Mapped),
                );
            }
        }
        Ok(Self { segments, size })
    }

    pub fn len(&self) -> u64 {
        self.size
    }
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Compares selected retained bytes without allocating or consulting mappings.
    pub(crate) fn same_backing_ranges(
        &self,
        offset: u64,
        other: &Self,
        other_start: u64,
        size: u64,
    ) -> bool {
        if offset.checked_add(size).is_none_or(|end| end > self.size)
            || other_start
                .checked_add(size)
                .is_none_or(|end| end > other.size)
        {
            return false;
        }
        if size == 0 {
            return true;
        }
        let mut first = 0;
        let mut skipped = offset;
        while first < self.segments.len() && skipped >= self.segments[first].size() {
            skipped -= self.segments[first].size();
            first += 1;
        }
        let mut second = 0;
        let mut other_offset = other_start;
        while second < other.segments.len() && other_offset >= other.segments[second].size() {
            other_offset -= other.segments[second].size();
            second += 1;
        }
        let mut remaining = size;
        while remaining != 0 {
            let a = &self.segments[first];
            let b = &other.segments[second];
            match (a.mapped(), b.mapped()) {
                (Some(a), Some(b))
                    if a.backing().shares_storage_with(b.backing())
                        && a.offset() + skipped == b.offset() + other_offset => {}
                (None, None) => (),
                _ => return false,
            }
            let count = (a.size() - skipped)
                .min(b.size() - other_offset)
                .min(remaining);
            remaining -= count;
            skipped += count;
            other_offset += count;
            if skipped == a.size() {
                first += 1;
                skipped = 0;
            }
            if other_offset == b.size() {
                second += 1;
                other_offset = 0;
            }
        }
        true
    }

    /// Validates copy bounds before changing output. The offset is within
    /// this retained range; it is not a GPU or CPU virtual address.
    pub fn read(&self, offset: u64, output: &mut [u8]) -> Result<(), MapError> {
        let end = checked_end(offset, output.len() as u64, self.size)?;
        self.visit(
            offset,
            end,
            |segment, backing_offset, buffer_offset, count| {
                let bytes = &mut output[buffer_offset..buffer_offset + count];
                match segment {
                    Some(segment) => segment.backing().read(backing_offset, bytes),
                    None => {
                        bytes.fill(0);
                        Ok(())
                    }
                }
            },
        )
    }

    /// Validates copy bounds before changing bytes. Repeated destinations
    /// are written in retained virtual order. This is host copy behavior, not a
    /// GPU dispatch aliasing or guest fault-atomicity rule.
    pub fn write(&self, offset: u64, input: &[u8]) -> Result<(), MapError> {
        let end = checked_end(offset, input.len() as u64, self.size)?;
        self.visit(
            offset,
            end,
            |segment, backing_offset, buffer_offset, count| match segment {
                Some(segment) => segment
                    .backing()
                    .write(backing_offset, &input[buffer_offset..buffer_offset + count]),
                None => Ok(()),
            },
        )
    }

    fn visit(
        &self,
        offset: u64,
        end: u64,
        mut copy: impl FnMut(
            Option<&GuestPhysicalSegment>,
            u64,
            usize,
            usize,
        ) -> Result<(), GuestMemoryError>,
    ) -> Result<(), MapError> {
        let mut position = 0;
        for segment in &self.segments {
            let segment_end = position + segment.size();
            let start = offset.max(position);
            let stop = end.min(segment_end);
            if start < stop {
                // Segments were checked during capture. Backing size
                // cannot change, and no caller can modify segment metadata.
                copy(
                    segment.mapped(),
                    segment
                        .mapped()
                        .map_or(0, |segment| segment.offset() + start - position),
                    (start - offset) as usize,
                    (stop - start) as usize,
                )
                .map_err(MapError::Backing)?;
            }
            position = segment_end;
            if position >= end {
                break;
            }
        }
        Ok(())
    }
}

fn aligned(value: u64) -> Result<(), MapError> {
    if value & PAGE_MASK == 0 {
        Ok(())
    } else {
        Err(MapError::Unaligned)
    }
}

fn checked_end(address: u64, size: u64, limit: u64) -> Result<u64, MapError> {
    address
        .checked_add(size)
        .filter(|&end| end <= limit)
        .ok_or(MapError::OutOfRange)
}

/// The reservations of `reservations` that overlap `start..end`, in address
/// order. Reservations do not overlap, so only the last one starting below
/// `start` can reach into the range.
fn overlapping(
    reservations: &BTreeMap<u64, u64>,
    start: u64,
    end: u64,
) -> impl Iterator<Item = (u64, u64)> {
    let before = reservations
        .range(..start)
        .next_back()
        .filter(|&(_, &reserved_end)| reserved_end > start);
    before
        .into_iter()
        .chain(reservations.range(start..end))
        .map(|(&from, &to)| (from, to))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_memory::GuestMemory;
    mod common {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/common/mod.rs"));
    }

    #[test]
    fn physical_translation_resolves_all_mapped_pages() {
        const PAGES: u64 = 4097;
        let mut maps = GpuAddressSpace::default();
        for page in 0..PAGES {
            maps.map(
                (page + 1) * PAGE_SIZE,
                (page * 2 + 1) * PAGE_SIZE,
                PAGE_SIZE,
                MappingKind::PITCH,
            )
            .unwrap();
        }
        let range = maps.physical_regions(PAGE_SIZE, PAGES * PAGE_SIZE).unwrap();
        assert_eq!(range.count(), PAGES as usize);
        for (page, range) in range.sub_ranges().enumerate() {
            assert_eq!(
                range,
                MemoryRange::new((page as u64 * 2 + 1) * PAGE_SIZE, PAGE_SIZE)
            );
        }
    }

    #[test]
    fn retired_leaf_copy_faults_before_cpu_access() {
        let mut maps = GpuAddressSpace::default();
        let size = TABLE_SIZE as u64 * PAGE_SIZE;
        maps.map(0, 0, size, MappingKind::PITCH).unwrap();
        maps.unmap(0, size).unwrap();
        let mut calls = 0;
        let result = maps.copy_ranges(0, size as usize, |_, _, _| {
            calls += 1;
            Ok(())
        });
        assert!(matches!(result, Err(MapError::Unmapped { address: 0 })));
        assert_eq!(calls, 0);
        maps.copy_ranges(0, 0, |_, _, _| panic!("empty copy touched CPU memory"))
            .unwrap();
    }

    #[test]
    fn live_view_keeps_sparse_table_and_kind_across_leaves() {
        let boundary = (TABLE_SIZE as u64) * PAGE_SIZE;
        let mut maps = GpuAddressSpace::default();
        maps.map(
            boundary - PAGE_SIZE,
            PAGE_SIZE,
            3 * PAGE_SIZE,
            MappingKind(255),
        )
        .unwrap();
        maps.map(
            ADDRESS_LIMIT - PAGE_SIZE,
            CPU_ADDRESS_LIMIT - PAGE_SIZE,
            PAGE_SIZE,
            MappingKind(255),
        )
        .unwrap();
        let live = maps.read_view();
        assert_eq!(
            live.physical_ranges(boundary - 7, PAGE_SIZE + 14).unwrap(),
            [MemoryRange::new(2 * PAGE_SIZE - 7, PAGE_SIZE + 14)]
        );
        assert_eq!(
            live.translate(ADDRESS_LIMIT - 1).unwrap(),
            CPU_ADDRESS_LIMIT - 1
        );
        assert_eq!(live.kind_at(ADDRESS_LIMIT - 1).unwrap(), MappingKind(255));
        maps.unmap(boundary, PAGE_SIZE).unwrap();
        assert_eq!(
            live.physical_ranges(boundary - PAGE_SIZE, 3 * PAGE_SIZE)
                .unwrap(),
            [
                MemoryRange::new(PAGE_SIZE, PAGE_SIZE),
                MemoryRange::new(u64::MAX, PAGE_SIZE),
                MemoryRange::new(3 * PAGE_SIZE, PAGE_SIZE)
            ]
        );
        drop(maps);
        assert_eq!(live.translate(boundary + PAGE_SIZE).unwrap(), 3 * PAGE_SIZE);
        assert!(matches!(
            live.translate(boundary),
            Err(MapError::Unmapped { .. })
        ));
    }

    #[test]
    fn fragmented_reads_observe_reentrant_next_page_remaps() {
        let (memory, cpu) = common::process(4);
        let owner = memory.retained_owner();
        memory.write(cpu + PAGE_SIZE - 1, &[11]).unwrap();
        memory.write(cpu + 2 * PAGE_SIZE, &[22]).unwrap();
        memory.write(cpu + 3 * PAGE_SIZE, &[33]).unwrap();
        let maps = Arc::new(std::sync::Mutex::new(GpuAddressSpace::default()));
        {
            let mut maps = maps.lock().unwrap();
            maps.map(PAGE_SIZE, cpu, PAGE_SIZE, MappingKind::PITCH)
                .unwrap();
            maps.map(
                2 * PAGE_SIZE,
                cpu + 2 * PAGE_SIZE,
                PAGE_SIZE,
                MappingKind(7),
            )
            .unwrap();
        }
        let live = maps.lock().unwrap().read_view();
        let tracking = owner
            .begin_tracking(cpu, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let edit = maps.clone();
        tracking
            .register_action(Some(Arc::new(move |_, _| {
                let mut maps = edit.try_lock().expect("mapping lock held during tracking");
                maps.map(
                    2 * PAGE_SIZE,
                    cpu + 3 * PAGE_SIZE,
                    PAGE_SIZE,
                    MappingKind(9),
                )
                .unwrap();
            })))
            .unwrap();
        let mut bytes = [0; 2];
        live.read_tracked(&owner.device_view(), 2 * PAGE_SIZE - 1, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [11, 33]);
        assert_eq!(live.kind_at(2 * PAGE_SIZE).unwrap(), MappingKind(9));
        maps.lock()
            .unwrap()
            .unmap(PAGE_SIZE, 2 * PAGE_SIZE)
            .unwrap();
        assert!(matches!(
            live.translate(2 * PAGE_SIZE),
            Err(MapError::Unmapped { .. })
        ));
    }

    /// More than 4096 separate mappings support remaps, live views and unmaps
    /// with their CPU coordinates, kinds and contiguous runs intact.
    #[test]
    fn more_than_4096_mappings_map_remap_live_view_and_unmap() {
        const COUNT: u64 = 5000;
        const GPU: u64 = 1 << 32;
        const CPU: u64 = 1 << 36;
        let kind = |page: u64| MappingKind((page % 3) as u8);
        let mut maps = GpuAddressSpace::default();
        // Adjacent GPU pages with CPU gaps never merge.
        for page in 0..COUNT {
            maps.map(
                GPU + page * PAGE_SIZE,
                CPU + 2 * page * PAGE_SIZE,
                PAGE_SIZE,
                kind(page),
            )
            .unwrap();
        }
        assert_eq!(
            maps.cpu_runs(GPU, GPU + COUNT * PAGE_SIZE).count(),
            COUNT as usize
        );
        for page in [0, 4095, 4096, COUNT - 1] {
            let address = GPU + page * PAGE_SIZE + 5;
            assert_eq!(
                maps.translate(address).unwrap(),
                CPU + 2 * page * PAGE_SIZE + 5
            );
            assert_eq!(maps.kind_at(address).unwrap(), kind(page));
        }
        let live = maps.read_view();
        assert_eq!(
            live.cpu_runs(GPU, GPU + COUNT * PAGE_SIZE).count(),
            COUNT as usize
        );
        assert_eq!(
            live.mapped_size(GPU, COUNT * PAGE_SIZE).unwrap(),
            COUNT * PAGE_SIZE
        );
        // Remap across entries 4000..4100 to one contiguous CPU range.
        let remapped = CPU + 4 * COUNT * PAGE_SIZE;
        maps.map(
            GPU + 4000 * PAGE_SIZE,
            remapped,
            100 * PAGE_SIZE,
            MappingKind::PITCH,
        )
        .unwrap();
        assert_eq!(
            maps.cpu_runs(GPU, GPU + COUNT * PAGE_SIZE).count(),
            COUNT as usize - 99
        );
        assert_eq!(
            maps.translate(GPU + 4050 * PAGE_SIZE).unwrap(),
            remapped + 50 * PAGE_SIZE
        );
        assert_eq!(
            maps.kind_at(GPU + 4099 * PAGE_SIZE).unwrap(),
            MappingKind::PITCH
        );
        assert_eq!(
            maps.translate(GPU + 3999 * PAGE_SIZE).unwrap(),
            CPU + 2 * 3999 * PAGE_SIZE
        );
        assert_eq!(
            maps.translate(GPU + 4100 * PAGE_SIZE).unwrap(),
            CPU + 2 * 4100 * PAGE_SIZE
        );
        assert_eq!(
            live.translate(GPU + 4050 * PAGE_SIZE).unwrap(),
            remapped + 50 * PAGE_SIZE
        );
        // A subrange inside the new run splits it; restoring CPU contiguity
        // merges it back into one run.
        maps.map(GPU + 4040 * PAGE_SIZE, CPU, 2 * PAGE_SIZE, MappingKind(9))
            .unwrap();
        assert_eq!(
            maps.cpu_runs(GPU, GPU + COUNT * PAGE_SIZE).count(),
            COUNT as usize - 97
        );
        assert_eq!(
            maps.translate(GPU + 4041 * PAGE_SIZE).unwrap(),
            CPU + PAGE_SIZE
        );
        assert_eq!(
            maps.translate(GPU + 4042 * PAGE_SIZE).unwrap(),
            remapped + 42 * PAGE_SIZE
        );
        maps.map(
            GPU + 4040 * PAGE_SIZE,
            remapped + 40 * PAGE_SIZE,
            2 * PAGE_SIZE,
            MappingKind::PITCH,
        )
        .unwrap();
        assert_eq!(
            maps.cpu_runs(GPU, GPU + COUNT * PAGE_SIZE).count(),
            COUNT as usize - 99
        );
        // Unmap every other page, then everything.
        for page in (0..COUNT).step_by(2) {
            maps.unmap(GPU + page * PAGE_SIZE, PAGE_SIZE).unwrap();
        }
        assert!(matches!(
            maps.translate(GPU + 4098 * PAGE_SIZE),
            Err(MapError::Unmapped { .. })
        ));
        assert_eq!(
            maps.translate(GPU + 4099 * PAGE_SIZE).unwrap(),
            remapped + 99 * PAGE_SIZE
        );
        assert_eq!(
            maps.translate(GPU + 4999 * PAGE_SIZE).unwrap(),
            CPU + 2 * 4999 * PAGE_SIZE
        );
        maps.unmap(GPU, COUNT * PAGE_SIZE).unwrap();
        assert_eq!(live.pte(GPU), UNMAPPED);
        assert_eq!(maps.mapped_size(GPU, COUNT * PAGE_SIZE).unwrap(), 0);
    }

    /// Two reservations of the size Mario Kart World asks for (about
    /// 5.7 GiB each) allocate only the leaves their unaligned ends share.
    #[test]
    fn large_sparse_reservations_allocate_only_boundary_leaves() {
        const REGION: u64 = 0x1_6ad8_0000;
        let mut maps = GpuAddressSpace::default();
        let first = 0x80_0000_0000 + PAGE_SIZE;
        let second = (first + REGION).next_multiple_of(LEAF_SPAN);
        maps.reserve_sparse(first, REGION).unwrap();
        maps.reserve_sparse(second, REGION).unwrap();
        let allocated = maps
            .table
            .leaves
            .iter()
            .filter(|leaf| leaf.get().is_some())
            .count();
        assert!(allocated <= 4, "{allocated} leaves allocated");
        let mut bytes = [1; 8];
        maps.read_untracked(
            &common::process(1).0.retained_owner().device_view(),
            second + REGION / 2,
            &mut bytes,
        )
        .unwrap();
        assert_eq!(bytes, [0; 8]);
    }

    #[test]
    fn retained_texture_holes_keep_offsets_and_ignore_writes() {
        let (memory, cpu) = common::process(2);
        memory.write(cpu + 13, &[11, 12]).unwrap();
        memory.write(cpu + PAGE_SIZE + 7, &[21, 22]).unwrap();
        let owner = memory.retained_owner();
        let ranges = [
            MemoryRange::new(cpu + 13, 2),
            MemoryRange::new(u64::MAX, 3),
            MemoryRange::new(cpu + PAGE_SIZE + 7, 2),
        ];
        let retained = RetainedRange::capture_cpu_ranges(&owner.device_view(), &ranges).unwrap();
        let mut bytes = [99; 7];
        retained.read(0, &mut bytes).unwrap();
        assert_eq!(bytes, [11, 12, 0, 0, 0, 21, 22]);
        retained.write(1, &[31, 32, 33, 34, 35]).unwrap();
        let mut first = [0; 2];
        let mut last = [0; 2];
        memory.read(cpu + 13, &mut first).unwrap();
        memory.read(cpu + PAGE_SIZE + 7, &mut last).unwrap();
        assert_eq!(first, [11, 31]);
        assert_eq!(last, [35, 22]);
        let same = RetainedRange::capture_cpu_ranges(&owner.device_view(), &ranges).unwrap();
        assert!(retained.same_backing_ranges(0, &same, 0, same.size));
        let different = [
            MemoryRange::new(u64::MAX, 1),
            MemoryRange::new(cpu + 13, 2),
            MemoryRange::new(u64::MAX, 4),
        ];
        let different =
            RetainedRange::capture_cpu_ranges(&owner.device_view(), &different).unwrap();
        assert!(!retained.same_backing_ranges(0, &different, 0, different.size));
        memory.set_heap_size(0).unwrap();
        retained.read(0, &mut bytes).unwrap();
        assert_eq!(bytes, [11, 31, 0, 0, 0, 35, 22]);
    }
}
