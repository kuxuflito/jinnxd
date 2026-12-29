//! Memory pools on the executor. Buffer ranges reach the game's own pages through Vulkan imports,
//! in windows that pools share (`windows`), each imported at its first buffer use.
//! The GPU reads CPU writes in place. GPU writes reach the CPU through the host-read barrier at
//! the end of each renderer submission, before its fence completes. The imports are host-coherent,
//! so `FlushMappedRange` and `InvalidateMappedRange` need no host cache maintenance.
//!
//! A buffer address names a pool and offset through the pools' address ranges. Each buffer range
//! must fit in one import window. A pool keeps its piece of each window it uses, by the slot of
//! the window's span. Virtual addresses resolve to physical pool storage before window placement.
//!
//! `UpdateUniformBuffer` writes reach pool storage at a commit (`waiting`); every access to
//! their bytes through a pool range, and every GPU write over them, commits them first.
//!
//! Shader address accesses reach the pools through the GPU address space (`segments`) on a
//! device with address segments, and through the address tables (`addresses`) elsewhere. The
//! address space binds every GPU-visible pool's storage and the mappings of every addressed
//! virtual pool (`virtual_extents`) before the first command whose program accesses addresses,
//! and follows pool, mapping and resident chunk changes from then on.
mod addresses;
mod coherency;
mod composite;
mod live;
mod lookup;
mod metadata;
mod pages;
mod placement;
mod resident;
mod segment_ranges;
mod segments;
mod updates;
mod virtual_extents;
mod waiting;
mod windows;
/// The alignment of a pool buffer's device address. Translated shaders access storage in
/// naturally aligned units of up to 16 bytes, which stay aligned on the device when the buffer's
/// address keeps the guest address's alignment.
const DEVICE_ADDRESS_ALIGNMENT: u64 = 16;
pub(crate) use coherency::ReleasedWord;
pub(crate) use segment_ranges::{Containment, RangeAccess, Reported};
pub(crate) use segments::AttentionStamp;
pub(crate) use updates::UniformPages;

use super::{
    memory::{ADDRESS_SPACE_SIZE, CpuAccess},
    unsupported::unsupported,
    virtual_pools::{self, BackingAddress},
};
use addresses::AddressTables;
use jinnxd_gpu::{
    FinalizedPools, HostDriverContext, HostDriverError, PoolAddress, PoolRegistration,
};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::PAGE_SIZE;
use jinnxd_shader::device_address::GlobalAddressUse;
use jinnxd_vulkan::{
    Device, GuestMemoryImport,
    driver::{DriverRange, DriverRecorder, Parts},
    gal::{OwnedBuffer, ThreadedRenderer},
};
pub(crate) use pages::Pages;
pub(crate) use resident::UPLOAD_SLICE_BYTES;
use segments::AddressSpace;
use std::{collections::VecDeque, ops::Range, sync::Arc};

/// A direct physical range or a virtual range that needs one host buffer over several units.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolSpan {
    pub(crate) id: Option<u32>,
    pub(crate) start: u64,
    pub(crate) size: u64,
}

impl PoolSpan {
    fn physical(id: u32, start: u64, size: u64) -> Self {
        Self {
            id: Some(id),
            start,
            size,
        }
    }

    pub(crate) fn is_composite(self) -> bool {
        self.id.is_none()
    }

    pub(crate) fn storage(self) -> (u64, u64) {
        (self.start, self.size)
    }

    pub(crate) fn with_size(self, size: u64) -> Self {
        Self { size, ..self }
    }

    pub(crate) fn suffix(self, prefix: u64) -> Self {
        Self {
            start: self.start + prefix,
            size: self.size - prefix,
            ..self
        }
    }
}

/// Index data already placed, or a virtual span that needs segment bookkeeping first.
pub(crate) enum IndexRange {
    Placed(DriverRange),
    Composite(PoolSpan),
}

/// A pool the executor learns of before any work that uses it.
pub(crate) struct NewPool {
    pub(crate) id: u32,
    pub(crate) registration: PoolRegistration,
    pub(crate) storage: u64,
    pub(crate) size: u64,
    /// Whether the storage address is itself GPU-visible, apart from any virtual mappings.
    pub(crate) gpu_visible: bool,
    /// The pool's place in the order of pool initializations ([`PoolRanges::initialized`]).
    pub(crate) initialized: u64,
    pub(crate) cpu_access: CpuAccess,
    pub(crate) cpu_mappable: bool,
    pub(crate) physical: bool,
    pub(crate) compressible: bool,
    /// Whether the game declared the pool to hold shader code, which the driver reads on the
    /// CPU when a program is set.
    pub(crate) shader_code: bool,
}

/// The live pools' storage ranges as a submission saw them.
#[derive(Clone, Default)]
pub(crate) struct PoolRanges {
    /// Each pool's storage start, end and id, by start.
    pub(crate) ranges: Arc<[(u64, u64, u32)]>,
    /// The largest end among `ranges` up to and including each one, which ends a backward
    /// search once no earlier pool reaches the searched end.
    reach: Arc<[u64]>,
    /// The pool initializations so far.
    pub(crate) initialized: u64,
    /// Changes when a pool enters or leaves the snapshot.
    revision: u64,
}

impl PoolRanges {
    pub(crate) fn insert(&mut self, start: u64, end: u64, id: u32) {
        let mut ranges = self.ranges.to_vec();
        let at = ranges.partition_point(|&(address, ..)| address < start);
        ranges.insert(at, (start, end, id));
        self.set_ranges(ranges.into());
        self.initialized += 1;
    }

    pub(crate) fn remove(&mut self, id: u32) {
        let ranges: Arc<[_]> = self
            .ranges
            .iter()
            .copied()
            .filter(|&(_, _, pool)| pool != id)
            .collect();
        if ranges.len() != self.ranges.len() {
            self.set_ranges(ranges);
        }
    }

    fn set_ranges(&mut self, ranges: Arc<[(u64, u64, u32)]>) {
        self.reach = ranges
            .iter()
            .scan(0, |reach, &(_, end, _)| {
                *reach = end.max(*reach);
                Some(*reach)
            })
            .collect();
        self.ranges = ranges;
        self.revision += 1;
    }
}

/// The executor's pools, by pool generation.
pub(crate) struct HostPools {
    memory: RetainedProcessMemory,
    pools: Vec<Option<HostPool>>,
    /// Live pools indexed by storage range so overlap queries skip finalized pool slots.
    live_pools: live::LivePools,
    /// The pools the running submission saw.
    ranges: PoolRanges,
    /// The pool over each page, as the running submission saw it.
    pool_pages: Arc<Pages>,
    pages: Pages,
    /// The uniform pages that hold kept `UpdateUniformBuffer` bytes.
    shadowed: updates::ShadowedPages,
    /// The ranges of `UpdateUniformBuffer` writes and their completions, oldest first.
    uniform_writes: VecDeque<(u64, u64, u64)>,
    /// The `UpdateUniformBuffer` writes that wait for their commit.
    waiting: waiting::WaitingUpdates,
    /// The GPU writes in flight, other than updates.
    gpu_writes: waiting::GpuWrites,
    /// The completion that follows the commands recorded now.
    recording: u64,
    /// How many times `finish_writes` or `finish_writes_in_range` ended the recorded writes.
    finishes: u64,
    backing: PoolBacking,
    addresses: Option<AddressTables>,
    /// The dirty ranges that pool changes and window imports hand to the address tables.
    address_dirty: Option<Vec<Range<u64>>>,
    /// The GPU address space on a device with address segments, from the first command whose
    /// program accesses addresses.
    address_space: Option<AddressSpace>,
    /// The later uniform updates that must survive address-store retirement.
    address_update_spans: Vec<Range<u64>>,
    /// The spans of the updates a resident commit writes, kept for their capacity.
    committed_spans: Vec<Range<u64>>,
    /// The mappings in executor order, by their virtual mapping unit.
    virtual_addresses: Vec<(u64, BackingAddress)>,
    /// The mapped virtual units by the process address of their storage, on a device with
    /// address segments: `(storage, gpu)`.
    virtual_by_storage: std::collections::BTreeSet<(u64, u64)>,
    /// Single-cache-line superpage filter over `virtual_by_storage` so ranges whose storage
    /// cannot overlap any virtual mapping skip the `BTreeSet` traversal.
    virtual_storage_filter: segment_ranges::VirtualStorageFilter,
    virtual_pools: virtual_extents::VirtualExtents,
    composite: composite::Views,

    /// Raised when a pool is added or released, a pool snapshot with a different map or pool
    /// over each page is selected, or a virtual mapping changes. A range resolved under an older
    /// generation is resolved again.
    generation: u64,
    /// Raised when a submission begins with CPU writes to resident chunks that may not have
    /// reached them (`begin_submission_sync`).
    cpu_write_syncs: u64,
    /// On a device with address segments, the resident chunks a range wanted during a command,
    /// as `(pool, chunk)`, which arrive at its end (`materialize_arrivals`).
    arrivals: Vec<(u32, usize)>,
}
enum PoolBacking {
    Unstarted,
    Imported {
        windows: windows::Windows,
        import: GuestMemoryImport,
        renderer: ThreadedRenderer,
    },
    Resident {
        resident: Box<resident::ResidentPools>,
        fallback: Option<(windows::Windows, GuestMemoryImport)>,
        renderer: ThreadedRenderer,
    },
}
struct HostPool {
    storage: u64,
    size: u64,
    initialized: u64,
    gpu_visible: bool,
    /// Whether the address segments show the storage at its own GPU address: a GPU-visible
    /// pool's, and where units bind device memory only, every pool's whose chunks are views of
    /// the segments (`ResidentPools::segment_view`).
    in_segments: bool,
    /// The piece of a window that holds the pool's ranges starting in each slot of
    /// `windows::STRIDE` bytes, counted from the slot of the pool's start; filled at first use.
    pieces: Vec<Option<windows::Piece>>,
}
impl HostPool {
    fn storage(&self) -> std::ops::Range<u64> {
        self.storage..self.storage + self.size
    }
    /// The index in `pieces` of the slot of `address`.
    fn slot(&self, address: u64) -> usize {
        (address / windows::STRIDE - self.storage / windows::STRIDE) as usize
    }
}

impl HostPools {
    pub(crate) fn new(memory: RetainedProcessMemory, uniform_pages: Arc<UniformPages>) -> Self {
        Self {
            memory,
            pools: Vec::new(),
            live_pools: live::LivePools::default(),
            ranges: PoolRanges::default(),
            pool_pages: Arc::new(Pages::new(uniform_pages.clone())),
            pages: Pages::new(uniform_pages),
            shadowed: updates::ShadowedPages::default(),
            uniform_writes: VecDeque::new(),
            waiting: waiting::WaitingUpdates::default(),
            gpu_writes: waiting::GpuWrites::default(),
            recording: 1,
            finishes: 0,
            backing: PoolBacking::Unstarted,
            addresses: None,
            address_dirty: None,
            address_space: None,
            address_update_spans: Vec::new(),
            committed_spans: Vec::new(),
            virtual_addresses: Vec::new(),
            virtual_by_storage: std::collections::BTreeSet::new(),
            virtual_storage_filter: segment_ranges::VirtualStorageFilter::default(),
            virtual_pools: Default::default(),
            composite: Default::default(),

            generation: 0,
            cpu_write_syncs: 0,
            arrivals: Vec::new(),
        }
    }
    pub(crate) fn start_imported(&mut self, import: GuestMemoryImport, renderer: ThreadedRenderer) {
        self.backing = PoolBacking::Imported {
            windows: windows::Windows::default(),
            import,
            renderer,
        };
    }
    pub(crate) fn start_resident(
        &mut self,
        device: Arc<Device>,
        renderer: ThreadedRenderer,
        parts: Arc<Parts>,
        finalized: FinalizedPools,
        fallback_import: Option<GuestMemoryImport>,
    ) {
        let segment_units = device.address_segments();
        self.backing = PoolBacking::Resident {
            resident: Box::new(resident::ResidentPools::new(
                device,
                renderer.clone(),
                parts,
                finalized,
                self.memory.clone(),
                segment_units,
            )),
            fallback: fallback_import.map(|import| (windows::Windows::default(), import)),
            renderer,
        };
    }
    pub(crate) fn is_resident(&self) -> bool {
        matches!(self.backing, PoolBacking::Resident { .. })
    }
    pub(crate) fn note_image_backing(&mut self, image: &crate::image_table::NewImage) {
        let PoolBacking::Resident { resident, .. } = &mut self.backing else {
            return;
        };
        match image.backing {
            crate::image_table::Backing::Storage(storage) => {
                resident.note_image_range(storage.pool, storage.address, image.size);
            }
            crate::image_table::Backing::Paged => {
                for page in &image.pages {
                    if let Some(address) = page.address {
                        resident.note_image_range(address.pool.id, address.address, page.size);
                    }
                }
            }
            crate::image_table::Backing::BeforeTiles
            | crate::image_table::Backing::Unmapped
            | crate::image_table::Backing::Discontiguous => {}
        }
    }
    pub(super) fn imported_access(&self) -> Option<GuestMemoryImport> {
        match &self.backing {
            PoolBacking::Imported { import, .. }
            | PoolBacking::Resident {
                fallback: Some((_, import)),
                ..
            } => Some(*import),
            PoolBacking::Resident { fallback: None, .. } | PoolBacking::Unstarted => None,
        }
    }
    /// Whether the address segments' units show homes of device memory, which hold every
    /// pool's bytes, rather than imports of guest pages.
    fn unit_homes(&self) -> bool {
        matches!(&self.backing, PoolBacking::Resident { resident, .. } if resident.unit_homes())
    }
    /// The import address segments' units show guest pages through.
    fn segment_import(&self) -> GuestMemoryImport {
        self.imported_access()
            .expect("a device with address segments imports guest memory")
    }
    pub(in crate::pools) fn windows_find(&self, range: &Range<u64>) -> Option<windows::Piece> {
        match &self.backing {
            PoolBacking::Imported { windows, .. }
            | PoolBacking::Resident {
                fallback: Some((windows, _)),
                ..
            } => windows.find(range),
            PoolBacking::Resident { fallback: None, .. } | PoolBacking::Unstarted => None,
        }
    }

    /// The generation ranges are resolved under.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
    /// Retains the pool over each page before later resource work changes it.
    pub(crate) fn pool_pages(&self) -> Arc<Pages> {
        self.pool_pages.clone()
    }
    /// Selects the batch's captured address map and pool over each page.
    pub(crate) fn exchange_ranges(&mut self, ranges: &mut PoolRanges, pages: &mut Arc<Pages>) {
        let same_pages = Arc::ptr_eq(&self.pool_pages, pages);
        std::mem::swap(&mut self.pool_pages, pages);
        self.select_ranges(ranges, same_pages);
    }
    /// Selects a step's captured address map over the executor's pool over each page.
    pub(crate) fn exchange_pool_ranges(&mut self, ranges: &mut PoolRanges) {
        self.select_ranges(ranges, true);
    }
    /// Swaps in `ranges`, raising the generation unless the map and, as `same_pages` tells, the
    /// pool over each page are the ones selected before. A map or page table is never changed
    /// while two owners share it (`PoolRanges::set_ranges`, `Arc::make_mut`), so the same
    /// allocation holds the same map.
    fn select_ranges(&mut self, ranges: &mut PoolRanges, same_pages: bool) {
        let same_map = Arc::ptr_eq(&self.ranges.ranges, &ranges.ranges);
        std::mem::swap(&mut self.ranges, ranges);
        if !(same_map && same_pages) {
            self.generation += 1;
        }
    }
    /// Registers a pool whose windows are imported at first use. A window over its storage that
    /// imported other pages than the process maps there now is retired.
    pub(crate) fn add(
        &mut self,
        pool: NewPool,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        // Physical pools back virtual mappings, so their storage too is process memory.
        let end = pool.storage + pool.size;
        if end > ADDRESS_SPACE_SIZE {
            return Err(unsupported(
                "nvnMemoryPoolInitialize",
                "pool storage outside process memory",
            ));
        }
        self.generation += 1;
        let index = pool.id as usize;
        if self.pools.len() <= index {
            self.pools.resize_with(index + 1, || None);
        }
        let unit_homes = self.unit_homes();
        let in_segments = match &self.backing {
            PoolBacking::Resident { resident, .. } if unit_homes => resident.segment_view(&pool),
            _ => pool.gpu_visible,
        };
        if let Some(previous) = &self.pools[index] {
            self.live_pools.remove(previous.storage, pool.id);
        }
        self.pools[index] = Some(HostPool {
            storage: pool.storage,
            size: end - pool.storage,
            initialized: pool.initialized,
            gpu_visible: pool.gpu_visible,
            in_segments,
            pieces: Vec::new(),
        });
        self.live_pools.insert(live::LivePool {
            start: pool.storage,
            end,
            id: pool.id,
            gpu_visible: pool.gpu_visible,
            in_segments,
        });
        if let Some(space) = &mut self.address_space {
            let retired = space.retire_remapped(&(pool.storage..end), &self.memory, recorder)?;
            self.composite.retire_storage(&retired, recorder);
            self.forget_pieces(&retired);
            // The executor's table keeps a released import until its last use completes.
            for buffer in self.release_unused_imports(recorder) {
                buffer.dispose()?;
            }
        }
        match &mut self.backing {
            PoolBacking::Imported { windows, .. } => {
                let retired = windows.retire_remapped(pool.storage..end, &self.memory);
                self.composite.retire_storage(&retired, recorder);
                self.forget_pieces(&retired);
            }
            PoolBacking::Resident {
                resident, fallback, ..
            } => {
                let (evicted, buffers) = resident.add(&pool, in_segments, recorder)?;
                if let Some((windows, _)) = fallback {
                    let retired = windows.retire_remapped(pool.storage..end, &self.memory);
                    self.composite.retire_storage(&retired, recorder);
                    self.forget_pieces(&retired);
                }
                self.apply_resident_evictions(evicted, buffers, recorder)?;
            }
            PoolBacking::Unstarted => unreachable!("the executor starts before adding pools"),
        }
        if pool.gpu_visible
            && let Some(dirty) = &mut self.address_dirty
        {
            dirty.push(pool.storage..end);
        }
        if pool.gpu_visible {
            let pages = Arc::make_mut(&mut self.pool_pages);
            let mut address = pool.storage;
            while address < end {
                pages.ensure(address).pool = Some(pool.id);
                address += PAGE_SIZE;
            }
            // A new or released directly visible pool's storage keeps no updates.
            self.shadowed
                .retire(&self.pages.uniforms, pool.storage, pool.size, u64::MAX);
        }
        if unit_homes && in_segments {
            self.add_home_users(&(pool.storage..end), recorder)?;
        }
        if in_segments {
            self.bind_storage(&(pool.storage..end), recorder)?;
        }
        if unit_homes && (pool.gpu_visible || pool.physical) {
            self.materialize_pool(pool.id, recorder)?;
        }
        Ok(())
    }
    /// Counts the pool over `storage` as a user of the homes of its units, giving homes to the
    /// units without one.
    fn add_home_users(
        &mut self,
        storage: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let PoolBacking::Resident { resident, .. } = &self.backing else {
            unreachable!("units have homes only for resident pools");
        };
        let renderer = resident.renderer().clone();
        self.address_space(&renderer, recorder)?
            .add_home_users(segments::units_over(storage), recorder)
    }
    /// Gives every chunk of pool `id` its buffer and the pool's bytes, where units have homes:
    /// a view of the segment over the units' homes, or memory of its own for a pool whose
    /// chunks virtual units bind on its own grid.
    fn materialize_pool(
        &mut self,
        id: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let PoolBacking::Resident { resident, .. } = &mut self.backing else {
            unreachable!("units have homes only for resident pools");
        };
        let mut space = self.address_space.as_mut();
        resident.materialize_pool(
            id,
            |gpu, recorder| match &mut space {
                Some(space) => space.chunk_view(gpu, recorder),
                None => Ok(None),
            },
            recorder,
        )
    }
    /// Removes a finalized pool after earlier batches execute, and returns the buffers of the
    /// windows no live pool overlaps then, which outlive the renderer work issued so far. The
    /// driver's table drops them once the parts that used them completed.
    pub(crate) fn release(
        &mut self,
        id: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<Vec<OwnedBuffer>, HostDriverError> {
        let Some(pool) = self.pools.get_mut(id as usize).and_then(Option::take) else {
            return Ok(Vec::new());
        };
        self.live_pools.remove(pool.storage, id);
        self.generation += 1;
        if pool.gpu_visible
            && let Some(dirty) = &mut self.address_dirty
        {
            dirty.push(pool.storage());
        }
        if pool.gpu_visible {
            let pool_end = pool.storage + pool.size;
            let mut overlapping: smallvec::SmallVec<[(u32, Range<u64>); 4]> = self
                .live_pools
                .overlapping(pool.storage..pool_end)
                .filter(|other| other.gpu_visible)
                .map(|other| (other.id, other.storage()))
                .collect();
            overlapping.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let pages = Arc::make_mut(&mut self.pool_pages);
            let mut address = pool.storage;
            while address < pool_end {
                if pages.get(address).is_some_and(|page| page.pool == Some(id)) {
                    let replacement = overlapping
                        .iter()
                        .find_map(|(other_id, span)| span.contains(&address).then_some(*other_id));
                    pages.ensure(address).pool = replacement;
                }
                address += PAGE_SIZE;
            }
            // A new or released directly visible pool's storage keeps no updates.
            self.shadowed
                .retire(&self.pages.uniforms, pool.storage, pool.size, u64::MAX);
        }
        let live_pools = &self.live_pools;
        match &mut self.backing {
            PoolBacking::Imported { windows, .. } => {
                let retired = windows.release(
                    pool.storage(),
                    |covered| live_pools.any_overlapping(covered.clone()),
                    |buffer, recorder| self.composite.retire_source(buffer, recorder),
                    recorder,
                );
                self.release_chunk_buffers(&[pool.storage()], &[], recorder)?;
                Ok(retired)
            }
            PoolBacking::Resident {
                resident, fallback, ..
            } => {
                let released = resident.release(id, recorder)?;
                for &buffer in &released {
                    self.composite.retire_source(buffer, recorder);
                }
                let retired = if let Some((windows, _)) = fallback {
                    windows.release(
                        pool.storage(),
                        |covered| live_pools.any_overlapping(covered.clone()),
                        |buffer, recorder| self.composite.retire_source(buffer, recorder),
                        recorder,
                    )
                } else {
                    Vec::new()
                };
                let mut released = released;
                if pool.in_segments
                    && let Some(space) = &mut self.address_space
                {
                    released.extend(space.remove_home_users(segments::units_over(&pool.storage())));
                }
                // The pool's units, and the virtual units mapped onto it, leave the address
                // space before its chunks' memory, the homes no pool is over and the imports no
                // pool uses do.
                self.release_chunk_buffers(&[pool.storage()], &released, recorder)?;
                let mut retired = retired;
                retired.extend(self.release_unused_imports(recorder));
                Ok(retired)
            }
            PoolBacking::Unstarted => Ok(Vec::new()),
        }
    }
    /// Resolves the whole binding, including the prefix needed for host alignment.
    pub(crate) fn resolve_range(
        &self,
        (address, size): (u64, u64),
        alignment: u64,
        entry: &'static str,
    ) -> Result<PoolSpan, HostDriverError> {
        let start = address & !(alignment - 1);
        let size = size + (address - start);
        match self.physical_span(start, size) {
            Some(span) => Ok(span),
            None => self.resolve_virtual_range(start, size, entry),
        }
    }

    /// A span in the physical pools visible to the current submission.
    fn physical_span(&self, start: u64, size: u64) -> Option<PoolSpan> {
        self.containing(start, size)
            .map(|id| PoolSpan::physical(id, start, size))
    }

    /// Resolves a span that the physical pool lookup could not hold.
    fn resolve_virtual_range(
        &self,
        start: u64,
        size: u64,
        entry: &'static str,
    ) -> Result<PoolSpan, HostDriverError> {
        if !virtual_pools::WINDOW.contains(&start) {
            return Err(buffer_outside_pool(entry));
        }
        Ok(self.virtual_span(start, size, entry))
    }

    /// Whether `address` lies in a physical pool of the current submission or in the window of
    /// virtual pools, where any address counts, reserved or not.
    pub(crate) fn holds(&self, address: u64) -> bool {
        virtual_pools::WINDOW.contains(&address) || self.containing(address, 1).is_some()
    }

    /// The span of a bound uniform or storage buffer, from `alignment` below its address, cut at
    /// its physical pool's end; none for an address outside every pool. A bind can overstate its
    /// buffer's size and can outlive its pool. The console's shaders fault only when they reach
    /// bytes no pool holds, so a program may declare such a binding.
    pub(crate) fn resolve_bound(
        &self,
        (address, size): (u64, u64),
        alignment: u64,
        entry: &'static str,
    ) -> Option<PoolSpan> {
        let start = address & !(alignment - 1);
        let size = size + (address - start);
        self.physical_span(start, size)
            .or_else(|| self.cut_at_pool_end(start, size, entry))
    }

    pub(crate) fn inferred_storage(
        &self,
        (address, size): (u64, u64),
        alignment: u64,
        entry: &'static str,
    ) -> Option<PoolSpan> {
        if self.containing(address, 1).is_some() {
            return self.resolve_bound((address, size), alignment, entry);
        }
        let start = address & !(alignment - 1);
        if !virtual_pools::WINDOW.contains(&start) {
            return None;
        }
        let size = self.virtual_extent(start, size + address - start);
        Some(self.virtual_span(start, size, entry))
    }

    /// The buffer range of the image's pool, cut at its end. The image loader checks the
    /// registration's lifetime, and the executor retains its pool id with the queued work.
    pub(crate) fn image_range(
        &mut self,
        (address, size): (PoolAddress, u64),
        entry: &'static str,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let start = address.address;
        let Some(end) = self.buffer_end(address) else {
            return Ok(None);
        };
        let Some(renderer) = self.renderer() else {
            return Ok(None);
        };
        self.place_physical_range(
            (address.pool.id, start, size.min(end - start)),
            RangeAccess::Read,
            entry,
            recorder,
            &renderer,
        )
        .map(Some)
    }
    /// The renderer the pools' buffers belong to; none before the executor starts.
    fn renderer(&self) -> Option<ThreadedRenderer> {
        match &self.backing {
            PoolBacking::Imported { renderer, .. } | PoolBacking::Resident { renderer, .. } => {
                Some(renderer.clone())
            }
            PoolBacking::Unstarted => None,
        }
    }
    /// The end of the pool storage `address` lies in, when a submission's buffer ranges reach
    /// it: a physical pool with no direct GPU access never belongs to them.
    fn buffer_end(&self, address: PoolAddress) -> Option<u64> {
        let pool = self.pools.get(address.pool.id as usize)?.as_ref()?;
        let storage = pool.storage();
        (pool.gpu_visible
            && pool.initialized <= self.ranges.initialized
            && storage.contains(&address.address))
        .then_some(storage.end)
    }
    /// The buffer range over the `size` bytes of pool storage at `address` themselves, where the
    /// GPU reads what the CPU last wrote. None where pools are not imports of guest memory,
    /// whose buffers hold copies, and for storage no buffer range reaches whole.
    pub(crate) fn imported_storage(
        &mut self,
        (address, size): (PoolAddress, u64),
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        const ENTRY: &str = "nvnTextureInitialize";
        let PoolBacking::Imported { renderer, .. } = &self.backing else {
            return Ok(None);
        };
        let renderer = renderer.clone();
        let (id, start) = (address.pool.id, address.address);
        if self
            .buffer_end(address)
            .is_none_or(|end| end - start < size)
        {
            return Ok(None);
        }
        let range = self.attend_units(
            (start, size),
            (Containment::Whole, RangeAccess::Read),
            ENTRY,
            &renderer,
            recorder,
        )?;
        if range.is_some() {
            return Ok(range);
        }
        let piece = self.piece(id, start..start + size, ENTRY, recorder, &renderer)?;
        self.access_storage_synced(None, (start, size), RangeAccess::Read, recorder)?;
        Ok(Some(DriverRange {
            buffer: piece.index,
            offset: piece.offset_of(start),
            size,
        }))
    }
    #[cold]
    fn cut_at_pool_end(&self, start: u64, size: u64, entry: &'static str) -> Option<PoolSpan> {
        let Some(id) = self.containing(start, 1) else {
            return virtual_pools::WINDOW
                .contains(&start)
                .then(|| self.virtual_span(start, size, entry));
        };
        let pool = self.pools[id as usize].as_ref().expect("a containing pool");
        Some(PoolSpan::physical(
            id,
            start,
            pool.storage + pool.size - start,
        ))
    }

    /// The range an indirect indexed draw can read before its index count is known.
    pub(crate) fn index_range(
        &mut self,
        address: u64,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<IndexRange, HostDriverError> {
        let Some(id) = self.containing(address, 1) else {
            return self.virtual_indices(address, entry, recorder, context);
        };
        let pool_end = self.pools[id as usize]
            .as_ref()
            .expect("a listed pool")
            .storage()
            .end;
        let range = self.place_physical_subspan(
            id,
            address,
            pool_end - address,
            entry,
            recorder,
            context.gal(),
        )?;
        if self.waiting.touches(&(address..address + range.size)) {
            self.commit_updates(recorder)?;
        }
        Ok(IndexRange::Placed(range))
    }

    #[cold]
    fn virtual_indices(
        &mut self,
        address: u64,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<IndexRange, HostDriverError> {
        let max_extent = if self.is_resident() {
            resident::CHUNK_BYTES
        } else {
            windows::WINDOW_BYTES
        };
        let size = self.virtual_extent(address, max_extent);
        let span = self.resolve_virtual_range(address, size, entry)?;
        // Preserve the single-window extent when contiguous storage has a shorter import piece.
        if let Some(id) = span.id {
            let range = self.place_physical_subspan(
                id,
                span.start,
                span.size,
                entry,
                recorder,
                context.gal(),
            )?;
            self.access_storage((span.start, range.size), RangeAccess::Read, recorder)?;
            return Ok(IndexRange::Placed(range));
        }
        Ok(IndexRange::Composite(span))
    }

    pub(crate) fn place_range(
        &mut self,
        span: PoolSpan,
        access: RangeAccess,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        self.place_storage_range(span, 0, access, entry, recorder, context)
    }

    /// Places a storage descriptor's aligned range. The shader reaches only the suffix.
    pub(crate) fn place_storage_range(
        &mut self,
        span: PoolSpan,
        prefix: u64,
        access: RangeAccess,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        let Some(id) = span.id else {
            return self.place_composite(span, access, prefix, entry, recorder, context);
        };
        let (start, size) = span.storage();
        self.place_physical_range((id, start, size), access, entry, recorder, context.gal())
    }

    /// The buffer range over `size` bytes at `start` of pool `id`, ordered for `access`.
    fn place_physical_range(
        &mut self,
        (id, mut start, size): (u32, u64, u64),
        access: RangeAccess,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<DriverRange, HostDriverError> {
        if size == 0 {
            // No byte lies at the pool's end: an empty range there takes the home of the last
            // page.
            let pool = self.pools[id as usize].as_ref().expect("a listed pool");
            if start == pool.storage + pool.size {
                start -= PAGE_SIZE;
            }
        }
        let use_resident = match &self.backing {
            PoolBacking::Resident {
                fallback: Some(_), ..
            } => self.takes_resident(id, (start, size), recorder),
            PoolBacking::Resident { fallback: None, .. } => true,
            _ => false,
        };
        if use_resident && let PoolBacking::Resident { resident, .. } = &mut self.backing {
            let placed = match resident.range(id, start, size, recorder)? {
                Some(result) => result,
                None => {
                    if let Some(range) = self.crossing_segment_range(
                        (id, start, size),
                        access,
                        entry,
                        renderer,
                        recorder,
                    )? {
                        self.access_storage_synced(Some(id), (start, size), access, recorder)?;
                        return Ok(range);
                    }
                    if access.is_written() {
                        return Err(unsupported(
                            entry,
                            "a written physical buffer range crossing a 64 MiB chunk boundary",
                        ));
                    }
                    return self.gather_cross_chunk(id, start, size, entry, recorder, renderer);
                }
            };
            if let Some(materialized) = placed.newly_materialized {
                self.chunk_materialized(materialized, recorder)?;
            }
            self.access_storage_synced(Some(id), (start, size), access, recorder)?;
            return Ok(placed.range);
        }
        let piece = self.piece(id, start..start + size, entry, recorder, renderer)?;
        self.access_storage_synced(None, (start, size), access, recorder)?;
        Ok(DriverRange {
            buffer: piece.index,
            offset: piece.offset_of(start),
            size,
        })
    }

    /// The range in its address segment of `size` bytes at `start` of pool `id`, which no one chunk
    /// holds, where the segments show the pool at its own address: its units show each chunk's
    /// memory, and where no chunk holds them the import or the unit's home. None on a device
    /// without segments, for a pool the segments do not show, and for a range that ends past
    /// its segment.
    #[cold]
    fn crossing_segment_range(
        &mut self,
        (id, start, size): (u32, u64, u64),
        access: RangeAccess,
        entry: &'static str,
        renderer: &ThreadedRenderer,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<DriverRange>, HostDriverError> {
        let in_segments = self.pools[id as usize]
            .as_ref()
            .is_some_and(|pool| pool.in_segments);
        if !in_segments {
            return Ok(None);
        }
        self.attend_units(
            (start, size),
            (Containment::Whole, access),
            entry,
            renderer,
            recorder,
        )
    }

    /// The piece of pool `id` that holds `range`, from the window imported at its first use; on
    /// a device with address segments from the cell import that holds it, or from a window when
    /// the range crosses the import's end.
    fn piece(
        &mut self,
        id: u32,
        range: std::ops::Range<u64>,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<windows::Piece, HostDriverError> {
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        if let Some(Some(piece)) = pool.pieces.get(pool.slot(range.start))
            && piece.holds(&range)
        {
            return Ok(*piece);
        }
        self.place(id, range, entry, recorder, renderer)
    }
    /// Finds or imports the window that holds `range` of pool `id`, and keeps the pool's piece
    /// of it.
    #[cold]
    fn place(
        &mut self,
        id: u32,
        range: std::ops::Range<u64>,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<windows::Piece, HostDriverError> {
        let storage = self.pools[id as usize]
            .as_ref()
            .expect("a listed pool")
            .storage();
        // No pool keeps a window over pages a cell import holds, so only the ranges that cross
        // the import's end take one, and every other use names the import.
        let keep = !recorder.address_segments();
        if !keep && let Some(piece) = self.import_piece(id, &range, recorder, renderer)? {
            return Ok(piece);
        }
        let piece = match &mut self.backing {
            PoolBacking::Imported { windows, .. }
            | PoolBacking::Resident {
                fallback: Some((windows, _)),
                ..
            } => match windows.find(&range) {
                Some(piece) => piece,
                None => {
                    let (piece, retired) = windows.import(
                        range.clone(),
                        storage.clone(),
                        entry,
                        &self.memory,
                        recorder,
                        renderer,
                    )?;
                    self.forget_pieces(&retired);
                    piece
                }
            },
            PoolBacking::Resident { fallback: None, .. } | PoolBacking::Unstarted => {
                unreachable!("resident fallback piece requested without guest import support")
            }
        };
        let piece = piece.within(&storage);
        Ok(if keep {
            self.keep_piece(id, &range, piece)
        } else {
            piece
        })
    }
    /// The piece of the cell import that holds `range` of pool `id`, kept as the pool's piece;
    /// none when the range crosses the import's end.
    fn import_piece(
        &mut self,
        id: u32,
        range: &Range<u64>,
        recorder: &mut DriverRecorder,
        renderer: &ThreadedRenderer,
    ) -> Result<Option<windows::Piece>, HostDriverError> {
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        if let Some(Some(piece)) = pool.pieces.get(pool.slot(range.start))
            && piece.holds(range)
        {
            return Ok(Some(*piece));
        }
        let storage = pool.storage();
        self.address_space(renderer, recorder)?;
        let space = self
            .address_space
            .as_mut()
            .expect("the address space started");
        Ok(space
            .window_piece(range, &self.memory, recorder)?
            .map(|piece| self.keep_piece(id, range, piece.within(&storage))))
    }
    /// Keeps `piece`, which holds `range`, as pool `id`'s piece for the range's slot.
    fn keep_piece(&mut self, id: u32, range: &Range<u64>, piece: windows::Piece) -> windows::Piece {
        let pool = self.pools[id as usize].as_mut().expect("a listed pool");
        let slot = pool.slot(range.start);
        if pool.pieces.len() <= slot {
            pool.pieces.resize(slot + 1, None);
        }
        pool.pieces[slot] = Some(piece);
        piece
    }
    /// Drops the pieces of the pools over `extents`, the address ranges of retired windows.
    fn forget_pieces(&mut self, extents: &[std::ops::Range<u64>]) {
        if extents.is_empty() {
            return;
        }
        if let Some(dirty) = &mut self.address_dirty {
            dirty.extend_from_slice(extents);
        }
        for extent in extents {
            for live in self.live_pools.overlapping(extent.clone()) {
                if let Some(pool) = self.pools[live.id as usize].as_mut() {
                    pool.pieces.clear();
                }
            }
        }
    }
    /// A resident chunk took over `storage` from the import fallback: the units that show its
    /// bytes show the chunk's memory.
    pub(super) fn chunk_materialized(
        &mut self,
        storage: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let Some(dirty) = &mut self.address_dirty {
            dirty.push(storage.clone());
        }
        self.rebind_chunk(&storage, recorder)
    }
    /// Orders pool updates and installs the address tables or the address space before a
    /// program accesses storage by address, and gives the support data their addresses.
    pub(crate) fn prepare_addresses(
        &mut self,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        self.commit_updates(recorder)?;
        if recorder.address_segments() {
            self.prepare_address_space(recorder, context)?;
        } else {
            let [gpu, copies, status, direct] = self.table_bindings(entry, recorder, context)?;
            context.set_device_tables([gpu, copies, status]);
            context.set_device_direct_directory(direct);
        }
        if let PoolBacking::Resident { resident, .. } = &mut self.backing {
            resident.sync_all_dirty_for_addresses(recorder)?;
        }
        Ok(())
    }

    /// Binds every GPU-visible pool and the mappings of every addressed virtual pool in the
    /// address space, once, and gives the support data the addresses of the segment table and
    /// summary.
    pub(crate) fn prepare_address_space(
        &mut self,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        if !self
            .address_space
            .as_ref()
            .is_some_and(AddressSpace::everything_bound)
        {
            self.bind_everything(context.gal(), recorder)?;
        }
        let [table, summary] = self
            .address_space
            .as_ref()
            .expect("the address space started")
            .bindings();
        context.set_address_segments(table, summary);
        Ok(())
    }

    /// The device addresses of the address tables, flushed for the running submission.
    fn table_bindings(
        &mut self,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<[u64; 4], HostDriverError> {
        let bindings = if let Some(tables) = &self.addresses
            && tables.revision == self.ranges.revision
            && self.address_dirty.as_ref().is_some_and(Vec::is_empty)
        {
            tables.bindings()
        } else {
            self.flush_addresses(entry, recorder, context)?
        };
        Ok(bindings)
    }

    #[cold]
    fn flush_addresses(
        &mut self,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<[u64; 4], HostDriverError> {
        let mut tables = match self.addresses.take() {
            Some(tables) => tables,
            None => {
                let tables = AddressTables::new(&self.ranges, recorder, context)?;
                let dirty = self.ranges.ranges.iter().map(|&(start, end, _)| start..end);
                let virtual_runs = self.virtual_addresses.iter().flat_map(|&(gpu, storage)| {
                    [
                        gpu..gpu + virtual_pools::MAPPING_UNIT,
                        storage.address..storage.address + virtual_pools::MAPPING_UNIT,
                    ]
                });
                self.address_dirty = Some(dirty.chain(virtual_runs).collect());
                tables
            }
        };
        let ranges = &self.ranges.ranges;
        if tables.revision != self.ranges.revision {
            let dirty = self
                .address_dirty
                .as_mut()
                .expect("address tables are active");
            mark_changed_pool_ranges(dirty, &tables.ranges, ranges);
            mark_changed_pool_ranges(dirty, ranges, &tables.ranges);
            tables.ranges.clear();
            tables.ranges.extend_from_slice(ranges);
            tables.revision = self.ranges.revision;
        }
        let flushed = tables.flush(self, entry, recorder, context);
        let bindings = tables.bindings();
        self.addresses = Some(tables);
        flushed.map(|()| bindings)
    }

    fn take_address_dirty(&mut self, ranges: &mut Vec<Range<u64>>) -> bool {
        let dirty = self
            .address_dirty
            .as_mut()
            .expect("address tables are active");
        std::mem::swap(dirty, ranges);
        !ranges.is_empty()
    }

    /// The next recorded completion includes a shader that accesses addresses.
    pub(crate) fn record_address_access(&mut self, usage: GlobalAddressUse, epoch: u64) {
        if let PoolBacking::Resident { resident, .. } = &mut self.backing {
            resident.note_address_use();
        }
        match (&mut self.address_space, &mut self.addresses) {
            (Some(space), _) => {
                if usage == GlobalAddressUse::Write {
                    space.record_store(self.recording, epoch);
                }
            }
            (None, Some(tables)) => tables.record_access(usage, self.recording, epoch),
            (None, None) => unreachable!("the command prepared the addresses"),
        }
    }

    /// Whether an address access whose completion the executor waits for is in the commands
    /// being recorded: a store on a device with address segments, any access with the tables,
    /// whose faults the completion reports.
    pub(crate) fn address_access_unissued(&self) -> bool {
        match (&self.address_space, &self.addresses) {
            (Some(space), _) => space.has_store_at(self.recording),
            (None, Some(tables)) => tables.has_access_at(self.recording),
            (None, None) => false,
        }
    }

    /// Adds to `pages` the pages that address stores retired by completion `retired` wrote, and
    /// returns the latest epoch of the stores; none when there were none.
    pub(crate) fn take_address_writes(
        &mut self,
        retired: u64,
        pages: &mut Vec<u64>,
    ) -> Result<Option<u64>, HostDriverError> {
        Ok(match (&mut self.address_space, &mut self.addresses) {
            (Some(space), _) => space.take_written(retired, &self.virtual_addresses, pages)?,
            (None, Some(tables)) => {
                tables.take_fault(retired)?;
                tables.take_written(retired, pages)?
            }
            (None, None) => None,
        })
    }

    /// Counts `pages`, which address stores wrote by `write_epoch`, in ascending order, as
    /// GPU-written. The saves of the images over them must know of the stores by then
    /// (`HostImages::begin_storage_loads`): what a save writes after this counts as newer.
    pub(crate) fn publish_address_writes(
        &mut self,
        pages: &[u64],
        write_epoch: u64,
    ) -> Result<(), HostDriverError> {
        if self.is_resident() {
            let mut idx = 0;
            while idx < pages.len() {
                let run_start = pages[idx];
                let Some(id) = self
                    .containing(run_start, PAGE_SIZE)
                    .or_else(|| self.pool_covering(run_start..run_start + PAGE_SIZE))
                else {
                    idx += 1;
                    continue;
                };
                let mut run_end = run_start + PAGE_SIZE;
                idx += 1;
                while idx < pages.len()
                    && pages[idx] == run_end
                    && self
                        .containing(run_end, PAGE_SIZE)
                        .or_else(|| self.pool_covering(run_end..run_end + PAGE_SIZE))
                        == Some(id)
                {
                    run_end += PAGE_SIZE;
                    idx += 1;
                }
                if let PoolBacking::Resident { resident, .. } = &mut self.backing {
                    resident.mark_retired_gpu_written(
                        id,
                        run_start,
                        run_end - run_start,
                        write_epoch,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Address stores already reached memory. Only later updates may still cover their bytes.
    pub(crate) fn address_storage_written(&mut self, range: &Range<u64>) {
        self.waiting.gpu_written(range);
        if !self.shadowed.touches(range) {
            return;
        }
        let preserved = &mut self.address_update_spans;
        preserved.clear();
        preserved.extend(self.uniform_writes.iter().filter_map(|&(start, size, _)| {
            let overlap = start.max(range.start)..(start + size).min(range.end);
            (overlap.start < overlap.end).then_some(overlap)
        }));
        preserved.sort_unstable_by_key(|span| span.start);
        let mut at = range.start;
        for span in preserved.iter() {
            if at < span.start {
                self.shadowed
                    .discard(&self.pages.uniforms, at, span.start - at);
            }
            at = at.max(span.end);
        }
        if at < range.end {
            self.shadowed
                .discard(&self.pages.uniforms, at, range.end - at);
        }
    }

    /// The buffer range a pitch-linear image loads from, over its storage. This also works at
    /// retirement, without a submission's pool snapshot, and for physical pools without direct GPU
    /// access.
    pub(crate) fn pitch_range(
        &mut self,
        (address, size): (PoolAddress, u64),
        entry: &'static str,
        recorder: &mut DriverRecorder,
    ) -> Result<DriverRange, HostDriverError> {
        let start = address.address;
        let id = address.pool.id;
        let end = start + size;
        let id = self
            .pools
            .get(id as usize)
            .and_then(Option::as_ref)
            .filter(|pool| pool.storage <= start && end <= pool.storage + pool.size)
            .map(|_| id)
            .or_else(|| self.pool_covering(start..end))
            .ok_or_else(|| buffer_outside_pool(entry))?;
        let renderer = self.renderer().expect("the executor starts before drawing");
        self.place_physical_range(
            (id, start, size),
            RangeAccess::Read,
            entry,
            recorder,
            &renderer,
        )
    }
    /// The GPU writes `size` bytes at `start` of pool storage, after the updates there: the
    /// kept `UpdateUniformBuffer` bytes there and the versions over them are stale until the
    /// write finishes.
    pub(crate) fn gpu_written(
        &mut self,
        (start, size): (u64, u64),
        reported: Reported,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let id = if self.is_resident() {
            self.containing(start, size)
                .or_else(|| self.pool_covering(start..start + size))
        } else {
            None
        };
        self.gpu_written_in_pool(id, (start, size), reported, recorder)
    }

    /// `gpu_written` for bytes of pool `resident_id`, which a resident backing marks written
    /// without looking the pool up.
    pub(crate) fn gpu_written_in_pool(
        &mut self,
        resident_id: Option<u32>,
        (start, size): (u64, u64),
        reported: Reported,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let range = start..start + size;
        if self.waiting.touches(&range) {
            self.commit_updates(recorder)?;
        }
        self.waiting.gpu_written(&range);
        self.gpu_writes.push(range, self.recording);
        self.shadowed.discard(&self.pages.uniforms, start, size);
        if let (Some(id), PoolBacking::Resident { resident, .. }) = (resident_id, &mut self.backing)
        {
            resident.mark_gpu_written(id, (start, size), reported, recorder)?;
        }
        Ok(())
    }
    /// Resolves a uniform update and reserves shadow pages for virtual writes at replay.
    pub(crate) fn uniform_update_span(
        &self,
        address: u64,
        size: u64,
        entry: &'static str,
    ) -> Result<PoolSpan, HostDriverError> {
        match self.containing(address, size) {
            Some(id) => Ok(PoolSpan::physical(id, address, size)),
            None => {
                let span = self.resolve_virtual_range(address, size, entry)?;
                let mut cursor = 0;
                while let Some(segment) = self.next_buffer_segment(span, &mut cursor) {
                    self.pages.uniforms.reserve(segment.start, segment.size);
                }
                Ok(span)
            }
        }
    }

    /// Takes an immediate write in command order. Its bytes serve uniform-handle reads and
    /// versions until completion `completion` makes them visible in pool storage.
    pub(crate) fn update_uniform(
        &mut self,
        span: PoolSpan,
        bytes: &[u8],
        completion: u64,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        if span.is_composite() {
            let mut cursor = 0;
            while let Some(segment) = self.next_buffer_segment(span, &mut cursor) {
                let mut offset = (cursor - segment.size) as usize;
                let mut remaining = segment;
                while remaining.size != 0 {
                    let id = remaining.id.expect("a mapped uniform update");
                    let placed = self.place_physical_subspan(
                        id,
                        remaining.start,
                        remaining.size,
                        entry,
                        recorder,
                        context.gal(),
                    )?;
                    let size = placed.size;
                    let end = offset + size as usize;
                    self.update_uniform(
                        remaining.with_size(size),
                        &bytes[offset..end],
                        completion,
                        entry,
                        recorder,
                        context,
                    )?;
                    remaining = remaining.suffix(size);
                    offset = end;
                }
            }
            return Ok(());
        }
        let id = span.id.expect("a physical update");
        let (mut address, mut size) = span.storage();
        if bytes.is_empty() {
            return Ok(());
        }
        let mut offset = 0usize;
        while size != 0 {
            let destination =
                self.place_physical_subspan(id, address, size, entry, recorder, context.gal())?;
            let step = destination.size;
            let end = offset + step as usize;
            self.shadowed.write(
                &self.pages.uniforms,
                address,
                &bytes[offset..end],
                completion,
            );
            self.uniform_writes.push_back((address, step, completion));
            self.waiting.push(address, destination, &bytes[offset..end]);
            self.attend_waiting(address..address + step);
            address += step;
            size -= step;
            offset = end;
        }
        Ok(())
    }
    /// Writes the waiting updates to pool storage in command order.
    pub(crate) fn commit_updates(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let Some(space) = &mut self.address_space {
            space.updates_committed();
        }
        if !self.is_resident() {
            return self.waiting.commit(recorder);
        }
        let mut spans = std::mem::take(&mut self.committed_spans);
        spans.clear();
        self.waiting.swap_spans(&mut spans);
        if spans.is_empty() {
            self.committed_spans = spans;
            return Ok(());
        }
        // The spans are synced and marked before the commit records the writes, so the marks'
        // uploads precede the writes in command order.
        for span in &spans {
            if let Err(error) = self.sync_and_mark_committed(span, recorder) {
                self.waiting.swap_spans(&mut spans);
                return Err(error);
            }
        }
        self.waiting.commit(recorder)?;
        self.committed_spans = spans;
        Ok(())
    }
    /// Syncs the CPU writes of `span`, which an update writes, and marks it GPU-written.
    fn sync_and_mark_committed(
        &mut self,
        span: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let size = span.end - span.start;
        self.sync_placed(span.start, size, recorder)?;
        let id = self
            .containing(span.start, size)
            .or_else(|| self.pool_covering(span.clone()));
        if let (Some(id), PoolBacking::Resident { resident, .. }) = (id, &mut self.backing) {
            resident.mark_gpu_written(id, (span.start, size), Reported::Whole, recorder)?;
        }
        Ok(())
    }
    /// The number of updates so far, which `updated_since` compares with.
    pub(crate) fn updates(&self) -> u64 {
        self.waiting.sequence()
    }
    /// Whether an update after the first `updates`, still waiting for its commit, writes a
    /// byte of `range`.
    pub(crate) fn updated_since(&self, range: &Range<u64>, updates: u64) -> bool {
        self.waiting.touched_since(range, updates)
    }
    /// Whether an update after the first `updates`, still waiting for its commit, writes a
    /// byte of a mapped run of the virtual range `start..start + size`.
    pub(crate) fn virtual_updated_since(&self, (start, size): (u64, u64), updates: u64) -> bool {
        let span = PoolSpan {
            id: None,
            start,
            size,
        };
        let mut cursor = 0;
        while let Some(segment) = self.next_buffer_segment(span, &mut cursor) {
            let run = segment.start..segment.start + segment.size;
            if self.updated_since(&run, updates) {
                return true;
            }
        }
        false
    }
    /// Whether an update waiting for its commit writes a byte of `range`.
    pub(crate) fn update_waiting(&self, range: &Range<u64>) -> bool {
        self.waiting.touches(range)
    }
    /// The bytes of `range` from the first to the last that an update waiting for its commit
    /// writes; none when no update writes a byte of it.
    pub(crate) fn updates_within(&self, range: &Range<u64>) -> Option<Range<u64>> {
        self.waiting.extent_within(range)
    }
    /// Whether a recorded pool write can still precede a host read of these physical bytes.
    pub(crate) fn has_pending_write(&mut self, range: &Range<u64>) -> bool {
        self.gpu_writes.touches(range) || self.shadowed.touches(range)
    }
    /// Whether a program that stores through addresses may still run.
    pub(crate) fn has_unfinished_store(&self) -> bool {
        match (&self.address_space, &self.addresses) {
            (Some(space), _) => space.has_unfinished_store(),
            (None, Some(tables)) => tables.has_unfinished_store(),
            (None, None) => false,
        }
    }
    /// Whether guest memory may lack a recorded write to a byte of `range`: any byte while a
    /// program that stores through addresses may still run.
    pub(crate) fn may_lack_writes(&mut self, range: &Range<u64>) -> bool {
        self.has_unfinished_store() || self.has_pending_write(range)
    }
    /// The latest unretired completion that writes a byte of `range`, or zero when none does.
    pub(crate) fn pending_write_completion(&mut self, range: &Range<u64>) -> u64 {
        let mut latest = self.gpu_writes.latest_completion(range);
        if self.shadowed.touches(range) {
            for &(start, size, completion) in self.uniform_writes.iter().rev() {
                if completion <= latest {
                    break;
                }
                if start < range.end && range.start < start + size {
                    latest = completion;
                    break;
                }
            }
        }
        latest
    }
    /// How many times the recorded pool writes were ended so far.
    pub(crate) fn finishes(&self) -> u64 {
        self.finishes
    }
    /// Finish every recorded pool write so CPU texture loads see the imported storage.
    pub(crate) fn finish_writes(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.wait_for_writes(recorder)?;
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            resident.flush_all_gpu_owned(recorder)?;
        }
        Ok(())
    }
    /// Finish recorded pool writes overlapping `range` so CPU texture loads see them without
    /// flushing unrelated resident GPU chunks.
    pub(crate) fn finish_writes_in_range(
        &mut self,
        range: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.wait_for_writes(recorder)?;
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            resident.flush_gpu_owned_in_range(range, recorder)?;
        }
        Ok(())
    }
    /// Waits for the recorded commands and ends the writes registered so far, those of a command
    /// that is still being resolved included: such a command registers its writes again.
    fn wait_for_writes(&mut self, recorder: &mut DriverRecorder) -> Result<(), HostDriverError> {
        self.commit_updates(recorder)?;
        let epoch = recorder.hand_over_signalled()?;
        recorder.parts().wait(epoch)?;
        self.retire_uniform_writes(self.recording);
        self.finishes += 1;
        Ok(())
    }
    /// Current recording completion sequence number.
    pub(crate) fn recording(&self) -> u64 {
        self.recording
    }

    /// The generation versions are made under; a version of an older one is stale.
    pub(crate) fn version_generation(&self) -> u64 {
        self.waiting.generation()
    }
    /// Fills `bytes` with the bytes of `range` in command order, for a version of it, and
    /// keeps the range until the commit. Returns false when the CPU cannot know them
    /// (`read_in_command_order`).
    pub(crate) fn version_base(
        &mut self,
        range: Range<u64>,
        bytes: &mut Vec<u8>,
    ) -> Result<bool, HostDriverError> {
        bytes.clear();
        bytes.resize((range.end - range.start) as usize, 0);
        if !self.read_in_command_order(range.start, bytes)? {
            return Ok(false);
        }
        self.waiting.versioned(range);
        Ok(true)
    }
    /// Fills `bytes` with the physical bytes at `start` in command order. Returns false while a
    /// recorded GPU write over them has not finished or a cached texture holds newer bytes
    /// there: their bytes are not in memory yet. Device-address stores are not recorded per
    /// range; the caller orders against them.
    pub(crate) fn read_in_command_order(
        &mut self,
        start: u64,
        bytes: &mut [u8],
    ) -> Result<bool, HostDriverError> {
        let size = bytes.len() as u64;
        if self.gpu_writes.touches(&(start..start + size)) {
            return Ok(false);
        }
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            let pool_id = self.containing(start, size);
            if resident.has_pending_gpu_writes(pool_id, start, size) {
                return Ok(false);
            }
        }
        let view = self.memory.device_view();
        if view.read_signals_tracking(start, size)? {
            return Ok(false);
        }
        view.read_untracked(start, bytes)?;
        self.pages.uniforms.overlay(start, bytes);
        Ok(true)
    }
    /// Commands recorded from now on belong to the completion after `completion`.
    pub(crate) fn issued(&mut self, completion: u64) {
        self.recording = completion + 1;
    }
    /// Forgets kept `UpdateUniformBuffer` bytes once `retired` covers every update on their page,
    /// and the GPU writes `retired` covers. Uniform-handle reads and versions then see pool
    /// storage, including subsequent CPU writes.
    pub(crate) fn retire_uniform_writes(&mut self, retired: u64) {
        self.gpu_writes.retire(retired);
        while let Some(&(address, size, completion)) = self.uniform_writes.front()
            && completion <= retired
        {
            self.shadowed
                .retire(&self.pages.uniforms, address, size, retired);
            self.uniform_writes.pop_front();
        }
    }
    /// The 64-bit word at a resolved storage address. Returns none while a cached texture
    /// holds newer bytes for the word.
    pub(crate) fn storage_word(&self, address: u64) -> Result<Option<u64>, HostDriverError> {
        const WORD_BYTES: u64 = 8;
        let view = self.memory.device_view();
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            let pool_id = self.containing(address, WORD_BYTES);
            if resident.has_pending_gpu_writes(pool_id, address, WORD_BYTES) {
                return Ok(None);
            }
        }
        if view.read_signals_tracking(address, WORD_BYTES)? {
            return Ok(None);
        }
        let mut word = [0; WORD_BYTES as usize];
        view.read_untracked(address, &mut word)?;
        Ok(Some(u64::from_le_bytes(word)))
    }
}

/// When a different batch takes over, only spans present in one snapshot need rebuilding.
fn mark_changed_pool_ranges(
    dirty: &mut Vec<Range<u64>>,
    ranges: &[(u64, u64, u32)],
    other: &[(u64, u64, u32)],
) {
    for &(start, end, id) in ranges {
        let first = other.partition_point(|&(address, ..)| address < start);
        let exists = other[first..]
            .iter()
            .take_while(|&&(address, ..)| address == start)
            .any(|&range| range == (start, end, id));
        if !exists {
            dirty.push(start..end);
        }
    }
}

#[cold]
pub(crate) fn buffer_outside_pool(entry: &'static str) -> HostDriverError {
    unsupported(entry, "a buffer range outside every memory pool")
}
