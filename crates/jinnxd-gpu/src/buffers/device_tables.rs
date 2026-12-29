//! The tables through which shaders translate guest GPU virtual addresses to
//! device addresses, for the global accesses no storage buffer binds. A
//! process's buffer cache owns them from its first command with address
//! accesses: a GPU table per GPU address space and one copy table. The back
//! brings them up to date before each such command with buffer updates
//! recorded ahead of it.
use super::{BufferCacheError, BufferCacheErrorKind, BufferOwner};
use crate::{GpuAddressSpace, memory::PageTable};
use jinnxd_kernel::{DeviceMappingCapture, RetainedProcessMemory};
use jinnxd_memory::{GuestPhysicalSegment, NonOverlappingRangeList};
use jinnxd_shader::device_address::{
    COPY_ADDRESS_ALIGNMENT, COPY_DIRECTORY_BYTES, COPY_DIRECTORY_ENTRIES, COPY_HOLE, COPY_IN_DRAM,
    COPY_LEAF_BYTES, COPY_POOL_ADDRESS_OFFSET, COPY_POOL_SLOT_BITS_OFFSET, GPU_DIRECTORY_BYTES,
    GPU_DIRECTORY_ENTRIES, GPU_LEAF_BYTES, GPU_LEAF_SPARSE, GPU_LEAF_SUMMARY_BYTES,
    GPU_LEAF_UNMAPPED, GPU_LEAF_WRITTEN_ADDRESS_OFFSET, GPU_PAGE_SPARSE,
    GPU_SUMMARY_ADDRESS_OFFSET, LEAF_PAGE_BITS, LEAF_PAGES, PAGE_BITS, POOL_BYTES,
    POOL_CLAIMED_OFFSET, POOL_KEYS_OFFSET, POOL_PAGES_OFFSET, POOL_SLOT_BITS, POOL_SLOTS,
    POOL_WRITTEN_BYTES, POOL_WRITTEN_OFFSET, WRITTEN_PAGES_BUFFER_BYTES,
};
use jinnxd_vulkan::gal::{
    BufferAccess, BufferHandle, BufferRange, GalProducer, MappedBuffer, OwnedBuffer,
};
use std::sync::{Arc, Weak};

mod dram;
mod holes;
mod writes;
pub(crate) use writes::{AddressStores, ChannelErrors};

pub(super) const PAGE_SIZE: u64 = 1 << PAGE_BITS;
/// A directory slot with no leaf.
const NO_LEAF: u32 = u32::MAX;
/// The pages one dirty mark of the page table covers.
const GROUP_PAGES: usize = 64;
/// The claimed pool slots from which an update applies the pending stores
/// before its command, which leaves the command the whole pool.
const DRAIN_SLOTS: usize = POOL_SLOTS / 4;

type Buffers = NonOverlappingRangeList<Arc<BufferOwner>>;

/// The device tables of one process.
pub(super) struct DeviceTables {
    gpu: Vec<GpuTable>,
    copy: CopyTable,
    /// The guest DRAM pages copy table entries point at.
    dram: dram::Dram,
    /// The write watches on hole pages.
    holes: holes::HoleWatches,
    /// The runs of hole pages written since the last update, each within
    /// one leaf, whose DRAM may hold data now.
    rechecks: Vec<(u32, u32)>,
    /// The parts of `rechecks` whose DRAM holds data now.
    filled: Vec<(u32, u32)>,
    /// The pool, which [`super::AddressStores`] owns.
    pool: BufferHandle,
    /// The pool slots the last publication copied to guest DRAM, which the
    /// next update clears.
    claimed: Vec<u32>,
    /// The most pool slots seen claimed at once, logged when the process's
    /// tables go.
    peak_claimed: usize,
    /// The CPU ranges of the cache buffers created, merged or moved to new
    /// storage since the last update.
    changed: Vec<(u64, u64)>,
    /// The CPU pages that GPU table entries written in an update reach.
    reached: Vec<u32>,
    /// The runs of CPU pages, each within a copy table leaf, whose copy
    /// table entries an update writes.
    runs: Vec<(u32, u32)>,
    /// The copy table entries of a run of pages being written.
    entries: Vec<u64>,
    /// The host sync after the last command whose stores through device
    /// addresses the back has not applied.
    pending_writes: Option<u64>,
    /// The status block of each channel with address accesses.
    statuses: Vec<writes::ChannelStatus>,
}

/// The GPU table of one GPU address space.
struct GpuTable {
    /// The page table it mirrors; the table is dropped once the address
    /// space is gone.
    source: Weak<PageTable>,
    directory: OwnedBuffer,
    address: u64,
    /// Per directory entry, the index of its leaf in `leaves`, or
    /// [`NO_LEAF`].
    slots: Box<[u32]>,
    leaves: Vec<GpuLeaf>,
    /// The leaf summary the table's writes mark.
    summary: MappedBuffer,
}

struct GpuLeaf {
    buffer: OwnedBuffer,
    /// The entries as last written to the buffer.
    entries: Box<[u32]>,
    /// The pages writes through the leaf marked.
    written: MappedBuffer,
}

/// The copy table of the process.
struct CopyTable {
    directory: OwnedBuffer,
    address: u64,
    /// Per directory entry, the index of its leaf in `leaves`, or
    /// [`NO_LEAF`].
    slots: Box<[u32]>,
    leaves: Vec<CopyLeaf>,
}

struct CopyLeaf {
    buffer: OwnedBuffer,
    /// One bit per page with an entry: a page some GPU table entry reached.
    reached: Box<[u64]>,
    /// One bit per page whose entry is [`COPY_HOLE`].
    holes: Box<[u64]>,
}

/// `address`, where page copies start: a cache buffer, a DRAM import or
/// the pool. Copy table entries keep its low bits beside their flag bits,
/// so it must meet [`COPY_ADDRESS_ALIGNMENT`].
pub(super) fn copy_address(address: u64) -> Result<u64, BufferCacheError> {
    if !address.is_multiple_of(COPY_ADDRESS_ALIGNMENT) {
        return Err(BufferCacheErrorKind::UnalignedDeviceAddress { address }.into());
    }
    Ok(address)
}

impl DeviceTables {
    /// The tables of a process, and the pool, which the caller hands to
    /// the process's [`super::AddressStores`].
    pub(super) fn new(gal: &GalProducer) -> Result<(Self, MappedBuffer), BufferCacheError> {
        let import = gal.device().capabilities().device_addresses.import()?;
        let (directory, address) = table_buffer(gal, COPY_DIRECTORY_BYTES)?;
        let pool = gal.create_mapped_buffer(POOL_BYTES as i32)?;
        gal.set_buffer_data(
            *directory,
            COPY_POOL_ADDRESS_OFFSET,
            &copy_address(pool.device_address)?.to_le_bytes(),
        )?;
        gal.set_buffer_data(
            *directory,
            COPY_POOL_SLOT_BITS_OFFSET,
            &POOL_SLOT_BITS.to_le_bytes(),
        )?;
        let tables = Self {
            gpu: Vec::new(),
            copy: CopyTable {
                directory,
                address,
                slots: vec![NO_LEAF; COPY_DIRECTORY_ENTRIES].into_boxed_slice(),
                leaves: Vec::new(),
            },
            dram: dram::Dram::new(import),
            holes: holes::HoleWatches::default(),
            rechecks: Vec::new(),
            filled: Vec::new(),
            pool: *pool.buffer,
            claimed: Vec::new(),
            peak_claimed: 0,
            changed: Vec::new(),
            reached: Vec::new(),
            runs: Vec::new(),
            entries: Vec::new(),
            pending_writes: None,
            statuses: Vec::new(),
        };
        Ok((tables, pool))
    }

    /// Records the clears of the pool slots that held pages, which the back
    /// copied to guest DRAM, and of the claimed-slot count, ahead of the
    /// next command, so every slot is free.
    fn clear_claimed(&mut self, gal: &GalProducer) -> Result<(), BufferCacheError> {
        if self.claimed.is_empty() {
            return Ok(());
        }
        let clear = |offset: u64, size: u64| {
            gal.pipeline()
                .clear_buffer(BufferRange::new(self.pool, offset as i32, size as i32), 0)
        };
        clear(POOL_CLAIMED_OFFSET, 4)?;
        for &slot in &self.claimed {
            let slot = u64::from(slot);
            clear(POOL_KEYS_OFFSET + slot * 4, 4)?;
            clear(
                POOL_WRITTEN_OFFSET + slot * POOL_WRITTEN_BYTES,
                POOL_WRITTEN_BYTES,
            )?;
            clear(POOL_PAGES_OFFSET + (slot << PAGE_BITS), PAGE_SIZE)?;
        }
        self.claimed.clear();
        Ok(())
    }

    /// Records that the cache buffer over the CPU range was created, merged
    /// or moved to new storage, so the next update points its pages at it.
    pub(super) fn buffer_changed(&mut self, address: u64, size: u64) {
        self.changed.push((address, size));
    }

    /// The CPU ranges of the cache buffers created, merged or moved to new
    /// storage since the last update.
    pub(super) fn changed(&self) -> &[(u64, u64)] {
        &self.changed
    }

    /// Brings the GPU table of `maps` and the copy table up to date with
    /// the page table, the cache's `buffers` and guest DRAM. Returns the
    /// device addresses of the two directories.
    ///
    /// A hole page written since the last update may hold data now, and
    /// its entry then points at its imported DRAM page. While `stores` are
    /// pending the pool may hold the page's earlier stores, which the
    /// command would not read there and which the publication would copy
    /// over its own; so when such a page holds data the stores are applied
    /// first, as at a publication.
    /// They are also applied once a quarter of the pool holds pages, so
    /// that pages written by earlier commands leave the pool to the
    /// command.
    pub(super) fn update(
        &mut self,
        gal: &GalProducer,
        maps: &GpuAddressSpace,
        buffers: &Buffers,
        memory: &RetainedProcessMemory,
        stores: &AddressStores,
    ) -> Result<[u64; 2], BufferCacheError> {
        self.filled.clear();
        self.find_filled(memory)?;
        let claimed = match self.pending_writes {
            Some(_) => stores.claimed_slots()?,
            None => 0,
        };
        self.peak_claimed = self.peak_claimed.max(claimed);
        let apply =
            self.pending_writes.is_some() && (!self.filled.is_empty() || claimed >= DRAIN_SLOTS);
        if apply && let Some(sync) = self.pending_writes.take() {
            self.apply_stores(gal, stores, buffers, memory, sync)?;
            // The pool copy wrote watched pages.
            self.find_filled(memory)?;
        }
        // A table whose pages are pending stays until they are read.
        if self.pending_writes.is_none() {
            self.gpu.retain(|table| table.source.strong_count() != 0);
        }
        let source = maps.page_table();
        let index = match self
            .gpu
            .iter()
            .position(|table| std::ptr::eq(table.source.as_ptr(), Arc::as_ptr(source)))
        {
            Some(index) => index,
            None => {
                self.gpu.push(GpuTable::new(gal, source)?);
                self.gpu.len() - 1
            }
        };
        self.clear_claimed(gal)?;
        self.reached.clear();
        self.gpu[index].update(gal, source, &mut self.reached)?;
        self.reached.sort_unstable();
        self.reached.dedup();
        self.runs.clear();
        let mut position = 0;
        while position < self.reached.len() {
            let first = self.reached[position];
            let mut end = first + 1;
            position += 1;
            while position < self.reached.len()
                && self.reached[position] == end
                && !end.is_multiple_of(LEAF_PAGES as u32)
            {
                end += 1;
                position += 1;
            }
            self.copy.reach(gal, first, end)?;
            self.runs.push((first, end));
        }
        for &(address, size) in &self.changed {
            let mut page = (address >> PAGE_BITS) as u32;
            let end = (address + size).div_ceil(PAGE_SIZE) as u32;
            while page < end {
                if !self.copy.is_reached(page) {
                    page += 1;
                    continue;
                }
                let mut run_end = page + 1;
                while run_end < end
                    && !run_end.is_multiple_of(LEAF_PAGES as u32)
                    && self.copy.is_reached(run_end)
                {
                    run_end += 1;
                }
                self.runs.push((page, run_end));
                page = run_end;
            }
        }
        self.changed.clear();
        let view = memory.device_view();
        {
            // The capture ends before the imports wait for the renderer.
            let capture = view.capture_mappings();
            self.runs.extend_from_slice(&self.filled);
            for &(first, end) in &self.runs {
                for (first, end) in uncached(buffers, first, end) {
                    for_each_segment(&capture, first, end, |_, segment| self.dram.reach(segment))?;
                }
            }
        }
        self.dram.import_pending(gal)?;
        for run in 0..self.runs.len() {
            let (first, end) = self.runs[run];
            self.write_copy_run(gal, buffers, memory, first, end)?;
        }
        let copy = &self.copy;
        self.holes.refresh(&view, |page| copy.is_hole(page))?;
        self.holes.watch_pending(&view)?;
        Ok([self.gpu[index].address, self.copy.address])
    }

    /// Adds to `filled` the hole pages written since the last call whose
    /// DRAM holds data now.
    fn find_filled(&mut self, memory: &RetainedProcessMemory) -> Result<(), BufferCacheError> {
        self.rechecks.clear();
        let copy = &self.copy;
        self.holes
            .take_written(|page| copy.is_hole(page), &mut self.rechecks)?;
        if self.rechecks.is_empty() {
            return Ok(());
        }
        let view = memory.device_view();
        let capture = view.capture_mappings();
        filled_holes(&capture, &self.rechecks, &mut self.filled)
    }

    /// Records that the GPU thread wrote CPU range `address..address + size`
    /// without signalling tracking, so the next update looks again at the
    /// hole pages it covers.
    pub(super) fn written(&mut self, address: u64, size: u64) {
        let end = (address + size).div_ceil(PAGE_SIZE) as u32;
        for page in (address >> PAGE_BITS) as u32..end {
            if self.copy.is_hole(page) {
                self.holes.written(page);
            }
        }
    }

    /// Writes the copy table entries of CPU pages `first..end`, which lie in
    /// one leaf that exists: the page's offset in the cache buffer that
    /// holds it, else its imported DRAM page, else a hole when its DRAM
    /// holds no data, else none.
    fn write_copy_run(
        &mut self,
        gal: &GalProducer,
        buffers: &Buffers,
        memory: &RetainedProcessMemory,
        first: u32,
        end: u32,
    ) -> Result<(), BufferCacheError> {
        self.entries.clear();
        let overlaps = buffers.find_overlaps(
            u64::from(first) << PAGE_BITS,
            u64::from(end - first) << PAGE_BITS,
        );
        let mut page = first;
        for index in overlaps {
            let buffer = &buffers.items()[index];
            let start = ((buffer.address() >> PAGE_BITS) as u32).clamp(page, end);
            self.dram_entries(memory, page, start)?;
            let base = copy_address(buffer.device_address(gal)?)?;
            let stop = ((buffer.end_address() >> PAGE_BITS) as u32).min(end);
            for page in start..stop {
                self.entries
                    .push(base + (u64::from(page) << PAGE_BITS) - buffer.address());
                self.copy.set_hole(page, false);
            }
            page = stop;
        }
        self.dram_entries(memory, page, end)?;
        self.copy.write(gal, first, &self.entries)
    }

    /// Adds the copy table entries of CPU pages `first..end`, which no
    /// cache buffer holds: the page's imported DRAM page, a hole, or 0 when
    /// the page has no backing.
    fn dram_entries(
        &mut self,
        memory: &RetainedProcessMemory,
        first: u32,
        end: u32,
    ) -> Result<(), BufferCacheError> {
        if first >= end {
            return Ok(());
        }
        let view = memory.device_view();
        let capture = view.capture_mappings();
        let mut page = first;
        for_each_segment(&capture, first, end, |cpu, segment| {
            for _ in page..cpu {
                self.entries.push(0);
            }
            for index in 0..segment.size() >> PAGE_BITS {
                let offset = segment.offset() + (index << PAGE_BITS);
                let page = cpu + index as u32;
                // A hole the update did not find filled stays one: the pool
                // may hold stores to it that the update did not apply. A
                // write since then marked its watch, so the next update
                // finds it filled and applies them first.
                let entry = match self.dram.address(segment.backing(), offset) {
                    Some(address)
                        if !self.copy.is_hole(page)
                            || self
                                .filled
                                .iter()
                                .any(|&(first, end)| (first..end).contains(&page)) =>
                    {
                        address | COPY_IN_DRAM
                    }
                    _ => COPY_HOLE,
                };
                self.entries.push(entry);
                if self.copy.set_hole(page, entry == COPY_HOLE) {
                    self.holes.became_hole(page);
                }
            }
            page = cpu + (segment.size() >> PAGE_BITS) as u32;
            Ok(())
        })?;
        for _ in page..end {
            self.entries.push(0);
        }
        Ok(())
    }
}

impl Drop for DeviceTables {
    fn drop(&mut self) {
        log::debug!(
            target: "Gpu",
            "Device address pool: at most {} of {POOL_SLOTS} slots claimed",
            self.peak_claimed,
        );
    }
}

/// The runs of CPU pages `first..end` no cache buffer in `buffers` holds.
fn uncached(buffers: &Buffers, first: u32, end: u32) -> impl Iterator<Item = (u32, u32)> + '_ {
    let overlaps = buffers.find_overlaps(
        u64::from(first) << PAGE_BITS,
        u64::from(end - first) << PAGE_BITS,
    );
    let mut page = first;
    overlaps
        .map(|index| {
            let buffer = &buffers.items()[index];
            (
                (buffer.address() >> PAGE_BITS) as u32,
                (buffer.end_address() >> PAGE_BITS) as u32,
            )
        })
        .chain(std::iter::once((end, end)))
        .filter_map(move |(start, stop)| {
            let gap = (page, start.clamp(page, end));
            page = stop.clamp(page, end);
            (gap.0 < gap.1).then_some(gap)
        })
}

/// Adds to `runs` the parts of the hole page runs `rechecks` whose DRAM
/// holds data now.
fn filled_holes(
    capture: &DeviceMappingCapture<'_>,
    rechecks: &[(u32, u32)],
    runs: &mut Vec<(u32, u32)>,
) -> Result<(), BufferCacheError> {
    for &(first, end) in rechecks {
        for_each_segment(capture, first, end, |cpu, segment| {
            segment.backing().resident_ranges(
                segment.offset(),
                segment.size(),
                |start, stop| {
                    let page =
                        |offset: u64| cpu + ((offset - segment.offset()) >> PAGE_BITS) as u32;
                    runs.push((page(start), page(stop)));
                },
            )?;
            Ok(())
        })?;
    }
    Ok(())
}

/// Calls `visit` with the first CPU page and the physical segment of each
/// mapped part of CPU pages `first..end`, in order. A page no mapping
/// covers has no copy and is skipped.
fn for_each_segment(
    capture: &DeviceMappingCapture<'_>,
    first: u32,
    end: u32,
    mut visit: impl FnMut(u32, &GuestPhysicalSegment) -> Result<(), BufferCacheError>,
) -> Result<(), BufferCacheError> {
    let address = u64::from(first) << PAGE_BITS;
    if let Ok(segments) = capture.physical_segments(address, u64::from(end - first) << PAGE_BITS) {
        let mut page = first;
        for segment in segments {
            visit(page, &segment)?;
            page += (segment.size() >> PAGE_BITS) as u32;
        }
        return Ok(());
    }
    // Some page of the run is unmapped: resolve each page on its own.
    for page in first..end {
        if let Ok(mut segments) = capture.physical_segments(u64::from(page) << PAGE_BITS, PAGE_SIZE)
            && let Some(segment) = segments.next()
        {
            visit(page, &segment)?;
        }
    }
    Ok(())
}

impl GpuTable {
    fn new(gal: &GalProducer, source: &Arc<PageTable>) -> Result<Self, BufferCacheError> {
        let (directory, address) = table_buffer(gal, GPU_DIRECTORY_BYTES)?;
        let summary = gal.create_mapped_buffer(GPU_LEAF_SUMMARY_BYTES as i32)?;
        gal.set_buffer_data(
            *directory,
            GPU_SUMMARY_ADDRESS_OFFSET,
            &summary.device_address.to_le_bytes(),
        )?;
        Ok(Self {
            source: Arc::downgrade(source),
            directory,
            address,
            slots: vec![NO_LEAF; GPU_DIRECTORY_ENTRIES].into_boxed_slice(),
            leaves: Vec::new(),
            summary,
        })
    }

    /// Writes the entries the page table marked dirty, adding the CPU pages
    /// of changed entries to `reached`. A new table takes every mark set
    /// since the page table was created.
    fn update(
        &mut self,
        gal: &GalProducer,
        source: &PageTable,
        reached: &mut Vec<u32>,
    ) -> Result<(), BufferCacheError> {
        for word in 0..GPU_DIRECTORY_ENTRIES / 64 {
            let mut leaves = source.take_dirty_leaves(word);
            while leaves != 0 {
                let leaf = word * 64 + leaves.trailing_zeros() as usize;
                leaves &= leaves - 1;
                self.update_leaf(gal, source, leaf, reached)?;
            }
        }
        Ok(())
    }

    fn update_leaf(
        &mut self,
        gal: &GalProducer,
        source: &PageTable,
        leaf: usize,
        reached: &mut Vec<u32>,
    ) -> Result<(), BufferCacheError> {
        if !source.has_leaf(leaf) {
            // A page table leaf is never freed, so neither is a GPU leaf.
            let entry = if source.absent_sparse(leaf) {
                GPU_LEAF_SPARSE
            } else {
                GPU_LEAF_UNMAPPED
            };
            gal.set_buffer_data(*self.directory, leaf as u64 * 8, &entry.to_le_bytes())?;
            return Ok(());
        }
        let slot = self.slots[leaf];
        if slot == NO_LEAF {
            return self.create_leaf(gal, source, leaf, reached);
        }
        let GpuLeaf {
            buffer, entries, ..
        } = &mut self.leaves[slot as usize];
        for word in 0..LEAF_PAGES / GROUP_PAGES / 64 {
            let mut groups = source.take_dirty_groups(leaf, word);
            while groups != 0 {
                let first = (word * 64 + groups.trailing_zeros() as usize) * GROUP_PAGES;
                groups &= groups - 1;
                let mut changed = false;
                for page in first..first + GROUP_PAGES {
                    let entry = source.device_entry(leaf, page);
                    if entry != entries[page] {
                        entries[page] = entry;
                        changed = true;
                        if entry < GPU_PAGE_SPARSE {
                            reached.push(entry);
                        }
                    }
                }
                if changed {
                    gal.set_buffer_data(
                        **buffer,
                        first as u64 * 4,
                        bytemuck::cast_slice(&entries[first..first + GROUP_PAGES]),
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Creates the GPU leaf of page table leaf `leaf` with all its entries.
    fn create_leaf(
        &mut self,
        gal: &GalProducer,
        source: &PageTable,
        leaf: usize,
        reached: &mut Vec<u32>,
    ) -> Result<(), BufferCacheError> {
        // The marks are taken before the entries are read, so a later write
        // marks its group again.
        for word in 0..LEAF_PAGES / GROUP_PAGES / 64 {
            source.take_dirty_groups(leaf, word);
        }
        let entries: Box<[u32]> = (0..LEAF_PAGES)
            .map(|page| source.device_entry(leaf, page))
            .collect();
        reached.extend(
            entries
                .iter()
                .copied()
                .filter(|&entry| entry < GPU_PAGE_SPARSE),
        );
        let (buffer, address) = table_buffer(gal, GPU_LEAF_BYTES)?;
        let written = gal.create_mapped_buffer(WRITTEN_PAGES_BUFFER_BYTES as i32)?;
        gal.set_buffer_data(*buffer, 0, bytemuck::cast_slice(&entries))?;
        gal.set_buffer_data(
            *buffer,
            GPU_LEAF_WRITTEN_ADDRESS_OFFSET,
            &written.device_address.to_le_bytes(),
        )?;
        gal.set_buffer_data(*self.directory, leaf as u64 * 8, &address.to_le_bytes())?;
        self.slots[leaf] = self.leaves.len() as u32;
        self.leaves.push(GpuLeaf {
            buffer,
            entries,
            written,
        });
        Ok(())
    }
}

impl CopyTable {
    /// Creates the leaf of pages `first..end`, one leaf's pages, if needed,
    /// and marks the pages reached.
    fn reach(&mut self, gal: &GalProducer, first: u32, end: u32) -> Result<(), BufferCacheError> {
        let leaf = (first >> LEAF_PAGE_BITS) as usize;
        if self.slots[leaf] == NO_LEAF {
            let (buffer, address) = table_buffer(gal, COPY_LEAF_BYTES)?;
            gal.set_buffer_data(*self.directory, leaf as u64 * 8, &address.to_le_bytes())?;
            self.slots[leaf] = self.leaves.len() as u32;
            self.leaves.push(CopyLeaf {
                buffer,
                reached: vec![0; LEAF_PAGES / 64].into_boxed_slice(),
                holes: vec![0; LEAF_PAGES / 64].into_boxed_slice(),
            });
        }
        let reached = &mut self.leaves[self.slots[leaf] as usize].reached;
        for page in first..end {
            let page = page as usize % LEAF_PAGES;
            reached[page / 64] |= 1 << (page % 64);
        }
        Ok(())
    }

    fn is_reached(&self, page: u32) -> bool {
        let slot = self.slots[(page >> LEAF_PAGE_BITS) as usize];
        slot != NO_LEAF && {
            let page = page as usize % LEAF_PAGES;
            self.leaves[slot as usize].reached[page / 64] & (1 << (page % 64)) != 0
        }
    }

    /// Marks whether the entry of `page`, in a leaf that exists, is a hole.
    /// True when it was not a hole before and is now.
    fn set_hole(&mut self, page: u32, hole: bool) -> bool {
        let leaf = &mut self.leaves[self.slots[(page >> LEAF_PAGE_BITS) as usize] as usize];
        let page = page as usize % LEAF_PAGES;
        let bit = 1 << (page % 64);
        let was_hole = leaf.holes[page / 64] & bit != 0;
        if hole {
            leaf.holes[page / 64] |= bit;
        } else {
            leaf.holes[page / 64] &= !bit;
        }
        hole && !was_hole
    }

    /// Whether the entry of `page` is a hole.
    fn is_hole(&self, page: u32) -> bool {
        let Some(&slot) = self.slots.get((page >> LEAF_PAGE_BITS) as usize) else {
            return false;
        };
        slot != NO_LEAF && {
            let page = page as usize % LEAF_PAGES;
            self.leaves[slot as usize].holes[page / 64] & (1 << (page % 64)) != 0
        }
    }

    /// Writes `entries` from CPU page `first` of an existing leaf.
    fn write(
        &self,
        gal: &GalProducer,
        first: u32,
        entries: &[u64],
    ) -> Result<(), BufferCacheError> {
        let leaf = &self.leaves[self.slots[(first >> LEAF_PAGE_BITS) as usize] as usize];
        let offset = (first as usize % LEAF_PAGES) as u64 * 8;
        gal.set_buffer_data(*leaf.buffer, offset, bytemuck::cast_slice(entries))?;
        Ok(())
    }
}

/// A device-local table buffer of `size` bytes, cleared to zero, and its
/// device address.
fn table_buffer(gal: &GalProducer, size: u64) -> Result<(OwnedBuffer, u64), BufferCacheError> {
    let buffer = gal.create_owned_buffer(size as i32, BufferAccess::DEVICE_MEMORY)?;
    gal.pipeline()
        .clear_buffer(BufferRange::new(*buffer, 0, size as i32), 0)?;
    let address = gal.buffer_device_address(&buffer)?;
    Ok((buffer, address))
}

#[cfg(test)]
mod tests;
