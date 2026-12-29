//! Buffers of one process, indexed by CPU virtual address.
use super::{
    BUFFER_RESOURCE, Buffer, BufferContext, BufferOwner, BufferSelection, BufferStage,
    backing_state::StorageAccess,
    device_tables::{AddressStores, ChannelErrors, DeviceTables},
    multi_range_buffer::MultiRangeBuffer,
    shared_list::{ListOwner, ListReader},
};
use crate::{GpuAddressSpace, MapError, memory::UnmapEventArgs};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{
    GuestMemoryError, INVALID_ADDRESS, MemoryRange, MultiRange, MultiRangeItem, MultiRangeList,
};
use jinnxd_vulkan::{
    MemoryType,
    gal::{BufferRange, GalProducer, SparseBinding, ThreadedRenderer},
};
use std::{
    cell::Cell,
    collections::{HashMap, TryReserveError},
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI32, Ordering},
    },
};

const BUFFER_ALIGNMENT_SIZE: u64 = 0x1000;
const BUFFER_ALIGNMENT_MASK: u64 = BUFFER_ALIGNMENT_SIZE - 1;

/// Alignment required for sparse buffer mappings.
pub(crate) const SPARSE_BUFFER_ALIGNMENT_SIZE: u64 = 0x10000;

const MAX_DYNAMIC_GROWTH_SIZE: u64 = 0x100000;

/// A buffer cache failure. The kind is boxed, so the results of the cache's
/// hot paths fit in two registers.
#[derive(Debug)]
pub struct BufferCacheError(Box<BufferCacheErrorKind>);
#[derive(Debug)]
pub(crate) enum BufferCacheErrorKind {
    /// The renderer refused a command.
    Native(jinnxd_vulkan::Error),
    /// A renderer data read failed.
    Gal(Arc<jinnxd_vulkan::Error>),
    Memory(GuestMemoryError),
    Map(MapError),
    Allocation(TryReserveError),
    /// No buffer holds a range the caller did not create first.
    Missing {
        address: u64,
        size: u64,
    },
    /// A descriptor or binding names a range the cache cannot hold.
    InvalidRange,
    UnsupportedMappingKind(crate::MappingKind),
    MappingChanged,
    /// The renderer placed a cache buffer at a device address that address
    /// accesses cannot reach their aligned words through.
    UnalignedDeviceAddress {
        address: u64,
    },
}
impl BufferCacheError {
    pub(crate) fn kind(&self) -> &BufferCacheErrorKind {
        &self.0
    }
}
impl fmt::Display for BufferCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use BufferCacheErrorKind::*;
        match self.kind() {
            Native(error) => write!(f, "buffer renderer command failed: {error}"),
            Gal(error) => write!(f, "buffer data read failed: {error}"),
            Memory(error) => write!(f, "buffer guest memory access failed: {error}"),
            Map(error) => write!(f, "buffer address translation failed: {error}"),
            Allocation(error) => write!(f, "buffer metadata allocation failed: {error}"),
            Missing { address, size } => {
                write!(f, "no buffer holds 0x{address:x}+0x{size:x}")
            }
            InvalidRange => f.write_str("invalid buffer range"),
            UnsupportedMappingKind(kind) => {
                write!(f, "unsupported buffer copy mapping kind {:#x}", kind.0)
            }
            MappingChanged => f.write_str("GPU mappings changed during buffer copy preparation"),
            UnalignedDeviceAddress { address } => {
                write!(
                    f,
                    "buffer device address 0x{address:x} is not 16-byte aligned"
                )
            }
        }
    }
}
impl std::error::Error for BufferCacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        use BufferCacheErrorKind::*;
        match self.kind() {
            Native(error) => Some(error),
            Gal(error) => Some(error.as_ref()),
            Memory(error) => Some(error),
            Map(error) => Some(error),
            Allocation(error) => Some(error),
            Missing { .. }
            | InvalidRange
            | UnsupportedMappingKind(_)
            | MappingChanged
            | UnalignedDeviceAddress { .. } => None,
        }
    }
}
impl From<BufferCacheErrorKind> for BufferCacheError {
    #[cold]
    fn from(kind: BufferCacheErrorKind) -> Self {
        Self(Box::new(kind))
    }
}
macro_rules! buffer_cache_error_from {
    ($source:ty, $variant:ident) => {
        impl From<$source> for BufferCacheError {
            fn from(error: $source) -> Self {
                BufferCacheErrorKind::$variant(error).into()
            }
        }
    };
}
buffer_cache_error_from!(jinnxd_vulkan::Error, Native);
buffer_cache_error_from!(Arc<jinnxd_vulkan::Error>, Gal);
buffer_cache_error_from!(GuestMemoryError, Memory);
buffer_cache_error_from!(MapError, Map);
buffer_cache_error_from!(TryReserveError, Allocation);

/// A cached lookup of the buffer at a GPU address, invalidated by unmapping.
struct BufferCacheEntry {
    address: u64,
    end_gpu_address: u64,
    buffer: Arc<BufferOwner>,
    unmapped_sequence: i32,
}
impl BufferCacheEntry {
    fn new(address: u64, gpu_address: u64, size: u64, buffer: Arc<BufferOwner>) -> Self {
        Self {
            address,
            end_gpu_address: gpu_address + size,
            unmapped_sequence: buffer.unmapped_sequence(),
            buffer,
        }
    }

    fn is_current(&self, end_gpu_address: u64) -> bool {
        self.end_gpu_address >= end_gpu_address
            && self.unmapped_sequence == self.buffer.unmapped_sequence()
    }
}

/// The buffers of one process, owned by the GPU thread's executor, which
/// reaches the cache through `&` and `&mut` borrows. Other threads use its
/// [`BufferCacheShared`].
pub(crate) struct BufferCache {
    context: Arc<BufferContext>,
    buffers: ListOwner,
    shared: Arc<BufferCacheShared>,
    multi_range_buffers: MultiRangeList<MultiRangeBuffer>,
    dirty_cache: HashMap<u64, BufferCacheEntry>,
    modified_cache: HashMap<u64, BufferCacheEntry>,
    /// Orders writes through copied multi-range buffers.
    virtual_modified_sequence_number: Cell<i32>,
    /// Replacement count; channels rebind when their last commit saw an older count.
    buffers_modified: u64,
    /// The GPU owner's ordered sync actions, shared with its other process caches.
    sync: std::rc::Rc<crate::host_sync::SyncRegistry>,
    resource_writer: jinnxd_kernel::ResourceWriter,
    /// The tables of global accesses through device addresses, from the
    /// first command with such accesses.
    pub(super) device_tables: Option<Box<DeviceTables>>,
    /// The upload sequence and forced loads when every buffer was last
    /// synchronized for a command with address accesses.
    address_synchronized: Option<(i32, u64)>,
}

/// Unmap notifications, lookup invalidation and disposal accessible from
/// other threads.
pub(crate) struct BufferCacheShared {
    buffers: ListReader,
    prune_caches: AtomicBool,
}

impl BufferCacheShared {
    /// Invalidates affected buffers before the mapping thread changes the
    /// page table.
    pub(crate) fn memory_unmapped(&self, sender: &GpuAddressSpace, e: &UnmapEventArgs) {
        let range = sender
            .physical_regions(e.address, e.size)
            .expect("buffer unmap physical-region allocation failed for a validated GPU range");
        for sub_range in range.sub_ranges().filter(|range| !range.is_unmapped()) {
            self.buffers
                .overlaps(sub_range.address, sub_range.size, |buffer| {
                    buffer.unmapped(sub_range.address, sub_range.size);
                });
        }
    }

    /// Drops invalid cached entries at the next dirty or modified lookup.
    pub(crate) fn queue_prune(&self) {
        self.prune_caches.store(true, Ordering::Release);
    }

    /// Releases host buffers while other holders of the cache may exist.
    /// The buffers are disposed after the list
    /// lock, as their disposal calls the renderer.
    pub(crate) fn dispose(&self) {
        let buffers = self.buffers.all();
        for buffer in buffers {
            if let Err(error) = buffer.dispose() {
                log::error!(target: "Gpu", "Buffer disposal failed: {error}");
            }
        }
    }
}

impl BufferCache {
    pub(crate) fn new(
        renderer: ThreadedRenderer,
        resource_writer: jinnxd_kernel::ResourceWriter,
        sync: std::rc::Rc<crate::host_sync::SyncRegistry>,
        sequence: Arc<AtomicI32>,
        address_stores: Arc<AddressStores>,
    ) -> Self {
        let memory = resource_writer.memory().clone();
        let capabilities = renderer.device().capabilities();
        let can_swap = capabilities.memory != MemoryType::Unified;
        let sparse = capabilities.sparse_buffer;
        let buffers = ListOwner::new();
        let shared = Arc::new(BufferCacheShared {
            buffers: buffers.reader(),
            prune_caches: AtomicBool::new(false),
        });
        Self {
            context: Arc::new(BufferContext {
                renderer,
                memory,
                sync: sync.shared().clone(),
                sequence,
                forced_loads: Default::default(),
                address_stores,
                can_swap,
                sparse,
            }),
            buffers,
            shared,
            multi_range_buffers: MultiRangeList::default(),
            dirty_cache: HashMap::new(),
            modified_cache: HashMap::new(),
            virtual_modified_sequence_number: Cell::new(0),
            buffers_modified: 0,
            sync,
            resource_writer,
            device_tables: None,
            address_synchronized: None,
        }
    }

    /// Brings the device tables of `maps` up to date before a command of
    /// the channel with error slot `errors` with address accesses, creating
    /// them at the first. Returns the device addresses of the GPU table and
    /// copy table directories and of the channel's status block.
    pub(crate) fn update_device_tables(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        errors: &ChannelErrors,
    ) -> Result<[u64; 3], BufferCacheError> {
        self.synchronize_address_reach(gal)?;
        let tables = match &mut self.device_tables {
            Some(tables) => tables,
            tables => {
                let (created, pool) = DeviceTables::new(gal)?;
                self.context.address_stores.set_pool(pool);
                tables.insert(Box::new(created))
            }
        };
        let [gpu, copy] = tables.update(
            gal,
            maps,
            self.buffers.get(),
            &self.context.memory,
            &self.context.address_stores,
        )?;
        let status = tables.status_address(gal, errors)?;
        self.context.address_stores.table_updated();
        Ok([gpu, copy, status])
    }

    /// Gives the buffers a command with address accesses may reach the CPU
    /// writes no consumer has uploaded yet, as the buffers a dispatch binds
    /// take them. Within one upload sequence a buffer loads only the ranges
    /// marked for loading and, when new, its whole range, so every buffer is
    /// synchronized only at the first such command of a sequence, after a
    /// range was marked, or while multi-range buffers hold GPU writes to
    /// copy back; otherwise only the buffers created, merged or moved since
    /// the last table update are.
    fn synchronize_address_reach(&mut self, gal: &mut GalProducer) -> Result<(), BufferCacheError> {
        let mark = (self.context.sequence_number(), self.context.forced_loads());
        let buffers = self.buffers.get();
        let changed = match &self.device_tables {
            Some(tables)
                if self.address_synchronized == Some(mark)
                    && self.multi_range_buffers.is_empty() =>
            {
                tables.changed()
            }
            _ => {
                for buffer in buffers.items() {
                    buffer.copy_from_dependant_virtual_buffers()?;
                    buffer.synchronize_memory(gal, buffer.address(), buffer.size())?;
                }
                self.address_synchronized = Some(mark);
                return Ok(());
            }
        };
        for &(address, size) in changed {
            for index in buffers.find_overlaps(address, size) {
                let buffer = &buffers.items()[index];
                buffer.synchronize_memory(gal, buffer.address(), buffer.size())?;
            }
        }
        Ok(())
    }

    /// Records that the work before host sync `sync`, of the channel with
    /// error slot `errors`, has address accesses, which store when `stores`.
    pub(crate) fn record_address_accesses(
        &mut self,
        errors: &ChannelErrors,
        sync: u64,
        stores: bool,
    ) {
        if let Some(tables) = &mut self.device_tables {
            tables.record_accesses(errors, sync, stores);
            if stores {
                self.context.address_stores.record(sync);
            }
        }
    }

    /// Applies the stores through device addresses before a publication,
    /// waiting for them while they are pending: the pool's pages are copied
    /// to guest DRAM, a page written in a cache buffer is marked
    /// GPU-modified in the buffer that holds it, as a storage-buffer store
    /// is, and a page written in DRAM or the pool is reported to write
    /// tracking as a CPU write, so buffers and textures that loaded it load
    /// it again. Then fails each channel whose completed address
    /// accesses faulted with the unmapped address; a channel with only
    /// loads pending is checked once its work completes, without a wait.
    pub(crate) fn apply_address_writes(
        &mut self,
        gal: &mut GalProducer,
    ) -> Result<(), BufferCacheError> {
        let Some(tables) = &mut self.device_tables else {
            return Ok(());
        };
        tables.apply_pending_stores(
            gal,
            &self.context.address_stores,
            self.buffers.get(),
            &self.context.memory,
        )?;
        if tables.has_unchecked_faults() {
            tables.check_faults(gal.get_current_sync()?)?;
        }
        Ok(())
    }

    /// Records for the device tables, once they exist, that the GPU thread
    /// wrote the CPU range without signalling tracking.
    pub(crate) fn address_written(&mut self, address: u64, size: u64) {
        if let Some(tables) = &mut self.device_tables {
            tables.written(address, size);
        }
    }

    /// Records a cache buffer created, merged or moved to new storage for
    /// the device tables, once they exist.
    fn buffer_changed(&mut self, address: u64, size: u64) {
        if let Some(tables) = &mut self.device_tables {
            tables.buffer_changed(address, size);
        }
    }

    pub(crate) fn shared(&self) -> &Arc<BufferCacheShared> {
        &self.shared
    }

    pub(crate) fn resource_writer(&self) -> &jinnxd_kernel::ResourceWriter {
        &self.resource_writer
    }

    pub(crate) fn renderer(&self) -> &ThreadedRenderer {
        &self.context.renderer
    }

    pub(crate) fn memory(&self) -> &RetainedProcessMemory {
        &self.context.memory
    }

    pub(crate) fn storage_offset_alignment(&self) -> u64 {
        self.context
            .renderer
            .device()
            .capabilities()
            .storage_buffer_offset_alignment
    }

    pub(crate) fn storage_range_generation(&self) -> Option<(u64, u64)> {
        self.buffers.storage_range_generation()
    }

    /// The buffer replacement count used by channels to detect stale bindings.
    pub(crate) fn buffers_modified(&self) -> u64 {
        self.buffers_modified
    }

    /// Invalidates selections and makes channels rebind at their next commit.
    fn notify_buffers_modified(&mut self) {
        self.buffers.invalidate_selections();
        self.buffers_modified = self.buffers_modified.wrapping_add(1);
    }

    /// Gives the GPU range's unbacked sparse blocks memory before a shader
    /// binding of `stage` that writes it is translated, so the buffer keeps
    /// its data in guest memory. Every translation for a stage calls this;
    /// writers without a storage stage (transform feedback, copies and clears)
    /// call `GpuAddressSpace::back_for_write` themselves.
    pub(crate) fn back_if_written(
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) {
        if stage.storage == StorageAccess::Write {
            maps.back_for_write(gpu_va, size);
        }
    }

    /// Translates the first address of a contiguous GPU range.
    pub(crate) fn translate_buffer(
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
    ) -> Result<MultiRange, BufferCacheError> {
        if gpu_va == 0 {
            return Ok(MultiRange::new(INVALID_ADDRESS, size));
        }
        let address = match maps.translate(gpu_va) {
            Ok(address) => address,
            Err(MapError::Unmapped { .. } | MapError::Sparse { .. }) => INVALID_ADDRESS,
            Err(error) => return Err(error.into()),
        };
        Ok(MultiRange::new(address, size))
    }

    /// Translates the first address and creates a buffer for the contiguous
    /// range. With a binding slot's `selection`, the buffer it names, or else
    /// the first buffer the list search finds, is kept when it covers the
    /// page-aligned range a creation would cover. It is then the only
    /// buffer overlapping that range, so creating would change nothing.
    pub(crate) fn translate_and_create_buffer(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
        selection: Option<&mut BufferSelection>,
    ) -> Result<MultiRange, BufferCacheError> {
        Self::back_if_written(maps, gpu_va, size, stage);
        let range = Self::translate_buffer(maps, gpu_va, size)?;
        let address = range.sub_range(0).address;
        if address != INVALID_ADDRESS {
            let (aligned_address, aligned_size) = buffer_range(address, size);
            let covered = selection.is_some_and(|selection| {
                self.buffers
                    .select(aligned_address, aligned_size, selection)
                    .is_some_and(|buffer| buffer.covers(aligned_address, aligned_size))
            });
            if !covered {
                self.create_buffer_aligned(gal, aligned_address, aligned_size, stage)?;
            }
        }
        Ok(range)
    }

    /// Translates every part of the GPU range.
    pub(crate) fn translate_multi_buffers(
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
    ) -> Result<MultiRange, BufferCacheError> {
        if gpu_va == 0 || size == 0 {
            return Ok(MultiRange::new(INVALID_ADDRESS, size));
        }
        Ok(crate::virtual_range_cache::normalize(
            maps.physical_regions(gpu_va, size)?,
            size,
        ))
    }

    /// Translates the range and creates physical and multi-range buffers as needed.
    pub(crate) fn translate_and_create_multi_buffers(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> Result<MultiRange, BufferCacheError> {
        if gpu_va == 0 || size == 0 {
            return Ok(MultiRange::new(INVALID_ADDRESS, size));
        }
        Self::back_if_written(maps, gpu_va, size, stage);
        let (found, range) = maps.cached_buffer_range(gpu_va, size)?;
        if found && range.count() == 1 {
            return Ok(range);
        }
        if !range.is_unmapped() {
            self.create_buffer_for_range(gal, &range, stage)?;
        }
        Ok(range)
    }

    /// Creates physical buffers for every translated part, sparse aligned
    /// when there are several.
    fn translate_and_create_multi_buffers_physical_only(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
        stage: BufferStage,
    ) -> Result<MultiRange, BufferCacheError> {
        if gpu_va == 0 {
            return Ok(MultiRange::new(INVALID_ADDRESS, size));
        }
        Self::back_if_written(maps, gpu_va, size, stage);
        let (found, range) = maps.cached_buffer_range(gpu_va, size)?;
        if found && range.count() == 1 {
            return Ok(range);
        }
        for sub_range in range.sub_ranges().filter(|range| !range.is_unmapped()) {
            if range.count() > 1 {
                self.create_buffer_aligned_to(
                    gal,
                    sub_range.address,
                    sub_range.size,
                    stage,
                    SPARSE_BUFFER_ALIGNMENT_SIZE,
                )?;
            } else {
                self.create_buffer(gal, sub_range.address, sub_range.size, stage)?;
            }
        }
        Ok(range)
    }

    pub(crate) fn create_buffer_for_range(
        &mut self,
        gal: &mut GalProducer,
        range: &MultiRange,
        stage: BufferStage,
    ) -> Result<(), BufferCacheError> {
        if range.count() > 1 {
            self.create_multi_range_buffer(gal, range, stage)
        } else {
            let sub_range = range.sub_range(0);
            if sub_range.is_unmapped() {
                return Ok(());
            }
            self.create_buffer(gal, sub_range.address, sub_range.size, stage)
        }
    }

    /// Creates or extends a buffer over the page-aligned range, with at
    /// least one page.
    fn create_buffer(
        &mut self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
        stage: BufferStage,
    ) -> Result<(), BufferCacheError> {
        let (aligned_address, aligned_size) = buffer_range(address, size);
        self.create_buffer_aligned(gal, aligned_address, aligned_size, stage)
    }

    /// Creates a buffer with an `alignment`-aligned start covering the range.
    fn create_buffer_aligned_to(
        &mut self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
        stage: BufferStage,
        alignment: u64,
    ) -> Result<(), BufferCacheError> {
        let (page_address, page_size) = buffer_range(address, size);
        let aligned_address = address & !(alignment - 1);
        let aligned_size = page_address + page_size - aligned_address;
        self.create_buffer_aligned_with_alignment(
            gal,
            aligned_address,
            aligned_size,
            stage,
            alignment,
        )
    }

    fn find_existing_buffer(
        &self,
        address: u64,
        size: u64,
    ) -> Result<&Arc<BufferOwner>, BufferCacheError> {
        let buffers = self.buffers.get();
        buffers
            .find_overlap(address, size)
            .map(|index| &buffers.items()[index])
            .ok_or_else(|| BufferCacheErrorKind::Missing { address, size }.into())
    }

    fn find_selected_buffer(
        &self,
        address: u64,
        size: u64,
        selection: Option<&mut BufferSelection>,
    ) -> Result<&Arc<BufferOwner>, BufferCacheError> {
        match selection {
            Some(selection) => self
                .buffers
                .select(address, size, selection)
                .ok_or_else(|| BufferCacheErrorKind::Missing { address, size }.into()),
            None => self.find_existing_buffer(address, size),
        }
    }

    fn find_multi_range_overlaps(&self, range: &MultiRange) -> Vec<Arc<MultiRangeBuffer>> {
        let mut overlaps = Vec::new();
        self.multi_range_buffers.find_overlaps(range, &mut overlaps);
        overlaps
    }

    /// The sparse form needs every part mapped: the GAL has no null sparse
    /// binding, so a range with holes takes the copied form.
    fn create_multi_range_buffer(
        &mut self,
        gal: &mut GalProducer,
        range: &MultiRange,
        stage: BufferStage,
    ) -> Result<(), BufferCacheError> {
        // Every part a non-contiguous buffer may use is sparse aligned.
        for sub_range in range.sub_ranges().filter(|range| !range.is_unmapped()) {
            self.create_buffer_aligned_to(
                gal,
                sub_range.address,
                sub_range.size,
                stage,
                SPARSE_BUFFER_ALIGNMENT_SIZE,
            )?;
        }
        let overlaps = self.find_multi_range_overlaps(range);
        if overlaps
            .iter()
            .any(|overlap| overlap.range().contains(range))
        {
            return Ok(());
        }
        for overlap in &overlaps {
            if range.contains(&overlap.range()) {
                self.multi_range_buffers.remove(overlap);
                overlap.dispose()?;
            }
        }
        let alignment_mask = SPARSE_BUFFER_ALIGNMENT_SIZE - 1;
        let aligned_sub_ranges: Vec<MemoryRange> = range
            .sub_ranges()
            .map(|sub_range| {
                if sub_range.is_unmapped() {
                    MemoryRange::new(
                        INVALID_ADDRESS,
                        (sub_range.size + alignment_mask) & !alignment_mask,
                    )
                } else {
                    let aligned_address = sub_range.address & !alignment_mask;
                    let aligned_end = (sub_range.end_address() + alignment_mask) & !alignment_mask;
                    MemoryRange::new(aligned_address, aligned_end - aligned_address)
                }
            })
            .collect();
        let aligned = MultiRange::from_ranges(aligned_sub_ranges.clone());
        let buffer =
            if self.context.sparse && !aligned_sub_ranges.iter().any(|range| range.is_unmapped()) {
                let mut storages = Vec::new();
                storages.try_reserve_exact(aligned_sub_ranges.len())?;
                for sub_range in &aligned_sub_ranges {
                    // The aligned end can pass the buffer's page-aligned end; the
                    // renderer checks the binding against the native allocation.
                    let buffer = self.find_existing_buffer(sub_range.address, sub_range.size)?;
                    storages.push(SparseBinding {
                        buffer: buffer.handle(),
                        offset: sub_range.address - buffer.address(),
                        size: sub_range.size,
                    });
                }
                Arc::new(MultiRangeBuffer::new_sparse(
                    self.context.clone(),
                    aligned,
                    storages,
                )?)
            } else {
                let buffer = Arc::new(MultiRangeBuffer::new(self.context.clone(), aligned)?);
                self.update_virtual_buffer_dependencies(&buffer)?;
                buffer
            };
        self.multi_range_buffers.add(buffer);
        Ok(())
    }

    /// Registers dependencies in both directions and copies the physical data in.
    fn update_virtual_buffer_dependencies(
        &self,
        virtual_buffer: &Arc<MultiRangeBuffer>,
    ) -> Result<(), BufferCacheError> {
        virtual_buffer.clear_physical_dependencies();
        let mut destination_offset = 0;
        let mut physical_buffers: Vec<Arc<BufferOwner>> = Vec::new();
        for sub_range in virtual_buffer.range().sub_ranges() {
            if !sub_range.is_unmapped() {
                let buffer = self.find_existing_buffer(sub_range.address, sub_range.size)?;
                virtual_buffer.add_physical_dependency(
                    &BufferOwner::shared(buffer),
                    sub_range.address,
                    destination_offset,
                    sub_range.size,
                );
                if !physical_buffers
                    .iter()
                    .any(|known| Arc::ptr_eq(known, buffer))
                {
                    physical_buffers.push(Arc::clone(buffer));
                }
            }
            destination_offset += sub_range.size;
        }
        for buffer in physical_buffers {
            buffer.copy_to_whole_dependant_virtual_buffer(virtual_buffer)?;
        }
        Ok(())
    }

    fn prune_if_queued(&mut self) {
        let prune_caches = &self.shared.prune_caches;
        if prune_caches.load(Ordering::Acquire) && prune_caches.swap(false, Ordering::AcqRel) {
            self.dirty_cache
                .retain(|_, entry| entry.unmapped_sequence == entry.buffer.unmapped_sequence());
            self.modified_cache
                .retain(|_, entry| entry.unmapped_sequence == entry.buffer.unmapped_sequence());
        }
    }

    /// Loads buffer data at the GPU range again at its next use. The lookup
    /// is cached by GPU address.
    pub(crate) fn force_dirty(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        self.prune_if_queued();
        if let Some(entry) = self
            .dirty_cache
            .get(&gpu_va)
            .filter(|entry| entry.is_current(gpu_va + size))
        {
            return entry.buffer.force_dirty(entry.address, size);
        }
        let stage = BufferStage::default();
        let range = self.translate_and_create_buffer(gal, maps, gpu_va, size, stage, None)?;
        let address = range.sub_range(0).address;
        if address == INVALID_ADDRESS {
            // Unmapped ranges have no buffer to update.
            return Ok(());
        }
        let buffer = Arc::clone(self.get_buffer(gal, address, size, stage, false)?);
        self.dirty_cache.insert(
            gpu_va,
            BufferCacheEntry::new(address, gpu_va, size, buffer.clone()),
        );
        buffer.force_dirty(address, size)
    }

    /// For each of the consecutive parts of `sizes` bytes from `gpu_va`,
    /// whether the GPU wrote any of its bytes that guest memory does not
    /// hold yet, with one translation of the whole range. Creates no buffer:
    /// a range without one holds no GPU writes.
    pub(crate) fn parts_modified<const N: usize>(
        &self,
        maps: &GpuAddressSpace,
        gpu_va: u64,
        sizes: [u64; N],
    ) -> Result<[bool; N], BufferCacheError> {
        let total = sizes.iter().sum();
        let range = Self::translate_multi_buffers(maps, gpu_va, total)?;
        let buffers = self.buffers.get();
        let mut modified = [false; N];
        // The GPU offset at which each translated part starts.
        let mut offset = 0;
        for sub_range in range.sub_ranges() {
            let (start, end) = (offset, offset + sub_range.size);
            offset = end;
            if sub_range.is_unmapped() {
                continue;
            }
            let overlaps = buffers.find_overlaps(sub_range.address, sub_range.size);
            let mut part_start = 0;
            for (part, size) in sizes.iter().enumerate() {
                let (low, high) = (part_start.max(start), (part_start + size).min(end));
                part_start += size;
                if low >= high || modified[part] {
                    continue;
                }
                let address = sub_range.address + (low - start);
                modified[part] = overlaps
                    .clone()
                    .any(|index| buffers.items()[index].is_modified(address, high - low));
            }
        }
        Ok(modified)
    }

    /// Whether the GPU modified the page-aligned range, and its CPU address.
    pub(crate) fn check_modified(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
    ) -> Result<(bool, u64), BufferCacheError> {
        self.prune_if_queued();
        let aligned_gpu_va = gpu_va & !BUFFER_ALIGNMENT_MASK;
        let aligned_end_gpu_va = (gpu_va + size + BUFFER_ALIGNMENT_MASK) & !BUFFER_ALIGNMENT_MASK;
        let size = aligned_end_gpu_va - aligned_gpu_va;
        let offset = gpu_va & BUFFER_ALIGNMENT_MASK;
        if let Some(entry) = self
            .modified_cache
            .get(&aligned_gpu_va)
            .filter(|entry| entry.is_current(aligned_end_gpu_va))
        {
            return Ok((
                entry.buffer.is_modified(entry.address, size),
                entry.address | offset,
            ));
        }
        let stage = BufferStage::default();
        let range =
            self.translate_and_create_buffer(gal, maps, aligned_gpu_va, size, stage, None)?;
        let address = range.sub_range(0).address;
        if address == INVALID_ADDRESS {
            // Unmapped ranges have no buffer to update.
            return Ok((false, address));
        }
        let buffer = Arc::clone(self.get_buffer(gal, address, size, stage, false)?);
        let modified = buffer.is_modified(address, size);
        self.modified_cache.insert(
            aligned_gpu_va,
            BufferCacheEntry::new(address, aligned_gpu_va, size, buffer),
        );
        Ok((modified, address | offset))
    }

    /// Keeps a containing buffer or merges overlaps into a new one.
    fn create_buffer_aligned(
        &mut self,
        gal: &mut GalProducer,
        mut address: u64,
        mut size: u64,
        stage: BufferStage,
    ) -> Result<(), BufferCacheError> {
        let buffers = self.buffers.get();
        let mut overlaps = buffers.find_overlaps(address, size);
        if overlaps.is_empty() {
            let buffer = Buffer::new(
                &self.context,
                (address, size),
                stage,
                false,
                &[],
                &self.sync,
                &mut self.resource_writer,
            )?;
            self.buffers.modify(|buffers| buffers.add(buffer));
            self.buffer_changed(address, size);
            return Ok(());
        }
        let mut end_address = address + size;
        let first = &buffers.items()[overlaps.start];
        if first.covers(address, size) {
            return Ok(());
        }
        if overlaps.len() == 1
            && address >= first.address()
            && end_address - first.end_address() <= BUFFER_ALIGNMENT_SIZE * 2
        {
            // Use the existing size plus a capped half-size increment as the
            // minimum requested span, rounded down to a page boundary. The union
            // below can extend it back to the existing start or to further overlaps.
            let existing_size = first.size();
            let growth_size = (existing_size + (existing_size >> 1).min(MAX_DYNAMIC_GROWTH_SIZE))
                & !BUFFER_ALIGNMENT_MASK;
            size = size.max(growth_size);
            end_address = address + size;
            overlaps = buffers.find_overlaps(address, size);
        }
        address = address.min(buffers.items()[overlaps.start].address());
        end_address = end_address.max(buffers.items()[overlaps.end - 1].end_address());
        let any_sparse_compatible = buffers.items()[overlaps.clone()]
            .iter()
            .any(|buffer| buffer.sparse_compatible());
        let removed = self
            .buffers
            .modify(|buffers| buffers.remove_range(overlaps));
        self.create_buffer_merged(
            gal,
            address,
            end_address - address,
            stage,
            any_sparse_compatible,
            removed,
        )
    }

    /// Keeps or creates a containing buffer aligned to `alignment`, requiring
    /// sparse compatibility when alignment is at least the sparse alignment.
    fn create_buffer_aligned_with_alignment(
        &mut self,
        gal: &mut GalProducer,
        mut address: u64,
        size: u64,
        stage: BufferStage,
        alignment: u64,
    ) -> Result<(), BufferCacheError> {
        let sparse_aligned = alignment >= SPARSE_BUFFER_ALIGNMENT_SIZE;
        let buffers = self.buffers.get();
        let mut overlaps = buffers.find_overlaps(address, size);
        if overlaps.is_empty() {
            let buffer = Buffer::new(
                &self.context,
                (address, size),
                stage,
                sparse_aligned,
                &[],
                &self.sync,
                &mut self.resource_writer,
            )?;
            self.buffers.modify(|buffers| buffers.add(buffer));
            self.buffer_changed(address, size);
            return Ok(());
        }
        let mut end_address = address + size;
        let first = &buffers.items()[overlaps.start];
        if first.covers(address, size)
            && first.address() & (alignment - 1) == 0
            && (first.sparse_compatible() || !sparse_aligned)
        {
            return Ok(());
        }
        // Aligning the start can reach more buffers; extend until the
        // overlaps stop changing.
        end_address = end_address.max(buffers.items()[overlaps.end - 1].end_address());
        loop {
            address = address.min(buffers.items()[overlaps.start].address());
            end_address = end_address.max(buffers.items()[overlaps.end - 1].end_address());
            address &= !(alignment - 1);
            let previous_count = overlaps.len();
            overlaps = buffers.find_overlaps(address, end_address - address);
            if overlaps.len() == previous_count {
                break;
            }
        }
        let removed = self
            .buffers
            .modify(|buffers| buffers.remove_range(overlaps));
        self.create_buffer_merged(
            gal,
            address,
            end_address - address,
            stage,
            sparse_aligned,
            removed,
        )
    }

    /// Replaces overlapping buffers, inheriting their data, modified ranges
    /// and tracking.
    fn create_buffer_merged(
        &mut self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
        stage: BufferStage,
        sparse_compatible: bool,
        overlaps: Vec<Arc<BufferOwner>>,
    ) -> Result<(), BufferCacheError> {
        let new_buffer = Buffer::new(
            &self.context,
            (address, size),
            stage,
            sparse_compatible,
            &overlaps,
            &self.sync,
            &mut self.resource_writer,
        )?;
        // The merged buffer is in the cache before the multi-range buffers
        // over its range are recreated, so their parts find it.
        self.buffers
            .modify(|buffers| buffers.add(new_buffer.clone()));
        self.buffer_changed(address, size);
        for buffer in &overlaps {
            buffer.copy_to(&new_buffer, buffer.address() - new_buffer.address())?;
            new_buffer.inherit_modified_ranges(buffer)?;
            buffer.decrement_reference_count();
        }
        new_buffer.synchronize_memory(gal, address, size)?;
        // Existing buffers were replaced: every channel binds again.
        self.notify_buffers_modified();
        self.recreate_multi_range_buffers(gal, address, size)
    }

    /// Recreates multi-range buffers over a sparse-aligned range. Each call
    /// retains its own overlap list because creation can merge a physical
    /// buffer and recursively recreate multi-range buffers.
    fn recreate_multi_range_buffers(
        &mut self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        if address & (SPARSE_BUFFER_ALIGNMENT_SIZE - 1) != 0
            || size & (SPARSE_BUFFER_ALIGNMENT_SIZE - 1) != 0
        {
            return Ok(());
        }
        let overlaps = self.find_multi_range_overlaps(&MultiRange::new(address, size));
        for overlap in &overlaps {
            self.multi_range_buffers.remove(overlap);
            overlap.dispose()?;
        }
        for overlap in &overlaps {
            self.create_multi_range_buffer(gal, &overlap.range(), BufferStage::default())?;
        }
        Ok(())
    }

    pub(crate) fn copy_buffer(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        source_va: u64,
        destination_va: u64,
        size: u64,
        required_kind: Option<crate::MappingKind>,
    ) -> Result<(), BufferCacheError> {
        maps.back_for_write(destination_va, size);
        let generation = if let Some(kind) = required_kind {
            let generation = maps
                .buffer_mapping_generation()
                .ok_or(BufferCacheErrorKind::MappingChanged)?;
            for address in [source_va, destination_va] {
                let end = address.checked_add(size).ok_or(MapError::OutOfRange)?;
                let mut page = address;
                while page < end {
                    let actual = maps.kind_at(page)?;
                    if actual != kind {
                        return Err(BufferCacheErrorKind::UnsupportedMappingKind(actual).into());
                    }
                    page = (page | jinnxd_memory::PAGE_MASK) + 1;
                }
            }
            Some(generation)
        } else {
            None
        };
        let stage = BufferStage::default();
        let (source, destination) = if required_kind.is_some() {
            (
                maps.cached_physical_regions(source_va, size)?,
                maps.cached_physical_regions(destination_va, size)?,
            )
        } else {
            (
                self.translate_and_create_multi_buffers_physical_only(
                    gal, maps, source_va, size, stage,
                )?,
                self.translate_and_create_multi_buffers_physical_only(
                    gal,
                    maps,
                    destination_va,
                    size,
                    stage,
                )?,
            )
        };
        if generation.is_some_and(|generation| maps.buffer_mapping_generation() != Some(generation))
        {
            return Err(BufferCacheErrorKind::MappingChanged.into());
        }
        if required_kind.is_some() {
            if source.overlaps_with(&destination) {
                return Err(BufferCacheErrorKind::InvalidRange.into());
            }
            for range in [&source, &destination] {
                for segment in range.sub_ranges() {
                    self.create_buffer(gal, segment.address, segment.size, stage)?;
                }
            }
        }
        if source.count() == 1 && destination.count() == 1 {
            return self.copy_buffer_single_range(
                gal,
                source.sub_range(0).address,
                destination.sub_range(0).address,
                size,
            );
        }
        let (mut copied, mut source_offset, mut destination_offset) = (0, 0, 0);
        let (mut source_index, mut destination_index) = (0, 0);
        while copied < size {
            if source.sub_range(source_index).size == source_offset {
                source_index += 1;
                source_offset = 0;
            }
            if destination.sub_range(destination_index).size == destination_offset {
                destination_index += 1;
                destination_offset = 0;
            }
            let source_range = source.sub_range(source_index);
            let destination_range = destination.sub_range(destination_index);
            let copy_size = (source_range.size - source_offset)
                .min(destination_range.size - destination_offset);
            self.copy_buffer_single_range(
                gal,
                source_range.address + source_offset,
                destination_range.address + destination_offset,
                copy_size,
            )?;
            source_offset += copy_size;
            destination_offset += copy_size;
            copied += copy_size;
        }
        Ok(())
    }

    /// Unmodified source data is also copied in guest memory, so the
    /// destination needs no flush.
    fn copy_buffer_single_range(
        &self,
        gal: &mut GalProducer,
        source_address: u64,
        destination_address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        let stage = BufferStage::default();
        let source = self.get_buffer(gal, source_address, size, stage, false)?;
        let destination = self.get_buffer(gal, destination_address, size, stage, false)?;
        self.context.renderer.pipeline().copy_buffer(
            BufferRange::new(
                source.handle(),
                (source_address - source.address()) as i32,
                size as i32,
            ),
            BufferRange::new(
                destination.handle(),
                (destination_address - destination.address()) as i32,
                size as i32,
            ),
        )?;
        if source.is_modified(source_address, size) {
            destination.signal_modified(destination_address, size, stage)?;
        } else {
            destination.clear_modified(destination_address, size);
            let view = self.context.memory.device_view();
            let mut data = Vec::new();
            data.try_reserve_exact(size as usize)?;
            data.resize(size as usize, 0);
            view.read_untracked(source_address, &mut data)?;
            self.resource_writer.write_tracked_resource(
                destination_address,
                &data,
                Some(BUFFER_RESOURCE),
            )?;
        }
        destination.copy_to_dependant_virtual_buffers(destination_address, size)
    }

    /// Fills `size` bytes at `gpu_va` with the repeated `value` word, on the
    /// GPU and in guest memory.
    pub(crate) fn clear_buffer(
        &mut self,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        gpu_va: u64,
        size: u64,
        value: u32,
    ) -> Result<(), BufferCacheError> {
        maps.back_for_write(gpu_va, size);
        let stage = BufferStage::default();
        let range =
            self.translate_and_create_multi_buffers_physical_only(gal, maps, gpu_va, size, stage)?;
        for sub_range in range.sub_ranges() {
            let buffer = self.get_buffer(gal, sub_range.address, sub_range.size, stage, false)?;
            self.context.renderer.pipeline().clear_buffer(
                BufferRange::new(
                    buffer.handle(),
                    (sub_range.address - buffer.address()) as i32,
                    sub_range.size as i32,
                ),
                value,
            )?;
            self.resource_writer.fill_tracked_resource(
                sub_range.address,
                sub_range.size,
                value,
                Some(BUFFER_RESOURCE),
            )?;
            buffer.copy_to_dependant_virtual_buffers(sub_range.address, sub_range.size)?;
        }
        Ok(())
    }

    /// Refreshes unchanged bindings without signalling a GPU modification.
    pub(crate) fn synchronize_buffer_range(
        &self,
        gal: &mut GalProducer,
        range: &MultiRange,
    ) -> Result<(), BufferCacheError> {
        self.synchronize_selected_buffer_range(gal, range, None)
    }

    pub(crate) fn synchronize_selected_buffer_range(
        &self,
        gal: &mut GalProducer,
        range: &MultiRange,
        mut selection: Option<&mut BufferSelection>,
    ) -> Result<(), BufferCacheError> {
        if range.count() != 1 {
            selection = None;
        }
        for sub_range in range
            .sub_ranges()
            .filter(|range| !range.is_unmapped() && range.size != 0)
        {
            let buffer = self.find_selected_buffer(
                sub_range.address,
                sub_range.size,
                selection.as_deref_mut(),
            )?;
            if range.count() == 1 {
                buffer.copy_from_dependant_virtual_buffers()?;
            }
            buffer.synchronize_memory(gal, sub_range.address, sub_range.size)?;
        }
        Ok(())
    }

    /// The selected buffer range extended to the next page.
    pub(crate) fn get_selected_buffer_range_aligned(
        &self,
        gal: &mut GalProducer,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
        selection: Option<&mut BufferSelection>,
    ) -> Result<BufferRange, BufferCacheError> {
        if range.count() > 1 {
            self.get_multi_range_buffer(gal, range, stage, write)?
                .get_range(range)
        } else {
            let sub_range = range.sub_range(0);
            Ok(self
                .get_selected_buffer(gal, sub_range, stage, write, selection)?
                .get_range_aligned(sub_range.address, sub_range.size, write))
        }
    }

    /// Resolves `range`, synchronizing guest writes and recording GPU writes
    /// when `write` is set.
    pub(crate) fn get_buffer_range(
        &self,
        gal: &mut GalProducer,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
    ) -> Result<BufferRange, BufferCacheError> {
        self.get_selected_buffer_range(gal, range, stage, write, None)
    }

    pub(crate) fn get_selected_buffer_range(
        &self,
        gal: &mut GalProducer,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
        selection: Option<&mut BufferSelection>,
    ) -> Result<BufferRange, BufferCacheError> {
        if range.count() > 1 {
            self.get_multi_range_buffer(gal, range, stage, write)?
                .get_range(range)
        } else {
            let sub_range = range.sub_range(0);
            Ok(self
                .get_selected_buffer(gal, sub_range, stage, write, selection)?
                .get_range(sub_range.address, sub_range.size, write))
        }
    }

    /// The previously created multi-range buffer containing `range`.
    fn get_multi_range_buffer(
        &self,
        gal: &mut GalProducer,
        range: &MultiRange,
        stage: BufferStage,
        write: bool,
    ) -> Result<Arc<MultiRangeBuffer>, BufferCacheError> {
        for sub_range in range.sub_ranges().filter(|range| !range.is_unmapped()) {
            let buffer = self.find_existing_buffer(sub_range.address, sub_range.size)?;
            buffer.synchronize_memory(gal, sub_range.address, sub_range.size)?;
            if write {
                buffer.signal_modified(sub_range.address, sub_range.size, stage)?;
            }
        }
        let buffer = self
            .find_multi_range_overlaps(range)
            .into_iter()
            .find(|overlap| overlap.range().contains(range))
            .ok_or_else(|| BufferCacheErrorKind::Missing {
                address: range.base_address(),
                size: range.size(),
            })?;
        if write && !buffer.is_sparse() {
            let sequence = self.virtual_modified_sequence_number.get() + 1;
            self.virtual_modified_sequence_number.set(sequence);
            buffer.add_modified_region(range, sequence);
        }
        Ok(buffer)
    }

    /// The previously created buffer containing the range, synchronized
    /// with guest memory.
    fn get_buffer(
        &self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
        stage: BufferStage,
        write: bool,
    ) -> Result<&Arc<BufferOwner>, BufferCacheError> {
        self.get_selected_buffer(gal, MemoryRange::new(address, size), stage, write, None)
    }

    fn get_selected_buffer(
        &self,
        gal: &mut GalProducer,
        range: MemoryRange,
        stage: BufferStage,
        write: bool,
        selection: Option<&mut BufferSelection>,
    ) -> Result<&Arc<BufferOwner>, BufferCacheError> {
        let MemoryRange { address, size } = range;
        if size == 0 {
            let buffers = self.buffers.get();
            return buffers
                .find_overlap_fast(address, 1)
                .map(|index| &buffers.items()[index])
                .ok_or_else(|| BufferCacheErrorKind::Missing { address, size: 1 }.into());
        }
        let buffer = self.find_selected_buffer(address, size, selection)?;
        buffer.copy_from_dependant_virtual_buffers()?;
        buffer.synchronize_memory(gal, address, size)?;
        if write {
            buffer.signal_modified(address, size, stage)?;
        }
        Ok(buffer)
    }

    /// Whether `buffer` belongs to this cache.
    pub(crate) fn owns(&self, buffer: &Buffer) -> bool {
        Arc::ptr_eq(&self.context, buffer.context())
    }
}

/// The page-aligned start and size of the buffer that covers `size` bytes
/// at `address`: at least one page.
fn buffer_range(address: u64, size: u64) -> (u64, u64) {
    let aligned_address = address & !BUFFER_ALIGNMENT_MASK;
    let mut aligned_end_address = (address + size + BUFFER_ALIGNMENT_MASK) & !BUFFER_ALIGNMENT_MASK;
    if aligned_end_address == aligned_address {
        aligned_end_address += BUFFER_ALIGNMENT_SIZE;
    }
    (aligned_address, aligned_end_address - aligned_address)
}

impl super::BufferCaches for BufferCache {
    /// The buffer's handle changed, so every channel binds again and
    /// multi-range buffers over it are recreated.
    fn buffer_backing_changed(
        &mut self,
        gal: &mut GalProducer,
        buffer: &Buffer,
    ) -> Result<(), BufferCacheError> {
        self.notify_buffers_modified();
        self.buffer_changed(buffer.address(), buffer.size());
        self.recreate_multi_range_buffers(gal, buffer.address(), buffer.size())
    }
}

#[cfg(test)]
mod tests;
