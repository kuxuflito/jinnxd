//! One host buffer for a page-aligned range of guest memory,
//! its write tracking, the ranges the GPU modified and their flushes.
use super::{
    BUFFER_RESOURCE, BufferCacheError, BufferContext, BufferFlushAction, BufferStage,
    backing_state::BufferBackingState, modified_range_list::BufferModifiedRangeList,
    multi_range_buffer::MultiRangeBuffer, pre_flush::BufferPreFlush,
};
use jinnxd_memory::{
    FallibleRegionSignal, MultiRegionHandle, NonOverlappingRange, PAGE_SIZE, RegionFlags,
    RegionHandle, UnflushedQuery,
};
use jinnxd_vulkan::gal::{BufferHandle, BufferRange, GalProducer};
use std::sync::{
    Arc, OnceLock, RwLock, Weak,
    atomic::{AtomicBool, AtomicI32, Ordering},
};

#[expect(
    unsafe_code,
    reason = "owner queries and shared projections have distinct access capabilities"
)]
mod owner;
use owner::TrackingQuery;
pub(super) use owner::{BufferOwner, SharedBuffer, SharedBufferWeak};

/// Buffers larger than this track each page separately.
const GRANULAR_BUFFER_THRESHOLD: u64 = 4096;

/// The adaptive tracking policy may keep written regions unprotected.
const TRACKING_FLAGS: RegionFlags = RegionFlags::ADAPTIVE_VOLATILE;

enum Tracking {
    Granular(Arc<MultiRegionHandle>),
    Single(RegionHandle),
}

mod dirty;
use dirty::DirtyRange;

/// Multi-range dependencies shared by owner updates and CPU-access flushes.
/// The flag permits an empty-list check without taking the list lock.
#[derive(Default)]
struct VirtualDependencies {
    list: RwLock<Vec<Weak<MultiRangeBuffer>>>,
    any: AtomicBool,
}

impl VirtualDependencies {
    fn change(&self, change: impl FnOnce(&mut Vec<Weak<MultiRangeBuffer>>)) {
        let mut list = self.list.write().unwrap();
        change(&mut list);
        self.any.store(!list.is_empty(), Ordering::Release);
    }

    fn any(&self) -> bool {
        self.any.load(Ordering::Acquire)
    }

    /// The multi-range buffers alive; empty without a lock when there are none.
    fn get(&self) -> Vec<Arc<MultiRangeBuffer>> {
        if !self.any.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.list
            .read()
            .unwrap()
            .iter()
            .filter_map(Weak::upgrade)
            .collect()
    }
}

/// A coherent backing/pre-flush snapshot for CPU-access flushes.
#[derive(Clone)]
struct Backing {
    handle: BufferHandle,
    pre_flush: Option<Arc<BufferPreFlush>>,
}

pub(crate) struct Buffer {
    context: Arc<BufferContext>,
    backing: RwLock<Backing>,
    address: u64,
    size: u64,
    /// Incremented when the buffer is (partially) unmapped or disposed.
    unmapped_sequence: AtomicI32,
    sparse_compatible: bool,
    modified_ranges: OnceLock<Arc<BufferModifiedRangeList>>,
    backing_state: BufferBackingState,
    tracking: Tracking,
    /// Multi-range buffers holding copies of this buffer's data.
    virtual_dependencies: VirtualDependencies,
    sequence_number: AtomicI32,
    sync_action_registered: AtomicBool,
    buffer_inherited: AtomicBool,
    reference_count: AtomicI32,
    this: SharedBufferWeak,
}

impl NonOverlappingRange for Buffer {
    fn address(&self) -> u64 {
        self.address
    }
    fn end_address(&self) -> u64 {
        self.address + self.size
    }
}

impl Buffer {
    /// Creates a backing and inherits tracking from the buffers it replaces.
    // The buffer is created inside the owner that shares it.
    #[expect(
        clippy::new_ret_no_self,
        reason = "Buffer construction returns its shared owner, which contains the buffer"
    )]
    pub(super) fn new(
        context: &Arc<BufferContext>,
        (address, size): (u64, u64),
        stage: BufferStage,
        sparse_compatible: bool,
        base_buffers: &[Arc<BufferOwner>],
        sync: &std::rc::Rc<crate::host_sync::SyncRegistry>,
        writer: &mut jinnxd_kernel::ResourceWriter,
    ) -> Result<Arc<BufferOwner>, BufferCacheError> {
        let backing_states: Vec<_> = base_buffers
            .iter()
            .map(|buffer| &buffer.backing_state)
            .collect();
        let backing_state = BufferBackingState::new(size, context.can_swap, stage, &backing_states);
        let access = backing_state.switch_access(sparse_compatible);
        let allocation = context.renderer.create_owned_buffer(size as i32, access)?;
        let handle = *allocation;
        let base_handles: Vec<RegionHandle> = base_buffers
            .iter()
            .flat_map(|buffer| match &buffer.tracking {
                Tracking::Granular(handles) => handles.handles().to_vec(),
                Tracking::Single(handle) => vec![handle.clone()],
            })
            .collect();
        let (query, registration) = writer.prepare_precise_tracking(
            address,
            size,
            base_handles,
            (size > GRANULAR_BUFFER_THRESHOLD).then_some(PAGE_SIZE),
            BUFFER_RESOURCE,
            TRACKING_FLAGS,
        )?;
        let tracking = match &query {
            TrackingQuery::Granular(query) => Tracking::Granular(query.handle().clone()),
            TrackingQuery::Single(query) => Tracking::Single(query.handle().clone()),
        };
        let buffer = Arc::new_cyclic(|this| BufferOwner {
            shared: Self {
                context: context.clone(),
                backing: RwLock::new(Backing {
                    handle,
                    pre_flush: None,
                }),
                address,
                size,
                unmapped_sequence: AtomicI32::new(0),
                sparse_compatible,
                modified_ranges: OnceLock::new(),
                backing_state,
                tracking,
                virtual_dependencies: VirtualDependencies::default(),
                // One behind the context, so that a buffer created before the
                // first sequence advance loads at its first synchronization.
                sequence_number: AtomicI32::new(context.sequence_number().wrapping_sub(1)),
                sync_action_registered: AtomicBool::new(false),
                buffer_inherited: AtomicBool::new(false),
                reference_count: AtomicI32::new(1),
                this: SharedBufferWeak::from_owner(this.clone()),
            },
            owner_backing: std::cell::UnsafeCell::new(Backing {
                handle,
                pre_flush: None,
            }),
            pre_flush_runs: std::cell::RefCell::default(),
            device_address: std::cell::Cell::new(None),
            placed: std::cell::Cell::new(context.address_stores.updates()),
            query: std::cell::UnsafeCell::new(query),
            registration: std::cell::OnceCell::new(),
            dirty: DirtyRange::new(),
            sync: sync.clone(),
            _owner: std::marker::PhantomData,
        });
        buffer.commit_precise(registration);
        allocation.into_handle();
        Ok(buffer)
    }

    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn end_address(&self) -> u64 {
        self.address + self.size
    }

    /// Whether the buffer holds all `size` bytes at `address`.
    pub(crate) fn covers(&self, address: u64, size: u64) -> bool {
        self.address <= address && address + size <= self.end_address()
    }

    pub(crate) fn handle(&self) -> BufferHandle {
        self.backing.read().unwrap().handle
    }

    /// The handle and pre-flush copy, read together.
    fn backing_snapshot(&self) -> (BufferHandle, Option<Arc<BufferPreFlush>>) {
        let backing = self.backing.read().unwrap();
        (backing.handle, backing.pre_flush.clone())
    }

    pub(crate) fn unmapped_sequence(&self) -> i32 {
        self.unmapped_sequence.load(Ordering::Acquire)
    }

    pub(crate) fn sparse_compatible(&self) -> bool {
        self.sparse_compatible
    }

    pub(super) fn context(&self) -> &Arc<BufferContext> {
        &self.context
    }

    fn ensure_range_list(&self) -> &Arc<BufferModifiedRangeList> {
        self.modified_ranges.get_or_init(|| {
            let weak = self.this.clone();
            let flush: BufferFlushAction = Arc::new(move |address, size, sync| {
                weak.upgrade()
                    .map_or(Ok(()), |buffer| buffer.flush(address, size, sync))
            });
            Arc::new(BufferModifiedRangeList::new(
                self.context.clone(),
                Some((self.this.clone(), flush)),
            ))
        })
    }

    /// Forgets GPU modifications overwritten in the range.
    pub(crate) fn clear_modified(&self, address: u64, size: u64) {
        if let Some(ranges) = self.modified_ranges.get() {
            ranges.clear(address, size);
        }
    }

    pub(crate) fn is_modified(&self, address: u64, size: u64) -> bool {
        self.modified_ranges
            .get()
            .is_some_and(|ranges| ranges.has_range(address, size))
    }

    /// Writes a backing range to guest memory, overlaying GPU writes from
    /// dependent multi-range buffers before writing when dependencies exist.
    fn flush_impl(
        &self,
        handle: &BufferHandle,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        let memory = self.context.memory.device_view();
        if self.virtual_dependencies.any() {
            let mut data = vec![0; size as usize];
            self.context
                .renderer
                .get_buffer_data(handle, address - self.address, &mut data)?;
            self.copy_from_dependant_virtual_buffers_into(&mut data, address)?;
            crate::code_watch::write_flush(&memory, address, &data)?;
        } else {
            self.context.renderer.with_buffer_data(
                handle,
                address - self.address,
                size,
                |data| crate::code_watch::write_flush_shared(&memory, address, data),
            )??;
        }
        Ok(())
    }

    /// Flushes through the pre-flush copy when present.
    pub(crate) fn flush(
        &self,
        address: u64,
        size: u64,
        sync_number: u64,
    ) -> Result<(), BufferCacheError> {
        self.backing_state.record_flush();
        let (handle, pre_flush) = self.backing_snapshot();
        match pre_flush {
            Some(pre_flush) => pre_flush.flush_with_action(address, size, sync_number),
            None => self.flush_impl(&handle, address, size),
        }
    }

    /// Captures the current backing and pre-flush copy for deferred deletion.
    pub(crate) fn snapshot_dispose_action(&self) -> Arc<dyn Fn() + Send + Sync> {
        let (handle, pre_flush) = self.backing_snapshot();
        let renderer = self.context.renderer.clone();
        Arc::new(move || {
            let disposed = renderer
                .delete_buffer(handle)
                .map_err(BufferCacheError::from);
            let disposed = disposed.and_then(|()| {
                pre_flush
                    .as_ref()
                    .map_or(Ok(()), |pre_flush| pre_flush.dispose())
            });
            if let Err(error) = disposed {
                log::error!(target: "Gpu", "Buffer migration disposal failed: {error}");
            }
        })
    }

    /// Captures the current backing handle for later flushes.
    pub(crate) fn snapshot_flush_action(&self) -> BufferFlushAction {
        let handle = self.handle();
        let weak = self.this.clone();
        Arc::new(move |address, size, _| {
            weak.upgrade()
                .map_or(Ok(()), |buffer| buffer.flush_impl(&handle, address, size))
        })
    }

    /// Expands the request to whole pages and flushes completed modifications,
    /// waiting on the CPU-access thread for syncs older than the current one.
    fn external_flush(&self, address: u64, size: u64) -> Result<(), BufferCacheError> {
        let Some(ranges) = self.modified_ranges.get() else {
            return Ok(());
        };
        let (start, size) = flush_pages(address, size);
        ranges.wait_for_and_flush_ranges(start, size)
    }

    /// Clears modifications and invalidates cached lookups on the unmapping
    /// thread.
    pub(crate) fn unmapped(&self, address: u64, size: u64) {
        if let Some(ranges) = self.modified_ranges.get() {
            ranges.clear(address, size);
        }
        self.unmapped_sequence.fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn add_virtual_dependency(&self, buffer: &Arc<MultiRangeBuffer>) {
        self.virtual_dependencies.change(|dependencies| {
            if !dependencies
                .iter()
                .any(|dependency| std::ptr::eq(dependency.as_ptr(), Arc::as_ptr(buffer)))
            {
                dependencies.push(Arc::downgrade(buffer));
            }
        });
    }

    pub(crate) fn remove_virtual_dependency(&self, buffer: &Arc<MultiRangeBuffer>) {
        self.virtual_dependencies.change(|dependencies| {
            dependencies
                .retain(|dependency| !std::ptr::eq(dependency.as_ptr(), Arc::as_ptr(buffer)));
        });
    }

    /// Copies GPU writes through multi-range buffers back here, oldest first.
    #[cold]
    #[inline(never)]
    fn copy_from_dependant_virtual_buffers_with_handle(
        &self,
        handle: BufferHandle,
    ) -> Result<(), BufferCacheError> {
        let mut buffers = self.virtual_dependencies.get();
        buffers.sort_by_key(|buffer| buffer.modification_sequence_number());
        for buffer in buffers {
            buffer.consume_modified_region(self.address, self.size, |address, size| {
                let end = (address + size).min(self.end_address());
                let address = address.max(self.address);
                self.copy_from_virtual(handle, &buffer, address, end - address)?;
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Copies `address..address + size` back from `buffer`, at the first
    /// place the multi-range buffer maps it.
    fn copy_from_virtual(
        &self,
        handle: BufferHandle,
        buffer: &MultiRangeBuffer,
        address: u64,
        size: u64,
    ) -> Result<u64, BufferCacheError> {
        let virtual_offset = buffer
            .get_range(&jinnxd_memory::MultiRange::new(address, size))?
            .offset;
        self.context.renderer.pipeline().copy_buffer(
            BufferRange::new(buffer.handle(), virtual_offset, size as i32),
            BufferRange::new(handle, (address - self.address) as i32, size as i32),
        )?;
        Ok(virtual_offset as u64)
    }

    /// Overlays `data`, starting at guest `address`, with GPU writes through
    /// multi-range buffers, oldest first.
    fn copy_from_dependant_virtual_buffers_into(
        &self,
        data: &mut [u8],
        address: u64,
    ) -> Result<(), BufferCacheError> {
        let size = data.len() as u64;
        let mut buffers = self.virtual_dependencies.get();
        buffers.sort_by_key(|buffer| buffer.modification_sequence_number());
        for buffer in buffers {
            buffer.consume_modified_region(address, size, |modified, modified_size| {
                let end = (modified + modified_size).min(address + size);
                let modified = modified.max(address);
                let offset = (modified - address) as usize;
                let length = (end - modified) as usize;
                let virtual_offset =
                    self.copy_from_virtual(self.handle(), &buffer, modified, end - modified)?;
                buffer.get_data(&mut data[offset..offset + length], virtual_offset)
            })?;
        }
        Ok(())
    }

    /// Copies the range to every place the multi-range buffer maps it.
    fn copy_to_dependant_virtual_buffer(
        &self,
        handle: BufferHandle,
        buffer: &MultiRangeBuffer,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        let inner = address - self.address;
        let inner_end = address + size - self.address;
        let mut last_offset = 0;
        while let Some((source_offset, destination_offset, copy_size)) =
            buffer.physical_offset(self, last_offset)
        {
            last_offset = destination_offset + copy_size;
            let copy_start = source_offset.max(inner);
            let copy_end = inner_end.min(source_offset + copy_size);
            if copy_end > copy_start {
                self.context.renderer.pipeline().copy_buffer(
                    BufferRange::new(handle, copy_start as i32, (copy_end - copy_start) as i32),
                    BufferRange::new(
                        buffer.handle(),
                        (destination_offset + copy_start - source_offset) as i32,
                        (copy_end - copy_start) as i32,
                    ),
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn increment_reference_count(&self) {
        self.reference_count.fetch_add(1, Ordering::AcqRel);
    }

    /// Releases the host data when the cache and migrations release their
    /// last reference.
    pub(crate) fn decrement_reference_count(&self) {
        if self.reference_count.fetch_sub(1, Ordering::AcqRel) == 1
            && let Err(error) = self.dispose_data()
        {
            log::error!(target: "Gpu", "Buffer disposal failed: {error}");
        }
    }

    /// Deletes the backing and pre-flush copy without ending memory tracking.
    fn dispose_data(&self) -> Result<(), BufferCacheError> {
        if let Some(ranges) = self.modified_ranges.get() {
            ranges.clear_all();
        }
        let (handle, pre_flush) = {
            let mut backing = self.backing.write().unwrap();
            (backing.handle, backing.pre_flush.take())
        };
        self.context.renderer.delete_buffer(handle)?;
        self.unmapped_sequence.fetch_add(1, Ordering::AcqRel);
        if let Some(pre_flush) = pre_flush {
            pre_flush.dispose()?;
        }
        Ok(())
    }

    /// Ends tracking and releases the cache's reference.
    pub(crate) fn dispose(&self) -> Result<(), BufferCacheError> {
        let mut error = None;
        match &self.tracking {
            Tracking::Granular(handles) => {
                for handle in handles.handles() {
                    if let Err(failure) = handle.dispose() {
                        error.get_or_insert(failure);
                    }
                }
            }
            Tracking::Single(handle) => {
                error = handle.dispose().err();
            }
        }
        self.decrement_reference_count();
        error.map_or(Ok(()), |error| Err(error.into()))
    }
}

/// The whole pages of a range, which the flush action writes back.
fn flush_pages(address: u64, size: u64) -> (u64, u64) {
    let start = address & !(PAGE_SIZE - 1);
    let end = (address + size + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    (start, end - start)
}
