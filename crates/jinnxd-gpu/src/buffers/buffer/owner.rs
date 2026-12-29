//! GPU-only query and sync views, and their transferable signal/flush projections.
use super::*;
use crate::host_sync::{SyncActionError, SyncActionHandler, SyncContext};
pub(super) use jinnxd_memory::PreciseQuery as TrackingQuery;
use std::cell::OnceCell;

// SAFETY: query-capable aliases stay in the private executor graph; shared
// projections cannot invoke owner operations. Transferring that graph permits
// subsequent calls on its destination thread. Query/shared fields and all
// registry handlers support thread-independent destruction under this same
// trait contract; the ownership marker performs no Rc operation.
unsafe impl SyncActionHandler for BufferOwner {
    /// Applies queued backing changes, notifies the owning cache and copies
    /// modified ranges selected for pre-flushing at this sync.
    fn sync_pre_action(
        &self,
        _syncpoint: bool,
        context: &mut dyn SyncContext,
    ) -> Result<bool, SyncActionError> {
        if self.buffer_inherited.load(Ordering::Acquire) {
            return Ok(true);
        }
        // A disposed buffer keeps its handler until its `sync_action`.
        if self.reference_count.load(Ordering::Acquire) == 0 {
            return Ok(false);
        }
        if self.backing_state.should_change_backing() {
            self.change_backing()?;
            context.buffer_backing_changed(self)?;
        }
        if self.backing_state.is_device_local() {
            // SAFETY: this owner operation excludes other owner access. End
            // the cell borrow before callbacks or modified-range operations.
            let pre_flush = unsafe {
                let backing = &mut *self.owner_backing.get();
                if backing.pre_flush.is_none() {
                    let weak = self.this.clone();
                    let pre_flush = Arc::new(BufferPreFlush::new(
                        self.context.clone(),
                        &self
                            .this
                            .upgrade()
                            .expect("a buffer in use has a strong owner"),
                        Arc::new(move |handle, address, size| {
                            weak.upgrade()
                                .map_or(Ok(()), |buffer| buffer.flush_impl(handle, address, size))
                        }),
                    ));
                    self.shared.backing.write().unwrap().pre_flush = Some(pre_flush.clone());
                    backing.pre_flush = Some(pre_flush);
                }
                backing.pre_flush.as_ref().unwrap().clone()
            };
            if pre_flush.should_copy()
                && let Some(registration) = self.registration.get()
            {
                let mut runs = self.pre_flush_runs.borrow_mut();
                registration.visit_modified(|address, size| {
                    pre_flush.copy_modified(self.handle(), address, size, &mut runs)
                })?;
            }
        }
        Ok(false)
    }

    /// Arms CPU-access flushes for published GPU writes.
    fn sync_action(
        self: Arc<Self>,
        _syncpoint: bool,
        _context: &mut dyn SyncContext,
    ) -> Result<bool, SyncActionError> {
        self.sync_action_registered.store(false, Ordering::Release);
        // A disposed buffer's handler stays registered until this action.
        // Skip registration because its renderer handle is deleted.
        if self.buffer_inherited.load(Ordering::Acquire)
            || self.reference_count.load(Ordering::Acquire) == 0
        {
            return Ok(true);
        }
        if let Some(registration) = self.registration.get() {
            registration.publish().map_err(BufferCacheError::from)?;
        }
        Ok(true)
    }
}

/// The GPU owner's view of a buffer. Shared callbacks receive its signal/flush projection.
///
/// The view is neither Send nor Sync. Its query state is reached by the executor's
/// exclusive operations and its owner-only sync list. Neither exposes this
/// view, a query reference, or an executor borrow to ordinary memory callbacks.
/// The private precise callback accesses only the interval through the process
/// writer's unique capability. It is unregistered before that capability retires.
/// Cell operations retain no borrow across callbacks; shared public projections
/// cannot extract the writer, precise callback, interval or query state.
pub(in crate::buffers) struct BufferOwner {
    pub(super) shared: Buffer,
    pub(super) query: std::cell::UnsafeCell<TrackingQuery>,
    pub(super) registration: OnceCell<jinnxd_memory::ResourceRegistration>,
    pub(super) dirty: DirtyRange,
    pub(super) owner_backing: std::cell::UnsafeCell<Backing>,
    /// The page runs of the pre-flush copy a sync pre-action is making;
    /// between pre-actions only its allocation matters.
    pub(super) pre_flush_runs: std::cell::RefCell<Vec<(usize, usize)>>,
    /// The device address of the backing handle it was asked for, so the
    /// device tables ask the renderer once per backing.
    pub(super) device_address: std::cell::Cell<Option<(BufferHandle, u64)>>,
    /// The device table updates when the buffer took its current storage,
    /// which tells its uploads whether pending stores through device
    /// addresses may have gone to guest DRAM in its place.
    pub(super) placed: std::cell::Cell<u64>,
    pub(super) sync: std::rc::Rc<crate::host_sync::SyncRegistry>,
    pub(super) _owner: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl std::ops::Deref for BufferOwner {
    type Target = Buffer;
    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}
impl NonOverlappingRange for BufferOwner {
    fn address(&self) -> u64 {
        self.shared.address()
    }
    fn end_address(&self) -> u64 {
        self.shared.end_address()
    }
}
impl BufferOwner {
    fn resource_registration(
        &self,
    ) -> Result<&jinnxd_memory::ResourceRegistration, BufferCacheError> {
        if let Some(registration) = self.registration.get() {
            return Ok(registration);
        }
        let weak = self.this.clone();
        let flush: FallibleRegionSignal = Arc::new(move |address, size| {
            let Some(buffer) = weak.upgrade() else {
                return Ok(());
            };
            Ok(buffer.external_flush(address, size)?)
        });
        let weak = self.this.clone();
        let unflushed: UnflushedQuery = Arc::new(move |address, size| {
            weak.upgrade().is_some_and(|buffer| {
                buffer.modified_ranges.get().is_some_and(|ranges| {
                    let (start, size) = flush_pages(address, size);
                    ranges.has_unflushed_range(start, size)
                })
            })
        });
        let registration = match &self.tracking {
            Tracking::Granular(handles) => handles.resource_registration(flush, unflushed, None)?,
            Tracking::Single(handle) => handle.resource_registration(flush, unflushed),
        };
        Ok(self.registration.get_or_init(|| registration))
    }

    fn force_tracking_dirty(&self, address: u64, size: u64) -> Result<(), BufferCacheError> {
        match &self.tracking {
            Tracking::Granular(handles) => handles.force_dirty(address, size)?,
            Tracking::Single(handle) => {
                handle.force_dirty();
                self.sequence_number.fetch_sub(1, Ordering::AcqRel);
            }
        }
        Ok(())
    }

    /// The dirty interval loads without querying its tracking regions, so
    /// this owner's copies of volatile regions would not hold the loaded bytes.
    fn invalidate_tracking_copies(&self, address: u64, size: u64) -> Result<(), BufferCacheError> {
        match &self.tracking {
            Tracking::Granular(handles) => handles.invalidate_copies(address, size)?,
            Tracking::Single(handle) => handle.invalidate_copy(),
        }
        Ok(())
    }

    /// Loads the range at the next synchronization,
    /// without reprotection or a sequence check.
    pub(crate) fn force_dirty(&self, address: u64, size: u64) -> Result<(), BufferCacheError> {
        // Only the device table updates read the count, from the first on.
        if self.context.address_stores.updates() != 0 {
            self.context.forced_loads.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(ranges) = self.modified_ranges.get() {
            ranges.clear(address, size);
        }
        let end = address + size;
        match self.dirty.get() {
            Some((start, dirty_end))
                if address.wrapping_sub(dirty_end) as i64 >= PAGE_SIZE as i64
                    || start.wrapping_sub(end) as i64 >= PAGE_SIZE as i64 =>
            {
                return self.force_tracking_dirty(address, size);
            }
            None => self.dirty.set(address, end),
            Some((start, dirty_end)) => self.dirty.set(start.min(address), dirty_end.max(end)),
        }
        self.invalidate_tracking_copies(address, size)
    }

    /// A resource write punches a hole into modified
    /// ranges instead of flushing them first.
    fn precise_action(&self, address: u64, size: u64, write: bool) -> bool {
        if !write {
            return false;
        }
        let start = address.max(self.address);
        let end = (address + size).min(self.end_address());
        if start >= end {
            return false;
        }
        if let Err(error) = self.force_dirty(start, end - start) {
            panic!("buffer write tracking failed: {error}");
        }
        true
    }

    pub(super) fn commit_precise(
        self: &Arc<Self>,
        registration: jinnxd_memory::PreciseRegistration<'_>,
    ) {
        let weak = SharedBufferWeak::from_owner(Arc::downgrade(self));
        let action = Arc::new(move |address, size, write| {
            // SAFETY: the opaque registration owns this writer's exact-tracker
            // handles. Its unique capability invokes and retires this private
            // callback with the complete executor graph exclusively accessible.
            unsafe { weak.owner_precise_action(address, size, write) }
        });
        registration.commit(action);
    }

    /// Copies GPU writes back from dependent multi-range buffers, if any.
    #[inline]
    pub(in crate::buffers) fn copy_from_dependant_virtual_buffers(
        &self,
    ) -> Result<(), BufferCacheError> {
        if !self.virtual_dependencies.any() {
            return Ok(());
        }
        self.copy_from_dependant_virtual_buffers_with_handle(self.handle())
    }

    /// The device address of the current backing.
    pub(in crate::buffers) fn device_address(
        &self,
        gal: &GalProducer,
    ) -> Result<u64, BufferCacheError> {
        let handle = self.handle();
        match self.device_address.get() {
            Some((known, address)) if known == handle => Ok(address),
            _ => {
                let address = gal.buffer_device_address(&handle)?;
                self.device_address.set(Some((handle, address)));
                Ok(address)
            }
        }
    }

    pub(in crate::buffers) fn handle(&self) -> BufferHandle {
        // SAFETY: shared projections cannot reach the owner-only backing.
        unsafe { (*self.owner_backing.get()).handle }
    }
    /// Copies data to a backing of the desired type. Modified-range flushes
    /// retain the old backing until the copy completes; the caller notifies
    /// the cache so channels rebind and multi-range buffers are recreated.
    fn change_backing(&self) -> Result<(), BufferCacheError> {
        let access = self.backing_state.switch_access(self.sparse_compatible);
        let new_handle = self
            .context
            .renderer
            .create_buffer(self.size as i32, access)?;
        self.context.renderer.pipeline().copy_buffer(
            BufferRange::new(self.handle(), 0, self.size as i32),
            BufferRange::new(new_handle, 0, self.size as i32),
        )?;
        if let Some(ranges) = self.modified_ranges.get() {
            ranges.self_migration();
        }
        // Pre-flush copies of device memory are not needed for host memory.
        // The migration disposes of the old one.
        let backing = Backing {
            handle: new_handle,
            pre_flush: None,
        };
        *self.shared.backing.write().unwrap() = backing.clone();
        // SAFETY: only the exclusive owner protocol changes this backing.
        unsafe {
            *self.owner_backing.get() = backing;
        }
        self.placed.set(self.context.address_stores.updates());
        Ok(())
    }

    /// From `address` to the next page boundary at or after
    /// `size` bytes.
    pub(crate) fn get_range_aligned(&self, address: u64, size: u64, write: bool) -> BufferRange {
        let end = (address.wrapping_add(size).wrapping_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1))
            .wrapping_sub(self.address);
        let offset = address.wrapping_sub(self.address);
        BufferRange {
            write,
            ..BufferRange::new(
                self.handle(),
                offset as i32,
                end.wrapping_sub(offset) as i32,
            )
        }
    }

    pub(crate) fn get_range(&self, address: u64, size: u64, write: bool) -> BufferRange {
        BufferRange {
            write,
            ..BufferRange::new(
                self.handle(),
                address.wrapping_sub(self.address) as i32,
                size as i32,
            )
        }
    }

    /// Loads the range except where the GPU modified it.
    fn load_excluding_modified(
        &self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        match self.modified_ranges.get() {
            Some(ranges) => {
                let mut loaded = Ok(());
                ranges.exclude_modified_regions(address, size, |address, size| {
                    if loaded.is_ok() {
                        loaded = self.load_region(gal, address, size);
                    }
                });
                loaded
            }
            None => self.load_region(gal, address, size),
        }
    }

    fn clear_dirty(&self, address: u64, size: u64) {
        self.dirty.clear_overlapping(address, size);
    }

    /// Uploads a CPU-written range, preserving portions modified by the GPU.
    fn region_modified(
        &self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        let address = address.max(self.address);
        let size = size.min(self.end_address() - address);
        self.clear_dirty(address, size);
        self.load_excluding_modified(gal, address, size)
    }

    fn load_region(
        &self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        self.context.address_stores.wait_for_buffer(
            &self.context.renderer,
            &self.context.memory,
            self.placed.get(),
        )?;
        self.backing_state.record_set();
        let source = self
            .context
            .memory
            .device_view()
            .prepare_read(address, size as usize)?;
        gal.set_buffer_data_from::<BufferCacheError>(
            self.handle(),
            address - self.address,
            source,
        )?;
        self.copy_to_dependant_virtual_buffers(address, size)
    }

    /// Copies all data to `destination` at `offset`, including dependent
    /// GPU writes.
    pub(crate) fn copy_to(
        &self,
        destination: &BufferOwner,
        offset: u64,
    ) -> Result<(), BufferCacheError> {
        self.copy_from_dependant_virtual_buffers()?;
        self.context.renderer.pipeline().copy_buffer(
            BufferRange::new(self.handle(), 0, self.size as i32),
            BufferRange::new(destination.handle(), offset as i32, self.size as i32),
        )?;
        Ok(())
    }

    pub(crate) fn copy_to_dependant_virtual_buffers(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        for buffer in self.virtual_dependencies.get() {
            self.copy_to_dependant_virtual_buffer(self.handle(), &buffer, address, size)?;
        }
        Ok(())
    }

    pub(crate) fn copy_to_whole_dependant_virtual_buffer(
        &self,
        buffer: &MultiRangeBuffer,
    ) -> Result<(), BufferCacheError> {
        self.copy_to_dependant_virtual_buffer(self.handle(), buffer, self.address, self.size)
    }

    pub(in crate::buffers) fn shared(this: &Arc<Self>) -> SharedBuffer {
        SharedBuffer(this.clone())
    }
    /// Loads the parts of the range the CPU wrote
    /// since the last synchronization, except those the GPU modified, through
    /// `gal`. The comparison state belongs to this owner view.
    pub(in crate::buffers) fn synchronize_memory(
        &self,
        gal: &mut GalProducer,
        address: u64,
        size: u64,
    ) -> Result<(), BufferCacheError> {
        let sequence = self.context.sequence_number();
        // SAFETY: the private owner protocol is documented on `BufferOwner`.
        let query = unsafe { &mut *self.query.get() };
        match query {
            TrackingQuery::Granular(handles) => {
                let mut loaded = Ok(());
                handles.query_modified_sequence(address, size, sequence, |address, size| {
                    if loaded.is_ok() {
                        loaded = self.region_modified(gal, address, size);
                    }
                })?;
                loaded?;
            }
            TrackingQuery::Single(query) => {
                if sequence != self.sequence_number.load(Ordering::Acquire)
                    && query.handle().dirty_or_volatile()
                {
                    if query.try_skip_unchanged()? {
                        // Kept writable and unchanged since its last upload.
                        self.sequence_number.store(sequence, Ordering::Release);
                    } else {
                        query.handle().reprotect(false)?;
                        self.load_excluding_modified(gal, self.address, self.size)?;
                        self.sequence_number.store(sequence, Ordering::Release);
                        self.dirty.clear();
                    }
                }
            }
        }
        if let Some((start, end)) = self.dirty.overlapping(address, size) {
            self.load_excluding_modified(gal, start, end - start)?;
            self.dirty.clear();
        }
        Ok(())
    }

    fn register_sync_action(self: &Arc<Self>) {
        if !self.sync_action_registered.swap(true, Ordering::AcqRel) {
            self.sync.register_sync_action(self.clone(), false);
        }
    }

    /// Queues a sync handler when this use requires a backing change.
    fn try_queue_backing_change(self: &Arc<Self>, stage: BufferStage) {
        if self.backing_state.should_change_backing_for(stage) {
            self.register_sync_action();
        }
    }

    /// Records the GPU write and queues its sync handler.
    pub(in crate::buffers) fn signal_modified(
        self: &Arc<Self>,
        address: u64,
        size: u64,
        stage: BufferStage,
    ) -> Result<(), BufferCacheError> {
        let ranges = self.ensure_range_list().clone();
        self.try_queue_backing_change(stage);
        ranges.signal_modified(address, size);
        self.resource_registration()?.mark_modified(address, size)?;
        self.register_sync_action();
        Ok(())
    }

    /// Takes over the modified and dirty
    /// ranges of a buffer this one replaces.
    pub(in crate::buffers) fn inherit_modified_ranges(
        self: &Arc<Self>,
        from: &Arc<BufferOwner>,
    ) -> Result<(), BufferCacheError> {
        from.buffer_inherited.store(true, Ordering::Release);
        if let Some(from_ranges) = from.modified_ranges.get()
            && from_ranges.has_ranges()
        {
            if from.sync_action_registered.load(Ordering::Acquire) {
                self.register_sync_action();
            }
            let inherited = self.ensure_range_list().inherit_ranges(from_ranges);
            let registration = self.resource_registration()?;
            let current = self.context.sync.sync_number();
            for range in inherited {
                if range.sync_number == current {
                    registration.mark_modified(range.address, range.size)?;
                } else {
                    registration.arm(range.address, range.size)?;
                }
            }
        }
        if let Some((start, end)) = from.dirty.get() {
            self.force_dirty(start, end - start)?;
        }
        Ok(())
    }
}

/// The transferable signal/flush projection of a buffer allocation. The Arc
/// always retains BufferOwner; this wrapper never exposes that owner view.
#[derive(Clone)]
pub(in crate::buffers) struct SharedBuffer(Arc<BufferOwner>);
#[derive(Clone)]
pub(in crate::buffers) struct SharedBufferWeak(Weak<BufferOwner>);

// SAFETY: shared views expose only &Buffer, whose fields are thread-safe.
// They cannot obtain the owner Arc or its query and sync fields. Dropping a
// view only decrements Arc's count; a final drop destroys the same allocation
// type. Every payload's destructor is thread-independent: tracking queries
// own bytes and shared signals, sync actions own buffers/textures, and their
// destruction releases resources without running owner operations. The precise
// callback's private projection is invoked only by the unique ResourceWriter,
// and registration retirement prevents invocation by a replacement owner.
// The Rc ownership marker is zero-sized and owns no Rc allocation.
unsafe impl Send for SharedBuffer {}
// SAFETY: only immutable, thread-safe Buffer fields are projected (see Send).
unsafe impl Sync for SharedBuffer {}
// SAFETY: weak views have the same restricted projection and destruction
// rules as SharedBuffer, and upgrading never exposes the owner.
unsafe impl Send for SharedBufferWeak {}
// SAFETY: normal upgrade yields SharedBuffer; the private owner projection
// requires the unique resource writer and exclusive executor graph.
unsafe impl Sync for SharedBufferWeak {}

impl std::ops::Deref for SharedBuffer {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        &self.0.shared
    }
}
impl SharedBuffer {
    pub(in crate::buffers) fn downgrade(this: &Self) -> SharedBufferWeak {
        SharedBufferWeak(Arc::downgrade(&this.0))
    }
}
impl SharedBufferWeak {
    pub(super) fn from_owner(owner: Weak<BufferOwner>) -> Self {
        Self(owner)
    }
    /// The private precise writer owns the entire buffer/query graph.
    unsafe fn owner_precise_action(&self, address: u64, size: u64, write: bool) -> bool {
        self.0
            .upgrade()
            .is_some_and(|owner| owner.precise_action(address, size, write))
    }
    pub(in crate::buffers) fn upgrade(&self) -> Option<SharedBuffer> {
        self.0.upgrade().map(SharedBuffer)
    }
}
