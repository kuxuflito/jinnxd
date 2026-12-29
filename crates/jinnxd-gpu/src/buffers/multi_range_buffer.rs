//! One host buffer for a GPU range that maps to
//! several physical ranges. With sparse buffers it aliases the physical
//! buffers; otherwise it holds a copy kept in sync with them.
use super::SharedBuffer;
use super::{
    Buffer, BufferCacheError, BufferCacheErrorKind, BufferContext,
    modified_range_list::BufferModifiedRangeList,
};
use jinnxd_memory::{MultiRange, MultiRangeItem};
use jinnxd_vulkan::gal::{BufferAccess, BufferHandle, BufferRange, SparseBinding};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicI32, Ordering},
};

/// Maps part of a physical buffer to an offset in a copied multi-range buffer.
struct PhysicalDependency {
    buffer: SharedBuffer,
    physical_offset: u64,
    virtual_offset: u64,
    size: u64,
}

pub(crate) struct MultiRangeBuffer {
    context: Arc<BufferContext>,
    handle: BufferHandle,
    range: MultiRange,
    /// Aliases the physical buffers instead of holding a copy.
    sparse: bool,
    modification_sequence_number: AtomicI32,
    dependencies: Mutex<Vec<PhysicalDependency>>,
    modified_ranges: OnceLock<BufferModifiedRangeList>,
}

impl MultiRangeItem for MultiRangeBuffer {
    fn range(&self) -> MultiRange {
        self.range.clone()
    }
}

impl MultiRangeBuffer {
    /// A buffer holding a copy of the physical buffers.
    pub(crate) fn new(
        context: Arc<BufferContext>,
        range: MultiRange,
    ) -> Result<Self, BufferCacheError> {
        let handle = context
            .renderer
            .create_buffer(range.size() as i32, BufferAccess::DEFAULT)?;
        Ok(Self::with_handle(context, range, handle, false))
    }

    /// A sparse buffer over the `storages` of the physical buffers.
    pub(crate) fn new_sparse(
        context: Arc<BufferContext>,
        range: MultiRange,
        storages: Vec<SparseBinding>,
    ) -> Result<Self, BufferCacheError> {
        let handle = context.renderer.create_sparse_buffer(storages)?;
        Ok(Self::with_handle(context, range, handle, true))
    }

    fn with_handle(
        context: Arc<BufferContext>,
        range: MultiRange,
        handle: BufferHandle,
        sparse: bool,
    ) -> Self {
        Self {
            context,
            handle,
            range,
            sparse,
            modification_sequence_number: AtomicI32::new(0),
            dependencies: Mutex::new(Vec::new()),
            modified_ranges: OnceLock::new(),
        }
    }

    pub(crate) fn handle(&self) -> BufferHandle {
        self.handle
    }

    pub(crate) fn is_sparse(&self) -> bool {
        self.sparse
    }

    pub(crate) fn modification_sequence_number(&self) -> i32 {
        self.modification_sequence_number.load(Ordering::Acquire)
    }

    /// The part of this buffer holding `range`.
    pub(crate) fn get_range(&self, range: &MultiRange) -> Result<BufferRange, BufferCacheError> {
        let offset = self
            .range
            .find_offset(range)
            .ok_or(BufferCacheErrorKind::InvalidRange)?;
        Ok(BufferRange::new(
            self.handle,
            offset as i32,
            range.size() as i32,
        ))
    }

    pub(crate) fn clear_physical_dependencies(&self) {
        self.dependencies.lock().unwrap().clear();
    }

    /// Retains the physical buffer and registers this buffer as its dependent.
    pub(super) fn add_physical_dependency(
        self: &Arc<Self>,
        buffer: &SharedBuffer,
        range_address: u64,
        virtual_offset: u64,
        size: u64,
    ) {
        self.dependencies.lock().unwrap().push(PhysicalDependency {
            buffer: buffer.clone(),
            physical_offset: range_address - buffer.address(),
            virtual_offset,
            size,
        });
        buffer.add_virtual_dependency(self);
    }

    /// The first dependency on `buffer` at or after `minimum_virtual_offset`,
    /// as (physical offset, virtual offset, size).
    pub(crate) fn physical_offset(
        &self,
        buffer: &Buffer,
        minimum_virtual_offset: u64,
    ) -> Option<(u64, u64, u64)> {
        self.dependencies
            .lock()
            .unwrap()
            .iter()
            .find(|dependency| {
                std::ptr::eq(&*dependency.buffer, buffer)
                    && dependency.virtual_offset >= minimum_virtual_offset
            })
            .map(|dependency| {
                (
                    dependency.physical_offset,
                    dependency.virtual_offset,
                    dependency.size,
                )
            })
    }

    /// Records a GPU write through this buffer at `sequence_number`.
    pub(crate) fn add_modified_region(&self, range: &MultiRange, sequence_number: i32) {
        let modified = self
            .modified_ranges
            .get_or_init(|| BufferModifiedRangeList::new(self.context.clone(), None));
        for sub_range in range.sub_ranges() {
            modified.signal_modified(sub_range.address, sub_range.size);
        }
        self.modification_sequence_number
            .store(sequence_number, Ordering::Release);
    }

    /// Calls `action` for modified regions overlapping the range, then
    /// forgets modifications within the range.
    pub(crate) fn consume_modified_region(
        &self,
        address: u64,
        size: u64,
        action: impl FnMut(u64, u64) -> Result<(), BufferCacheError>,
    ) -> Result<(), BufferCacheError> {
        if let Some(modified) = self.modified_ranges.get() {
            modified.get_ranges(address, size, action)?;
            modified.clear(address, size);
        }
        Ok(())
    }

    pub(crate) fn get_data(&self, output: &mut [u8], offset: u64) -> Result<(), BufferCacheError> {
        self.context
            .renderer
            .get_buffer_data(&self.handle, offset, output)?;
        Ok(())
    }

    /// Removes physical dependencies and deletes the host buffer.
    pub(crate) fn dispose(self: &Arc<Self>) -> Result<(), BufferCacheError> {
        let dependencies = std::mem::take(&mut *self.dependencies.lock().unwrap());
        for dependency in dependencies {
            dependency.buffer.remove_virtual_dependency(self);
        }
        self.context.renderer.delete_buffer(self.handle)?;
        Ok(())
    }
}
