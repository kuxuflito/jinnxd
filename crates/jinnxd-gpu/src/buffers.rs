//! Guest-memory buffers, GPU-modified ranges, pre-flush copies and migrations,
//! with multi-range bindings and a buffer cache for each process.
mod backing_state;
mod buffer;
mod buffer_cache;
mod device_tables;
mod migration;
mod modified_range_list;
mod multi_range_buffer;
mod pre_flush;
#[expect(
    unsafe_code,
    reason = "one list shared by its GPU-thread owner and other threads' locked reads"
)]
mod shared_list;
mod updater;

pub(crate) use backing_state::BufferStage;
pub(crate) use buffer::Buffer;
use buffer::{BufferOwner, SharedBuffer, SharedBufferWeak};
pub use buffer_cache::BufferCacheError;
pub(crate) use buffer_cache::BufferCacheErrorKind;
pub(crate) use buffer_cache::SPARSE_BUFFER_ALIGNMENT_SIZE;
pub(crate) use buffer_cache::{BufferCache, BufferCacheShared};
pub(crate) use device_tables::AddressStores;
pub(crate) use migration::BufferMigration;
pub(crate) use shared_list::BufferSelection;
pub(crate) use updater::BufferUpdater;

use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::MultiRange;
use jinnxd_vulkan::gal::{BufferRange, GalProducer, ThreadedRenderer};
use std::sync::{
    Arc,
    atomic::{AtomicI32, Ordering},
};

use crate::tracking_ids::BUFFER_RESOURCE;

/// Writes `size` bytes at `address` back to guest memory, from data complete
/// at sync number `sync`.
pub(crate) type BufferFlushAction =
    Arc<dyn Fn(u64, u64, u64) -> Result<(), BufferCacheError> + Send + Sync>;

/// Renderer, guest memory and synchronization shared by one process's buffers.
pub(crate) struct BufferContext {
    pub(crate) renderer: ThreadedRenderer,
    pub(crate) memory: RetainedProcessMemory,
    pub(crate) sync: Arc<crate::host_sync::SyncState>,
    /// Upload sequence shared by the process's buffers.
    sequence: Arc<AtomicI32>,
    /// The ranges of the process's buffers marked for loading at their next
    /// synchronization since its first device table update, which loads
    /// within one upload sequence.
    forced_loads: std::sync::atomic::AtomicU64,
    /// The process's stores through device addresses not applied yet.
    address_stores: Arc<AddressStores>,
    /// Separate host and device memory permit backing changes.
    can_swap: bool,
    /// The renderer supports sparse buffer bindings.
    sparse: bool,
}

/// Routes a backing change from a buffer's sync pre-action to its process cache.
pub(crate) trait BufferCaches {
    fn buffer_backing_changed(
        &mut self,
        gal: &mut GalProducer,
        buffer: &Buffer,
    ) -> Result<(), BufferCacheError>;
}

impl BufferContext {
    fn sequence_number(&self) -> i32 {
        self.sequence.load(Ordering::Acquire)
    }
    fn forced_loads(&self) -> u64 {
        self.forced_loads.load(Ordering::Relaxed)
    }
}

/// The CPU ranges of a buffer binding, translated when the guest sets it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BufferBounds {
    pub range: MultiRange,
}
impl BufferBounds {
    pub(crate) fn new(range: MultiRange) -> Self {
        Self { range }
    }

    pub(crate) fn is_unmapped(&self) -> bool {
        self.range.is_unmapped()
    }

    /// The CPU address of the first part, if it is mapped.
    pub(crate) fn first_cpu_address(&self) -> Option<u64> {
        let first = self.range.sub_range(0);
        (!first.is_unmapped()).then_some(first.address)
    }

    /// Resolves mapped bounds to a buffer range at binding commit, using buffers
    /// created when the binding was set.
    pub(crate) fn buffer_range(
        &self,
        cache: &BufferCache,
        gal: &mut GalProducer,
        stage: BufferStage,
        write: bool,
    ) -> Result<Option<BufferRange>, BufferCacheError> {
        if self.is_unmapped() {
            return Ok(None);
        }
        cache
            .get_buffer_range(gal, &self.range, stage, write)
            .map(Some)
    }
}
