use super::NativeBuffer;
use crate::{
    Error, Queue, Result,
    resources::{Buffer, Fence, FencePurpose, complete_before_drop},
};
use ash::vk;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU8, Ordering},
};

const UNBOUND: u8 = 0;
const ADMITTED: u8 = 1;
const READY: u8 = 2;

/// A physical allocation extent, which may include admitted padding beyond the
/// backing buffer's logical range. It cannot be used as a command BufferRange.
#[derive(Clone)]
pub(crate) struct SparseBinding {
    pub(crate) buffer: Arc<NativeBuffer>,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}
impl SparseBinding {
    fn native_bind(
        &self,
        offset: u64,
        requirements: vk::MemoryRequirements,
    ) -> Option<vk::SparseMemoryBind> {
        BindMemory::of(&self.buffer)?.bind(self.offset, self.size, offset, requirements)
    }
}

/// The memory of a buffer that can back ranges of a sparse buffer: its own allocation, not
/// dedicated to it. Plain data, fixed for the buffer's life.
#[derive(Clone, Copy)]
pub(crate) struct BindMemory {
    memory: vk::DeviceMemory,
    memory_type: u32,
    memory_offset: u64,
    allocation_size: u64,
    imported: bool,
}
impl BindMemory {
    /// The memory of `buffer`, or `None` when it cannot back a sparse range: a sparse buffer, a
    /// buffer without memory, or one with a dedicated allocation.
    pub(crate) fn of(buffer: &NativeBuffer) -> Option<Self> {
        let backing = &buffer.inner;
        (buffer.sparse.is_none()
            && backing.memory != vk::DeviceMemory::null()
            && !backing.is_dedicated())
        .then_some(Self {
            memory: backing.memory,
            memory_type: backing.memory_type,
            memory_offset: backing.memory_offset,
            allocation_size: backing.allocation_size,
            imported: backing.is_imported(),
        })
    }
    pub(crate) fn is_imported(&self) -> bool {
        self.imported
    }
    /// The bind of bytes `offset..offset + size` of the buffer at `resource_offset` of a
    /// sparse buffer with `requirements`, or `None` when the device's requirements refuse it.
    pub(crate) fn bind(
        &self,
        offset: u64,
        size: u64,
        resource_offset: u64,
        requirements: vk::MemoryRequirements,
    ) -> Option<vk::SparseMemoryBind> {
        let memory_offset = self.memory_offset.checked_add(offset)?;
        if !resource_offset.is_multiple_of(requirements.alignment)
            || !memory_offset.is_multiple_of(requirements.alignment)
            || !size.is_multiple_of(requirements.alignment)
            || requirements.memory_type_bits & (1 << self.memory_type) == 0
            || offset.checked_add(size)? > self.allocation_size
        {
            return None;
        }
        Some(
            vk::SparseMemoryBind::default()
                .resource_offset(resource_offset)
                .size(size)
                .memory(self.memory)
                .memory_offset(memory_offset),
        )
    }
}

/// Immutable aliases into actual allocation owners. Initial binding is the only
/// native mutation; no guest mapping or callback is retained here.
pub(crate) struct SparseBacking {
    pub ranges: Vec<SparseBinding>,
    pub binds: Vec<vk::SparseMemoryBind>,
    state: AtomicU8,
    bind_fence: OnceLock<Arc<Fence>>,
}
impl SparseBacking {
    pub(crate) fn new(ranges: Vec<SparseBinding>, binds: Vec<vk::SparseMemoryBind>) -> Self {
        Self {
            ranges,
            binds,
            state: AtomicU8::new(UNBOUND),
            bind_fence: OnceLock::new(),
        }
    }
    pub fn claim(&self) -> Result<()> {
        self.state
            .compare_exchange(UNBOUND, ADMITTED, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| Error::Unsupported("sparse initial bind already admitted"))
    }
    pub fn ready(&self) -> bool {
        self.state.load(Ordering::Acquire) == READY
    }
    pub fn publish_ready(&self) {
        self.state.store(READY, Ordering::Release);
    }
}

impl NativeBuffer {
    /// Fails for a sparse buffer whose initial bind was never submitted.
    /// Background recordings follow the submitted binds on the graphics
    /// queue (`QueueSynchronization::bound`).
    pub(crate) fn sparse_binding_submitted(&self) -> Result<()> {
        if let Some(backing) = &self.sparse
            && backing.bind_fence.get().is_none()
        {
            return Err(Error::Unsupported("sparse binding not submitted"));
        }
        Ok(())
    }
    /// Compare selected bytes by retained allocation identity, including sparse
    /// occurrences whose logical offsets differ from their backing offsets.
    /// The caller validates both logical ranges before comparing them.
    pub(crate) fn overlaps_ranges(
        &self,
        offset: u64,
        size: u64,
        other: &Self,
        other_offset: u64,
        other_size: u64,
    ) -> bool {
        if !Arc::ptr_eq(self.device(), other.device()) {
            return false;
        }
        self.any_backing_span(offset, size, |_, memory, start, end| {
            other.any_backing_span(other_offset, other_size, |_, other_memory, lo, hi| {
                memory == other_memory && start < hi && lo < end
            })
        })
    }

    /// Check whether selected logical bytes repeat physical allocation bytes.
    /// Disjoint clipped occurrences remain usable.
    pub(super) fn has_aliased_bytes(&self, offset: u64, size: u64) -> bool {
        self.any_backing_span(offset, size, |index, memory, start, end| {
            self.any_backing_span(offset, size, |other, other_memory, lo, hi| {
                index < other && memory == other_memory && start < hi && lo < end
            })
        })
    }

    pub(super) fn any_backing_span(
        &self,
        offset: u64,
        size: u64,
        mut predicate: impl FnMut(usize, vk::DeviceMemory, u64, u64) -> bool,
    ) -> bool {
        let end = offset.saturating_add(size);
        if let Some(sparse) = &self.sparse {
            let mut base = 0;
            for (index, binding) in sparse.ranges.iter().enumerate() {
                let next = base + binding.size;
                let lo = offset.max(base);
                let hi = end.min(next);
                if lo < hi
                    && predicate(
                        index,
                        binding.buffer.inner.memory,
                        binding.buffer.inner.memory_offset + binding.offset + (lo - base),
                        binding.buffer.inner.memory_offset + binding.offset + (hi - base),
                    )
                {
                    return true;
                }
                base = next;
            }
            false
        } else {
            offset < end
                && predicate(
                    0,
                    self.inner.memory,
                    self.inner.memory_offset + offset,
                    self.inner.memory_offset + end,
                )
        }
    }

    /// An immutable, fully backed sparse address range. Execution must follow
    /// the initial bind on its queue or wait for that bind's fence.
    pub(crate) fn sparse_alias(
        device: Arc<crate::Device>,
        ranges: &[SparseBinding],
    ) -> Result<Arc<Self>> {
        if !device.capabilities().sparse_buffer || ranges.is_empty() {
            return Err(Error::Unsupported(
                "native sparse buffer capability or empty binding",
            ));
        }
        let mut size = 0u64;
        for range in ranges {
            if !Arc::ptr_eq(range.buffer.device(), &device)
                || range.buffer.sparse.is_some()
                || (range.buffer.inner.is_pooled()
                    && (range.buffer.inner.allocation_size < 64 * 1024
                        || !range.buffer.inner.memory_offset.is_multiple_of(64 * 1024)))
            {
                return Err(Error::Unsupported(
                    "sparse alias requires same-device sparse-compatible ordinary backing",
                ));
            }
            if range.size == 0
                || range
                    .offset
                    .checked_add(range.size)
                    .is_none_or(|end| end > range.buffer.inner.allocation_size)
            {
                return Err(Error::Unsupported(
                    "sparse binding exceeds backing allocation",
                ));
            }
            size = size
                .checked_add(range.size)
                .ok_or(Error::Unsupported("sparse size overflow"))?;
        }
        let usage = super::resource::destination_usage(&device)
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
        let inner = Buffer::sparse(device.clone(), size, usage)?;
        // SAFETY: The buffer was created on this device and remains live until it is bound.
        let requirements = unsafe { device.raw.get_buffer_memory_requirements(inner.handle) };
        let mut captures = Vec::new();
        let mut binds = Vec::new();
        captures
            .try_reserve_exact(ranges.len())
            .map_err(|_| Error::Unsupported("sparse capture allocation"))?;
        binds
            .try_reserve_exact(ranges.len())
            .map_err(|_| Error::Unsupported("sparse bind allocation"))?;
        let mut offset = 0;
        for range in ranges {
            let bind = range
                .native_bind(offset, requirements)
                .ok_or(Error::Unsupported("sparse native binding requirements"))?;
            binds.push(bind);
            captures.push(range.clone());
            offset += range.size;
        }
        if size != requirements.size {
            return Err(Error::Unsupported(
                "sparse binding does not cover required native allocation",
            ));
        }
        Ok(Self::with_sparse_backing(inner, captures, binds))
    }

    /// A sparse buffer over `ranges`, which `binds` bind in order; its bind is still to submit.
    pub(crate) fn with_sparse_backing(
        inner: Buffer,
        ranges: Vec<SparseBinding>,
        binds: Vec<vk::SparseMemoryBind>,
    ) -> Arc<Self> {
        let usage = inner.usage;
        Arc::new(Self {
            uses: super::buffer_uses::BufferUses::new(inner.size),
            inner,
            sparse: Some(SparseBacking::new(ranges, binds)),
            converted: Default::default(),
            texel_usage: usage
                & (vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                    | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER),
            feedback_usage: usage.contains(vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT),
            retention: Default::default(),
            pending: Default::default(),
            segment_unit_memory: false,
        })
    }
}

pub(crate) struct SparseSubmission {
    pub buffer: Arc<NativeBuffer>,
    fence: Option<Arc<Fence>>,
    completed: bool,
}
impl SparseSubmission {
    pub fn new(buffer: Arc<NativeBuffer>) -> Self {
        Self {
            buffer,
            fence: None,
            completed: false,
        }
    }
    pub fn enqueue(&mut self, queue: &mut Queue) -> Result<()> {
        self.enqueue_after(queue, None)
    }
    pub(crate) fn enqueue_after(
        &mut self,
        queue: &Queue,
        after: Option<crate::device::TimelineWait>,
    ) -> Result<()> {
        if self.fence.is_some() || !Arc::ptr_eq(queue.device(), self.buffer.device()) {
            return Err(Error::Unsupported("invalid sparse initial bind enqueue"));
        }
        let backing = self
            .buffer
            .sparse
            .as_ref()
            .ok_or(Error::Unsupported("not a sparse native buffer"))?;
        let fence = Arc::new(Fence::new(
            self.buffer.device().clone(),
            false,
            FencePurpose::Render,
        )?);
        let bindings = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(self.buffer.inner.handle)
            .binds(&backing.binds)];
        #[cfg(feature = "fault-injection")]
        crate::fault::render_submit_checkpoint()?;
        queue.bind_sparse_after(&bindings, &[], &[], fence.handle, after)?;
        assert!(backing.bind_fence.set(fence.clone()).is_ok());
        self.fence = Some(fence);
        Ok(())
    }
    pub(crate) fn fence(&self) -> Option<Arc<Fence>> {
        self.fence.clone().filter(|_| !self.completed)
    }
    pub(crate) fn publish_queue_ordered(&self) {
        // Following main-queue submissions wait for the bind on the queue's
        // timeline, so they need no host wait. This submission retains the
        // aliased buffer and backing allocations until completion.
        self.buffer.sparse.as_ref().unwrap().publish_ready();
    }
    pub(crate) fn wait(mut self) -> Result<()> {
        self.fence
            .as_ref()
            .ok_or(Error::Unsupported("sparse bind not enqueued"))?
            .wait()?;
        self.completed = true;
        self.buffer.sparse.as_ref().unwrap().publish_ready();
        Ok(())
    }
    pub(crate) fn try_complete(&mut self) -> Result<bool> {
        let fence = self
            .fence
            .as_ref()
            .ok_or(Error::Unsupported("sparse bind not enqueued"))?;
        if !fence.ready()? {
            return Ok(false);
        }
        self.completed = true;
        self.buffer.sparse.as_ref().unwrap().publish_ready();
        Ok(true)
    }
}
impl Drop for SparseSubmission {
    fn drop(&mut self) {
        if !self.completed
            && let Some(fence) = &self.fence
        {
            complete_before_drop(|| fence.wait());
        }
    }
}
