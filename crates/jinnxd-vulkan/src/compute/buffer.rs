use crate::{Device, Error, Result, resources::Buffer};
use ash::vk;
use std::sync::Arc;

pub(super) struct Allocation {
    pub buffer: Buffer,
}
impl Allocation {
    pub(super) fn new(device: Arc<Device>, size: u64, usage: vk::BufferUsageFlags) -> Result<Self> {
        Ok(Self {
            buffer: Buffer::new(device, size, usage)?,
        })
    }
}
/// Initialized storage belonging to one consumer. CPU access ends at creation;
/// submitted owners retain the allocation through completion.
pub struct ComputeBuffer {
    pub(super) allocation: Allocation,
    pub(super) consumer: Arc<()>,
}
impl std::fmt::Debug for ComputeBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputeBuffer")
            .field("size", &self.size())
            .finish_non_exhaustive()
    }
}
impl ComputeBuffer {
    pub fn size(&self) -> u64 {
        self.allocation.buffer.size
    }
}

/// A completed staging allocation retaining its persistent mapping. Delivery
/// only copies bytes and uses Rust's ordinary OOM behavior.
pub(super) struct MappedReadback {
    allocation: Allocation,
    pointer: *const u8,
}
// The allocation is exclusively owned and the GPU fence has completed. Moving
// the owner changes neither the mapped address nor the allocation's lifetime.
unsafe impl Send for MappedReadback {}
impl MappedReadback {
    pub(super) fn new(allocation: Allocation) -> Result<Self> {
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::ComputeReadback)?;
        // Compute staging uses standalone HOST_COHERENT allocations mapped at
        // creation. MemoryBlock owns that mapping through allocation teardown.
        let pointer = allocation
            .buffer
            .mapped_allocation_pointer()
            .ok_or(Error::Unsupported(
                "compute readback requires mapped allocation",
            ))?;
        Ok(Self {
            allocation,
            pointer,
        })
    }
    pub(super) fn into_bytes(self) -> Box<[u8]> {
        unsafe { std::slice::from_raw_parts(self.pointer, self.allocation.buffer.size as usize) }
            .into()
    }
}
