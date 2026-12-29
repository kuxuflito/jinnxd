use crate::{
    Device,
    graphics::{MemoryAllocationDomain, MemoryPoolClass},
};
use std::sync::Arc;

pub(super) struct Allocations {
    pub(super) buffers: Arc<MemoryAllocationDomain>,
    pub(super) images: Arc<MemoryAllocationDomain>,
}
impl Allocations {
    /// The caller's image and buffer domains, of the renderer's device.
    pub(super) fn from_domains(
        device: &Arc<Device>,
        images: Arc<MemoryAllocationDomain>,
        buffers: Arc<MemoryAllocationDomain>,
    ) -> crate::Result<Self> {
        if images.class() != MemoryPoolClass::OptimalImage
            || buffers.class() != MemoryPoolClass::Buffer
            || !Arc::ptr_eq(images.device(), device)
            || !Arc::ptr_eq(buffers.device(), device)
        {
            return Err(crate::Error::Unsupported("renderer allocation domains"));
        }
        Ok(Self { buffers, images })
    }
}
