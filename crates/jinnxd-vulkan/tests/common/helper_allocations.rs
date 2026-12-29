use jinnxd_vulkan::{
    Device,
    graphics::{MemoryAllocationDomain, MemoryPoolClass},
};
use std::sync::Arc;

pub fn staging(device: Arc<Device>) -> Arc<MemoryAllocationDomain> {
    domain(device, MemoryPoolClass::Buffer)
}
pub fn images(device: Arc<Device>) -> Arc<MemoryAllocationDomain> {
    domain(device, MemoryPoolClass::OptimalImage)
}
fn domain(device: Arc<Device>, class: MemoryPoolClass) -> Arc<MemoryAllocationDomain> {
    Arc::new(MemoryAllocationDomain::new(
        device,
        class,
        Default::default(),
    ))
}
