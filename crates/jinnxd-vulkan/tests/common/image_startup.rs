use jinnxd_vulkan::{Queue, Result, graphics::*};
use std::sync::Arc;

/// Startup fixtures use the same blocking domain upload as shipping host assets.
pub fn upload(queue: &mut Queue, size: [u32; 2], rgba: &[u8]) -> Result<Arc<NativeImage>> {
    let images = MemoryAllocationDomain::new(
        queue.device().clone(),
        MemoryPoolClass::OptimalImage,
        AllocationSettings {
            preallocation: Some(false),
            ..Default::default()
        },
    );
    let staging = MemoryAllocationDomain::new(
        queue.device().clone(),
        MemoryPoolClass::Buffer,
        AllocationSettings {
            preallocation: Some(false),
            ..Default::default()
        },
    );
    images.upload_rgba_for_startup(&staging, queue, size, rgba)
}
