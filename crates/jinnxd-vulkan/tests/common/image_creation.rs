use ash::vk;
use jinnxd_vulkan::{Queue, Result, graphics::*};
use std::sync::Arc;

/// Native fixtures use the same admitted standalone creation boundary as the
/// shipping background renderer, with lifetime owned by the supplied queue.
pub fn create(
    queue: &Queue,
    info: ImageInfo,
    formats: &[vk::Format],
    mutable: bool,
) -> Result<Arc<NativeImage>> {
    let domain = MemoryAllocationDomain::new(
        queue.device().clone(),
        MemoryPoolClass::OptimalImage,
        AllocationSettings {
            preallocation: Some(false),
            ..Default::default()
        },
    );
    if mutable {
        domain.allocate_mutable_image(queue, info, formats)
    } else {
        domain.allocate_image(queue, info, formats)
    }
}
