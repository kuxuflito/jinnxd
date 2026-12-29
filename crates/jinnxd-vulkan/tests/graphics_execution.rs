#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_vulkan::{Device, Instance, graphics::*};
use std::sync::Arc;
fn stage(stage: vk::ShaderStageFlags, bytes: &[u8]) -> StageSource {
    let words: Arc<[u32]> = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    // Maintained modules match their declared resource and push layouts. Tests
    // allocate images and buffers for the declared invocation/access bounds.
    unsafe { StageSource::new(stage, words) }.unwrap()
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn compute_program_accepts_shared_image_arrays_and_push_layout() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let program = ShaderProgram::new(
        device.clone(),
        vec![stage(
            vk::ShaderStageFlags::COMPUTE,
            include_bytes!("shaders/resources.comp.spv"),
        )],
        ShaderLayout {
            descriptors: vec![
                DescriptorDeclaration {
                    set: 2,
                    binding: 7,
                    kind: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    count: 2,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 0,
                },
                DescriptorDeclaration {
                    set: 1,
                    binding: 3,
                    kind: vk::DescriptorType::STORAGE_IMAGE,
                    count: 2,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 0,
                },
                DescriptorDeclaration {
                    set: 3,
                    binding: 11,
                    kind: vk::DescriptorType::STORAGE_BUFFER,
                    count: 1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    min_size: 1024,
                },
            ],
            push_constants: vec![
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .size(4),
            ],
        },
    )
    .unwrap();
    drop((program, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn cube_array_view_creation_uses_enabled_feature() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let image = image_creation::create(
        &queue,
        ImageInfo {
            cube: true,
            layers: 12,
            usage: vk::ImageUsageFlags::SAMPLED,
            ..ImageInfo::color([16, 16])
        },
        &[],
        false,
    )
    .unwrap();
    let view = image
        .view(ViewInfo {
            kind: vk::ImageViewType::CUBE_ARRAY,
            aspect: vk::ImageAspectFlags::COLOR,
            mips: 0..1,
            layers: 0..12,
            components: vk::ComponentMapping::default(),
        })
        .unwrap();
    assert_ne!(
        device.features().image_cube_array,
        0,
        "lavapipe supports cube arrays"
    );
    drop((view, image, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
