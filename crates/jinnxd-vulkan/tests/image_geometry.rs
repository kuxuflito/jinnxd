#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_vulkan::{Device, Instance, graphics::*};
use std::sync::Arc;

fn view(
    image: &Arc<NativeImage>,
    kind: vk::ImageViewType,
    mip: u32,
    layers: std::ops::Range<u32>,
) -> Arc<ImageView> {
    image
        .view(ViewInfo {
            kind,
            aspect: image.info().aspect(),
            mips: mip..mip + 1,
            layers,
            components: vk::ComponentMapping::default(),
        })
        .unwrap()
}
fn volume_info() -> ImageInfo {
    let mut info = ImageInfo::color([16, 8]);
    info.kind = vk::ImageType::TYPE_3D;
    info.extent[2] = 8;
    info.mip_levels = 2;
    info
}
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn attachment_slice_bounds_and_sampled_only_usage_are_validated() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut info = volume_info();
    info.usage |= vk::ImageUsageFlags::STORAGE;
    let volume = image_creation::create(&queue, info, &[], false).unwrap();
    for (mips, layers, kind) in [
        (1..2, 3..5, vk::ImageViewType::TYPE_2D_ARRAY),
        (0..2, 0..1, vk::ImageViewType::TYPE_2D),
        (1..2, 1..3, vk::ImageViewType::TYPE_2D),
        (1..2, 0..0, vk::ImageViewType::TYPE_2D_ARRAY),
    ] {
        assert!(
            volume
                .view(ViewInfo {
                    kind,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mips,
                    layers,
                    components: vk::ComponentMapping::default()
                })
                .is_err()
        );
    }
    let mut sampled_info = volume_info();
    sampled_info.usage = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST;
    let sampled_only = image_creation::create(&queue, sampled_info, &[], false).unwrap();
    assert!(
        sampled_only
            .view(ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping::default()
            })
            .is_err()
    );
    let slices = view(&volume, vk::ImageViewType::TYPE_2D_ARRAY, 1, 1..3);
    assert_eq!(slices.usage(), vk::ImageUsageFlags::COLOR_ATTACHMENT);
    assert_eq!(slices.extent(), [8, 4, 1]);
    drop((slices, volume, sampled_only, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
