#![cfg(feature = "fault-injection")]

#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_vulkan::{Device, Format, Instance, graphics::*};
use std::sync::Arc;

fn selection(mip: u32, layer: u32) -> ViewInfo {
    ViewInfo {
        kind: vk::ImageViewType::TYPE_2D,
        aspect: vk::ImageAspectFlags::COLOR,
        mips: mip..mip + 1,
        layers: layer..layer + 1,
        components: vk::ComponentMapping::default(),
    }
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn extended_usage_supports_unorm_storage_and_srgb_sampling() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    assert!(!device.formats().optimal(
        vk::FormatFeatureFlags::STORAGE_IMAGE,
        &[Format::R8G8B8A8Srgb],
    ));
    let mut info = ImageInfo::color([2, 2]);
    info.format = vk::Format::R8G8B8A8_SRGB;
    info.usage |= vk::ImageUsageFlags::STORAGE;
    info.mip_levels = 2;
    info.layers = 2;
    let image = image_creation::create(&queue, info, &[vk::Format::R8G8B8A8_UNORM], false)
        .expect("sRGB sampling and compatible UNORM storage must share one image");
    let sampled = image.view(selection(1, 1)).unwrap();
    let written = image
        .view_with_format(selection(1, 1), vk::Format::R8G8B8A8_UNORM)
        .unwrap();
    assert!(Arc::ptr_eq(sampled.image(), written.image()));
    assert!(!sampled.usage().contains(vk::ImageUsageFlags::STORAGE));
    assert!(written.usage().contains(vk::ImageUsageFlags::STORAGE));
    drop((sampled, written, image));
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn extended_usage_checks_support_and_attachment_combinations() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut info = ImageInfo::color([1, 1]);
    info.format = vk::Format::R8G8B8A8_SRGB;
    info.usage |= vk::ImageUsageFlags::STORAGE;
    assert!(image_creation::create(&queue, info, &[], false).is_err());
    assert!(image_creation::create(&queue, info, &[], false).is_err());
    assert!(
        image_creation::create(
            &queue,
            info,
            &[vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_SRGB],
            false
        )
        .is_err()
    );
    assert!(image_creation::create(&queue, info, &[vk::Format::R16_UNORM], false).is_err());
    info.format = vk::Format::R8G8B8A8_UNORM;
    for usage in [
        vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
    ] {
        info.usage = usage;
        assert!(image_creation::create(&queue, info, &[vk::Format::R8G8B8A8_SRGB], false).is_err());
    }
    for (format, attachment, aspect) in [
        (
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
        ),
        (
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
        ),
    ] {
        info.format = format;
        info.usage = attachment
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        let image = image_creation::create(&queue, info, &[format, format], false).unwrap();
        let view = image
            .view(ViewInfo {
                aspect,
                ..selection(0, 0)
            })
            .unwrap();
        assert!(view.usage().contains(vk::ImageUsageFlags::INPUT_ATTACHMENT));
        drop((view, image));
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
