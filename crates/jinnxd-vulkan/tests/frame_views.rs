#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_vulkan::{Device, Frame, Instance, graphics::*};
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn frames_require_sampled_color_2d_views_and_retain_images() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let color = image_creation::create(&queue, ImageInfo::color([16, 16]), &[], false).unwrap();
    let weak = std::sync::Arc::downgrade(&color);
    let frame = Frame::full(color.full_view().unwrap()).unwrap();
    let identity = vk::ComponentMapping::default()
        .r(vk::ComponentSwizzle::R)
        .g(vk::ComponentSwizzle::G)
        .b(vk::ComponentSwizzle::B)
        .a(vk::ComponentSwizzle::A);
    for components in [
        identity.r(vk::ComponentSwizzle::B),
        identity.a(vk::ComponentSwizzle::ONE),
    ] {
        let swizzled = color
            .view(ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components,
            })
            .unwrap();
        assert!(Frame::full(swizzled).is_err());
    }
    assert!(Frame::new(color.full_view().unwrap(), [15, 0, 2, 16], [false; 2]).is_err());
    for info in [
        ImageInfo {
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            ..ImageInfo::color([16, 16])
        },
        ImageInfo {
            samples: vk::SampleCountFlags::TYPE_4,
            ..ImageInfo::color([16, 16])
        },
        ImageInfo {
            format: vk::Format::R8G8B8A8_UINT,
            ..ImageInfo::color([16, 16])
        },
        ImageInfo {
            kind: vk::ImageType::TYPE_3D,
            extent: [16, 16, 2],
            usage: vk::ImageUsageFlags::SAMPLED,
            ..ImageInfo::color([16, 16])
        },
        ImageInfo {
            layers: 2,
            ..ImageInfo::color([16, 16])
        },
        ImageInfo {
            format: vk::Format::D32_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED,
            ..ImageInfo::color([16, 16])
        },
        ImageInfo {
            mip_levels: 2,
            ..ImageInfo::color([16, 16])
        },
    ] {
        let invalid = image_creation::create(&queue, info, &[], false).unwrap();
        assert!(Frame::full(invalid.full_view().unwrap()).is_err());
    }
    let array = image_creation::create(
        &queue,
        ImageInfo {
            layers: 2,
            mip_levels: 2,
            ..ImageInfo::color([16, 16])
        },
        &[],
        false,
    )
    .unwrap();
    let selected = array
        .view(ViewInfo {
            kind: vk::ImageViewType::TYPE_2D,
            aspect: vk::ImageAspectFlags::COLOR,
            mips: 1..2,
            layers: 1..2,
            components: identity,
        })
        .unwrap();
    assert!(Frame::full(selected.clone()).is_ok());
    assert!(Frame::new(selected, [0, 0, 9, 8], [false; 2]).is_err());
    drop(array);
    drop(color);
    assert!(weak.upgrade().is_some());
    drop(frame);
    assert!(
        weak.upgrade().is_some(),
        "initialization retains its image until retirement"
    );
    drop(queue);
    assert!(weak.upgrade().is_none());
    drop((device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
