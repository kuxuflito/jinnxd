#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_vulkan::{Device, Instance, graphics::*};

/// Sampled attachment storage and its view carry supported feedback usage.
/// Attachment-capable images include that usage when the device supports it.
#[test]
#[ignore = "requires native Vulkan attachment feedback and Khronos validation"]
fn sampled_attachments_and_views_get_supported_feedback_usage() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut info = ImageInfo::color([1, 1]);
    info.usage = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::STORAGE;
    let image = image_creation::create(&queue, info, &[vk::Format::R32_UINT], true).unwrap();
    let view = image.full_view().unwrap();
    assert_eq!(
        image
            .info()
            .usage
            .contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT),
        device.enabled_features().attachment_feedback_loop_layout,
        "attachment usage implies feedback usage when the device supports it"
    );
    // The descriptor view, which is also the attachment view, carries it too.
    assert_eq!(
        view.usage()
            .contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT),
        device.enabled_features().attachment_feedback_loop_layout
    );
    // An image that can never be sampled keeps its declared usage.
    let mut target_only = ImageInfo::color([1, 1]);
    target_only.usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
    let target_only = image_creation::create(&queue, target_only, &[], false).unwrap();
    assert_eq!(
        target_only.info().usage,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC
    );
    drop((view, image, target_only, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// A view of an attachment image in another format of its class carries
/// only usage that format supports, so validation accepts it whether or not
/// the format can be an attachment.
#[test]
#[ignore = "requires native Vulkan attachment feedback and Khronos validation"]
fn views_in_another_format_of_feedback_images_validate() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let format = vk::Format::E5B9G9R9_UFLOAT_PACK32;
    let image = image_creation::create(&queue, ImageInfo::color([1, 1]), &[format], true).unwrap();
    let info = ViewInfo {
        kind: vk::ImageViewType::TYPE_2D,
        aspect: vk::ImageAspectFlags::COLOR,
        mips: 0..1,
        layers: 0..1,
        components: vk::ComponentMapping::default(),
    };
    let view = image.view_with_format(info, format).unwrap();
    drop((view, image, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
