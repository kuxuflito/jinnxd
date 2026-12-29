#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_vulkan::{Device, Error, Format, Instance, graphics::*};
use std::sync::Arc;

fn view_info(mip: u32, layer: u32) -> ViewInfo {
    ViewInfo {
        kind: vk::ImageViewType::TYPE_2D,
        aspect: vk::ImageAspectFlags::COLOR,
        mips: mip..mip + 1,
        layers: layer..layer + 1,
        components: vk::ComponentMapping::default(),
    }
}

#[test]
fn image_formats_have_aspect_specific_transfer_blocks() {
    for &format in Format::ALL {
        let mut info = ImageInfo::color([1, 1]);
        info.format = format.vulkan();
        if info.format == vk::Format::UNDEFINED {
            assert!(info.transfer_block(vk::ImageAspectFlags::COLOR).is_err());
            continue;
        }
        for aspect in [
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageAspectFlags::STENCIL,
        ] {
            let block = info.transfer_block(aspect);
            if info.aspect().contains(aspect) {
                let [width, height, bytes] = block.unwrap_or_else(|e| panic!("{format:?}: {e:?}"));
                assert!(width > 0 && height > 0 && bytes > 0);
            } else {
                assert!(block.is_err(), "{format:?}, {aspect:?}");
            }
        }
        assert!(info.transfer_block(vk::ImageAspectFlags::empty()).is_err());
        assert!(
            info.transfer_block(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                .is_err()
        );
    }
    for (format, expected) in [
        (vk::Format::R4G4_UNORM_PACK8, [1, 1, 1]),
        (vk::Format::A4B4G4R4_UNORM_PACK16, [1, 1, 2]),
        (vk::Format::R16G16B16_SFLOAT, [1, 1, 6]),
        (vk::Format::A2B10G10R10_SSCALED_PACK32, [1, 1, 4]),
        (vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK, [4, 4, 8]),
        (vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK, [4, 4, 16]),
        (vk::Format::ASTC_5X4_UNORM_BLOCK, [5, 4, 16]),
        (vk::Format::ASTC_12X10_SRGB_BLOCK, [12, 10, 16]),
    ] {
        let mut info = ImageInfo::color([1, 1]);
        info.format = format;
        assert_eq!(
            info.transfer_block(vk::ImageAspectFlags::COLOR).unwrap(),
            expected
        );
    }
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn mutable_srgb_aliases_share_storage_and_keep_formats() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    for (linear, srgb) in [
        (vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB),
        (vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB),
    ] {
        let mut info = ImageInfo::color([2, 2]);
        info.format = linear;
        info.layers = 2;
        info.mip_levels = 2;
        let source = image_creation::create(&queue, info, &[srgb, srgb], false).unwrap();
        let parent = source.full_view().unwrap();
        let alias = source
            .view_with_format(
                ViewInfo {
                    kind: vk::ImageViewType::TYPE_2D_ARRAY,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mips: 0..2,
                    layers: 0..2,
                    components: vk::ComponentMapping::default(),
                },
                srgb,
            )
            .unwrap();
        assert_eq!(alias.format(), srgb);
        assert_eq!(parent.format(), linear);
        assert!(Arc::ptr_eq(alias.image(), parent.image()));
        assert_eq!(alias.transfer_block().unwrap(), [1, 1, 4]);
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn compressed_aliases_keep_blocks_and_reject_wrong_classes() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    for (linear, srgb, bytes_per_block) in [
        (
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::Format::BC1_RGBA_SRGB_BLOCK,
            8,
        ),
        (vk::Format::BC2_UNORM_BLOCK, vk::Format::BC2_SRGB_BLOCK, 16),
        (vk::Format::BC3_UNORM_BLOCK, vk::Format::BC3_SRGB_BLOCK, 16),
        (vk::Format::BC7_UNORM_BLOCK, vk::Format::BC7_SRGB_BLOCK, 16),
    ] {
        let mut info = ImageInfo::color([5, 4]);
        info.format = linear;
        info.usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let image = image_creation::create(&queue, info, &[srgb], false).unwrap();
        let alias = image.view_with_format(view_info(0, 0), srgb).unwrap();
        assert_eq!(alias.format(), srgb);
        assert_eq!(alias.transfer_block().unwrap(), [4, 4, bytes_per_block]);
        let incompatible = if bytes_per_block == 8 {
            vk::Format::BC4_UNORM_BLOCK
        } else {
            vk::Format::BC5_UNORM_BLOCK
        };
        assert!(image_creation::create(&queue, info, &[incompatible], false).is_err());
        assert!(
            image
                .view_with_format(view_info(0, 0), incompatible)
                .is_err()
        );
        assert!(
            image_creation::create(&queue, info, &[], false)
                .unwrap()
                .view_with_format(view_info(0, 0), srgb)
                .is_err()
        );
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn alias_admission_checks_usage_and_astc_compatibility() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut info = ImageInfo::color([1, 1]);
    info.usage |= vk::ImageUsageFlags::STORAGE;
    if !device.formats().optimal(
        vk::FormatFeatureFlags::STORAGE_IMAGE,
        &[Format::R8G8B8A8Srgb],
    ) {
        info.format = vk::Format::R8G8B8A8_SRGB;
        assert!(image_creation::create(&queue, info, &[vk::Format::R8G8B8A8_SRGB], false).is_err());
    }
    let transfer_only = image_creation::create(
        &queue,
        ImageInfo {
            usage: vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            ..info
        },
        &[],
        false,
    )
    .unwrap();
    assert!(transfer_only.full_view().is_err());
    drop(transfer_only);
    info.format = vk::Format::ASTC_4X4_UNORM_BLOCK;
    assert!(matches!(
        image_creation::create(&queue, info, &[vk::Format::ASTC_5X4_UNORM_BLOCK], false),
        Err(Error::Unsupported("incompatible native image view format"))
    ));
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn native_4444_aliases_require_enabled_format_features() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let physical_support = device.formats().optimal(
        vk::FormatFeatureFlags::SAMPLED_IMAGE,
        &[Format::R4G4B4A4Unorm],
    );
    let device_id = device.id().to_owned();
    eprintln!(
        "4444 physical format support={physical_support}, enabled A4B4G4R4={}",
        device.enabled_features().format_a4b4g4r4
    );
    let mut info = ImageInfo::color([1, 1]);
    info.format = vk::Format::R16_UINT;
    let source = image_creation::create(&queue, info, &[vk::Format::A4B4G4R4_UNORM_PACK16], false);
    if device.enabled_features().format_a4b4g4r4 {
        let source = source.unwrap();
        drop(
            source
                .view_with_format(view_info(0, 0), vk::Format::A4B4G4R4_UNORM_PACK16)
                .unwrap(),
        );
    } else {
        assert!(matches!(
            source,
            Err(Error::Unsupported("native 4444 image format feature"))
        ));
    }
    drop((queue, device));
    let (device, queue) =
        jinnxd_vulkan::fault::device_without_image_4444_formats(&instance).unwrap();
    assert_eq!(device.id(), device_id);
    assert_eq!(
        device.formats().optimal(
            vk::FormatFeatureFlags::SAMPLED_IMAGE,
            &[Format::R4G4B4A4Unorm]
        ),
        physical_support
    );
    assert!(
        !device.enabled_features().format_a4b4g4r4 && !device.enabled_features().format_a4r4g4b4
    );
    assert!(matches!(
        image_creation::create(&queue, info, &[vk::Format::A4B4G4R4_UNORM_PACK16], false),
        Err(Error::Unsupported("native 4444 image format feature"))
    ));
    info.format = vk::Format::A4B4G4R4_UNORM_PACK16;
    assert!(matches!(
        image_creation::create(&queue, info, &[], false),
        Err(Error::Unsupported("native 4444 image format feature"))
    ));
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn image_preflight_checks_geometry_usage_and_view_formats() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut info = ImageInfo::color([8, 4]);
    info.kind = vk::ImageType::TYPE_3D;
    info.extent[2] = 4;
    info.mip_levels = 3;
    info.usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE;
    NativeImage::validate_info(&device, info).unwrap();
    let image = image_creation::create(&queue, info, &[], false).unwrap();
    let slice = image
        .view(ViewInfo {
            kind: vk::ImageViewType::TYPE_2D,
            aspect: vk::ImageAspectFlags::COLOR,
            mips: 1..2,
            layers: 1..2,
            components: vk::ComponentMapping::default(),
        })
        .unwrap();
    assert_eq!(slice.extent(), [4, 2, 1]);
    assert_eq!(slice.usage(), vk::ImageUsageFlags::COLOR_ATTACHMENT);
    drop((slice, image));
    info.format = vk::Format::R8G8B8A8_SRGB;
    let image = image_creation::create(&queue, info, &[vk::Format::R8G8B8A8_UNORM], false).unwrap();
    assert!(
        !image
            .full_view()
            .unwrap()
            .usage()
            .contains(vk::ImageUsageFlags::STORAGE)
    );
    assert!(NativeImage::validate_info(&device, info).is_err());
    assert!(image_creation::create(&queue, info, &[], false).is_err());
    assert!(matches!(
        image_creation::create(&queue, info, &[vk::Format::R16_UINT], false),
        Err(Error::Unsupported("incompatible native image view format"))
    ));
    let invalid = ImageInfo { layers: 2, ..info };
    assert!(image_creation::create(&queue, invalid, &[vk::Format::R8G8B8A8_UNORM], false).is_err());
    let oversized = ImageInfo {
        extent: [u32::MAX, 4, 4],
        ..info
    };
    assert!(
        image_creation::create(&queue, oversized, &[vk::Format::R8G8B8A8_UNORM], false).is_err()
    );
    drop((image, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn image_preflight_does_not_create_or_allocate_native_images() {
    use jinnxd_vulkan::fault::{self, FaultPoint};
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let info = ImageInfo::color([4, 4]);
    fault::fail_once(FaultPoint::ImageCreate);
    NativeImage::validate_info(&device, info).unwrap();
    let invalid = ImageInfo {
        extent: [0, 4, 1],
        ..info
    };
    assert!(NativeImage::validate_info(&device, invalid).is_err());
    assert!(image_creation::create(&queue, invalid, &[], false).is_err());
    assert!(image_creation::create(&queue, info, &[], false).is_err());
    let image = image_creation::create(&queue, info, &[], false).unwrap();
    assert_eq!(image.info().extent, info.extent);
    drop((image, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn feedback_usage_requires_feature_and_usable_attachments() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let feedback = vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
    let mut info = ImageInfo::color([4, 4]);
    info.usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT | feedback;
    if device.enabled_features().attachment_feedback_loop_layout {
        NativeImage::validate_info(&device, info).unwrap();
        let image = image_creation::create(&queue, info, &[], false).unwrap();
        let view = image.full_view().unwrap();
        assert!(view.usage().contains(feedback));
        for usage in [
            vk::ImageUsageFlags::SAMPLED | feedback,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | feedback,
        ] {
            let invalid = ImageInfo { usage, ..info };
            assert!(NativeImage::validate_info(&device, invalid).is_err());
            assert!(image_creation::create(&queue, invalid, &[], false).is_err());
        }
    } else {
        assert!(matches!(
            NativeImage::validate_info(&device, info),
            Err(Error::Unsupported("attachment feedback loop image feature"))
        ));
        assert!(matches!(
            image_creation::create(&queue, info, &[], false),
            Err(Error::Unsupported("attachment feedback loop image feature"))
        ));
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
