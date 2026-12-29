//! Device selection on a real Vulkan driver with Khronos validation.
#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_vulkan::{Device, DeviceSettings, Error, Format, Instance, MemoryType, Vendor};

#[test]
#[ignore = "requires a Vulkan shader-object device and Khronos validation"]
fn selected_device_is_created_without_validation_errors() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let hardware = device.hardware().clone();
    let capabilities = *device.capabilities();
    println!("{hardware:?}\n{capabilities:#?}");
    assert_eq!(hardware.model, device.name());
    // Headless selection enables core robustness for NVIDIA.
    let robust = capabilities.vendor == Vendor::Nvidia;
    assert_eq!(device.features().robust_buffer_access != 0, robust);
    assert_eq!(device.enabled_features().robust_buffer_access, robust);
    assert!(capabilities.subgroups.size.is_power_of_two());
    assert_eq!(
        capabilities.shader_host().subgroup_size,
        capabilities.subgroups.size
    );
    assert!(
        capabilities
            .sample_counts
            .contains(vk::SampleCountFlags::TYPE_1)
    );
    assert_eq!(
        device.formats().texture(Format::R8G8B8A8Unorm, false),
        Some(vk::Format::R8G8B8A8_UNORM)
    );

    // An acceptable preference is honored; an unknown one falls back.
    let id = device.id().to_owned();
    drop((queue, device));
    let (preferred, queue) = Device::headless_with(
        &instance,
        DeviceSettings {
            preferred_gpu: Some(id.clone()),
            ..DeviceSettings::default()
        },
    )
    .unwrap();
    assert_eq!(preferred.id(), id);
    drop((queue, preferred));
    let (fallback, queue) = Device::headless_with(
        &instance,
        DeviceSettings {
            preferred_gpu: Some("0x0_0x0".to_owned()),
            ..DeviceSettings::default()
        },
    )
    .unwrap();
    assert_eq!(fallback.id(), id);
    drop((queue, fallback));

    let devices = Device::headless_devices(&instance, DeviceSettings::default()).unwrap();
    let compatible: Vec<_> = devices
        .iter()
        .filter(|device| device.unavailable.is_none())
        .collect();
    assert!(!compatible.is_empty());
    for expected in compatible {
        let (device, _queue) = Device::headless_with_target(
            &instance,
            DeviceSettings {
                preferred_gpu: Some(id.clone()),
                ..DeviceSettings::default()
            },
            &expected.id,
        )
        .unwrap();
        assert_eq!(device.hardware(), &expected.hardware);
    }
    assert!(matches!(
        Device::headless_with_target(&instance, DeviceSettings::default(), "missing"),
        Err(Error::HeadlessDeviceMissing(id)) if id == "missing"
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn native_buffer_robustness_follows_the_selected_vendor_policy() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let robust = device.capabilities().vendor == Vendor::Nvidia;
    assert_eq!(device.enabled_features().robust_buffer_access, robust);
    assert_eq!(device.features().robust_buffer_access != 0, robust);
    drop((queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Mesa lavapipe and Khronos validation"]
fn lavapipe_reports_its_capabilities() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    // Lavapipe is the subject whatever device the host prefers.
    let lavapipe = Device::headless_devices(&instance, DeviceSettings::default())
        .unwrap()
        .into_iter()
        .find(|device| device.hardware.driver == "LLVMpipe")
        .expect("Mesa lavapipe is installed");
    let (device, queue) =
        Device::headless_with_target(&instance, DeviceSettings::default(), &lavapipe.id).unwrap();
    let hardware = device.hardware();
    assert_eq!(hardware.driver, "LLVMpipe", "{hardware:?}");
    assert_eq!(hardware.vendor, "Mesa");
    let c = device.capabilities();
    assert_eq!(c.vendor, Vendor::Unknown);
    assert_eq!(c.memory, MemoryType::Unified);
    assert_eq!(c.gather_bias_precision, 0);
    assert!(c.cubemap_view);
    // Optional features follow the enabled device and translator policy.
    let enabled = device.enabled_features();
    assert_eq!(c.depth_clip_enable, enabled.depth_clip_enable);
    assert_eq!(c.bresenham_lines, enabled.bresenham_lines);
    assert_eq!(c.quad_control, enabled.shader_quad_control);
    assert_eq!(c.logic_op, enabled.logic_op);
    assert_eq!(c.depth_clamp, enabled.depth_clamp);
    assert!(!c.sparse_buffer || enabled.sparse_binding);
    let host = c.shader_host();
    assert_eq!(host.transform_feedback, c.transform_feedback);
    assert_eq!(host.depth_clip_control, c.depth_clip_control);
    assert_eq!(host.quad_control, c.quad_control);
    assert!(!host.front_facing_bug && !host.vector_indexing_bug);
    drop((queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// Multisampled color attachments and single-sample storage images do not
/// depend on the multisampled storage image feature.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn msaa_attachments_do_not_need_storage_msaa() {
    use jinnxd_vulkan::graphics::ImageInfo;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut storage = ImageInfo::color([8, 8]);
    storage.usage = vk::ImageUsageFlags::STORAGE;
    let single_storage = image_creation::create(&queue, storage, &[], false).unwrap();
    let mut attachment = ImageInfo::color([8, 8]);
    attachment.usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    attachment.samples = vk::SampleCountFlags::TYPE_4;
    let multisampled_attachment = image_creation::create(&queue, attachment, &[], false).unwrap();
    assert_eq!(
        multisampled_attachment.info().samples,
        vk::SampleCountFlags::TYPE_4
    );
    drop((single_storage, multisampled_attachment, queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn storage_image_report_matches_enabled_logical_device_feature() {
    use jinnxd_vulkan::graphics::ImageInfo;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    assert_eq!(
        device.capabilities().storage_image_multisample,
        device.features().shader_storage_image_multisample != 0
    );
    if device.capabilities().storage_image_multisample {
        let mut info = ImageInfo::color([8, 8]);
        info.usage = vk::ImageUsageFlags::STORAGE;
        info.samples = vk::SampleCountFlags::TYPE_4;
        // Feature admission succeeds; native format support is checked independently.
        match image_creation::create(&queue, info, &[], false) {
            Ok(image) => {
                assert_eq!(image.info().samples, vk::SampleCountFlags::TYPE_4);
                drop(image);
            }
            Err(jinnxd_vulkan::Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)) => {}
            Err(jinnxd_vulkan::Error::Unsupported("native image format/geometry/sample count")) => {
            }
            Err(error) => panic!("{error}"),
        }
    }
    drop((queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
