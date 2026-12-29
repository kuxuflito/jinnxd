use ash::vk;
use jinnxd_vulkan::{Device, Instance, graphics::*};
#[cfg(feature = "fault-injection")]
use std::sync::Arc;

#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn raw_custom_border_enums_are_rejected() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    for border in [
        vk::BorderColor::FLOAT_CUSTOM_EXT,
        vk::BorderColor::INT_CUSTOM_EXT,
        vk::BorderColor::from_raw(-1),
    ] {
        assert!(
            NativeSampler::new(
                device.clone(),
                &SamplerInfo {
                    border: SamplerBorderColor::Predefined(border),
                    ..Default::default()
                },
            )
            .is_err()
        );
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn unsupported_sampler_features_keep_predefined_fallback_valid() {
    use jinnxd_vulkan::{Error, fault::device_without_optional_sampler_features};
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = device_without_optional_sampler_features(&instance).unwrap();
    assert!(!device.supports_custom_border_color());
    assert!(!device.supports_mirror_clamp_to_edge());
    for info in [
        SamplerInfo {
            border: SamplerBorderColor::CustomRgba([0.25, 0.5, 0.75, 1.0]),
            ..Default::default()
        },
        SamplerInfo {
            address: [vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE; 3],
            ..Default::default()
        },
    ] {
        assert!(matches!(
            NativeSampler::new(device.clone(), &info),
            Err(Error::Unsupported(_))
        ));
    }
    let fallback = NativeSampler::new(
        device.clone(),
        &SamplerInfo {
            border: SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_OPAQUE_BLACK),
            address: [vk::SamplerAddressMode::CLAMP_TO_BORDER; 3],
            ..Default::default()
        },
    )
    .unwrap();
    drop((fallback, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn custom_sampler_quota_rolls_back_and_tracks_owners() {
    use jinnxd_vulkan::{
        Error,
        fault::{FaultPoint, fail_once},
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let info = SamplerInfo {
        border: SamplerBorderColor::CustomRgba([0.25, 0.5, 0.75, 1.0]),
        address: [vk::SamplerAddressMode::CLAMP_TO_BORDER; 3],
        ..Default::default()
    };
    let mut held = Vec::new();
    let exhausted = loop {
        match NativeSampler::new(device.clone(), &info) {
            Ok(sampler) => held.push(sampler),
            Err(error) => break error,
        }
    };
    assert!(matches!(exhausted, Error::DeviceLimit(_)), "{exhausted:?}");
    assert!(!held.is_empty());
    // Dropping the last owner returns its slot to the quota.
    let sampler = held.pop().unwrap();
    let weak = Arc::downgrade(&sampler);
    drop(sampler);
    assert!(weak.upgrade().is_none());
    // A failed creation returns its reservation, so the slot stays free.
    fail_once(FaultPoint::SamplerCreate);
    assert!(NativeSampler::new(device.clone(), &info).is_err());
    let replacement = NativeSampler::new(device.clone(), &info).unwrap();
    assert!(matches!(
        NativeSampler::new(device.clone(), &info),
        Err(Error::DeviceLimit(_))
    ));
    drop((replacement, held, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
