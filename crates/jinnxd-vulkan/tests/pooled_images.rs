#![cfg(feature = "fault-injection")]

use jinnxd_vulkan::{
    Device, DeviceMemoryStats, Error, Instance,
    fault::{FaultPoint, fail_once},
    graphics::*,
};
use std::sync::Arc;

fn image_domain(device: Arc<Device>) -> MemoryAllocationDomain {
    MemoryAllocationDomain::new(
        device,
        MemoryPoolClass::OptimalImage,
        AllocationSettings {
            min_block_bytes: 65536,
            keep_empty_blocks: 1,
            preallocation: Some(false),
            ..Default::default()
        },
    )
}

#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn optimal_images_share_selected_storage_until_queue_retirement() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let domain = image_domain(device.clone());
    assert!(matches!(
        domain.upload(&[1; 64]),
        Err(Error::Unsupported("buffer allocation in image domain"))
    ));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    let a = domain
        .allocate_image(&queue, ImageInfo::color([4, 2]), &[])
        .unwrap();
    let b = domain
        .allocate_image(&queue, ImageInfo::color([4, 2]), &[])
        .unwrap();
    assert!(b.memory_offset() > a.memory_offset());
    let one_block = device.memory_stats();
    assert_eq!(one_block.blocks, 1);
    drop((a, b, domain, queue));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop(device);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn image_domain_refunds_failed_creation_and_allocation() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let domain = image_domain(device.clone());
    let mut invalid = ImageInfo::color([4, 2]);
    invalid.extent[0] = 0;
    fail_once(FaultPoint::ImageCreate);
    assert!(domain.allocate_image(&queue, invalid, &[]).is_err());
    assert!(matches!(
        domain.allocate_image(&queue, ImageInfo::color([4, 2]), &[]),
        Err(Error::Vulkan(_))
    ));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    fail_once(FaultPoint::MemoryAllocate);
    assert!(matches!(
        domain.allocate_image(&queue, ImageInfo::color([4, 2]), &[]),
        Err(Error::Vulkan(_))
    ));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    let image = domain
        .allocate_image(&queue, ImageInfo::color([4, 2]), &[])
        .unwrap();
    assert_eq!(device.memory_stats().blocks, 1);
    let weak = Arc::downgrade(&image);
    let view = image.full_view().unwrap();
    drop((image, view, domain));
    assert!(
        weak.upgrade().is_some(),
        "initialization retains native storage until retirement"
    );
    drop(queue);
    assert!(weak.upgrade().is_none());
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop(device);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
