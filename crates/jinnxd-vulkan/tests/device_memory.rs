#![cfg(feature = "fault-injection")]
#[path = "common/image_creation.rs"]
mod image_creation;
use jinnxd_vulkan::{Device, DeviceMemoryStats, Instance, graphics::*};
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn physical_accounting_tracks_image_buffer_retirement() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    let plain = NativeBuffer::allocate(device.clone(), 256, BufferMemoryClass::HostMapped).unwrap();
    let first = device.memory_stats();
    assert_eq!(first.blocks, 1);
    assert!(first.physical_bytes >= 256);
    NativeImage::validate_info(&device, ImageInfo::color([4, 2])).unwrap();
    assert_eq!(device.memory_stats(), first, "admission does not allocate");
    let image = image_creation::create(&queue, ImageInfo::color([4, 2]), &[], false).unwrap();
    let with_image = device.memory_stats();
    assert_eq!(with_image.blocks, 2);
    assert!(with_image.physical_bytes > first.physical_bytes);
    let view = image.full_view().unwrap();
    let domain = MemoryAllocationDomain::new(
        device.clone(),
        MemoryPoolClass::Buffer,
        AllocationSettings {
            min_block_bytes: 65536,
            preallocation: Some(false),
            ..Default::default()
        },
    );
    let a = domain.upload(&[0x44; 256]).unwrap();
    let b = domain.upload(&[0x55; 256]).unwrap();
    let base = device.memory_stats();
    assert_eq!(base.blocks, 3, "both buffers share one pool block");
    assert!(base.physical_bytes >= with_image.physical_bytes + 65536);
    assert!(base.device_local_bytes <= base.physical_bytes);
    drop((plain, image, view, a, b, domain, queue));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop((device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
