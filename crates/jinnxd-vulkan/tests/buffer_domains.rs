#![cfg(feature = "fault-injection")]
use ash::vk;
use jinnxd_vulkan::{
    Device, DeviceMemoryStats, Error, Instance,
    fault::{FaultPoint, fail_once},
    graphics::*,
};
fn settings() -> AllocationSettings {
    AllocationSettings {
        min_block_bytes: 1 << 20,
        keep_empty_blocks: 1,
        preallocation: Some(false),
        ..Default::default()
    }
}
fn allocation_alignment(device: &Device) {
    let automatic = ((16u64 << 30) / u64::from(device.limits().max_memory_allocation_count))
        .min(i32::MAX as u64);
    assert!(
        automatic <= 1 << 20,
        "fixture requires automatic alignment at most 1 MiB"
    );
}

#[test]
#[ignore = "requires Vulkan, automatic alignment at most 1 MiB and Khronos validation"]
fn mapped_upload_recovery_refunds_failed_bindings() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    allocation_alignment(&device);
    for point in [
        FaultPoint::MemoryAllocate,
        FaultPoint::MemoryMap,
        FaultPoint::BufferBind,
    ] {
        let domain =
            MemoryAllocationDomain::new(device.clone(), MemoryPoolClass::Buffer, settings());
        fail_once(point);
        let attempted = domain.upload(&[0x66; 256]);
        let buffer = if matches!(point, FaultPoint::BufferBind) {
            assert!(matches!(
                attempted,
                Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            ));
            assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
            domain.upload(&[0x66; 256]).unwrap()
        } else {
            let buffer = attempted.unwrap();
            assert_eq!(
                buffer.memory_class(),
                Some(BufferMemoryClass::HostMappedNoCache)
            );
            buffer
        };
        drop((buffer, domain));
        assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn heap_smaller_than_standard_block_serves_own_size_blocks() {
    const ABOVE_EVERY_HEAP: u64 = 1 << 40;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let domain = MemoryAllocationDomain::new(
        device.clone(),
        MemoryPoolClass::Buffer,
        AllocationSettings {
            min_block_bytes: ABOVE_EVERY_HEAP,
            preallocation: Some(false),
            ..Default::default()
        },
    );
    let buffer = domain.allocate(64, BufferMemoryClass::DeviceLocal).unwrap();
    assert_eq!(buffer.memory_class(), Some(BufferMemoryClass::DeviceLocal));
    let held = device.memory_stats();
    assert_eq!(held.blocks, 1);
    assert!(held.physical_bytes < ABOVE_EVERY_HEAP);
    drop(buffer);
    assert_eq!(
        device.memory_stats(),
        DeviceMemoryStats::default(),
        "an own-size block is released when it empties"
    );
    drop((domain, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
