#![cfg(feature = "fault-injection")]
use ash::vk;
use jinnxd_vulkan::{
    Device, DeviceMemoryStats, Error, Instance,
    fault::{FaultPoint, fail_once},
    graphics::*,
};

#[test]
#[ignore = "requires host-visible device-local memory and Khronos validation"]
fn memory_class_recovery_keeps_binding_errors() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let initial =
        NativeBuffer::allocate(device.clone(), 64, BufferMemoryClass::DeviceLocalMapped).unwrap();
    assert_eq!(
        initial.memory_class(),
        Some(BufferMemoryClass::DeviceLocalMapped),
        "fixture requires an actually supported first class"
    );
    drop(initial);
    for fault in [FaultPoint::MemoryAllocate, FaultPoint::MemoryMap] {
        fail_once(fault);
        let output =
            NativeBuffer::allocate(device.clone(), 64, BufferMemoryClass::DeviceLocalMapped)
                .unwrap();
        assert_eq!(output.memory_class(), Some(BufferMemoryClass::DeviceLocal));
        assert_eq!(
            device.memory_stats().blocks,
            1,
            "failed class owner refunded"
        );
        drop(output);
        assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    }
    fail_once(FaultPoint::BufferBind);
    assert!(matches!(
        NativeBuffer::allocate(device.clone(), 64, BufferMemoryClass::DeviceLocalMapped),
        Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
    ));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires host-visible device-local memory, automatic alignment at most 1 MiB and Khronos validation"]
fn mapped_classes_retain_blocks_per_memory_type_and_mapping() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let automatic = ((16u64 << 30) / u64::from(device.limits().max_memory_allocation_count))
        .min(i32::MAX as u64);
    assert!(
        automatic <= 1 << 20,
        "fixture requires automatic alignment at most 1 MiB"
    );
    let domain = MemoryAllocationDomain::new(
        device.clone(),
        MemoryPoolClass::Buffer,
        AllocationSettings {
            min_block_bytes: 1 << 20,
            keep_empty_blocks: 1,
            preallocation: Some(false),
            ..Default::default()
        },
    );
    assert!(domain.allocate(0, BufferMemoryClass::DeviceLocal).is_err());
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    let local = domain.allocate(64, BufferMemoryClass::DeviceLocal).unwrap();
    let other = domain.allocate(64, BufferMemoryClass::DeviceLocal).unwrap();
    assert_eq!(device.memory_stats().blocks, 1);
    fail_once(FaultPoint::MemoryMap);
    let recovered = domain
        .allocate(64, BufferMemoryClass::DeviceLocalMapped)
        .unwrap();
    assert_eq!(
        recovered.memory_class(),
        Some(BufferMemoryClass::DeviceLocal)
    );
    assert_eq!(
        device.memory_stats().blocks,
        1,
        "failed mapped block was refunded"
    );
    drop(recovered);
    let mapped = domain
        .allocate(64, BufferMemoryClass::DeviceLocalMapped)
        .unwrap();
    assert_eq!(
        mapped.memory_class(),
        Some(BufferMemoryClass::DeviceLocalMapped)
    );
    assert_eq!(device.memory_stats().blocks, 2);
    assert_eq!(device.memory_stats().physical_bytes, 2 << 20);
    fail_once(FaultPoint::BufferBind);
    assert!(matches!(
        domain.allocate(64, BufferMemoryClass::DeviceLocalMapped),
        Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
    ));
    assert_eq!(
        device.memory_stats().blocks,
        2,
        "the failed bind made no block"
    );
    drop((local, other, mapped));
    let retained = device.memory_stats();
    assert_eq!(retained.blocks, 2, "one empty block per mapping stays");
    assert_eq!(retained.physical_bytes, 2 << 20);
    let local = domain.allocate(64, BufferMemoryClass::DeviceLocal).unwrap();
    let mapped = domain
        .allocate(64, BufferMemoryClass::DeviceLocalMapped)
        .unwrap();
    assert_eq!(
        device.memory_stats().blocks,
        2,
        "the missing map class creates a separate block"
    );
    drop((local, mapped, domain));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
