#![cfg(feature = "fault-injection")]

use jinnxd_vulkan::{Device, DeviceMemoryStats, Instance, graphics::*};
use std::sync::Arc;

/// A buffer domain with 1 MiB blocks, keeping `keep_empty_blocks` empty ones.
fn domain(device: Arc<Device>, keep_empty_blocks: usize) -> MemoryAllocationDomain {
    let automatic_alignment = ((16u64 << 30)
        / u64::from(device.limits().max_memory_allocation_count))
    .min(i32::MAX as u64);
    assert!(
        automatic_alignment <= 1 << 20,
        "this fixture requires automatic alignment no larger than 1 MiB"
    );
    MemoryAllocationDomain::new(
        device,
        MemoryPoolClass::Buffer,
        AllocationSettings {
            min_block_bytes: 1 << 20,
            keep_empty_blocks,
            preallocation: Some(false),
            ..Default::default()
        },
    )
}

#[test]
#[ignore = "requires Vulkan, automatic block alignment no larger than 1 MiB and Khronos validation"]
fn pooled_buffers_reuse_coalesced_storage_after_drop() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let domain = domain(device.clone(), 1);
    let a = domain.upload(&[0x11; 256]).unwrap();
    let b = domain.upload(&[0x22; 256]).unwrap();
    let one_block = device.memory_stats();
    assert_eq!(one_block.blocks, 1);
    assert_eq!(one_block.physical_bytes, 1 << 20);
    drop((a, b));
    assert_eq!(device.memory_stats(), one_block);
    // Both holes and the untouched tail must coalesce into the same physical block.
    let whole = domain.upload(&[0x44; 1_000_000]).unwrap();
    assert_eq!(device.memory_stats(), one_block);
    // The resource keeps the pool, and with it the block, after its domain drops.
    drop(domain);
    assert_eq!(device.memory_stats(), one_block);
    drop(whole);
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan, automatic block alignment no larger than 1 MiB and Khronos validation"]
fn domains_keep_independent_owners_and_release_empty_blocks() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let left = domain(device.clone(), 0);
    let right = domain(device.clone(), 0);
    let a = left.upload(&[7; 256]).unwrap();
    let b = right.upload(&[9; 256]).unwrap();
    assert_eq!(device.memory_stats().blocks, 2, "one block per domain");
    assert!(left.upload(&[]).is_err());
    drop(a);
    assert_eq!(device.memory_stats().blocks, 1);
    drop((b, left, right));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires Vulkan, automatic block alignment no larger than 1 MiB and Khronos validation"]
fn configured_empty_retention_drives_real_buffer_reuse() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let domain = domain(device.clone(), 1);
    let a = domain.upload(&[5; 256]).unwrap();
    let b = domain.upload(&[6; 256]).unwrap();
    assert_eq!(device.memory_stats().blocks, 1);
    drop((a, b));
    assert_eq!(device.memory_stats().blocks, 1, "the empty block is kept");
    let c = domain.upload(&[8; 8192]).unwrap();
    assert_eq!(device.memory_stats().blocks, 1);
    drop((c, domain));
    assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
