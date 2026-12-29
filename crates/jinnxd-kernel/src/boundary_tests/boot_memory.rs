use super::common;
use crate::{
    BootSharedMemory, KernelError, MemoryPools, MemoryRegion, MemoryRegionConfig,
    MemoryRetirementOwner, Permission, PreparationError,
};
use jinnxd_memory::GuestMemory;

#[test]
fn boot_storage_uses_fixed_ranges_without_regional_allocation() {
    let pools = MemoryPools::new(std::array::from_fn(|index| MemoryRegionConfig {
        address: 0x90000000 + index as u64 * 0x10000000,
        size: 0x2000000,
    }))
    .unwrap();
    let region = pools
        .region_info(MemoryRegion::SystemNonSecure as usize)
        .unwrap();
    let boot = BootSharedMemory::new(&pools, &MemoryRetirementOwner::new()).unwrap();
    let mut offset = 0;
    for (pages, size) in [
        (boot.hid.pages(), 0x40000),
        (boot.font.pages(), 0x1100000),
        (boot.infrared.pages(), 0x8000),
        (boot.time.pages(), 0x1000),
        (boot.capture.pages(), 0x384000),
    ] {
        assert_eq!(pages.size(), size);
        assert_eq!(pages.physical_address(0), Some(region.address + offset));
        offset += size;
    }
    assert_eq!(pools.region_info(3).unwrap().free_pages, region.free_pages);
    assert!(boot.capture.creator().is_none());
    assert_eq!(boot.capture.address(), 0);
    assert_eq!(boot.capture.size(), 0);
    assert_eq!(boot.capture.permission(), Permission::ReadWrite);

    let first = common::loaded();
    let second = common::loaded();
    let first_address = first.layout().stack.start + 0x10000;
    let second_address = second.layout().stack.start + 0x10000;
    for (memory, address, pid) in [(&first, first_address, 1), (&second, second_address, 2)] {
        boot.hid
            .map(
                &memory.retained_owner(),
                address,
                0x40000,
                pid,
                Permission::Read,
            )
            .unwrap();
        assert!(matches!(
            boot.hid.map(
                &memory.retained_owner(),
                address + 0x40000,
                0x40000,
                pid,
                Permission::ReadWrite
            ),
            Err(PreparationError::Kernel(KernelError::InvalidPermission))
        ));
    }
    boot.hid.pages().write(0x1000, b"input").unwrap();
    for (memory, address) in [(&first, first_address), (&second, second_address)] {
        let mut bytes = [0; 5];
        memory.read(address + 0x1000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"input");
    }
    assert_eq!(pools.region_info(3).unwrap().free_pages, region.free_pages);
}
