use super::common;
use super::test_kernel;
use crate::{
    MemoryPools, MemoryRegion, MemoryRegionConfig, PageState, Permission, PreparationError,
};
use jinnxd_memory::GuestMemory;
use std::sync::Arc;
fn pools(pages: u64) -> Arc<MemoryPools> {
    MemoryPools::new(std::array::from_fn(|i| MemoryRegionConfig {
        address: 0x90000000 + i as u64 * 0x10000000,
        size: pages * 0x1000,
    }))
    .unwrap()
}
#[test]
fn mapping_refs_release_explicitly_and_process_keeps_pool_usage() {
    let pools = pools(32);
    let process = common::loaded_in_pool(pools.clone());
    assert_eq!(pools.region_info(0).unwrap().free_pages, 29);
    process.set_heap_capacity(0x10000);
    let heap = process.set_heap_size(0x3000).unwrap();
    assert_eq!(pools.region_info(0).unwrap().free_pages, 26);
    process.write(heap, &[0x31]).unwrap();
    let pages = process.resolve_pages(heap, 0x1000).unwrap();
    let alias = process.layout().stack.start + 0x10000;
    process
        .map_pages(alias, &pages, PageState::Stack, Permission::ReadWrite)
        .unwrap();
    process.set_heap_size(0).unwrap();
    assert_eq!(pools.region_info(0).unwrap().free_pages, 28);
    let mut byte = [0];
    process.read(alias, &mut byte).unwrap();
    assert_eq!(byte, [0x31]);
    process
        .unmap_pages(alias, &pages, PageState::Stack)
        .unwrap();
    assert_eq!(pools.region_info(0).unwrap().free_pages, 29);
    drop(pages);
    assert_eq!(pools.region_info(0).unwrap().free_pages, 29);
    let retained = process.retained_owner();
    drop(process);
    assert_eq!(pools.region_info(0).unwrap().free_pages, 29);
    drop(retained);
    assert_eq!(pools.region_info(0).unwrap().free_pages, 29);
}

#[test]
fn application_code_unmap_releases_its_only_physical_reference() {
    let pools = pools(32);
    let process = common::loaded_in_pool(pools.clone());
    let text = process.resolve_pages(process.entrypoint(), 0x1000).unwrap();
    process
        .unmap_pages(process.entrypoint(), &text, PageState::CodeStatic)
        .unwrap();
    assert_eq!(pools.region_info(0).unwrap().free_pages, 30);
    assert!(process.fetch_word(process.entrypoint()).is_err());
}

#[test]
fn final_owner_keeps_charges_and_signal_exit_releases_them() {
    use crate::{Resource, ResourceLimit};
    for signal_exit in [false, true] {
        let process = common::loaded();
        let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
        limit.set_limit(Resource::Memory, 0x10000).unwrap();
        process.bind_resource_limit(limit.clone()).unwrap();
        process
            .retain_reservation(limit.reserve(Resource::Memory, 0x3000).unwrap())
            .unwrap();
        process.set_heap_capacity(0x10000);
        process.set_heap_size(0x2000).unwrap();
        process
            .map_physical_memory(process.layout().alias.start + 0x10000, 0x1000)
            .unwrap();
        process.set_heap_size(0x1000).unwrap();
        assert_eq!(limit.values(Resource::Memory).current, 0x5000);
        if signal_exit {
            process.release_process_reservations();
        }
        drop(process);
        let values = limit.values(Resource::Memory);
        let expected = if signal_exit { 0 } else { 0x5000 };
        assert_eq!(values.current, expected);
        assert_eq!(values.available_current, expected);
        assert_eq!(values.peak, 0x6000);
    }
}
#[test]
fn exhaustion_keeps_mappings_and_partial_retirement_reuses_page() {
    let pools = pools(7);
    let process = common::loaded_in_pool(pools.clone());
    process.set_heap_capacity(0x10000);
    let heap = process.set_heap_size(0x3000).unwrap();
    let freed = process
        .resolve_pages(heap + 0x2000, 0x1000)
        .unwrap()
        .physical_address(0)
        .unwrap();
    process.write(heap, &[0x7d]).unwrap();
    assert!(process.set_heap_size(0x5000).is_err());
    assert_eq!(pools.region_info(0).unwrap().free_pages, 1);
    assert_eq!(process.heap_size(), 0x3000);
    process.set_heap_size(0x2000).unwrap();
    assert_eq!(pools.region_info(0).unwrap().free_pages, 2);
    let pages = pools.allocate(MemoryRegion::Application, 1).unwrap();
    assert_eq!(pages.physical_address(0), Some(freed));
    let mut byte = [0];
    process.read(heap, &mut byte).unwrap();
    assert_eq!(byte, [0x7d]);
}
#[test]
fn application_code_allocation_failure_keeps_free_pool_pages() {
    let pools = pools(2);
    let input = common::input();
    assert!(matches!(
        input
            .create_address_space(Some(pools.clone()))
            .and_then(|space| space.initialize_memory_with_context_ids(
                Some(crate::MemoryBlockSlab::new(64)),
                &crate::KernelContextIds::new()
            )),
        Err(crate::PreparationError::Kernel(
            crate::KernelError::OutOfMemory
        ))
    ));
    assert_eq!(pools.region_info(0).unwrap().free_pages, 2);
}

#[test]
fn thread_local_pages_use_separate_slab() {
    let pools = pools(8);
    let process = common::loaded_in_pool(pools.clone());
    let address = process
        .allocate_pages(
            process.layout().tls_io.clone(),
            0x1000,
            PageState::ThreadLocal,
            Permission::ReadWrite,
        )
        .unwrap();
    assert_eq!(pools.region_info(0).unwrap().free_pages, 5);
    let physical = process
        .resolve_pages(address, 0x1000)
        .unwrap()
        .physical_address(0)
        .unwrap();
    assert!((0x800e5000..0x804c3000).contains(&physical));
    process.write(address, &[0x7a; 0x1000]).unwrap();
    process
        .free_pages(address, 0x1000, PageState::ThreadLocal)
        .unwrap();
    let reused = process
        .allocate_pages(
            process.layout().tls_io.clone(),
            0x1000,
            PageState::ThreadLocal,
            Permission::ReadWrite,
        )
        .unwrap();
    assert_eq!(
        process
            .resolve_pages(reused, 0x1000)
            .unwrap()
            .physical_address(0),
        Some(physical)
    );
    let mut contents = [0xff; 0x1000];
    process.read(reused, &mut contents).unwrap();
    assert_eq!(contents, [0; 0x1000]);
    process
        .free_pages(reused, 0x1000, PageState::ThreadLocal)
        .unwrap();
}

#[test]
fn region_allocation_uses_block_classes_and_coalesces_frees() {
    let pools = pools(0x4000);
    let total = pools.region_info(0).unwrap().free_pages;
    let a = pools.allocate(MemoryRegion::Application, 16).unwrap();
    let b = pools.allocate(MemoryRegion::Application, 512).unwrap();
    let c = pools.allocate(MemoryRegion::Application, 1024).unwrap();
    let d = pools.allocate(MemoryRegion::Application, 8192).unwrap();
    let e = pools.allocate(MemoryRegion::Application, 1).unwrap();
    assert_eq!(a.physical_address(0), Some(0x90000000));
    assert_eq!(b.physical_address(0), Some(0x90200000));
    assert_eq!(c.physical_address(0), Some(0x90400000));
    assert_eq!(d.physical_address(0), Some(0x92000000));
    assert_eq!(e.physical_address(0), Some(0x90010000));
    assert_eq!(
        pools.region_info(0).unwrap().free_pages,
        total - 16 - 512 - 1024 - 8192 - 1
    );
    drop((a, b, c, d, e));
    assert_eq!(pools.region_info(0).unwrap().free_pages, total);
    assert_eq!(
        pools
            .allocate(MemoryRegion::Application, 8192)
            .unwrap()
            .physical_address(0),
        Some(0x90000000)
    );
}
#[test]
fn unaligned_regions_keep_pages_within_bounds() {
    let configs = std::array::from_fn(|i| MemoryRegionConfig {
        address: 0x90001000 + i as u64 * 0x100000,
        size: 37 * 0x1000,
    });
    let pools = MemoryPools::new(configs).unwrap();
    let pages = pools.allocate(MemoryRegion::Application, 37).unwrap();
    for offset in (0..pages.size()).step_by(0x1000) {
        assert!(
            (configs[0].address..configs[0].address + configs[0].size)
                .contains(&pages.physical_address(offset).unwrap())
        );
    }
    assert_eq!(pools.region_info(0).unwrap().free_pages, 0);
    assert!(pools.allocate(MemoryRegion::Application, 1).is_err());
    drop(pages);
    assert_eq!(pools.region_info(0).unwrap().free_pages, 37);
}

#[test]
fn large_regions_keep_sparse_backing_and_exact_counts() {
    let configs = std::array::from_fn(|i| MemoryRegionConfig {
        address: 0x100000000 + i as u64 * 0x100000000,
        size: 0x80000000,
    });
    let pools = MemoryPools::new(configs).unwrap();
    let half_gib = pools.allocate(MemoryRegion::Application, 131072).unwrap();
    let gib = pools.allocate(MemoryRegion::Application, 262144).unwrap();
    assert_eq!(half_gib.physical_address(0), Some(0x100000000));
    assert_eq!(gib.physical_address(0), Some(0x140000000));
    assert_eq!(pools.region_info(0).unwrap().free_pages, 131072);
    assert!(pools.allocate(MemoryRegion::Application, 131073).is_err());
    drop((half_gib, gib));
    assert_eq!(pools.region_info(0).unwrap().free_pages, 524288);
}

#[test]
fn fixed_physical_commit_does_not_consume_allocation_bits() {
    let pools = pools(8);
    let region = pools.region_info(3).unwrap();
    let fixed = pools.describe_physical(region.address, 0x1000).unwrap();
    assert_eq!(fixed.physical_address(0), Some(region.address));
    assert_eq!(pools.region_info(3).unwrap().free_pages, 8);
    fixed.write(0, b"fixed").unwrap();
    let allocated = pools.allocate(MemoryRegion::SystemNonSecure, 1).unwrap();
    assert_eq!(allocated.physical_address(0), Some(region.address));
    allocated.write(0, b"alias").unwrap();
    let mut bytes = [0; 5];
    fixed.read(0, &mut bytes).unwrap();
    assert_eq!(&bytes, b"alias");
    drop(allocated);
    assert_eq!(pools.region_info(3).unwrap().free_pages, 8);
    drop(fixed);
    assert_eq!(pools.region_info(3).unwrap().free_pages, 8);
}

#[test]
fn a_region_overlapping_the_tls_slab_is_rejected() {
    // The TLS slab occupies 0x800e5000..0x804c3000 of the same DRAM object.
    let mut configs: [MemoryRegionConfig; 4] = std::array::from_fn(|i| MemoryRegionConfig {
        address: 0x90000000 + i as u64 * 0x1000000,
        size: 0x10000,
    });
    configs[3] = MemoryRegionConfig {
        address: 0x804c2000,
        size: 0x2000,
    };
    assert!(matches!(
        MemoryPools::new(configs),
        Err(PreparationError::Kernel(
            crate::KernelError::InvalidMemoryRange
        ))
    ));
    configs[3].address = 0x804c3000;
    MemoryPools::new(configs).unwrap();
}
