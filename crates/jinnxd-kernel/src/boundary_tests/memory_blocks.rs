use super::common;
use super::test_kernel;
use crate::{
    KernelError, MemoryBlockSlab, MemoryPools, MemoryRegionConfig, PageState, Permission,
    PreparationError, Resource, ResourceLimit,
};
use std::sync::Arc;

#[test]
fn shared_count_tracks_mutations_past_process_destruction() {
    let slab = MemoryBlockSlab::new(64);
    let first = common::loaded_with_owners(None, slab.clone());
    let second = common::loaded_with_owners(None, slab.clone());
    let initial = first.policy_block_count() + second.policy_block_count() - 2;
    assert_eq!(slab.count(), initial as i32);
    first.set_heap_capacity(0x10000);
    first.set_heap_size(0x1000).unwrap();
    assert_eq!(slab.count(), initial as i32 + 2);
    first.set_heap_size(0).unwrap();
    assert_eq!(slab.count(), initial as i32);
    drop(first);
    drop(second);
    assert_eq!(slab.count(), initial as i32);
}

#[test]
fn permission_admission_failure_keeps_prior_block_count() {
    let slab = MemoryBlockSlab::new(3);
    let input = common::input();
    let mut initialization = input
        .create_address_space(None)
        .unwrap()
        .initialize_memory_with_context_ids(Some(slab.clone()), &crate::KernelContextIds::new())
        .unwrap();
    initialization
        .initialize_capabilities(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ))
        .unwrap();
    let owner = initialization.memory().retained_owner();
    let entry = initialization.memory().entrypoint();
    assert!(matches!(
        initialization.load_modules(),
        Err(PreparationError::Kernel(KernelError::OutOfResource))
    ));
    assert_eq!(slab.count(), 2);
    assert_eq!(
        owner.query_memory(entry).unwrap().permission,
        Permission::None
    );
    assert_eq!(slab.count(), 2);
}

#[test]
fn exhausted_slab_keeps_noop_permissions_and_pool_error_order() {
    let initial = common::loaded().policy_block_count() as u64 - 1;
    let slab = MemoryBlockSlab::new(initial + 2);
    let pools = MemoryPools::new(std::array::from_fn(|index| MemoryRegionConfig {
        address: 0x90000000 + index as u64 * 0x10000000,
        size: 0x4000,
    }))
    .unwrap();
    let process = common::loaded_with_owners(Some(pools.clone()), slab.clone());
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x10000).unwrap();
    process.bind_resource_limit(limit.clone()).unwrap();
    process.set_heap_capacity(0x10000);
    process.set_heap_size(0x1000).unwrap();
    assert_eq!(slab.count(), initial as i32 + 2);
    process
        .set_process_memory_permission(process.entrypoint(), 0x1000, Permission::ReadExecute)
        .unwrap();
    assert!(matches!(
        process.set_process_memory_permission(process.entrypoint(), 0x1000, Permission::Read),
        Err(PreparationError::Kernel(KernelError::OutOfResource))
    ));
    assert!(matches!(
        process.set_heap_size(0x2000),
        Err(PreparationError::Kernel(KernelError::OutOfMemory))
    ));
    assert_eq!(limit.values(Resource::Memory).current, 0x1000);
    assert_eq!(limit.values(Resource::Memory).peak, 0x2000);
    assert_eq!(pools.region_info(0).unwrap().free_pages, 0);
    assert!(matches!(
        process.set_heap_size(0),
        Err(PreparationError::Kernel(KernelError::OutOfResource))
    ));
    assert!(matches!(
        process.set_heap_size(0x1000),
        Err(PreparationError::Kernel(KernelError::OutOfResource))
    ));
    assert_eq!(process.heap_size(), 0x1000);
}

#[test]
fn code_unmap_capacity_failure_keeps_policy_after_retirement() {
    let initial = common::loaded().policy_block_count() as u64 - 1;
    let slab = MemoryBlockSlab::new(initial + 6);
    let process = common::loaded_with_owners(None, slab.clone());
    process.set_heap_capacity(0x10000);
    let heap = process.set_heap_size(0x2000).unwrap();
    let destination = process.layout().stack.start + 0x10000;
    process
        .map_process_code_memory(destination, heap, 0x1000)
        .unwrap();
    assert!(process.resolve_pages(destination, 0x1000).is_ok());
    assert!(matches!(
        process.unmap_process_code_memory(destination, heap, 0x1000),
        Err(PreparationError::Kernel(KernelError::OutOfResource))
    ));
    assert!(process.resolve_pages(destination, 0x1000).is_err());
    assert_eq!(
        process.query_memory(destination).unwrap().state,
        PageState::ModCodeStatic
    );
    assert_eq!(process.query_memory(heap).unwrap().attribute, 1);
    assert_eq!(slab.count(), initial as i32 + 5);
}
