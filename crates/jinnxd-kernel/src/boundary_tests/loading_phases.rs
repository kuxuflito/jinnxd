use super::common;
use crate::{
    KernelError, MemoryBlockSlab, MemoryPools, MemoryRegion, MemoryRegionConfig, PageState,
    Permission, PreparationError,
};
fn pools() -> std::sync::Arc<MemoryPools> {
    MemoryPools::new(std::array::from_fn(|index| MemoryRegionConfig {
        address: 0x90000000 + index as u64 * 0x10000000,
        size: 0x10000,
    }))
    .unwrap()
}
#[test]
fn code_map_caps_tls_and_permissions_are_distinct_phases() {
    let entry = 0x8500000;
    let input = common::input();
    let pools = pools();
    let slab = MemoryBlockSlab::new(16);
    let address_space = input.create_address_space(Some(pools.clone())).unwrap();
    let cpu_memory = address_space.cpu_memory();
    assert!(cpu_memory.fetch_word(entry).is_err());
    assert_eq!(
        pools
            .region_info(MemoryRegion::Application as usize)
            .unwrap()
            .free_pages,
        16
    );
    let mut initialization = address_space
        .initialize_memory_with_context_ids(Some(slab.clone()), &crate::KernelContextIds::new())
        .unwrap();
    let memory = initialization.memory();
    assert_eq!(
        memory.query_memory(entry).unwrap().permission,
        Permission::None
    );
    assert_eq!(slab.count(), 2);
    initialization
        .initialize_capabilities(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ))
        .unwrap();
    let tls = initialization
        .memory()
        .allocate_pages(
            initialization.memory().layout().tls_io.clone(),
            4096,
            PageState::ThreadLocal,
            Permission::ReadWrite,
        )
        .unwrap();
    let memory = initialization.load_modules().unwrap();
    assert_eq!(
        memory.query_memory(tls).unwrap().state,
        PageState::ThreadLocal
    );
    assert_eq!(cpu_memory.fetch_word(entry).unwrap(), 0xd503201f);
    assert_eq!(
        memory.query_memory(entry).unwrap().permission,
        Permission::ReadExecute
    );
    assert_eq!(
        memory.query_memory(entry + 4096).unwrap().permission,
        Permission::Read
    );
}
#[test]
fn block_initialization_failure_allocates_no_application_code() {
    let input = common::input();
    let pools = pools();
    assert!(matches!(
        input
            .create_address_space(Some(pools.clone()))
            .and_then(|space| space.initialize_memory_with_context_ids(
                Some(MemoryBlockSlab::new(0)),
                &crate::KernelContextIds::new()
            )),
        Err(PreparationError::Kernel(KernelError::OutOfResource))
    ));
    assert_eq!(pools.region_info(0).unwrap().free_pages, 16);
}
