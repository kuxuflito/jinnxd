use super::common;
use super::region_queries::RegionQueries;
use super::test_kernel;
use crate::{
    KernelError, KernelReference, KernelRetirementFault, MemoryPages, Permission, PreparationError,
    Resource, ResourceLimit,
};
use common::{loaded, loaded_in_pool};
use jinnxd_memory::GuestMemory;
use std::sync::Arc;
fn retire_raw<T: crate::CountedObject>(object: Arc<T>) -> crate::RetirementResult {
    crate::release_raw(object, &crate::RetirementContext::native())
}
fn memory_fault(fault: KernelRetirementFault) -> crate::MemoryRetirementFault {
    let KernelRetirementFault::Memory(fault) = fault else {
        panic!("expected memory fault");
    };
    fault
}
#[test]
fn transfer_object_alias_lifetime_restores_source_and_charge() {
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x10000).unwrap();
    limit.set_limit(Resource::TransferMemory, 1).unwrap();
    let source = loaded();
    source.bind_resource_limit(limit.clone()).unwrap();
    source.set_heap_capacity(0x10000);
    let heap = source.set_heap_size(0x1000).unwrap();
    source.write(heap, b"source").unwrap();
    let creator = source.retained_owner();
    let transfer = Arc::new(
        crate::TransferMemory::new(creator.clone(), heap, 0x1000, Permission::None).unwrap(),
    );
    assert_eq!(
        creator.query_memory(heap).unwrap().permission,
        Permission::ReadWrite
    );
    assert_eq!(creator.query_memory(heap).unwrap().attribute, 1);
    let target = loaded();
    let address = target.layout().stack.start + 0x10000;
    let receiver = target.retained_owner();
    transfer
        .map(&receiver, address, 0x1000, Permission::None)
        .unwrap();
    receiver.write(address, b"shared").unwrap();
    assert!(matches!(
        transfer.map(&receiver, address + 0x1000, 0x1000, Permission::None),
        Err(PreparationError::Kernel(KernelError::InvalidState))
    ));
    transfer.unmap(&receiver, address, 0x1000).unwrap();
    drop(source);
    assert_eq!(limit.values(Resource::TransferMemory).current, 1);
    retire_raw(transfer.clone()).unwrap();
    drop(transfer);
    assert_eq!(creator.query_memory(heap).unwrap().attribute, 0);
    assert_eq!(limit.values(Resource::TransferMemory).current, 0);
    let mut bytes = [0; 6];
    creator.read(heap, &mut bytes).unwrap();
    assert_eq!(&bytes, b"shared");
    drop(creator);
    // Final process destruction does not release the remaining heap charge.
    assert_eq!(limit.values(Resource::Memory).current, 0x1000);
}
#[test]
fn shared_and_code_objects_preserve_aliases_and_unborrow() {
    let source = loaded();
    source.set_heap_capacity(0x10000);
    let heap = source.set_heap_size(0x1000).unwrap();
    let owner = source.retained_owner();
    let code = Arc::new(crate::CodeMemory::new(owner.clone(), heap, 0x1000).unwrap());
    let mut initial = [0; 4];
    owner.read(heap, &mut initial).unwrap();
    assert_eq!(initial, [255; 4]);
    let writable = source.layout().stack.start + 0x30000;
    code.map(&owner, writable, 0x1000, Permission::None)
        .unwrap();
    owner.write(writable, &0xd503201fu32.to_le_bytes()).unwrap();
    let executable = writable + 0x10000;
    code.map_to_owner(executable, 0x1000, Permission::ReadExecute)
        .unwrap();
    assert_eq!(owner.fetch_word(executable).unwrap(), 0xd503201f);
    code.unmap(&owner, writable, 0x1000).unwrap();
    code.unmap_from_owner(executable, 0x1000).unwrap();
    retire_raw(code.clone()).unwrap();
    drop(code);
    assert_eq!(owner.query_memory(heap).unwrap().attribute, 0);
    let pages = MemoryPages::new(0x1000).unwrap();
    let shared = crate::SharedMemory::new(pages, 1, Permission::ReadWrite, Permission::Read);
    assert!(matches!(
        shared.map(&owner, writable, 0x1000, 2, Permission::ReadWrite),
        Err(PreparationError::Kernel(KernelError::InvalidPermission))
    ));
    shared
        .map(&owner, writable, 0x1000, 1, Permission::ReadWrite)
        .unwrap();
    shared
        .map(&owner, executable, 0x1000, 2, Permission::Read)
        .unwrap();
    owner.write(writable, b"shared").unwrap();
    let mut bytes = [0; 6];
    owner.read(executable, &mut bytes).unwrap();
    assert_eq!(&bytes, b"shared");
    shared.unmap(&owner, writable, 0x1000).unwrap();
    shared.unmap(&owner, executable, 0x1000).unwrap();
}

#[test]
fn transfer_retirement_keeps_borrow_and_target_pool_lease() {
    let configs = std::array::from_fn(|i| crate::MemoryRegionConfig {
        address: 0x90000000 + i as u64 * 0x1000000,
        size: 16 * 0x1000,
    });
    let pools = crate::MemoryPools::new(configs).unwrap();
    let source = loaded_in_pool(pools.clone());
    let creator = source.retained_owner();
    source.set_heap_capacity(0x10000);
    let heap = source.set_heap_size(0x1000).unwrap();
    let transfer = Arc::new(
        crate::TransferMemory::new(creator.clone(), heap, 0x1000, Permission::None).unwrap(),
    );
    let target = loaded();
    let receiver = target.retained_owner();
    let address = target.layout().stack.start + 0x10000;
    transfer
        .map(&receiver, address, 0x1000, Permission::None)
        .unwrap();
    transfer.pages().write(0, b"held").unwrap();
    retire_raw(transfer.clone()).unwrap();
    drop(transfer);
    assert_eq!(creator.query_memory(heap).unwrap().attribute, 1);
    drop((creator, source));
    assert_eq!(pools.region_info(0).unwrap().free_pages, 12);
    let mut bytes = [0; 4];
    receiver.read(address, &mut bytes).unwrap();
    assert_eq!(&bytes, b"held");
    drop((receiver, target));
    assert_eq!(pools.region_info(0).unwrap().free_pages, 12);
}

#[test]
fn unwind_retirement_keeps_backing_without_kernel_release() {
    let source = loaded();
    let memory_retirement_owner = crate::MemoryRetirementOwner::new();
    source.bind_retirement_owner(&memory_retirement_owner);
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x10000).unwrap();
    limit.set_limit(Resource::TransferMemory, 1).unwrap();
    source.bind_resource_limit(limit.clone()).unwrap();
    source.set_heap_capacity(0x10000);
    let heap = source.set_heap_size(0x1000).unwrap();
    let transfer = Arc::new(
        crate::TransferMemory::new(source.retained_owner(), heap, 0x1000, Permission::None)
            .unwrap(),
    );
    let weak_transfer = Arc::downgrade(&transfer);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _transfer = KernelReference::initial(transfer.clone());
        source.set_heap_size(0).unwrap();
        panic!("host caller failed");
    }));
    assert!(outcome.is_err());
    assert_eq!(
        crate::CountedObject::references(transfer.as_ref()).count(),
        1
    );
    assert_eq!(limit.values(Resource::TransferMemory).current, 1);
    let retirement_owner = memory_retirement_owner.retirement_owner();
    drop((source, transfer));
    assert!(weak_transfer.upgrade().is_some());
    retirement_owner.seal_and_drain_backing();
    assert!(weak_transfer.upgrade().is_none());
    assert_eq!(limit.values(Resource::TransferMemory).current, 1);
    memory_retirement_owner.seal_and_drain();
    assert_eq!(limit.values(Resource::TransferMemory).current, 1);
}

#[test]
fn code_retirement_releases_creator_despite_raw_backing() {
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let input = crate::ProcessMemoryInput::hosted_service(
        b"memory-owner",
        crate::PreparationOptions::default(),
    )
    .unwrap();
    let process = registry.create_hosted(input).unwrap();
    let creator = process.identity();
    let memory = creator.resources.memory.clone();
    memory.set_heap_capacity(0x1000);
    let heap = memory.set_heap_size(0x1000).unwrap();
    let code = Arc::new(crate::CodeMemory::new(memory.clone(), heap, 0x1000).unwrap());
    let raw_backing = code.clone();
    assert_eq!(
        crate::CountedObject::references(creator.as_ref()).count(),
        2
    );
    assert_eq!(memory.query_memory(heap).unwrap().attribute & 1, 1);
    // The loader's initial owner remains until an explicit raw release.
    crate::release_raw(creator.clone(), &crate::RetirementContext::native()).unwrap();
    assert_eq!(
        crate::CountedObject::references(creator.as_ref()).count(),
        1
    );
    assert!(matches!(
        KernelReference::initial(code)
            .release(&crate::RetirementContext::native())
            .unwrap(),
        ()
    ));
    assert_eq!(
        crate::CountedObject::references(creator.as_ref()).count(),
        0
    );
    assert_eq!(
        crate::CountedObject::references(raw_backing.as_ref()).count(),
        0
    );
    assert_eq!(memory.query_memory(heap).unwrap().attribute & 1, 0);
    let mut bytes = [0; 4];
    memory.read(heap, &mut bytes).unwrap();
    assert_eq!(bytes, [0xff; 4]);
    assert_eq!(
        registry
            .kernel
            .resource_limit
            .values(Resource::Memory)
            .current,
        0x62000
    );
}

#[test]
fn shared_allocation_survives_handle_close_and_alias_unmap() {
    let pools = crate::MemoryPools::new(std::array::from_fn(|i| crate::MemoryRegionConfig {
        address: 0x90000000 + i as u64 * 0x1000000,
        size: 16 * 0x1000,
    }))
    .unwrap();
    let pages = pools.allocate(crate::MemoryRegion::Application, 1).unwrap();
    let shared = crate::SharedMemory::new(pages, 1, Permission::ReadWrite, Permission::Read);
    let target = loaded();
    let memory = target.retained_owner();
    let address = target.layout().stack.start + 0x10000;
    shared
        .map(&memory, address, 0x1000, 1, Permission::ReadWrite)
        .unwrap();
    let descriptor = shared.pages().clone();
    drop(shared);
    assert_eq!(pools.region_info(0).unwrap().free_pages, 15);
    memory
        .unmap_pages(address, &descriptor, crate::PageState::SharedMemory)
        .unwrap();
    drop(descriptor);
    assert_eq!(pools.region_info(0).unwrap().free_pages, 15);
}

#[test]
fn raw_code_maps_floored_backing_and_preserves_kernel_query_gap() {
    use jinnxd_memory::{GuestMemory, GuestMemoryError};
    let source = loaded();
    source.set_heap_capacity(0x10000);
    let heap = source.set_heap_size(0x1000).unwrap();
    let memory = source.retained_owner();
    let code = Arc::new(crate::CodeMemory::new(memory.clone(), heap, 0x1000).unwrap());
    let outside = source.layout().address_space.end - 1;
    assert!(matches!(
        code.map(&memory, outside, 0x1000, Permission::None),
        Err(PreparationError::Kernel(KernelError::InvalidMemoryState))
    ));
    let raw = source.layout().stack.start + 0x10001;
    code.map(&memory, raw, 1, Permission::None).unwrap();
    assert!(matches!(memory.query_memory(raw - 1),
        Err(PreparationError::MissingMemoryBlock { address }) if address == raw - 1));
    assert!(
        matches!(memory.allocate_pages(raw - 1..raw - 1 + 0x10000, 0x1000,
        crate::PageState::Stack, Permission::ReadWrite),
        Err(PreparationError::MissingMemoryBlock { address }) if address == raw - 1)
    );
    let block = memory.query_memory(raw).unwrap();
    assert_eq!(block.range.start, raw);
    assert_eq!(block.size(), 0x1000);
    assert_eq!(block.state, crate::PageState::CodeWritable);
    let mut bytes = [0; 8];
    memory.read(raw - 1, &mut bytes).unwrap();
    assert_eq!(bytes, [0xff; 8]);
    assert!(matches!(
        memory.read(raw + 0xfff, &mut [0; 1]),
        Err(GuestMemoryError::Unmapped { .. })
    ));
    assert!(matches!(
        code.unmap(&memory, raw, 0x1000),
        Err(PreparationError::Kernel(KernelError::InvalidMemoryRange))
    ));
    assert!(matches!(
        source.set_heap_size(0),
        Err(PreparationError::Kernel(KernelError::InvalidMemoryState))
    ));
    KernelReference::initial(code)
        .release(&crate::RetirementContext::native())
        .unwrap();
    memory.read(raw - 1, &mut bytes).unwrap();
    assert_eq!(bytes, [0xff; 8]);
}

// The capture storage's transfer memory has no creator, so its destruction
// faults; two threads racing to drop its last references see that fault once.
#[test]
fn concurrent_final_refs_report_one_retirement_fault() {
    let pools = crate::MemoryPools::new(std::array::from_fn(|i| crate::MemoryRegionConfig {
        address: 0x90000000 + i as u64 * 0x1000000,
        size: 8 * 0x1000,
    }))
    .unwrap();
    let physical = pools.region_info(3).unwrap().address;
    let object = Arc::new(crate::TransferMemory::from_storage(
        pools.describe_physical(physical, 0x1000).unwrap(),
        crate::MemoryRetirementOwner::new(),
    ));
    let first = KernelReference::initial(object.clone());
    let second = KernelReference::retain(object.clone());
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let workers: Vec<_> = [first, second]
        .into_iter()
        .map(|object| {
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                object.release(&crate::RetirementContext::native())
            })
        })
        .collect();
    let faults: Vec<_> = workers
        .into_iter()
        .filter_map(|worker| worker.join().unwrap().err())
        .collect();
    assert_eq!(faults.len(), 1);
}

#[test]
fn fixed_shared_alias_preserves_unallocated_bitmap() {
    let pools = crate::MemoryPools::new(std::array::from_fn(|i| crate::MemoryRegionConfig {
        address: 0x90000000 + i as u64 * 0x1000000,
        size: 8 * 0x1000,
    }))
    .unwrap();
    let physical = pools.region_info(3).unwrap().address;
    let pages = pools.describe_physical(physical, 0x1000).unwrap();
    let shared = crate::SharedMemory::new(pages, 0, Permission::None, Permission::Read);
    let target = loaded();
    let memory = target.retained_owner();
    let address = target.layout().stack.start + 0x10000;
    shared
        .map(&memory, address, 0x1000, 1, Permission::Read)
        .unwrap();
    assert_eq!(pools.region_info(3).unwrap().free_pages, 8);
    shared.pages().write(0, b"NV").unwrap();
    let mut bytes = [0; 2];
    memory.read(address, &mut bytes).unwrap();
    assert_eq!(&bytes, b"NV");
    shared.unmap(&memory, address, 0x1000).unwrap();
    // Fixed physical-address lists never remove these bitmap bits; unmapping counts
    // that reach zero still return the page and increment the free count.
    assert_eq!(pools.region_info(3).unwrap().free_pages, 9);
    drop(shared);
    assert_eq!(pools.region_info(3).unwrap().free_pages, 9);
}

#[test]
fn storage_transfer_keeps_missing_creator_destruction_fault() {
    for unmap_before_close in [false, true] {
        let pools = crate::MemoryPools::new(std::array::from_fn(|i| crate::MemoryRegionConfig {
            address: 0x90000000 + i as u64 * 0x1000000,
            size: 8 * 0x1000,
        }))
        .unwrap();
        let physical = pools.region_info(3).unwrap().address;
        let owner = crate::MemoryRetirementOwner::new();
        let transfer = Arc::new(crate::TransferMemory::from_storage(
            pools.describe_physical(physical, 0x1000).unwrap(),
            owner.clone(),
        ));
        assert!(transfer.creator().is_none());
        assert_eq!(transfer.address(), 0);
        assert_eq!(transfer.size(), 0);
        assert_eq!(transfer.permission(), Permission::ReadWrite);
        let target = loaded();
        let memory = target.retained_owner();
        let address = target.layout().stack.start + 0x10000;
        transfer
            .map(&memory, address, 0x1000, Permission::ReadWrite)
            .unwrap();
        memory.write(address, b"capture").unwrap();
        if unmap_before_close {
            transfer.unmap(&memory, address, 0x1000).unwrap();
        }
        let fault = memory_fault(
            KernelReference::initial(transfer)
                .release(&crate::RetirementContext::native())
                .err()
                .unwrap(),
        );
        assert_eq!(fault.size, 0);
        assert!(matches!(fault.error, PreparationError::MissingMemoryOwner));
    }
}

/// Catches a service write through a shared-memory object that bypasses
/// tracking: cached GPU copies and watches of every mapping must see it as
/// a CPU write there.
#[test]
fn shared_memory_write_marks_tracking_at_each_mapping() {
    let pools = crate::MemoryPools::new(std::array::from_fn(|i| crate::MemoryRegionConfig {
        address: 0x90000000 + i as u64 * 0x1000000,
        size: 16 * 0x1000,
    }))
    .unwrap();
    let pages = pools.allocate(crate::MemoryRegion::Application, 1).unwrap();
    let shared = crate::SharedMemory::new(pages, 1, Permission::ReadWrite, Permission::ReadWrite);
    let target = loaded();
    let memory = target.retained_owner();
    let first = target.layout().stack.start + 0x10000;
    let second = first + 0x2000;
    let handles: Vec<_> = [first, second]
        .into_iter()
        .map(|address| {
            shared
                .map(&memory, address, 0x1000, 1, Permission::ReadWrite)
                .unwrap();
            let handle = memory
                .begin_tracking(address, 0x1000, 3, jinnxd_memory::RegionFlags::NONE)
                .unwrap();
            handle.modified_ranges().unwrap();
            handle
        })
        .collect();

    shared.write(0x10, &[5]).unwrap();

    for (handle, address) in handles.iter().zip([first, second]) {
        assert_eq!(handle.modified_ranges().unwrap().len(), 1);
        let mut byte = [0];
        memory.read(address + 0x10, &mut byte).unwrap();
        assert_eq!(byte, [5]);
    }
}
