use super::common;
use super::region_queries;
use super::test_kernel;
use crate::test_support as loading;
use crate::{
    HostedThread, KernelError, MemoryPages, PageState, Permission, PreparationError,
    PreparationLimits, Resource, ResourceLimit, SvcCall,
};
use common::loaded;
use jinnxd_content::{npdm::parse_npdm, parse_nso};
use jinnxd_memory::GuestMemory;
use region_queries::RegionQueries;
use std::sync::Arc;
#[test]
fn heap_alias_restore_and_unmap_failure_keep_backing_and_policy() {
    let memory = loaded();
    memory.set_heap_capacity(0x10000);
    let heap = memory.set_heap_size(0x3000).unwrap();
    memory.write(heap, b"source").unwrap();
    let stack = memory.layout().stack.start + 0x20000;
    memory.map_memory(stack, heap, 0x1000).unwrap();
    assert_eq!(memory.query_memory(heap).unwrap().attribute, 1);
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        Permission::None
    );
    memory.write(stack, b"alias!").unwrap();
    let other = MemoryPages::new(0x1000).unwrap();
    let target = stack + 0x10000;
    memory
        .map_pages(target, &other, PageState::Stack, Permission::ReadWrite)
        .unwrap();
    assert!(matches!(
        memory.unmap_memory(target, heap, 0x1000),
        Err(PreparationError::Kernel(KernelError::InvalidMemoryRange))
    ));
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        Permission::None
    );
    memory.unmap_memory(stack, heap, 0x1000).unwrap();
    let mut output = [0; 6];
    memory.read(heap, &mut output).unwrap();
    assert_eq!(&output, b"alias!");
    assert_eq!(
        memory.query_memory(stack).unwrap().state,
        PageState::Unmapped
    );
    assert_eq!(memory.query_memory(heap).unwrap().attribute, 0);
}
#[test]
fn heap_admission_rollback_shrink_and_retained_owner_lifetime() {
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x4000).unwrap();
    let memory = loaded();
    memory.bind_resource_limit(limit.clone()).unwrap();
    memory.set_heap_capacity(0x10000);
    let heap = memory.set_heap_size(0x3000).unwrap();
    memory.write(heap, b"retained").unwrap();
    assert!(matches!(
        memory.set_heap_size(0x5000),
        Err(PreparationError::Kernel(KernelError::ResourceLimitExceeded))
    ));
    assert_eq!(memory.heap_size(), 0x3000);
    assert_eq!(limit.values(Resource::Memory).current, 0x3000);
    memory.set_heap_size(0x1000).unwrap();
    assert_eq!(limit.values(Resource::Memory).current, 0x1000);
    let owner = memory.retained_owner();
    drop(memory);
    let mut output = [0; 8];
    owner.read(heap, &mut output).unwrap();
    assert_eq!(&output, b"retained");
    assert_eq!(limit.values(Resource::Memory).current, 0x1000);
    drop(owner);
    assert_eq!(limit.values(Resource::Memory).current, 0x1000);
}
// Mapping the holes of a partly mapped range must not report the mapped
// part as unmapped, which would drop its pending device writeback.
#[test]
fn mapping_over_mapped_page_keeps_pending_writeback() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x10000).unwrap();
    let process = loaded();
    let memory = process.retained_owner();
    memory.bind_resource_limit(limit).unwrap();
    let address = process.layout().alias.start;
    memory.map_physical_memory(address, 0x1000).unwrap();
    let handle = memory
        .begin_tracking(address, 0x1000, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let physical = memory.resolve_pages(address, 0x1000).unwrap();
    handle
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            observed.fetch_add(1, Ordering::SeqCst);
            physical.write(0, b"gpu").unwrap();
        })))
        .unwrap();
    memory.map_physical_memory(address, 0x2000).unwrap();
    let mut output = [0; 3];
    memory.cpu_view().read(address, &mut output).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(&output, b"gpu");
}
#[test]
fn physical_maps_fill_holes_and_release_partial_ranges_once() {
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x10000).unwrap();
    let memory = loaded();
    memory.bind_resource_limit(limit.clone()).unwrap();
    let address = memory.layout().alias.start;
    memory.map_physical_memory(address, 0x3000).unwrap();
    memory.write(address + 0x1000, b"keep").unwrap();
    memory
        .map_physical_memory(address + 0x1000, 0x3000)
        .unwrap();
    assert_eq!(memory.physical_memory_usage(), 0x4000);
    assert_eq!(limit.values(Resource::Memory).current, 0x4000);
    memory.unmap_physical_memory(address, 0x1000).unwrap();
    memory.unmap_physical_memory(address, 0x1000).unwrap();
    let mut output = [0; 4];
    memory.read(address + 0x1000, &mut output).unwrap();
    assert_eq!(&output, b"keep");
    assert_eq!(memory.physical_memory_usage(), 0x3000);
    assert_eq!(limit.values(Resource::Memory).current, 0x3000);
    memory.unmap_physical_memory(address, 0x4000).unwrap();
    assert_eq!(limit.values(Resource::Memory).current, 0);
}
// A range inside one block gets the same state check as a range across
// several: the kernel checks the block that holds the range's end too.
#[test]
fn set_memory_permission_rejects_one_unmapped_block() {
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let input = crate::ProcessMemoryInput::hosted_service(
        b"range-check",
        crate::PreparationOptions::default(),
    )
    .unwrap();
    let process = registry.create_hosted(input).unwrap();
    process.start_hosted().unwrap();
    let memory = process.identity().resources.memory.clone();
    let hole = memory.layout().stack.start + 0x100000;
    assert_eq!(
        memory.query_memory(hole).unwrap().state,
        PageState::Unmapped
    );
    let mut host = HostedThread::attach(process.clone(), process.main_thread_id()).unwrap();
    let reply = std::thread::spawn(move || {
        let _caller = host.enter_callback();
        let reply = host
            .call(SvcCall::SetMemoryPermission {
                address: hole,
                size: 0x1000,
                permission: Permission::Read as u32,
            })
            .unwrap();
        host.finish().unwrap();
        reply
    })
    .join()
    .unwrap();
    assert_eq!(
        reply.result,
        u64::from(KernelError::InvalidMemoryState.result_code())
    );
    let info = memory.query_memory(hole).unwrap();
    assert_eq!(
        (info.state, info.permission),
        (PageState::Unmapped, Permission::None)
    );
}
#[test]
fn reserved_query_covers_space_above_layout() {
    let memory = loaded();
    let reserved = memory
        .query_memory(memory.layout().address_space.end)
        .unwrap();
    assert_eq!(reserved.state, PageState::Reserved);
    assert_eq!(
        reserved.size(),
        memory.layout().address_space.end.wrapping_neg()
    );
}
#[test]
fn aslr_system_resources_and_capability_mapping_stubs_prepare() {
    let mut bytes = include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    bytes[0xc] = 0x23;
    bytes[0x14..0x18].copy_from_slice(&0x3000u32.to_le_bytes());
    let npdm = parse_npdm(&bytes).unwrap();
    let mut image = vec![0; 0x10c];
    image[..4].copy_from_slice(b"NSO0");
    for (at, value) in [
        (0x10, 0x100u32),
        (0x18, 4),
        (0x20, 0x104),
        (0x24, 0x1000),
        (0x28, 4),
        (0x30, 0x108),
        (0x34, 0x2000),
        (0x38, 4),
    ] {
        image[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    let process = crate::ProcessMemoryInput::application(
        &[parse_nso(&image, 0x10000).unwrap()],
        &npdm,
        b"aslr",
        2,
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: 0x10000,
            max_metadata_bytes: 0x10000,
        },
        crate::PreparationOptions::default(),
    )
    .and_then(loading::load)
    .unwrap();
    assert_eq!(process.metadata().system_resource_size, 0x3000);
    assert_ne!(process.layout().alias.start, 0x80000000);
}

#[test]
fn multihole_admission_failure_keeps_peak_and_prior_bytes() {
    let limit = Arc::new(ResourceLimit::new(&test_kernel::wake()));
    limit.set_limit(Resource::Memory, 0x3000).unwrap();
    let memory = loaded();
    memory.bind_resource_limit(limit.clone()).unwrap();
    let address = memory.layout().alias.start;
    memory
        .map_physical_memory(address + 0x1000, 0x1000)
        .unwrap();
    memory
        .map_physical_memory(address + 0x3000, 0x1000)
        .unwrap();
    memory.write(address + 0x1000, b"prior").unwrap();
    let before = limit.values(Resource::Memory);
    assert!(matches!(
        memory.map_physical_memory(address, 0x4000),
        Err(PreparationError::Kernel(KernelError::ResourceLimitExceeded))
    ));
    assert_eq!(limit.values(Resource::Memory), before);
    assert_eq!(memory.physical_memory_usage(), 0x2000);
    let mut bytes = [0; 5];
    memory.read(address + 0x1000, &mut bytes).unwrap();
    assert_eq!(&bytes, b"prior");
    assert_eq!(
        memory.query_memory(address).unwrap().state,
        PageState::Unmapped
    );
}
#[test]
fn concurrent_address_allocations_publish_distinct_backings() {
    let memory = loaded();
    let owner = memory.retained_owner();
    let region = memory.layout().stack.clone();
    let barrier = Arc::new(std::sync::Barrier::new(3));
    let handles = (0..2)
        .map(|value| {
            let owner = owner.clone();
            let region = region.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                let address = owner
                    .allocate_pages(region, 0x1000, PageState::Stack, Permission::ReadWrite)
                    .unwrap();
                owner.write(address, &[value]).unwrap();
                (address, value)
            })
        })
        .collect::<Vec<_>>();
    barrier.wait();
    let first = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect::<Vec<_>>();
    assert_ne!(first[0].0, first[1].0);
    for (address, value) in first {
        let mut bytes = [0];
        owner.read(address, &mut bytes).unwrap();
        assert_eq!(bytes[0], value);
    }
}

#[test]
fn code_permission_change_rejects_mixed_permission_range() {
    let memory = loaded();
    let base = memory.entrypoint();
    assert!(matches!(
        memory.set_process_memory_permission(base, 0x2000, Permission::ReadExecute),
        Err(PreparationError::Kernel(KernelError::InvalidMemoryState))
    ));
    assert_eq!(
        memory.query_memory(base + 0x1000).unwrap().permission,
        Permission::Read
    );
}
// A loaded module has static and mutable code blocks; unmapping it checks
// each for code aliasing rather than requiring one state, and checks that the
// alias holds the source's pages.
#[test]
fn code_unmap_accepts_static_and_mutable_blocks() {
    let memory = loaded();
    memory.set_heap_capacity(0x3000);
    let heap = memory.set_heap_size(0x2000).unwrap();
    memory.write(heap, b"original").unwrap();
    let code = memory.layout().stack.start + 0x80000;
    memory.map_process_code_memory(code, heap, 0x2000).unwrap();
    memory
        .set_process_memory_permission(code + 0x1000, 0x1000, Permission::ReadWrite)
        .unwrap();
    memory
        .set_memory_attribute(code + 0x1000, 0x1000, 16, 16)
        .unwrap();
    assert_eq!(
        memory.query_memory(code + 0x1000).unwrap().state,
        PageState::ModCodeMutable
    );
    // Both ranges pass the state checks, but the alias holds other pages.
    assert!(matches!(
        memory.unmap_process_code_memory(code, heap + 0x1000, 0x1000),
        Err(PreparationError::Kernel(KernelError::InvalidMemoryRange))
    ));
    memory
        .unmap_process_code_memory(code, heap, 0x2000)
        .unwrap();
    assert_eq!(
        memory.query_memory(code).unwrap().state,
        PageState::Unmapped
    );
    assert_eq!(
        memory.query_memory(heap).unwrap().permission,
        Permission::ReadWrite
    );
    let mut bytes = [0; 8];
    memory.read(heap, &mut bytes).unwrap();
    assert_eq!(&bytes, b"original");
}

// SetMemoryAttribute accepts blocks that differ in the attributes it can set
// and changes only the requested bits of each block.
#[test]
fn set_memory_attribute_changes_only_masked_bits() {
    use crate::attribute::{PERMISSION_LOCKED, UNCACHED};
    let memory = loaded();
    memory.set_heap_capacity(0x3000);
    let heap = memory.set_heap_size(0x2000).unwrap();
    let code = memory.layout().stack.start + 0x80000;
    memory.map_process_code_memory(code, heap, 0x2000).unwrap();
    memory
        .set_process_memory_permission(code, 0x2000, Permission::ReadWrite)
        .unwrap();
    memory
        .set_memory_attribute(code + 0x1000, 0x1000, PERMISSION_LOCKED, PERMISSION_LOCKED)
        .unwrap();
    memory
        .set_memory_attribute(code, 0x2000, UNCACHED, UNCACHED)
        .unwrap();
    let attribute = |address| memory.query_memory(address).unwrap().attribute;
    assert_eq!(attribute(code), UNCACHED);
    assert_eq!(attribute(code + 0x1000), UNCACHED | PERMISSION_LOCKED);
}

#[test]
fn aslr_and_tls_stack_placement_match_recording() {
    for line in include_str!("../../tests/fixtures/aslr-placement.tsv")
        .lines()
        .filter(|line| line.starts_with("placement"))
    {
        let fields = line.split('\t').collect::<Vec<_>>();
        let number = |index: usize| fields[index].parse::<u64>().unwrap();
        let process = common::loaded_with_flags(number(2) as u8);
        let layout = process.layout();
        assert_eq!(
            [
                layout.alias.start,
                layout.alias.end,
                layout.heap.start,
                layout.heap.end,
                layout.stack.start,
                layout.stack.end,
                layout.tls_io.start,
                layout.tls_io.end
            ],
            std::array::from_fn::<_, 8, _>(|index| number(index + 6)),
            "{}",
            fields[1]
        );
        let tls = process
            .allocate_pages(
                layout.tls_io.clone(),
                0x1000,
                PageState::ThreadLocal,
                Permission::ReadWrite,
            )
            .unwrap();
        let stack = process
            .allocate_pages(
                layout.stack.clone(),
                0x2000,
                PageState::Stack,
                Permission::ReadWrite,
            )
            .unwrap();
        assert_eq!([tls, stack], [number(14), number(15)], "{}", fields[1]);
        assert_eq!(
            process.query_memory(tls).unwrap().state,
            PageState::ThreadLocal
        );
        assert_eq!(process.query_memory(stack).unwrap().state, PageState::Stack);
    }
}
#[test]
fn gpu_sharable_covers_exactly_the_pages_it_was_set_on() {
    let memory = loaded();
    memory.set_heap_capacity(0x3000);
    let heap = memory.set_heap_size(0x3000).unwrap();
    memory.set_gpu_memory_attribute(heap, 0x2000, true).unwrap();
    assert!(memory.is_gpu_sharable(heap, 0x2000).unwrap());
    assert!(!memory.is_gpu_sharable(heap, 0x3000).unwrap());
    memory
        .set_gpu_memory_attribute(heap + 0x1000, 0x1000, false)
        .unwrap();
    assert!(memory.is_gpu_sharable(heap, 0x1000).unwrap());
    assert!(!memory.is_gpu_sharable(heap, 0x2000).unwrap());
    assert!(
        !memory
            .is_gpu_sharable(memory.layout().alias.start, 0x1000)
            .unwrap()
    );
    // Unmapped memory does not allow attribute changes.
    assert!(
        memory
            .set_gpu_memory_attribute(memory.layout().alias.start, 0x1000, true)
            .is_err()
    );
}
