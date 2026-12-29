#[path = "../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use jinnxd_gpu::{GpuAddressSpace, MapError, MappingKind};
use jinnxd_kernel::{PageState, Permission};
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use region_queries::RegionQueries;
mod common;

#[test]
fn live_gpu_read_observes_current_cpu_backing_after_cpu_remap() {
    let (memory, heap) = common::process(2);
    let owner = memory.retained_owner();
    let cpu = memory.layout().stack.start + 0x10000;
    let old = owner.resolve_pages(heap, PAGE_SIZE).unwrap();
    let new = owner.resolve_pages(heap + PAGE_SIZE, PAGE_SIZE).unwrap();
    owner
        .map_pages(cpu, &old, PageState::KernelStack, Permission::ReadWrite)
        .unwrap();
    memory.write(cpu, b"old").unwrap();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(0x20000, cpu, PAGE_SIZE, MappingKind(0x7b)).unwrap();
    let captured = gpu.capture(&owner.device_view(), 0x20000, 3).unwrap();
    owner
        .unmap_pages(cpu, &old, PageState::KernelStack)
        .unwrap();
    owner
        .map_pages(cpu, &new, PageState::KernelStack, Permission::ReadWrite)
        .unwrap();
    owner.write(cpu, b"new").unwrap();
    let mut output = [0; 3];
    gpu.read_untracked(&owner.device_view(), 0x20000, &mut output)
        .unwrap();
    assert_eq!(&output, b"new");
    captured.read(0, &mut output).unwrap();
    assert_eq!(&output, b"old");
    assert_eq!(gpu.kind_at(0x20000).unwrap(), MappingKind(0x7b));
}

#[test]
fn maps_keep_cpu_coordinates_without_backing_storage() {
    let (memory, cpu) = common::process(1);
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(0x20000, cpu + PAGE_SIZE, PAGE_SIZE, MappingKind(0xfe))
        .unwrap();
    assert_eq!(gpu.translate(0x20007).unwrap(), cpu + PAGE_SIZE + 7);
    assert_eq!(gpu.mapped_size(0x20000, PAGE_SIZE).unwrap(), PAGE_SIZE);
    assert_eq!(
        gpu.mapped_copy_size(&owner.device_view(), 0x20000, PAGE_SIZE)
            .unwrap(),
        0
    );
    assert!(matches!(
        gpu.capture(&owner.device_view(), 0x20000, 1),
        Err(MapError::Backing(_))
    ));
    assert_eq!(gpu.kind_at(0x20000).unwrap(), MappingKind(0xfe));
}

#[test]
fn mirror_reads_keep_pending_visibility_without_permissions() {
    let (memory, cpu) = common::process(1);
    memory.write(cpu, &[1]).unwrap();
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(0x20000, cpu, PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    let captured = owner.device_view().resolve_physical(cpu, 1).unwrap();
    let handle = owner
        .begin_tracking(cpu, 32, 2, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    handle
        .register_action(Some(std::sync::Arc::new(
            move |event_address, event_size| {
                assert_eq!((event_address, event_size), (cpu, 1));
                captured[0]
                    .backing()
                    .write(captured[0].offset(), &[7])
                    .unwrap();
            },
        )))
        .unwrap();
    owner
        .set_memory_permission(cpu, PAGE_SIZE, Permission::None)
        .unwrap();
    let mut output = [0];
    gpu.read_untracked(&owner.device_view(), 0x20000, &mut output)
        .unwrap();
    assert_eq!(output, [1]);
    gpu.read_tracked(&owner.device_view(), 0x20000, &mut output)
        .unwrap();
    assert_eq!(output, [7]);
    assert!(handle.modified_ranges().unwrap().is_empty());
}

#[test]
fn mapping_kinds_share_one_contiguous_cpu_copy() {
    let (memory, cpu) = common::process(2);
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(0x20000, cpu, PAGE_SIZE, MappingKind::PITCH)
        .unwrap();
    gpu.map(0x21000, cpu + PAGE_SIZE, PAGE_SIZE, MappingKind(0x7b))
        .unwrap();
    let handle = owner
        .begin_tracking(cpu, PAGE_SIZE * 2, 2, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    handle
        .register_action(Some(std::sync::Arc::new(
            move |event_address, event_size| {
                assert_eq!((event_address, event_size), (cpu + PAGE_SIZE - 1, 2));
            },
        )))
        .unwrap();
    let mut output = [0; 2];
    gpu.read_tracked(&owner.device_view(), 0x20fff, &mut output)
        .unwrap();
    assert_eq!(gpu.kind_at(0x21000).unwrap(), MappingKind(0x7b));
    assert_eq!(gpu.translate(0x21001).unwrap(), cpu + PAGE_SIZE + 1);
}
