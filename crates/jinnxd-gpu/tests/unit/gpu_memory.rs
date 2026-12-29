#[path = "../../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use crate::{GpuAddressSpace, MapError, MappingKind, RetainedRange};
use jinnxd_memory::{GuestAddressSpace, GuestMemory, GuestMemoryError, PAGE_SIZE};
use region_queries::RegionQueries;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
#[path = "../common/mod.rs"]
mod common;
const PAGE: u64 = PAGE_SIZE;
const GPU: u64 = 0x20000;
const LIMIT: u64 = 1 << 40;

fn bytes(range: &RetainedRange) -> Vec<u8> {
    let mut bytes = vec![0; range.len() as usize];
    range.read(0, &mut bytes).unwrap();
    bytes
}

#[test]
fn upper_gpu_page_and_checked_endpoints_preserve_bytes() {
    let (memory, cpu) = common::process(1);
    memory.write(cpu + PAGE - 2, &[0x35, 0x36]).unwrap();
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(LIMIT - PAGE, cpu, PAGE, MappingKind::PITCH)
        .unwrap();
    let range = gpu.capture(&owner.device_view(), LIMIT - 2, 2).unwrap();
    assert_eq!(bytes(&range), [0x35, 0x36]);
    assert!(
        gpu.capture(&owner.device_view(), LIMIT, 0)
            .unwrap()
            .is_empty()
    );
    for (address, size) in [(LIMIT, 1), (LIMIT - 1, 2), (u64::MAX, 2)] {
        assert!(matches!(
            gpu.capture(&owner.device_view(), address, size),
            Err(MapError::OutOfRange)
        ));
    }
    assert!(matches!(
        gpu.map(LIMIT, cpu, PAGE, MappingKind::PITCH),
        Err(MapError::OutOfRange)
    ));
    assert!(matches!(
        gpu.map(LIMIT - PAGE, cpu + 1, PAGE, MappingKind::PITCH),
        Err(MapError::Unaligned)
    ));
    assert_eq!(bytes(&range), [0x35, 0x36]);
}

#[test]
fn final_page_writes_keep_bytes_and_tracking_before_fault() {
    #[derive(Clone, Copy, Debug)]
    enum WriteRole {
        Untracked,
        Ordinary,
        Resource,
    }
    for role in [
        WriteRole::Untracked,
        WriteRole::Ordinary,
        WriteRole::Resource,
    ] {
        let (memory, cpu) = common::process(1);
        memory.write(cpu, &[1]).unwrap();
        let owner = memory.retained_owner();
        let handle = owner
            .begin_tracking(cpu, PAGE, 2, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        handle.modified_ranges().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let captured = owner.device_view().resolve_physical(cpu, PAGE).unwrap();
        handle
            .register_action(Some(std::sync::Arc::new(
                move |event_address, event_size| {
                    assert_eq!((event_address, event_size), (cpu, PAGE));

                    observed.fetch_add(1, Ordering::SeqCst);
                    captured[0]
                        .backing()
                        .write(captured[0].offset(), &[7])
                        .unwrap();
                },
            )))
            .unwrap();
        let events = Arc::new(AtomicUsize::new(0));
        let observed = events.clone();
        handle.register_dirty_event(Arc::new(move || {
            observed.fetch_add(1, Ordering::SeqCst);
        }));
        let mut gpu = GpuAddressSpace::default();
        gpu.map(LIMIT - PAGE, cpu, PAGE, MappingKind::PITCH)
            .unwrap();
        assert!(matches!(
            gpu.capture(&owner.device_view(), LIMIT - PAGE, PAGE + 1),
            Err(MapError::OutOfRange)
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let input = vec![9; PAGE as usize + 1];
        let result = match role {
            WriteRole::Untracked => gpu.write_untracked(&owner.device_view(), LIMIT - PAGE, &input),
            WriteRole::Ordinary => gpu.write(&owner.device_view(), LIMIT - PAGE, &input),
            WriteRole::Resource => gpu.write_tracked_resource(
                &owner.claim_resource_writer().unwrap(),
                LIMIT - PAGE,
                &input,
                Some(1),
            ),
        };
        assert!(matches!(result, Err(MapError::OutOfRange)));
        let mut output = vec![0; PAGE as usize];
        owner
            .device_view()
            .read_untracked(cpu, &mut output)
            .unwrap();
        assert!(output.iter().all(|&byte| byte == 9), "write role {role:?}");
        let tracked = usize::from(!matches!(role, WriteRole::Untracked));
        assert_eq!(calls.load(Ordering::SeqCst), tracked);
        assert_eq!(events.load(Ordering::SeqCst), tracked);
        assert_eq!(handle.modified_ranges().unwrap().len(), tracked);
        gpu.read_tracked(&owner.device_view(), LIMIT - PAGE, &mut output)
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            output[0],
            if matches!(role, WriteRole::Untracked) {
                7
            } else {
                9
            }
        );
    }
}

#[test]
fn final_page_reads_keep_output_and_flush_before_fault() {
    for tracked in [false, true] {
        let (memory, cpu) = common::process(1);
        memory.write(cpu, &[1]).unwrap();
        let owner = memory.retained_owner();
        let handle = owner
            .begin_tracking(cpu, PAGE, 2, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        handle.modified_ranges().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let captured = owner.device_view().resolve_physical(cpu, PAGE).unwrap();
        handle
            .register_action(Some(std::sync::Arc::new(
                move |event_address, event_size| {
                    assert_eq!((event_address, event_size), (cpu, PAGE));
                    observed.fetch_add(1, Ordering::SeqCst);
                    captured[0]
                        .backing()
                        .write(captured[0].offset(), &[7])
                        .unwrap();
                },
            )))
            .unwrap();
        let mut gpu = GpuAddressSpace::default();
        gpu.map(LIMIT - PAGE, cpu, PAGE, MappingKind::PITCH)
            .unwrap();
        let mut output = vec![0xa5; PAGE as usize + 1];
        let result = if tracked {
            gpu.read_tracked(&owner.device_view(), LIMIT - PAGE, &mut output)
        } else {
            gpu.read_untracked(&owner.device_view(), LIMIT - PAGE, &mut output)
        };
        assert!(matches!(result, Err(MapError::OutOfRange)));
        assert_eq!(output[0], if tracked { 7 } else { 1 });
        assert!(output[1..PAGE as usize].iter().all(|&byte| byte == 0));
        assert_eq!(output[PAGE as usize], 0xa5);
        assert_eq!(calls.load(Ordering::SeqCst), usize::from(tracked));
        assert!(handle.modified_ranges().unwrap().is_empty());
        gpu.read_tracked(
            &owner.device_view(),
            LIMIT - PAGE,
            &mut output[..PAGE as usize],
        )
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(output[0], 7);
    }
}

#[test]
fn reversed_cpu_pages_and_aliases_copy_in_gpu_order() {
    let (memory, cpu) = common::process(3);
    memory.write(cpu, &vec![0x11; PAGE as usize]).unwrap();
    memory
        .write(cpu + PAGE, &vec![0x22; PAGE as usize])
        .unwrap();
    memory
        .write(cpu + PAGE * 2, &vec![0x33; PAGE as usize])
        .unwrap();
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    for (page, target) in [cpu + PAGE, cpu + PAGE * 2, cpu].into_iter().enumerate() {
        gpu.map(GPU + page as u64 * PAGE, target, PAGE, MappingKind::PITCH)
            .unwrap();
    }
    let captured = gpu
        .capture(&owner.device_view(), GPU + PAGE - 2, PAGE + 4)
        .unwrap();
    let read = bytes(&captured);
    assert_eq!(&read[..2], [0x22, 0x22]);
    assert!(read[2..2 + PAGE as usize].iter().all(|&v| v == 0x33));
    assert_eq!(&read[2 + PAGE as usize..], [0x11, 0x11]);
    gpu.write_untracked(
        &owner.device_view(),
        GPU + PAGE - 2,
        &vec![0x71; PAGE as usize + 4],
    )
    .unwrap();
    assert!(bytes(&captured).iter().all(|&v| v == 0x71));
    let mut edges = [0; 4];
    owner.read(cpu, &mut edges).unwrap();
    assert_eq!(edges, [0x71, 0x71, 0x11, 0x11]);
    owner.read(cpu + PAGE * 2 - 4, &mut edges).unwrap();
    assert_eq!(edges, [0x22, 0x22, 0x71, 0x71]);
}

#[test]
fn gpu_copy_keeps_prefix_and_cpu_copy_preflights_holes() {
    let (memory, cpu) = common::process(1);
    memory.set_heap_capacity(PAGE * 3);
    memory.write(cpu, &vec![7; PAGE as usize]).unwrap();
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(GPU, cpu, PAGE * 2, MappingKind::PITCH).unwrap();
    let mut output = vec![0xa5; PAGE as usize * 2];
    assert!(matches!(
        gpu.read_untracked(&owner.device_view(), GPU, &mut output),
        Err(MapError::Backing(GuestMemoryError::Unmapped { .. }))
    ));
    assert!(output.iter().all(|&v| v == 0xa5));
    gpu.map(GPU + PAGE * 2, cpu, PAGE, MappingKind::PITCH)
        .unwrap();
    output.resize(PAGE as usize * 3, 0xa5);
    assert!(
        gpu.read_untracked(&owner.device_view(), GPU, &mut output)
            .is_err()
    );
    assert!(output[..PAGE as usize].iter().all(|&v| v == 7));
    assert!(output[PAGE as usize..].iter().all(|&v| v == 0xa5));
    assert!(
        gpu.write_untracked(&owner.device_view(), GPU, &vec![9; PAGE as usize * 3])
            .is_err()
    );
    let mut stored = [0];
    owner.read(cpu, &mut stored).unwrap();
    assert_eq!(stored, [9]);
    gpu.unmap(GPU + PAGE, PAGE).unwrap();
    assert_eq!(gpu.mapped_size(GPU + 7, PAGE * 3).unwrap(), PAGE - 7);
    assert!(
        matches!(gpu.capture(&owner.device_view(), GPU, PAGE * 3), Err(MapError::Unmapped { address }) if address == GPU + PAGE)
    );
}

#[test]
fn tracked_page_copy_keeps_prior_dirty_and_flush_effects() {
    let (memory, cpu) = common::process(1);
    memory.set_heap_capacity(PAGE * 2);
    let owner = memory.retained_owner();
    let handle = owner
        .begin_tracking(cpu, PAGE, 2, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let captured = owner.device_view().resolve_physical(cpu, PAGE).unwrap();
    handle
        .register_action(Some(std::sync::Arc::new(
            move |event_address, event_size| {
                assert_eq!((event_address, event_size), (cpu, PAGE));
                observed.fetch_add(1, Ordering::SeqCst);
                captured[0]
                    .backing()
                    .write(captured[0].offset(), &[7])
                    .unwrap();
            },
        )))
        .unwrap();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(GPU, cpu, PAGE, MappingKind::PITCH).unwrap();
    gpu.map(GPU + PAGE, cpu + PAGE * 2, PAGE, MappingKind::PITCH)
        .unwrap();
    assert!(
        gpu.write_tracked_resource(
            &owner.claim_resource_writer().unwrap(),
            GPU,
            &vec![9; PAGE as usize * 2],
            Some(1)
        )
        .is_err()
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(handle.modified_ranges().unwrap().len(), 1);
    let mut output = [0; 2];
    owner.read(cpu, &mut output).unwrap();
    assert_eq!(output, [9, 9]);
}

#[test]
fn bad_copy_lengths_preserve_storage() {
    let (memory, cpu) = common::process(2);
    memory.write(cpu, &[0x44]).unwrap();
    memory.write(cpu + PAGE, &[0x55]).unwrap();
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(GPU, cpu, PAGE, MappingKind::PITCH).unwrap();
    let range = gpu.capture(&owner.device_view(), GPU, 4).unwrap();
    let mut output = [0xa5; 4];
    assert!(matches!(
        range.read(1, &mut output),
        Err(MapError::OutOfRange)
    ));
    assert_eq!(output, [0xa5; 4]);
    assert!(matches!(range.write(1, &[9; 4]), Err(MapError::OutOfRange)));
    assert_eq!(bytes(&range), [0x44, 0, 0, 0]);
    let mut value = [0];
    owner.read(cpu + PAGE, &mut value).unwrap();
    assert_eq!(value, [0x55]);
}

#[test]
fn aliased_writes_follow_gpu_order_and_retain_remapped_owners() {
    let (memory, cpu) = common::process(2);
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(GPU, cpu, PAGE, MappingKind::PITCH).unwrap();
    gpu.map(GPU + PAGE, cpu, PAGE, MappingKind::PITCH).unwrap();
    let captured = gpu.capture(&owner.device_view(), GPU, PAGE * 2).unwrap();
    let mut input = vec![0x31; PAGE as usize * 2];
    input[PAGE as usize..].fill(0x42);
    captured.write(0, &input).unwrap();
    assert!(bytes(&captured).iter().all(|&v| v == 0x42));
    gpu.map(GPU, cpu + PAGE, PAGE, MappingKind(0xfe)).unwrap();
    captured.write(0, &[7]).unwrap();
    let mut output = [0];
    gpu.read_untracked(&owner.device_view(), GPU, &mut output)
        .unwrap();
    assert_eq!(output, [0]);
    gpu.read_untracked(&owner.device_view(), GPU + PAGE, &mut output)
        .unwrap();
    assert_eq!(output, [7]);
    gpu.unmap(GPU, PAGE * 2).unwrap();
    drop(gpu);
    captured.write(1, &[8]).unwrap();
    assert_eq!(&bytes(&captured)[..2], [7, 8]);
}

#[test]
fn captured_ranges_and_native_views_share_process_storage() {
    let (memory, cpu) = common::process(1);
    let owner = memory.retained_owner();
    let physical = owner.device_view().resolve_physical(cpu, PAGE).unwrap();
    let mut native = GuestAddressSpace::new(physical[0].backing().clone(), 14).unwrap();
    native.map(PAGE * 2, physical[0].offset(), PAGE).unwrap();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(GPU, cpu, PAGE, MappingKind::PITCH).unwrap();
    let captured = gpu.capture(&owner.device_view(), GPU, 3).unwrap();
    captured.write(0, &[31, 32, 33]).unwrap();
    // The writable mirror aliases the captured process storage.
    // SAFETY: this fixture retains the mapped mirror and is its only accessor.
    #[expect(
        unsafe_code,
        reason = "the mirror pointer aliases the retained process storage whose bytes the test checks"
    )]
    unsafe {
        let mirror = native.ensure_mirror().unwrap();
        assert_eq!(mirror.add(PAGE as usize * 2).read(), 31);
        mirror.add(PAGE as usize * 2 + 1).write(47);
    }
    assert_eq!(bytes(&captured), [31, 47, 33]);
    native.unmap(PAGE * 2, PAGE).unwrap();
    gpu.unmap(GPU, PAGE).unwrap();
    assert_eq!(bytes(&captured), [31, 47, 33]);
}

#[test]
fn retained_ranges_cross_threads_after_mapping_retirement() {
    use std::sync::Barrier;
    let (memory, cpu) = common::process(1);
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    gpu.map(GPU, cpu, PAGE, MappingKind::PITCH).unwrap();
    let captured = Arc::new(gpu.capture(&owner.device_view(), GPU, 512).unwrap());
    gpu.unmap(GPU, PAGE).unwrap();
    drop(gpu);
    let start = Barrier::new(3);
    std::thread::scope(|scope| {
        let writer = captured.clone();
        let start = &start;
        scope.spawn(move || {
            start.wait();
            for value in 1..=100 {
                writer.write(0, &[value; 512]).unwrap();
            }
        });
        let reader = captured.clone();
        scope.spawn(move || {
            start.wait();
            // Copies are not transactions: a read racing a write may mix
            // bytes of two writes, but never sees a value nobody wrote.
            let mut output = [0; 512];
            for _ in 0..100 {
                reader.read(0, &mut output).unwrap();
                assert!(output.iter().all(|byte| *byte <= 100));
            }
        });
        start.wait();
    });
    assert_eq!(bytes(&captured), [100; 512]);
}

#[test]
fn mapping_revision_tracks_successful_nonempty_changes() {
    let (memory, cpu) = common::process(2);
    memory.write(cpu, b"left").unwrap();
    memory.write(cpu + PAGE, b"next").unwrap();
    let owner = memory.retained_owner();
    let mut gpu = GpuAddressSpace::default();
    assert_eq!(gpu.revision(), 0);
    gpu.map(GPU, cpu, PAGE, MappingKind::PITCH).unwrap();
    let revision = gpu.revision();
    let mut result = [0; 4];
    gpu.read_untracked(&owner.device_view(), GPU, &mut result)
        .unwrap();
    assert_eq!(&result, b"left");
    gpu.map(GPU, cpu, 0, MappingKind::PITCH).unwrap();
    gpu.unmap(GPU, 0).unwrap();
    assert_eq!(gpu.revision(), revision);
    gpu.map(GPU, cpu + PAGE, PAGE, MappingKind::PITCH).unwrap();
    assert_eq!(gpu.revision(), revision.wrapping_add(1));
    gpu.read_untracked(&owner.device_view(), GPU, &mut result)
        .unwrap();
    assert_eq!(&result, b"next");
    gpu.unmap(GPU, PAGE).unwrap();
    assert_eq!(gpu.revision(), revision.wrapping_add(2));
    assert!(matches!(
        gpu.read_untracked(&owner.device_view(), GPU, &mut result),
        Err(MapError::Unmapped { .. })
    ));
}
