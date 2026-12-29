use super::region_queries;
use crate::Permission;
use jinnxd_memory::copy::ByteSource;
use jinnxd_memory::{GuestMemory, GuestMemoryError, PAGE_SIZE};
use region_queries::RegionQueries;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use super::common;

#[test]
fn gpu_metadata_reads_ignore_cpu_read_permission() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    memory.write(address, b"descriptor").unwrap();
    memory
        .set_memory_permission(address, PAGE_SIZE, Permission::None)
        .unwrap();
    let owner = memory.retained_owner();
    let mut output = [0; 10];
    owner
        .device_view()
        .read_untracked(address, &mut output)
        .unwrap();
    assert_eq!(&output, b"descriptor");
    assert!(matches!(
        owner.device_view().prepare_read(address + PAGE_SIZE, 1),
        Err(GuestMemoryError::Unmapped { .. })
    ));
    let prepared = owner.device_view().prepare_read(address, 10).unwrap();
    owner
        .device_view()
        .write_untracked(address, b"new source")
        .unwrap();
    let mut output = [std::mem::MaybeUninit::uninit(); 10];
    prepared.initialize(&mut output).unwrap();
    // SAFETY: Successful ByteSource initialization covers every output byte.
    #[expect(
        unsafe_code,
        reason = "the successful device read initialized every output byte"
    )]
    let bytes = output.map(|byte| unsafe { byte.assume_init() });
    assert_eq!(&bytes, b"new source");
    assert!(matches!(
        owner
            .device_view()
            .prepare_read(address, 10)
            .unwrap()
            .initialize(&mut output[..9]),
        Err(GuestMemoryError::OutOfRange)
    ));
}

#[test]
fn pool_tracking_remap_resets_dirty_state_and_tracks_new_writes() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    memory.write(address, &[1]).unwrap();
    let owner = memory.retained_owner();
    let handle = owner
        .begin_tracking(address, 32, 3, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    assert_eq!(handle.modified_ranges().unwrap().len(), 1);
    owner.write(address, &[2]).unwrap();
    owner.set_heap_size(0).unwrap();
    assert!(handle.modified_ranges().unwrap().is_empty());
    owner.set_heap_size(PAGE_SIZE).unwrap();
    assert!(handle.modified_ranges().unwrap().is_empty());
    owner.write(address, &[7]).unwrap();
    assert_eq!(handle.modified_ranges().unwrap().len(), 1);
    let mut output = [0];
    owner.read(address, &mut output).unwrap();
    assert_eq!(output, [7]);
}

#[test]
fn failed_gpu_copy_keeps_prior_flush_and_dirty_effects() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE * 2);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    memory.write(address, &[1]).unwrap();
    let owner = memory.retained_owner();
    let physical = owner.resolve_pages(address, PAGE_SIZE).unwrap();
    let handle = owner
        .begin_tracking(address, PAGE_SIZE, 2, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let exempt = owner
        .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    exempt.modified_ranges().unwrap();
    exempt
        .register_action(Some(std::sync::Arc::new(|_, _| {
            panic!("exempt owner must not flush")
        })))
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    handle
        .register_action(Some(std::sync::Arc::new(
            move |event_address, event_size| {
                let event = jinnxd_memory::MemoryRange::new(event_address, event_size);
                assert_eq!((event.address, event.size), (address, PAGE_SIZE));
                physical.write(0, &[7]).unwrap();
                observed.fetch_add(1, Ordering::SeqCst);
            },
        )))
        .unwrap();
    let input = vec![9; PAGE_SIZE as usize + 1];
    assert!(matches!(
        owner.claim_resource_writer().unwrap().write_tracked_resource(address, &input, Some(1)),
        Err(GuestMemoryError::Unmapped { address: fault }) if fault == address
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(handle.modified_ranges().unwrap().len(), 1);
    assert!(exempt.modified_ranges().unwrap().is_empty());
    let mut output = [0; 2];
    owner.read(address, &mut output).unwrap();
    assert_eq!(output, [7, 0]);
}

#[test]
fn privileged_metadata_skips_tracking_and_service_reads_track() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    memory.write(address, &[1, 2, 3]).unwrap();
    let owner = memory.retained_owner();
    let captured = owner.device_view().resolve_physical(address, 3).unwrap();
    memory
        .set_memory_permission(address, PAGE_SIZE, Permission::None)
        .unwrap();
    let handle = owner
        .begin_tracking(address, 3, 2, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    handle
        .register_action(Some(std::sync::Arc::new(
            move |event_address, event_size| {
                let event = jinnxd_memory::MemoryRange::new(event_address, event_size);

                assert_eq!((event.address, event.size), (address + 1, 1));
                (captured[0].backing().write(captured[0].offset() + 1, &[7]))
                    .expect("fixture readback failed");
            },
        )))
        .unwrap();
    let mut output = [0; 3];
    owner
        .device_view()
        .read_untracked(address, &mut output)
        .unwrap();
    assert_eq!(output, [1, 2, 3]);
    owner
        .device_view()
        .read_tracked(address + 1, &mut output[1..2])
        .unwrap();
    assert_eq!(output, [1, 7, 3]);
    assert!(handle.modified_ranges().unwrap().is_empty());
}

#[test]
fn precise_resource_writes_exempt_owner_and_notify_other_group() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    let owner = memory.retained_owner();
    let buffer = owner
        .begin_tracking(address, 32, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let mut writer = owner.claim_resource_writer().unwrap();
    let (query, registration) = writer
        .prepare_precise_tracking(
            address,
            32,
            Vec::new(),
            None,
            3,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    let jinnxd_memory::PreciseQuery::Single(query) = query else {
        unreachable!()
    };
    let pool = query.handle();
    buffer.modified_ranges().unwrap();
    pool.modified_ranges().unwrap();
    let exempt_calls = Arc::new(AtomicUsize::new(0));
    let calls = exempt_calls.clone();
    let captured = owner.device_view().resolve_physical(address, 32).unwrap();
    buffer
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            (captured[0].backing().write(captured[0].offset(), &[4]))
                .expect("fixture readback failed");
        })))
        .unwrap();
    let precise_calls = Arc::new(AtomicUsize::new(0));
    let calls = precise_calls.clone();
    registration.commit(std::sync::Arc::new(
        move |event_address, event_size, event_write| {
            assert!(event_write);
            assert_eq!((event_address, event_size), (address + 2, 2));
            calls.fetch_add(1, Ordering::SeqCst);
            false
        },
    ));
    owner
        .set_memory_permission(address, PAGE_SIZE, Permission::None)
        .unwrap();
    writer
        .write_tracked_resource(address + 2, &[8, 9], Some(1))
        .unwrap();
    assert_eq!(exempt_calls.load(Ordering::SeqCst), 0);
    assert_eq!(precise_calls.load(Ordering::SeqCst), 1);
    assert!(buffer.modified_ranges().unwrap().is_empty());
    assert_eq!(pool.modified_ranges().unwrap().len(), 1);
    let mut output = [0; 4];
    owner
        .device_view()
        .read_untracked(address, &mut output)
        .unwrap();
    assert_eq!(output, [0, 0, 8, 9]);
    owner
        .device_view()
        .read_tracked(address, &mut output[..1])
        .unwrap();
    assert_eq!(exempt_calls.load(Ordering::SeqCst), 1);
    assert_eq!(output, [4, 0, 8, 9]);
}

#[test]
fn captured_device_storage_outlives_live_cpu_remap() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    memory.write(address + 5, b"old").unwrap();
    let owner = memory.retained_owner();
    let captured = owner
        .device_view()
        .resolve_physical(address + 5, 3)
        .unwrap();
    owner.set_heap_size(0).unwrap();
    owner.set_heap_size(PAGE_SIZE).unwrap();
    owner.write(address + 5, b"new").unwrap();
    let mut output = [0; 3];
    captured[0]
        .backing()
        .read(captured[0].offset(), &mut output)
        .unwrap();
    assert_eq!(&output, b"old");
    captured[0]
        .backing()
        .write(captured[0].offset(), b"pin")
        .unwrap();
    owner
        .device_view()
        .read_untracked(address + 5, &mut output)
        .unwrap();
    assert_eq!(&output, b"new");
}

#[test]
fn ordinary_and_untracked_device_writes_notify_differently() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    let owner = memory.retained_owner();
    let mut writer = owner.claim_resource_writer().unwrap();
    let (query, registration) = writer
        .prepare_precise_tracking(
            address,
            32,
            Vec::new(),
            None,
            3,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    let jinnxd_memory::PreciseQuery::Single(query) = query else {
        unreachable!()
    };
    let handle = query.handle();
    handle.modified_ranges().unwrap();
    let precise_calls = Arc::new(AtomicUsize::new(0));
    let calls = precise_calls.clone();
    registration.commit(std::sync::Arc::new(move |_, _, _| {
        calls.fetch_add(1, Ordering::SeqCst);
        false
    }));
    owner
        .set_memory_permission(address, PAGE_SIZE, Permission::None)
        .unwrap();
    owner.device_view().write_untracked(address, &[3]).unwrap();
    assert!(handle.modified_ranges().unwrap().is_empty());
    owner.device_view().write(address + 1, &[5]).unwrap();
    assert_eq!(handle.modified_ranges().unwrap().len(), 1);
    assert_eq!(precise_calls.load(Ordering::SeqCst), 0);
    let mut output = [0; 2];
    owner
        .device_view()
        .read_untracked(address, &mut output)
        .unwrap();
    assert_eq!(output, [3, 5]);
}

#[test]
fn out_of_bounds_resource_notification_has_no_effects() {
    let memory = common::loaded();
    memory.set_heap_capacity(PAGE_SIZE);
    let address = memory.set_heap_size(PAGE_SIZE).unwrap();
    let owner = memory.retained_owner();
    let handle = owner
        .begin_tracking(address, 32, 2, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let captured = owner.device_view().resolve_physical(address, 32).unwrap();
    handle
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            observed.fetch_add(1, Ordering::SeqCst);
            (captured[0].backing().write(captured[0].offset(), &[6]))
                .expect("fixture readback failed");
        })))
        .unwrap();
    assert!(matches!(
        owner
            .claim_resource_writer()
            .unwrap()
            .write_tracked_resource(address, &[1], Some(2)),
        Ok(())
    ));
    let overflow = (1u64 << 39) - 1;
    assert!(matches!(
        owner
            .claim_resource_writer()
            .unwrap()
            .write_tracked_resource(overflow, &[3, 4], None),
        Err(GuestMemoryError::OutOfRange)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(handle.modified_ranges().unwrap().is_empty());
    let mut output = [0];
    owner
        .device_view()
        .read_untracked(address, &mut output)
        .unwrap();
    assert_eq!(output, [1]);
    owner
        .device_view()
        .read_tracked(address, &mut output)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(output, [6]);
}
