use jinnxd_memory as memory_api;
#[path = "support/native_mapping.rs"]
mod native_mapping;
#[path = "support/native_memory.rs"]
mod native_memory;
use native_memory::NativeMemory;
#[path = "../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use region_queries::RegionQueries;

use jinnxd_memory::{
    AccessKind, GuestAddressSpace, GuestBacking, GuestMemory, GuestMemoryError, MemoryTracker,
    PAGE_SIZE,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn recursive_monitor_release_hands_off_to_all_waiters() {
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    const WORKERS: usize = 4;
    const ROUNDS: usize = 64;

    let monitor = Arc::new(jinnxd_memory::MemoryMonitor::default());
    let start = Arc::new(Barrier::new(WORKERS + 1));
    let count = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = mpsc::channel();
    let mut workers = Vec::new();
    for _ in 0..WORKERS {
        let monitor = monitor.clone();
        let start = start.clone();
        let count = count.clone();
        let done = done_tx.clone();
        workers.push(std::thread::spawn(move || {
            for _ in 0..ROUNDS {
                start.wait();
                let guard = monitor.enter();
                let value = count.load(Ordering::Relaxed);
                std::thread::yield_now();
                count.store(value + 1, Ordering::Relaxed);
                drop(guard);
                done.send(()).unwrap();
            }
        }));
    }
    for round in 0..ROUNDS {
        let outer = monitor.enter();
        let inner = monitor.enter();
        start.wait();
        drop(inner);
        assert!(done_rx.try_recv().is_err());
        assert_eq!(count.load(Ordering::Relaxed), round * WORKERS);
        drop(outer);
        for _ in 0..WORKERS {
            done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        }
    }
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(count.load(Ordering::Relaxed), WORKERS * ROUNDS);
}

#[test]
fn ordinary_action_uses_the_owned_current_mapping_after_remap() {
    use std::sync::Mutex;
    let backing = GuestBacking::new((2 * PAGE_SIZE) as usize).unwrap();
    let mut space = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    space.map(0, 0, PAGE_SIZE).unwrap();
    let space = Arc::new(Mutex::new(space));
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handle = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    handle
        .register_action(Some(std::sync::Arc::new({
            let space = space.clone();
            let calls = calls.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                (space.lock().unwrap().write(9, &[73])).expect("fixture readback failed");
            }
        })))
        .unwrap();
    tracker.notify_unmap(0, PAGE_SIZE).unwrap();
    space.lock().unwrap().unmap(0, PAGE_SIZE).unwrap();
    space.lock().unwrap().map(0, PAGE_SIZE, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    tracker.signal_memory_tracking(0, 1, false).unwrap();
    let mut old = [0];
    let mut current = [0];
    backing.read(9, &mut old).unwrap();
    backing.read(PAGE_SIZE + 9, &mut current).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(old, [0]);
    assert_eq!(current, [73]);
}

#[test]
fn precise_notifications_keep_original_range_per_granule() {
    use std::sync::Mutex;
    let backing = GuestBacking::new((PAGE_SIZE * 2) as usize).unwrap();
    let mut space = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    space.map(0, 0, PAGE_SIZE * 2).unwrap();
    let tracker = MemoryTracker::new(0, PAGE_SIZE * 2).unwrap();
    tracker.notify_map(0, PAGE_SIZE * 2).unwrap();
    let clipped = tracker
        .begin_granular_tracking(
            0,
            PAGE_SIZE * 2,
            Vec::new(),
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    let original = tracker
        .begin_granular_tracking(
            0,
            PAGE_SIZE * 2,
            Vec::new(),
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    clipped.modified_ranges().unwrap();
    original.modified_ranges().unwrap();
    let clipped_calls = Arc::new(Mutex::new(Vec::new()));
    let original_calls = Arc::new(Mutex::new(Vec::new()));
    clipped
        .register_precise_action(
            0,
            2 * PAGE_SIZE,
            Some(std::sync::Arc::new({
                let calls = clipped_calls.clone();
                move |event_address, event_size, event_write| {
                    let event = jinnxd_memory::AccessEvent {
                        address: event_address,
                        size: event_size,
                        access: if event_write {
                            jinnxd_memory::AccessKind::Write
                        } else {
                            jinnxd_memory::AccessKind::Read
                        },
                    };
                    calls.lock().unwrap().push((event.address, event.size));
                    true
                }
            })),
        )
        .unwrap();
    original
        .register_precise_action(
            0,
            2 * PAGE_SIZE,
            Some(std::sync::Arc::new({
                let calls = original_calls.clone();
                move |event_address, event_size, event_write| {
                    let event = jinnxd_memory::AccessEvent {
                        address: event_address,
                        size: event_size,
                        access: if event_write {
                            jinnxd_memory::AccessKind::Write
                        } else {
                            jinnxd_memory::AccessKind::Read
                        },
                    };
                    calls.lock().unwrap().push((event.address, event.size));
                    true
                }
            })),
        )
        .unwrap();
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: PAGE_SIZE - 2,
                size: 4,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    space.write(PAGE_SIZE - 2, b"data").unwrap();
    let mut bytes = [0; 4];
    backing.read(PAGE_SIZE - 2, &mut bytes).unwrap();
    assert_eq!(&bytes, b"data");
    assert_eq!(*clipped_calls.lock().unwrap(), [(PAGE_SIZE - 2, 4); 2]);
    assert_eq!(*original_calls.lock().unwrap(), [(PAGE_SIZE - 2, 4); 2]);
    assert!(clipped.modified_ranges().unwrap().is_empty());
    assert!(original.modified_ranges().unwrap().is_empty());
}

#[test]
fn distant_pages_and_address_reuse_keep_consumers_independent() {
    let tracker = MemoryTracker::new(0, 1 << 39).unwrap();
    let high = (1 << 39) - PAGE_SIZE;
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    tracker.notify_map(high, PAGE_SIZE).unwrap();
    let low = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let far = tracker
        .begin_tracking(high, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    low.modified_ranges().unwrap();
    far.modified_ranges().unwrap();
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: high,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert!(low.modified_ranges().unwrap().is_empty());
    assert_eq!(far.modified_ranges().unwrap()[0].address, high);
    tracker.notify_unmap(high, PAGE_SIZE).unwrap();
    tracker.notify_map(high, PAGE_SIZE).unwrap();
    assert!(far.modified_ranges().unwrap().is_empty());
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: high,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert_eq!(far.modified_ranges().unwrap()[0].address, high);
    assert!(MemoryTracker::new(PAGE_SIZE, 1 << 39).is_err());
    assert!(MemoryTracker::new(0, (1 << 39) + PAGE_SIZE).is_err());
}

#[test]
fn untracked_write_signal_marks_only_handles_of_its_id() {
    use jinnxd_memory::RegionFlags;
    let tracker = MemoryTracker::new(0, 1 << 39).unwrap();
    tracker.notify_map(0, 2 * PAGE_SIZE).unwrap();
    let writer = tracker
        .begin_tracking(0, 2 * PAGE_SIZE, 1, RegionFlags::NONE)
        .unwrap();
    let watch = tracker
        .begin_tracking(PAGE_SIZE, PAGE_SIZE, 4, RegionFlags::NONE)
        .unwrap();
    writer.reprotect(false).unwrap();
    watch.reprotect(false).unwrap();

    tracker.signal_untracked_write(0, PAGE_SIZE, 4).unwrap();
    assert!(!watch.dirty());
    tracker.signal_untracked_write(PAGE_SIZE - 1, 2, 4).unwrap();
    assert!(watch.dirty());
    assert!(!writer.dirty());
}

/// An announced write marks a handle marked on landing only where its bytes reach, and the
/// writer's landing marks it again once it is armed; a handle without the flag sees the page.
#[test]
fn announced_writes_mark_landing_handles_by_their_bytes() {
    use jinnxd_memory::RegionFlags;
    let tracker = MemoryTracker::new(0, 1 << 39).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let half = PAGE_SIZE / 2;
    let written = tracker
        .begin_tracking(0, half, 5, RegionFlags::MARKED_ON_LANDING)
        .unwrap();
    let neighbour = tracker
        .begin_tracking(half, half, 5, RegionFlags::MARKED_ON_LANDING)
        .unwrap();
    let paged = tracker
        .begin_tracking(half, half, 1, RegionFlags::NONE)
        .unwrap();
    for handle in [&written, &neighbour, &paged] {
        handle.reprotect(false).unwrap();
    }

    tracker.signal_memory_tracking(0, 16, true).unwrap();
    assert!(written.dirty());
    assert!(!neighbour.dirty());
    assert!(paged.dirty());

    written.reprotect(false).unwrap();
    tracker.landed(0, 16).unwrap();
    assert!(written.dirty());
    assert!(!neighbour.dirty());
}

#[test]
fn unmap_count_advances_when_an_unmapping_reaches_a_handle() {
    use jinnxd_memory::RegionFlags;
    let tracker = MemoryTracker::new(0, 1 << 39).unwrap();
    tracker.notify_map(0, 2 * PAGE_SIZE).unwrap();
    let watch = tracker
        .begin_tracking(0, PAGE_SIZE, 4, RegionFlags::NONE)
        .unwrap();
    watch.reprotect(false).unwrap();
    let count = tracker.unmap_count();

    tracker.notify_unmap(PAGE_SIZE, PAGE_SIZE).unwrap();
    assert_eq!(tracker.unmap_count(), count);
    tracker.notify_unmap(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    // The handle alone does not show that its range was mapped again.
    assert!(!watch.dirty() && !watch.unmapped());
    assert_ne!(tracker.unmap_count(), count);
}

#[test]
fn dirty_callbacks_run_on_the_writer_before_signal_returns() {
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handle = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
    for index in 0..2 {
        handle.register_dirty_event(std::sync::Arc::new({
            let calls = calls.clone();
            move || {
                calls
                    .lock()
                    .unwrap()
                    .push((index, std::thread::current().id()))
            }
        }));
    }
    let writer = std::thread::current().id();
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert_eq!(*calls.lock().unwrap(), [(0, writer), (1, writer)]);
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert_eq!(calls.lock().unwrap().len(), 2);
    handle.modified_ranges().unwrap();
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert_eq!(calls.lock().unwrap().len(), 4);
}

#[test]
fn dirty_callback_can_reenter_tracking_for_another_consumer() {
    let tracker = MemoryTracker::new(0, 2 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 2 * PAGE_SIZE).unwrap();
    let first = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let second = tracker
        .begin_tracking(PAGE_SIZE, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    first.modified_ranges().unwrap();
    second.modified_ranges().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    second.register_dirty_event(std::sync::Arc::new({
        let count = count.clone();
        move || {
            count.fetch_add(1, Ordering::SeqCst);
        }
    }));
    first.register_dirty_event(std::sync::Arc::new({
        let tracker = tracker.clone();
        let count = count.clone();
        move || {
            tracker
                .virtual_memory_event(
                    jinnxd_memory::AccessEvent {
                        address: PAGE_SIZE,
                        size: 1,
                        access: AccessKind::Write,
                    },
                    jinnxd_memory::RegionTarget::Managed,
                    None,
                )
                .unwrap();
            assert_eq!(count.load(Ordering::SeqCst), 1);
        }
    }));
    tracker
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 1);
    assert_eq!(second.modified_ranges().unwrap().len(), 1);
}

#[test]
fn unmap_skips_dirty_events_registered_after_write() {
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handle = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    handle.register_dirty_event(std::sync::Arc::new({
        let count = count.clone();
        move || {
            count.fetch_add(1, Ordering::SeqCst);
        }
    }));
    tracker.notify_unmap(0, PAGE_SIZE).unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 0);
    assert!(handle.modified_ranges().unwrap().is_empty());
}

#[test]
fn callback_disposal_releases_last_handle_outside_tracking_gate() {
    let tracker = MemoryTracker::new(0, 2 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 2 * PAGE_SIZE).unwrap();
    let callback_owner = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let captured = Arc::new(
        tracker
            .begin_tracking(PAGE_SIZE, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
            .unwrap(),
    );
    let retained = Arc::downgrade(&captured);
    callback_owner.register_dirty_event(std::sync::Arc::new(move || {
        let _ = captured.real_address();
    }));
    // Disposing the first consumer destroys its callback, whose final strong
    // reference disposes the second consumer and acquires the tracking gate.
    drop(callback_owner);
    assert!(retained.upgrade().is_none());
    let next = tracker
        .begin_granular_tracking(
            0,
            2 * PAGE_SIZE,
            Vec::new(),
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    next.modified_ranges().unwrap();
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: PAGE_SIZE,
                size: 1,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert_eq!(next.modified_ranges().unwrap()[0].address, PAGE_SIZE);
}

#[test]
fn external_registration_waits_for_callback_completion() {
    use std::sync::{Mutex, atomic::AtomicBool, mpsc};
    use std::time::Duration;

    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handle = Arc::new(
        tracker
            .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
            .unwrap(),
    );
    let first_calls = Arc::new(AtomicUsize::new(0));
    let replacement_calls = Arc::new(AtomicUsize::new(0));
    let callback_released = Arc::new(AtomicBool::new(false));
    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let release_rx = Mutex::new(release_rx);
    handle
        .register_action(Some(std::sync::Arc::new({
            let calls = first_calls.clone();
            let released = callback_released.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                let _ = entered_tx.send(());
                released.store(
                    release_rx
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(3))
                        .is_ok(),
                    Ordering::SeqCst,
                );
            }
        })))
        .unwrap();
    let worker = std::thread::spawn({
        let tracker = tracker.clone();
        move || {
            tracker
                .claim_resource_tracking()
                .unwrap()
                .virtual_memory_event(
                    jinnxd_memory::AccessEvent {
                        address: 0,
                        size: 1,
                        access: AccessKind::Read,
                    },
                    jinnxd_memory::RegionTarget::Managed,
                    None,
                )
        }
    });
    let entered = entered_rx.recv_timeout(Duration::from_secs(3));
    let registrar = entered.as_ref().ok().map(|_| {
        let handle = handle.clone();
        let calls = replacement_calls.clone();
        std::thread::spawn(move || {
            handle.register_action(Some(std::sync::Arc::new(move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
            })))
        })
    });
    let released = release_tx.send(());
    let joined = worker.join();
    let registered = registrar.map(|registrar| registrar.join());

    entered.unwrap();
    registered.unwrap().unwrap().unwrap();
    assert!(released.is_ok());
    joined.unwrap().unwrap();
    assert!(callback_released.load(Ordering::SeqCst));
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: AccessKind::Read,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        replacement_calls.load(Ordering::SeqCst),
        1,
        "callback completion consumed its replacement"
    );
}

#[test]
fn callback_replacement_and_disposal_release_captured_handles() {
    for operation in 0..4 {
        let tracker = MemoryTracker::new(0, 3 * PAGE_SIZE).unwrap();
        tracker.notify_map(0, 3 * PAGE_SIZE).unwrap();
        let owner_tracking = tracker
            .begin_granular_tracking(
                0,
                2 * PAGE_SIZE,
                Vec::new(),
                2 * PAGE_SIZE,
                0,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap();
        let owner = owner_tracking.handles()[0].clone();
        let captured = Arc::new(
            tracker
                .begin_tracking(
                    2 * PAGE_SIZE,
                    PAGE_SIZE,
                    0,
                    jinnxd_memory::RegionFlags::NONE,
                )
                .unwrap(),
        );
        let retained = Arc::downgrade(&captured);
        let calls = Arc::new(AtomicUsize::new(0));
        match operation {
            0 => {
                owner.register_dirty_event(std::sync::Arc::new(move || {
                    let _ = captured.real_address();
                }));
                assert!(retained.upgrade().is_some());
                owner.modified_ranges().unwrap();
                owner.register_dirty_event(std::sync::Arc::new({
                    let calls = calls.clone();
                    move || {
                        calls.fetch_add(1, Ordering::SeqCst);
                    }
                }));
                tracker
                    .claim_resource_tracking()
                    .unwrap()
                    .virtual_memory_event(
                        jinnxd_memory::AccessEvent {
                            address: 0,
                            size: 1,
                            access: AccessKind::Write,
                        },
                        jinnxd_memory::RegionTarget::Managed,
                        None,
                    )
                    .unwrap();
                assert_eq!(calls.load(Ordering::SeqCst), 1);
            }
            1 => {
                owner
                    .register_action(Some(std::sync::Arc::new(move |_, _| {
                        let _ = captured.real_address();
                    })))
                    .unwrap();
                assert!(retained.upgrade().is_some());
                owner
                    .register_action(Some(std::sync::Arc::new({
                        let calls = calls.clone();
                        move |_, _| {
                            calls.fetch_add(1, Ordering::SeqCst);
                        }
                    })))
                    .unwrap();
                tracker
                    .claim_resource_tracking()
                    .unwrap()
                    .virtual_memory_event(
                        jinnxd_memory::AccessEvent {
                            address: 0,
                            size: 1,
                            access: AccessKind::Read,
                        },
                        jinnxd_memory::RegionTarget::Managed,
                        None,
                    )
                    .unwrap();
                assert_eq!(calls.load(Ordering::SeqCst), 1);
            }
            2 => {
                let precise = tracker.claim_resource_tracking().unwrap();
                owner_tracking
                    .register_precise_action(
                        0,
                        2 * PAGE_SIZE,
                        Some(std::sync::Arc::new(move |_, _, _| {
                            let _ = captured.real_address();
                            false
                        })),
                    )
                    .unwrap();
                assert!(retained.upgrade().is_some());
                owner_tracking
                    .register_precise_action(
                        0,
                        2 * PAGE_SIZE,
                        Some(std::sync::Arc::new({
                            let calls = calls.clone();
                            move |_, _, _| {
                                calls.fetch_add(1, Ordering::SeqCst);
                                false
                            }
                        })),
                    )
                    .unwrap();
                precise
                    .virtual_memory_event(
                        jinnxd_memory::AccessEvent {
                            address: 0,
                            size: 1,
                            access: AccessKind::Read,
                        },
                        jinnxd_memory::RegionTarget::Managed,
                        None,
                    )
                    .unwrap();
                assert_eq!(calls.load(Ordering::SeqCst), 1);
            }
            _ => {
                owner
                    .register_action(Some(std::sync::Arc::new(move |_, _| {
                        let _ = captured.real_address();
                    })))
                    .unwrap();
                assert!(retained.upgrade().is_some());
                tracker.notify_unmap(PAGE_SIZE, PAGE_SIZE).unwrap();
                assert!(owner.modified_ranges().unwrap().is_empty());
                tracker.notify_map(PAGE_SIZE, PAGE_SIZE).unwrap();
                tracker
                    .claim_resource_tracking()
                    .unwrap()
                    .virtual_memory_event(
                        jinnxd_memory::AccessEvent {
                            address: 0,
                            size: 1,
                            access: AccessKind::Read,
                        },
                        jinnxd_memory::RegionTarget::Managed,
                        None,
                    )
                    .unwrap();
            }
        }
        drop(owner);
        drop(owner_tracking);
        assert!(retained.upgrade().is_none());
        tracker
            .claim_resource_tracking()
            .unwrap()
            .virtual_memory_event(
                jinnxd_memory::AccessEvent {
                    address: 2 * PAGE_SIZE,
                    size: 1,
                    access: AccessKind::Write,
                },
                jinnxd_memory::RegionTarget::Managed,
                None,
            )
            .unwrap();
    }
}

#[test]
fn native_unmap_keeps_action_until_inactive_event_consumes_it() {
    use std::sync::Mutex;
    let backing = GuestBacking::new(3 * PAGE_SIZE as usize).unwrap();
    let mut native = native_memory::space(backing, 3 * PAGE_SIZE as usize).unwrap();
    native.map(0, 0, 3 * PAGE_SIZE).unwrap();
    let tracker = MemoryTracker::new(0, 3 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 3 * PAGE_SIZE).unwrap();
    // SAFETY: this fixture retains the owner without replacing its storage;
    // mapping transitions use the registration until all native views retire.
    let mapping =
        unsafe { NativeMemory::register(tracker.clone(), Arc::new(Mutex::new(native))) }.unwrap();
    let owner = tracker
        .begin_tracking(0, 2 * PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let captured = Arc::new(
        tracker
            .begin_tracking(
                2 * PAGE_SIZE,
                PAGE_SIZE,
                0,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap(),
    );
    let retained = Arc::downgrade(&captured);
    owner
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            let _ = captured.real_address();
        })))
        .unwrap();
    mapping
        .change_mapping(PAGE_SIZE, PAGE_SIZE, false, |native| {
            native.unmap(PAGE_SIZE, PAGE_SIZE)
        })
        .unwrap();
    assert!(retained.upgrade().is_some());
    tracker
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: jinnxd_memory::AccessKind::Read,
            },
            jinnxd_memory::RegionTarget::Guest,
            None,
        )
        .unwrap();
    assert!(retained.upgrade().is_none());
    assert_eq!(mirror_byte(&mapping, 2 * PAGE_SIZE).unwrap(), 0);
    assert!(matches!(
        mirror_byte(&mapping, PAGE_SIZE),
        Err(GuestMemoryError::Unmapped { .. })
    ));
}

#[test]
fn inactive_precise_notifications_consume_nonexempt_actions() {
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let exempt = tracker
        .begin_tracking(0, PAGE_SIZE, 7, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let selected = tracker
        .begin_tracking(0, PAGE_SIZE, 9, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let exempt_calls = Arc::new(AtomicUsize::new(0));
    let selected_calls = Arc::new(AtomicUsize::new(0));
    for (handle, calls) in [
        (&exempt, exempt_calls.clone()),
        (&selected, selected_calls.clone()),
    ] {
        handle
            .register_action(Some(std::sync::Arc::new(move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
            })))
            .unwrap();
    }
    tracker.notify_unmap(0, PAGE_SIZE).unwrap();
    tracker
        .claim_resource_tracking()
        .unwrap()
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: 1,
                access: jinnxd_memory::AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            Some(7),
        )
        .unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    tracker.signal_memory_tracking(0, 1, false).unwrap();
    assert_eq!(exempt_calls.load(Ordering::SeqCst), 1);
    assert_eq!(selected_calls.load(Ordering::SeqCst), 0);
}

fn mirror_byte(memory: &NativeMemory, address: u64) -> Result<u8, GuestMemoryError> {
    let mut output = [0];
    memory.read(address, &mut output)?;
    Ok(output[0])
}

#[test]
fn managed_accesses_check_mapping_and_tracking_across_words() {
    let tracker = MemoryTracker::new(0, 128 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 70 * PAGE_SIZE).unwrap();
    assert!(tracker.is_range_mapped(PAGE_SIZE + 5, 64 * PAGE_SIZE));
    assert!(!tracker.is_range_mapped(60 * PAGE_SIZE, 11 * PAGE_SIZE));
    assert!(matches!(
        tracker.signal_memory_tracking(60 * PAGE_SIZE, 11 * PAGE_SIZE, false),
        Err(GuestMemoryError::Unmapped { address }) if address == 60 * PAGE_SIZE
    ));
    let handle = tracker
        .begin_tracking(
            65 * PAGE_SIZE,
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    handle.reprotect(false).unwrap();
    let access = 30 * PAGE_SIZE + 7..66 * PAGE_SIZE;
    tracker
        .signal_memory_tracking(access.start, access.end - access.start, false)
        .unwrap();
    assert!(!handle.dirty());
    tracker
        .signal_memory_tracking(access.start, access.end - access.start, true)
        .unwrap();
    assert!(handle.dirty());
    let calls = Arc::new(AtomicUsize::new(0));
    handle
        .register_action(Some(Arc::new({
            let calls = calls.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
            }
        })))
        .unwrap();
    tracker
        .signal_memory_tracking(access.start, access.end - access.start, false)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn empty_writes_signal_inside_page_and_keep_later_tracking() {
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handle = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.reprotect(false).unwrap();
    tracker.signal_memory_tracking(0, 0, true).unwrap();
    assert!(!handle.dirty());
    tracker.signal_memory_tracking(1, 0, true).unwrap();
    assert!(handle.dirty());
    handle.reprotect(false).unwrap();
    tracker.signal_memory_tracking(1, 1, true).unwrap();
    assert!(handle.dirty());
}

#[test]
fn managed_only_tracks_managed_writes_without_guest_protection() {
    let tracker = MemoryTracker::new(0, 4 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 4 * PAGE_SIZE).unwrap();
    let guest_handle = tracker
        .begin_tracking(0, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    guest_handle.reprotect(false).unwrap();
    let managed = tracker
        .begin_tracking_batch(
            &[(0, PAGE_SIZE), (PAGE_SIZE, PAGE_SIZE)],
            2,
            jinnxd_memory::RegionFlags::MARKED_ON_LANDING
                | jinnxd_memory::RegionFlags::MANAGED_ONLY,
        )
        .unwrap();
    let marks = Arc::new(AtomicUsize::new(0));
    for handle in &managed {
        let marks = marks.clone();
        handle.register_dirty_event(Arc::new(move || {
            marks.fetch_add(1, Ordering::SeqCst);
        }));
    }
    jinnxd_memory::RegionHandle::reprotect_all_clean(&managed).unwrap();
    assert!(!managed[0].dirty() && !managed[1].dirty());

    // A guest hardware fault event reaches the normal guest handle but not the managed-only ones.
    tracker
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: PAGE_SIZE,
                access: AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Guest,
            None,
        )
        .unwrap();
    assert!(guest_handle.dirty());
    assert!(!managed[0].dirty());
    assert_eq!(marks.load(Ordering::SeqCst), 0);

    // Managed engine writes and landing notifications still mark managed-only handles.
    tracker.signal_memory_tracking(PAGE_SIZE, 16, true).unwrap();
    assert!(managed[1].dirty());
    assert_eq!(marks.load(Ordering::SeqCst), 1);

    tracker.landed(0, 16).unwrap();
    assert!(managed[0].dirty());
    assert_eq!(marks.load(Ordering::SeqCst), 2);

    jinnxd_memory::RegionHandle::dispose_all(&managed).unwrap();
    guest_handle.reprotect(false).unwrap();
    assert!(!guest_handle.dirty());
}

#[test]
fn owner_take_before_read_finds_every_noticed_write() {
    use std::sync::atomic::AtomicU64;
    const STORES: u64 = 100_000;
    let tracker = MemoryTracker::new(0, 4 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 4 * PAGE_SIZE).unwrap();
    let pool = tracker
        .begin_granular_tracking(
            PAGE_SIZE,
            2 * PAGE_SIZE,
            Vec::new(),
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::WRITE_NOTICES,
        )
        .unwrap();
    jinnxd_memory::RegionHandle::reprotect_all_clean(pool.handles()).unwrap();
    let events = Arc::new(AtomicUsize::new(0));
    for handle in pool.handles() {
        let events = events.clone();
        handle.register_dirty_event(Arc::new(move || {
            events.fetch_add(1, Ordering::SeqCst);
        }));
    }
    // The guest bytes of the store's page.
    let bytes = Arc::new(AtomicU64::new(0));
    let writer = std::thread::spawn({
        let tracker = tracker.clone();
        let bytes = bytes.clone();
        move || {
            for value in 1..=STORES {
                tracker
                    .tracked_write(2 * PAGE_SIZE + 8, 8, || {
                        bytes.store(value, Ordering::Relaxed)
                    })
                    .unwrap();
            }
        }
    });
    let mut synced = 0;
    let mut sync = || {
        let mut written = Vec::new();
        pool.take_written(PAGE_SIZE, 2 * PAGE_SIZE, |page| written.push(page))
            .unwrap();
        if !written.is_empty() {
            assert_eq!(written, [1]);
            synced = bytes.load(Ordering::Relaxed);
        }
    };
    while !writer.is_finished() {
        sync();
    }
    writer.join().unwrap();
    sync();
    assert_eq!(synced, STORES);
    assert_eq!(events.load(Ordering::SeqCst), 0);
}

/// A noticed store whose page stops being a notice page between its check and its landing,
/// because another owner started tracking the page and read it, reaches that owner.
#[test]
fn noticed_store_landing_after_notices_end_reaches_new_owner() {
    let tracker = MemoryTracker::new(0, 2 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 2 * PAGE_SIZE).unwrap();
    let pool = tracker
        .begin_granular_tracking(
            PAGE_SIZE,
            PAGE_SIZE,
            Vec::new(),
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::WRITE_NOTICES,
        )
        .unwrap();
    jinnxd_memory::RegionHandle::reprotect_all_clean(pool.handles()).unwrap();
    let mut owner = None;
    tracker
        .tracked_write(PAGE_SIZE + 8, 8, || {
            let handle = tracker
                .begin_tracking(PAGE_SIZE, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
                .unwrap();
            handle.reprotect(false).unwrap();
            assert!(!handle.dirty());
            owner = Some(handle);
        })
        .unwrap();
    assert!(owner.unwrap().dirty());
}

/// An owner clears written handles while a CPU access writes them again. A handle that ends dirty
/// had an event since, or its owner never learns of the write.
#[test]
fn a_write_during_a_clear_runs_its_dirty_event() {
    /// Handles over one page: one write reaches them all, which gives it many chances to meet
    /// the clear.
    const HANDLES: usize = 64;
    const ROUNDS: usize = 20_000;
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handles: Vec<_> = (0..HANDLES)
        .map(|_| {
            let flags = jinnxd_memory::RegionFlags::NONE;
            tracker.begin_tracking(0, PAGE_SIZE, 0, flags).unwrap()
        })
        .collect();
    let events: Arc<[AtomicUsize]> = (0..HANDLES).map(|_| AtomicUsize::new(0)).collect();
    for (index, handle) in handles.iter().enumerate() {
        let events = events.clone();
        handle.register_dirty_event(Arc::new(move || {
            events[index].fetch_add(1, Ordering::SeqCst);
        }));
    }
    let clean = || jinnxd_memory::RegionHandle::reprotect_all_clean(&handles).unwrap();
    let write = || {
        let event = jinnxd_memory::AccessEvent {
            address: 0,
            size: 1,
            access: AccessKind::Write,
        };
        let target = jinnxd_memory::RegionTarget::Managed;
        tracker.virtual_memory_event(event, target, None).unwrap();
    };
    let [started, ended] = [(); 2].map(|()| AtomicUsize::new(0));
    let reach = |count: &AtomicUsize, round| {
        while count.load(Ordering::SeqCst) < round {
            std::hint::spin_loop();
        }
    };
    let unmarked = std::thread::scope(|scope| {
        scope.spawn(|| {
            for round in 1..=ROUNDS {
                reach(&started, round);
                write();
                ended.store(round, Ordering::SeqCst);
            }
        });
        (1..=ROUNDS)
            .map(|round| {
                clean();
                write();
                let before: Vec<_> = events.iter().map(|e| e.load(Ordering::SeqCst)).collect();
                started.store(round, Ordering::SeqCst);
                clean();
                reach(&ended, round);
                let ends = handles.iter().zip(&*events).zip(before);
                ends.filter(|((handle, events), before)| {
                    handle.dirty() && events.load(Ordering::SeqCst) == *before
                })
                .count()
            })
            .sum::<usize>()
    });
    assert_eq!(unmarked, 0);
}
