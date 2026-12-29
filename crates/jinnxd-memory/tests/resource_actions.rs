//! Lifetime flush sources preserve publication, replacement and fault ordering.
use jinnxd_memory::{GuestMemoryError, MemoryTracker, PAGE_SIZE, RegionFlags};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::Duration;

#[test]
fn foreign_inheritance_cannot_mix_tracking_monitors() {
    let first = MemoryTracker::new(0, 2 * PAGE_SIZE).unwrap();
    let second = MemoryTracker::new(0, 2 * PAGE_SIZE).unwrap();
    first.notify_map(0, 2 * PAGE_SIZE).unwrap();
    second.notify_map(0, 2 * PAGE_SIZE).unwrap();
    let inherited = first
        .begin_tracking(0, PAGE_SIZE, 0, RegionFlags::NONE)
        .unwrap();
    assert!(matches!(
        second.begin_granular_tracking(
            0,
            2 * PAGE_SIZE,
            vec![inherited],
            PAGE_SIZE,
            0,
            RegionFlags::NONE,
        ),
        Err(GuestMemoryError::UnsupportedAccess)
    ));
}

#[test]
fn published_pages_rearm_after_a_reached_action_is_consumed() {
    let tracker = MemoryTracker::new(0, 3 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 3 * PAGE_SIZE).unwrap();
    let handles = tracker
        .begin_granular_tracking(
            0,
            3 * PAGE_SIZE,
            Vec::new(),
            PAGE_SIZE,
            0,
            RegionFlags::NONE,
        )
        .unwrap();
    handles.query_modified(|_, _| {}).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let current = Arc::new(AtomicBool::new(true));
    let registration = handles
        .resource_registration(
            Arc::new({
                let calls = calls.clone();
                move |address, size| {
                    calls.lock().unwrap().push((address, size));
                    Ok(())
                }
            }),
            Arc::new({
                let current = current.clone();
                move |address, _| address == PAGE_SIZE && current.load(Ordering::Acquire)
            }),
            None,
        )
        .unwrap();
    registration.mark_modified(0, 3 * PAGE_SIZE).unwrap();
    registration.publish().unwrap();
    tracker.signal_memory_tracking(0, 1, false).unwrap();
    assert_eq!(*calls.lock().unwrap(), [(0, 3 * PAGE_SIZE)]);
    tracker
        .signal_memory_tracking(2 * PAGE_SIZE, 1, false)
        .unwrap();
    assert_eq!(calls.lock().unwrap().len(), 1);
    current.store(false, Ordering::Release);
    registration.mark_modified(0, 1).unwrap();
    registration.publish().unwrap();
    tracker.signal_memory_tracking(0, 1, false).unwrap();
    assert_eq!(
        *calls.lock().unwrap(),
        [(0, 3 * PAGE_SIZE), (0, 2 * PAGE_SIZE)]
    );
    tracker.signal_memory_tracking(PAGE_SIZE, 1, true).unwrap();
    let mut modified = Vec::new();
    handles
        .query_modified(|address, size| modified.push((address, size)))
        .unwrap();
    assert_eq!(modified, [(PAGE_SIZE, PAGE_SIZE)]);
}

#[test]
fn a_failed_resource_flush_keeps_the_access_protected() {
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handle = tracker
        .begin_tracking(0, PAGE_SIZE, 0, RegionFlags::NONE)
        .unwrap();
    handle.reprotect(false).unwrap();
    let fail = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let registration = handle.resource_registration(
        Arc::new({
            let (fail, calls) = (fail.clone(), calls.clone());
            move |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                if fail.load(Ordering::Acquire) {
                    Err(Box::new(std::io::Error::other("readback failed")))
                } else {
                    Ok(())
                }
            }
        }),
        Arc::new(|_, _| false),
    );
    registration.mark_modified(0, PAGE_SIZE).unwrap();
    registration.publish().unwrap();
    assert!(matches!(
        tracker.signal_memory_tracking(0, 1, false),
        Err(GuestMemoryError::Tracking(_))
    ));
    fail.store(false, Ordering::Release);
    tracker.signal_memory_tracking(0, 1, false).unwrap();
    tracker.signal_memory_tracking(0, 1, false).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn replacement_waits_for_a_retained_source_fault_to_retire() {
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let handle = tracker
        .begin_tracking(0, PAGE_SIZE, 0, RegionFlags::NONE)
        .unwrap();
    handle.reprotect(false).unwrap();
    let (entered, entry) = mpsc::channel();
    let (resume, resumed) = mpsc::channel();
    let resumed = Mutex::new(resumed);
    let old = handle.resource_registration(
        Arc::new(move |_, _| {
            entered.send(()).unwrap();
            resumed
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            Ok(())
        }),
        Arc::new(|_, _| false),
    );
    old.arm(0, PAGE_SIZE).unwrap();
    let reader = {
        let tracker = tracker.clone();
        std::thread::spawn(move || tracker.signal_memory_tracking(0, 1, false).unwrap())
    };
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let replacement = handle.resource_registration(
        Arc::new({
            let calls = calls.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }),
        Arc::new(|_, _| false),
    );
    drop(old);
    let resumer = std::thread::spawn(move || resume.send(()).unwrap());
    replacement.arm(0, PAGE_SIZE).unwrap();
    resumer.join().unwrap();
    reader.join().unwrap();
    tracker.signal_memory_tracking(0, 1, false).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}
