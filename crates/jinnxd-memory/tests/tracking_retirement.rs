#[path = "../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use jinnxd_memory::{AccessKind, MemoryTracker, PAGE_SIZE, RegionHandle};
use region_queries::RegionQueries;
use std::sync::{
    Arc, Barrier,
    atomic::{AtomicBool, Ordering},
};

struct CapturedConsumer {
    releasing: Arc<AtomicBool>,
    handle: RegionHandle,
}
impl CapturedConsumer {
    fn real_address(&self) -> u64 {
        self.handle.real_address()
    }
}
impl Drop for CapturedConsumer {
    fn drop(&mut self) {
        // Published before the captured handle's destructor acquires its gate.
        self.releasing.store(true, Ordering::SeqCst);
    }
}

#[test]
fn event_snapshot_releases_disposed_owner_after_pre_action() {
    let tracker = MemoryTracker::new(0, 4 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 4 * PAGE_SIZE).unwrap();
    let first = tracker
        .begin_tracking(0, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let second = tracker
        .begin_tracking(PAGE_SIZE, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    first.modified_ranges().unwrap();
    second.modified_ranges().unwrap();
    let releasing = Arc::new(AtomicBool::new(false));
    let captured = CapturedConsumer {
        releasing: releasing.clone(),
        handle: tracker
            .begin_tracking(
                2 * PAGE_SIZE,
                PAGE_SIZE,
                0,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap(),
    };
    second.register_dirty_event(std::sync::Arc::new(move || {
        let _ = captured.real_address();
    }));
    let mut others = Vec::new();
    for _ in 0..10 {
        others.push(
            tracker
                .begin_tracking(
                    3 * PAGE_SIZE,
                    PAGE_SIZE,
                    0,
                    jinnxd_memory::RegionFlags::NONE,
                )
                .unwrap(),
        );
    }
    let entered = Arc::new(Barrier::new(2));
    let resume = Arc::new(Barrier::new(2));
    first
        .register_action(Some(std::sync::Arc::new({
            let entered = entered.clone();
            let resume = resume.clone();
            move |_, _| {
                entered.wait();
                resume.wait();
            }
        })))
        .unwrap();
    let writer_done = Arc::new(AtomicBool::new(false));
    let writer = std::thread::spawn({
        let tracker = tracker.clone();
        let done = writer_done.clone();
        move || {
            tracker
                .claim_resource_tracking()
                .unwrap()
                .virtual_memory_event(
                    jinnxd_memory::AccessEvent {
                        address: 0,
                        size: 2 * PAGE_SIZE,
                        access: AccessKind::Write,
                    },
                    jinnxd_memory::RegionTarget::Managed,
                    None,
                )
                .unwrap();
            done.store(true, Ordering::SeqCst);
        }
    });
    entered.wait();
    drop(second);
    // The event snapshot retains the disposed consumer while the first
    // pre-action releases the tracking monitor. Its captured handle must retire
    // after the snapshot releases that monitor.
    let querier = std::thread::spawn(move || {
        others[0].modified_ranges().unwrap();
    });
    querier.join().unwrap();
    resume.wait();
    writer.join().unwrap();
    assert!(writer_done.load(Ordering::SeqCst));
    assert!(releasing.load(Ordering::SeqCst));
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
