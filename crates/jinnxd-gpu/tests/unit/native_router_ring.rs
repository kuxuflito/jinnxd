use super::*;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// A ring whose back answers sync requests with `sync` and reads the other
/// records without applying them, on its own thread, until the front stops.
fn ring_with_back(
    mut sync: impl FnMut(&Shared) + Send + 'static,
) -> (Link, Arc<Shared>, thread::JoinHandle<Ending>) {
    let (link, mut reader) = ring(
        crate::threed_registers::initialized(),
        RegisterState::new_unshadowed(0x3800),
        Arc::default(),
    );
    let shared = link.shared.clone();
    let back = thread::spawn(move || {
        loop {
            let shared = reader.shared.clone();
            reader
                .answer_sync_requests(|| {
                    sync(&shared);
                    Ok(())
                })
                .unwrap();
            if let Woken::Ended(ending) =
                reader.wait_for_records(STOPPED | RETIRED | ENDED, None, Wakes::RecordsOnly)
            {
                return ending;
            }
            while reader.pop().is_some() {}
        }
    });
    (link, shared, back)
}

/// Waits until a side sleeps on `position`, its word.
fn sleeps(position: &AtomicU64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while position.load(Ordering::Acquire) & SLEEPING == 0 {
        assert!(Instant::now() < deadline, "the side never slept");
        thread::yield_now();
    }
}

/// Runs `sync_applied` on its own thread and returns the link once the
/// back answered, failing after ten seconds.
fn sync_applied(link: Link) -> Link {
    let (done, synced) = mpsc::channel();
    thread::spawn(move || {
        let mut link = link;
        link.sync_applied().unwrap();
        done.send(link).unwrap();
    });
    synced
        .recv_timeout(Duration::from_secs(10))
        .expect("the back answers the sync request")
}

/// A back that has read every record and sleeps still answers a sync
/// request, which then releases the front.
#[test]
fn a_sync_request_wakes_a_sleeping_back() {
    let syncs = Arc::new(AtomicUsize::new(0));
    let counted = syncs.clone();
    let (link, shared, back) = ring_with_back(move |_| {
        counted.fetch_add(1, Ordering::Relaxed);
    });
    sleeps(&shared.published.0);
    let mut link = sync_applied(link);
    assert_eq!(syncs.load(Ordering::Relaxed), 1);
    link.stop();
    assert!(back.join().unwrap() == Ending::Stopped);
}

/// A host driver's wake reaches a back that sleeps on the ring, with no record of the front.
#[test]
fn a_host_driver_wake_wakes_a_sleeping_back() {
    let (runtime, _queue) = crate::GpuRuntime::new();
    let (link, mut reader) = ring(
        crate::threed_registers::initialized(),
        RegisterState::new_unshadowed(0x3800),
        runtime.host_driver_wake(),
    );
    let back = thread::spawn(move || {
        reader.host_driver.register_back();
        let woken =
            reader.wait_for_records(STOPPED | RETIRED | ENDED, None, Wakes::RecordsAndHostDriver);
        matches!(woken, Woken::Records) && reader.host_driver.take()
    });
    sleeps(&link.shared.published.0);
    runtime.host_driver_work();
    assert!(back.join().unwrap());
}

/// A front that sleeps on a sync request wakes when the back answers it.
#[test]
fn a_sync_answer_wakes_a_sleeping_front() {
    let (link, _, back) = ring_with_back(|shared| sleeps(&shared.consumed.0));
    let mut link = sync_applied(link);
    link.stop();
    assert!(back.join().unwrap() == Ending::Stopped);
}

/// A request counted while the back creates a sync may follow a value
/// written after that sync began, so the back answers it with another.
#[test]
fn a_request_during_a_sync_gets_its_own() {
    let syncs = Arc::new(AtomicUsize::new(0));
    let counted = syncs.clone();
    let (link, shared, back) = ring_with_back(move |shared| {
        if counted.fetch_add(1, Ordering::Relaxed) == 0 {
            shared.sync_requests.0.fetch_add(1, Ordering::AcqRel);
        }
    });
    let mut link = sync_applied(link);
    let deadline = Instant::now() + Duration::from_secs(10);
    while shared.requests_answered.0.load(Ordering::Acquire) < 2 {
        assert!(
            Instant::now() < deadline,
            "the second request was not answered"
        );
        thread::yield_now();
    }
    assert_eq!(syncs.load(Ordering::Relaxed), 2);
    link.stop();
    assert!(back.join().unwrap() == Ending::Stopped);
}
