use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn readings_ordered_across_threads_are_ordered() {
    // Long enough to cross a segment of the TSC timeline.
    let end = HostInstant::now() + Duration::from_millis(1_500);
    let latest = &AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(move || {
                while HostInstant::now() < end {
                    let published = latest.load(Ordering::Acquire);
                    let now = HostInstant::now().as_nanos();
                    assert!(now >= published, "{now} read after {published}");
                    latest.fetch_max(now, Ordering::AcqRel);
                }
            });
        }
    });
}
