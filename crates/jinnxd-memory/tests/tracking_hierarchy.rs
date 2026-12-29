use jinnxd_memory::{GuestMemoryError, MemoryTracker, PAGE_SIZE, RegionFlags, UntrackedMemory};
use std::sync::{Arc, Mutex};

/// Memory for a tracker whose handles are not adaptive: never read.
struct Unread;
impl UntrackedMemory for Unread {
    fn read_untracked(&self, _: u64, _: &mut [u8]) -> Result<(), GuestMemoryError> {
        unreachable!("non-adaptive handles are not compared")
    }
    fn matches_untracked(&self, _: u64, _: &[u8]) -> Result<bool, GuestMemoryError> {
        unreachable!("non-adaptive handles are not compared")
    }
}

#[test]
fn granular_push_coalesces_defers_and_reports_forced_handles() {
    let tracker = MemoryTracker::new(0, 4 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 4 * PAGE_SIZE).unwrap();
    let memory: Arc<dyn UntrackedMemory> = Arc::new(Unread);
    tracker.bind_memory(Arc::downgrade(&memory)).unwrap();
    let mut writer = tracker.claim_resource_tracking().unwrap();
    let (query, registration) = writer
        .prepare_precise_tracking(
            0,
            4 * PAGE_SIZE,
            Vec::new(),
            Some(PAGE_SIZE),
            17,
            RegionFlags::NONE,
        )
        .unwrap();
    drop(registration);
    let jinnxd_memory::PreciseQuery::Granular(mut query) = query else {
        unreachable!()
    };
    let handle = query.handle().clone();
    let mut ranges = Vec::new();
    query
        .query_modified_sequence(0, 4 * PAGE_SIZE, 9, |address, size| {
            ranges.push((address, size))
        })
        .unwrap();
    assert_eq!(ranges, [(0, 4 * PAGE_SIZE)]);
    tracker
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: PAGE_SIZE,
                size: 2 * PAGE_SIZE,
                access: jinnxd_memory::AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    ranges.clear();
    query
        .query_modified_sequence(0, 4 * PAGE_SIZE, 9, |address, size| {
            ranges.push((address, size))
        })
        .unwrap();
    assert!(ranges.is_empty());
    // A forced handle is checked again at the sequence number every handle
    // was checked at.
    handle.force_dirty(PAGE_SIZE, PAGE_SIZE).unwrap();
    query
        .query_modified_sequence(0, 4 * PAGE_SIZE, 9, |address, size| {
            ranges.push((address, size))
        })
        .unwrap();
    assert_eq!(ranges, [(PAGE_SIZE, PAGE_SIZE)]);
}

#[test]
fn precise_suppression_and_resource_exemption_keep_action() {
    let tracker = MemoryTracker::new(0, PAGE_SIZE).unwrap();
    tracker.notify_map(0, PAGE_SIZE).unwrap();
    let tracking = tracker
        .begin_granular_tracking(0, PAGE_SIZE, Vec::new(), PAGE_SIZE, 41, RegionFlags::NONE)
        .unwrap();
    let handle = &tracking.handles()[0];
    handle.reprotect(false).unwrap();
    let actions = Arc::new(Mutex::new(Vec::new()));
    handle
        .register_action(Some({
            let actions = actions.clone();
            Arc::new(move |address, size| actions.lock().unwrap().push((address, size)))
        }))
        .unwrap();
    let precise = tracker.claim_resource_tracking().unwrap();
    tracking
        .register_precise_action(0, PAGE_SIZE, Some(Arc::new(|_, _, _| true)))
        .unwrap();
    precise
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 19,
                size: 1,
                access: jinnxd_memory::AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Managed,
            None,
        )
        .unwrap();
    tracker
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: PAGE_SIZE,
                access: jinnxd_memory::AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Guest,
            Some(41),
        )
        .unwrap();
    assert!(!handle.dirty());
    assert!(actions.lock().unwrap().is_empty());
    tracker
        .virtual_memory_event(
            jinnxd_memory::AccessEvent {
                address: 0,
                size: PAGE_SIZE,
                access: jinnxd_memory::AccessKind::Write,
            },
            jinnxd_memory::RegionTarget::Guest,
            None,
        )
        .unwrap();
    assert!(handle.dirty());
    assert_eq!(*actions.lock().unwrap(), [(0, PAGE_SIZE)]);
}

#[test]
fn mapping_queries_ignore_permissions_and_stop_at_first_hole() {
    let tracker = MemoryTracker::new(0, 4 * PAGE_SIZE).unwrap();
    tracker.notify_map(PAGE_SIZE, 2 * PAGE_SIZE).unwrap();
    assert!(tracker.is_range_mapped(PAGE_SIZE + 8, 2 * PAGE_SIZE - 8));
    assert!(!tracker.is_range_mapped(PAGE_SIZE, 3 * PAGE_SIZE));
    assert_eq!(
        tracker.mapped_size(PAGE_SIZE + 8, 4 * PAGE_SIZE),
        2 * PAGE_SIZE - 8
    );
    assert_eq!(tracker.mapped_size(0, 4 * PAGE_SIZE), 0);
}
