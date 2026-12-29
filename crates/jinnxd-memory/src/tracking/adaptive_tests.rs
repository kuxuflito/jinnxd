use super::*;
use crate::tracking::{ManagedAccess, MultiRegionHandle, UntrackedMemory};
use crate::{GuestAddressSpace, GuestBacking, MemoryRange, MemoryTracker, PAGE_SIZE, RegionFlags};
use std::sync::{Arc, Mutex};

struct Memory {
    space: GuestAddressSpace,
    tracker: MemoryTracker,
    change_after_compare: AtomicBool,
    fail_second_page: AtomicBool,
    /// Whether each compared page was write-tracked (read-only) at compare time.
    compare_write_tracked: Mutex<Vec<bool>>,
}
impl UntrackedMemory for Memory {
    fn read_untracked(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
        if address >= PAGE_SIZE && self.fail_second_page.load(Ordering::Acquire) {
            return Err(GuestMemoryError::Unmapped { address });
        }
        self.space.read(address, bytes)
    }
    fn matches_untracked(&self, address: u64, bytes: &[u8]) -> Result<bool, GuestMemoryError> {
        let mut current = vec![0; bytes.len()];
        self.space.read(address, &mut current)?;
        let equal = current == bytes;
        let pages = &self.tracker.0.pages;
        self.compare_write_tracked.lock().unwrap().push(
            pages.signal_memory_tracking(address, 1, true) == ManagedAccess::Tracked
                && pages.signal_memory_tracking(address, 1, false) == ManagedAccess::Untracked,
        );
        if equal && self.change_after_compare.swap(false, Ordering::AcqRel) {
            self.space.write(address + 7, b"late")?;
        }
        Ok(equal)
    }
}
struct Setup {
    tracker: MemoryTracker,
    owner: std::cell::RefCell<super::super::MultiRegionQuery>,
    handle: Arc<MultiRegionHandle>,
    memory: Arc<Memory>,
}
fn setup(flags: RegionFlags) -> Setup {
    let tracker = MemoryTracker::new(0, 2 * PAGE_SIZE).unwrap();
    tracker.notify_map(0, 2 * PAGE_SIZE).unwrap();
    let mut space =
        GuestAddressSpace::new(GuestBacking::new((2 * PAGE_SIZE) as usize).unwrap(), 32).unwrap();
    space.map(0, 0, 2 * PAGE_SIZE).unwrap();
    let memory = Arc::new(Memory {
        space,
        tracker: tracker.clone(),
        change_after_compare: AtomicBool::new(false),
        fail_second_page: AtomicBool::new(false),
        compare_write_tracked: Mutex::new(Vec::new()),
    });
    let reader: Arc<dyn UntrackedMemory> = memory.clone();
    tracker.bind_memory(Arc::downgrade(&reader)).unwrap();
    let mut writer = tracker.claim_resource_tracking().unwrap();
    let (query, registration) = writer
        .prepare_precise_tracking(0, 2 * PAGE_SIZE, Vec::new(), Some(PAGE_SIZE), 0, flags)
        .unwrap();
    drop(registration);
    let super::super::PreciseQuery::Granular(query) = query else {
        unreachable!()
    };
    let handle = query.handle().clone();
    let owner = std::cell::RefCell::new(query);
    for child in handle.handles() {
        child.inner.adaptive.volatile.store(
            flags.contains(RegionFlags::ADAPTIVE_VOLATILE),
            Ordering::Release,
        );
        shadow(&owner, child, |shadow| shadow.idle_ms = u64::MAX);
    }
    Setup {
        tracker,
        owner,
        handle,
        memory,
    }
}
fn shadow<R>(
    owner: &std::cell::RefCell<super::super::MultiRegionQuery>,
    handle: &RegionHandle,
    access: impl FnOnce(&mut Shadow) -> R,
) -> R {
    let mut query = owner.borrow_mut();
    let index = query
        .handle
        .handles()
        .iter()
        .position(|candidate| Arc::ptr_eq(&candidate.inner, &handle.inner))
        .unwrap();
    access(&mut query.shadows[index])
}
/// Whether the owner holds no copy of the handle, or drops it at its next
/// check.
fn no_copy(
    owner: &std::cell::RefCell<super::super::MultiRegionQuery>,
    handle: &RegionHandle,
) -> bool {
    handle.inner.adaptive.discarded.load(Ordering::Acquire)
        || shadow(owner, handle, |shadow| shadow.bytes.is_empty())
}
fn query(setup: &Setup, sequence: i32) -> Vec<MemoryRange> {
    let mut ranges = Vec::new();
    setup
        .owner
        .borrow_mut()
        .query_modified_sequence(0, 2 * PAGE_SIZE, sequence, |address, size| {
            ranges.push(MemoryRange::new(address, size));
        })
        .unwrap();
    ranges
}

#[test]
fn hot_queries_skip_identical_bytes_and_upload_changed_bytes() {
    let setup = setup(RegionFlags::ADAPTIVE_VOLATILE);
    let (tracker, handle, memory, owner) =
        (&setup.tracker, &setup.handle, &setup.memory, &setup.owner);
    let first = &handle.handles()[0];
    let policy = &first.inner.adaptive;
    let second = &handle.handles()[1];
    assert_eq!(query(&setup, 1), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    tracker.signal_memory_tracking(7, 4, true).unwrap();
    memory.space.write(7, &[0; 4]).unwrap();
    assert!(query(&setup, 2).is_empty());
    memory.space.write(7, b"next").unwrap();
    assert_eq!(query(&setup, 3), [MemoryRange::new(0, PAGE_SIZE)]);
    assert!(query(&setup, 4).is_empty());
    memory.space.write(PAGE_SIZE + 3, b"neighbor").unwrap();
    assert_eq!(query(&setup, 5), [MemoryRange::new(PAGE_SIZE, PAGE_SIZE)]);
    first.force_dirty();
    assert_eq!(query(&setup, 6), [MemoryRange::new(0, PAGE_SIZE)]);
    let calls = Arc::new(AtomicU64::new(0));
    handle.handles()[0]
        .register_action(Some(Arc::new({
            let calls = calls.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
            }
        })))
        .unwrap();
    assert!(!policy.volatile.load(Ordering::Acquire));
    assert!(no_copy(owner, first));
    tracker.signal_memory_tracking(7, 4, true).unwrap();
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(query(&setup, 7), [MemoryRange::new(0, PAGE_SIZE)]);
    tracker.notify_unmap(PAGE_SIZE, PAGE_SIZE).unwrap();
    assert!(!second.inner.adaptive.volatile.load(Ordering::Acquire));
    assert!(no_copy(owner, second));
}

#[test]
fn invalidated_copies_upload_bytes_that_match_them() {
    // The owner loads part of a volatile page by another path, then a write
    // restores the bytes it copied: comparing with that copy would skip the
    // write, so the next query must upload the page.
    let setup = setup(RegionFlags::ADAPTIVE_VOLATILE);
    let (handle, memory) = (&setup.handle, &setup.memory);
    memory.space.write(7, b"copy").unwrap();
    assert_eq!(query(&setup, 1), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    memory.space.write(7, b"load").unwrap();
    handle.invalidate_copies(7, 4).unwrap();
    memory.space.write(7, b"copy").unwrap();
    assert_eq!(query(&setup, 2), [MemoryRange::new(0, PAGE_SIZE)]);
}

#[test]
fn idle_demotion_protects_compares_and_observes_stores() {
    let setup = setup(RegionFlags::ADAPTIVE_VOLATILE);
    let (tracker, handle, memory, owner) =
        (&setup.tracker, &setup.handle, &setup.memory, &setup.owner);
    let first = &handle.handles()[0];
    let policy = &first.inner.adaptive;
    assert_eq!(query(&setup, 1), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    shadow(owner, first, |shadow| {
        shadow.last_change = 0;
        shadow.idle_ms = 0;
    });
    memory.change_after_compare.store(true, Ordering::Release);
    assert_eq!(query(&setup, 2), [MemoryRange::new(0, PAGE_SIZE)]);
    let write_tracked = memory.compare_write_tracked.lock().unwrap();
    assert_eq!(write_tracked[..2], [false, true]);
    drop(write_tracked);
    assert!(!policy.volatile.load(Ordering::Acquire));
    let mut bytes = [0; 4];
    memory.space.read(7, &mut bytes).unwrap();
    assert_eq!(&bytes, b"late");
    assert!(query(&setup, 3).is_empty());
    shadow(owner, first, |shadow| shadow.idle_ms = 1000);
    policy.volatile.store(true, Ordering::Release);
    tracker.signal_memory_tracking(7, 4, true).unwrap();
    memory.space.write(7, b"late").unwrap();
    assert_eq!(query(&setup, 4), [MemoryRange::new(0, PAGE_SIZE)]);
    assert_eq!(shadow(owner, first, |shadow| shadow.idle_ms), 2000);
    shadow(owner, first, |shadow| {
        shadow.last_change = 0;
        shadow.idle_ms = 0;
    });
    memory.compare_write_tracked.lock().unwrap().clear();
    assert!(query(&setup, 5).is_empty());
    let write_tracked = memory.compare_write_tracked.lock().unwrap();
    assert_eq!(write_tracked[..2], [false, true]);
    assert!(!policy.volatile.load(Ordering::Acquire));
    assert!(!first.dirty());
}

#[test]
fn failed_shadow_read_keeps_both_granules_uploadable() {
    let setup = setup(RegionFlags::ADAPTIVE_VOLATILE);
    let (handle, memory, owner) = (&setup.handle, &setup.memory, &setup.owner);
    let second = &handle.handles()[1];
    assert_eq!(query(&setup, 1), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    let calls = Arc::new(AtomicU64::new(0));
    for child in handle.handles() {
        child.register_dirty_event(Arc::new({
            let calls = calls.clone();
            move || {
                calls.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    memory.space.write(7, b"next").unwrap();
    shadow(owner, second, |shadow| shadow.bytes.clear());
    memory.fail_second_page.store(true, Ordering::Release);
    assert_eq!(query(&setup, 2), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    assert_eq!(calls.load(Ordering::Acquire), 0);
    memory.fail_second_page.store(false, Ordering::Release);
    assert_eq!(query(&setup, 3), [MemoryRange::new(PAGE_SIZE, PAGE_SIZE)]);
    assert!(query(&setup, 4).is_empty());
    assert_eq!(calls.load(Ordering::Acquire), 0);
}

#[test]
fn consecutive_queries_promote_and_scalar_queries_observe_clean() {
    let setup = setup(RegionFlags::ADAPTIVE_VOLATILE);
    let (tracker, handle, memory, owner) =
        (&setup.tracker, &setup.handle, &setup.memory, &setup.owner);
    let first = &handle.handles()[0];
    let policy = &first.inner.adaptive;
    let second = &handle.handles()[1];
    for child in handle.handles() {
        child.inner.adaptive.reset();
    }
    assert_eq!(query(&setup, 1), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    for sequence in 2..=5 {
        // Exercise query-frequency promotion independently of the wall clock's
        // quick-rewrite path.
        policy.protected_at.store(0, Ordering::Release);
        tracker.signal_memory_tracking(7, 1, true).unwrap();
        memory.space.write(7, &[sequence as u8]).unwrap();
        assert_eq!(query(&setup, sequence), [MemoryRange::new(0, PAGE_SIZE)]);
        assert_eq!(policy.volatile.load(Ordering::Acquire), sequence == 5);
    }
    assert!(!first.dirty());
    assert!(no_copy(owner, first));
    let mut ranges = Vec::new();
    owner
        .borrow_mut()
        .query_modified_sequence(0, PAGE_SIZE, 6, |address, size| {
            ranges.push((address, size))
        })
        .unwrap();
    assert_eq!(ranges, [(0, PAGE_SIZE)]);
    ranges.clear();
    owner
        .borrow_mut()
        .query_modified_sequence(0, PAGE_SIZE, 6, |address, size| {
            ranges.push((address, size))
        })
        .unwrap();
    assert!(ranges.is_empty());
    assert_eq!(
        shadow(owner, first, |shadow| shadow.bytes.len()),
        PAGE_SIZE as usize
    );
    for round in 0..4 {
        assert!(query(&setup, 7 + round * 2).is_empty());
        second
            .inner
            .adaptive
            .protected_at
            .store(0, Ordering::Release);
        tracker
            .signal_memory_tracking(PAGE_SIZE + 7, 1, true)
            .unwrap();
        memory.space.write(PAGE_SIZE + 7, &[round as u8]).unwrap();
        assert_eq!(
            query(&setup, 8 + round * 2),
            [MemoryRange::new(PAGE_SIZE, PAGE_SIZE)]
        );
        assert!(!second.inner.adaptive.volatile.load(Ordering::Acquire));
    }
}

#[test]
fn nonadaptive_multi_reports_volatile_children_without_shadow() {
    let setup = setup(RegionFlags::NONE);
    let (tracker, handle, memory, owner) =
        (&setup.tracker, &setup.handle, &setup.memory, &setup.owner);
    let first = &handle.handles()[0];
    let policy = &first.inner.adaptive;
    assert_eq!(query(&setup, 1), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    for sequence in 2..=5 {
        tracker.signal_memory_tracking(7, 1, true).unwrap();
        memory.space.write(7, &[sequence as u8]).unwrap();
        assert_eq!(query(&setup, sequence), [MemoryRange::new(0, PAGE_SIZE)]);
        assert_eq!(policy.volatile.load(Ordering::Acquire), sequence == 5);
    }
    for sequence in 6..=7 {
        let mut ranges = Vec::new();
        owner
            .borrow_mut()
            .query_modified_sequence(0, PAGE_SIZE, sequence, |address, size| {
                ranges.push(MemoryRange::new(address, size));
            })
            .unwrap();
        assert_eq!(ranges, [MemoryRange::new(0, PAGE_SIZE)]);
        assert!(!first.dirty());
        assert!(no_copy(owner, first));
    }
    assert!(memory.compare_write_tracked.lock().unwrap().is_empty());
    assert!(!policy.enabled);
}

#[test]
fn quick_rewrites_promote_only_without_a_pre_action() {
    let setup = setup(RegionFlags::ADAPTIVE_VOLATILE);
    let (tracker, handle, memory) = (&setup.tracker, &setup.handle, &setup.memory);
    for child in handle.handles() {
        child.inner.adaptive.reset();
    }
    assert_eq!(query(&setup, 1), [MemoryRange::new(0, 2 * PAGE_SIZE)]);
    let first = &handle.handles()[0];
    let policy = &first.inner.adaptive;
    for rewrite in 1..=QUICK_REWRITES {
        first.reprotect(false).unwrap();
        // A future protection timestamp makes elapsed time zero, so each
        // write counts as a quick rewrite.
        policy.protected_at.store(u64::MAX, Ordering::Release);
        tracker.signal_memory_tracking(7, 4, true).unwrap();
        memory.space.write(7, b"same").unwrap();
        assert_eq!(
            policy.volatile.load(Ordering::Acquire),
            rewrite == QUICK_REWRITES
        );
    }
    assert_eq!(query(&setup, 2), [MemoryRange::new(0, PAGE_SIZE)]);
    assert!(query(&setup, 3).is_empty());
    let second = &handle.handles()[1];
    let calls = Arc::new(AtomicU64::new(0));
    second
        .register_action(Some(Arc::new({
            let calls = calls.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
            }
        })))
        .unwrap();
    second
        .inner
        .adaptive
        .protected_at
        .store(u64::MAX, Ordering::Release);
    tracker
        .signal_memory_tracking(PAGE_SIZE + 7, 4, true)
        .unwrap();
    memory.space.write(PAGE_SIZE + 7, b"next").unwrap();
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(
        second.inner.adaptive.quick_rewrites.load(Ordering::Acquire),
        0
    );
    assert!(!second.inner.adaptive.volatile.load(Ordering::Acquire));
}
