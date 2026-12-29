use super::{
    MemoryTracker, Permission, RegionTarget,
    bitmap::{Bitmap, DirtyFlag, DirtyNotices},
    owner::MultiRegionQuery,
    regions::ProtectionBatch,
};
use crate::{GuestMemoryError, MemoryRange};
use std::{
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

pub type RegionSignal = Arc<dyn Fn(u64, u64) + Send + Sync>;
/// A tracking action whose failure must prevent the accessing instruction.
pub type FallibleRegionSignal =
    Arc<dyn Fn(u64, u64) -> Result<(), Box<dyn std::error::Error + Send + Sync>> + Send + Sync>;

fn fallible(action: RegionSignal) -> FallibleRegionSignal {
    Arc::new(move |address, size| {
        action(address, size);
        Ok(())
    })
}
/// Whether a range still holds data its action did not flush; asked right
/// after the action ran.
pub type UnflushedQuery = Arc<dyn Fn(u64, u64) -> bool + Send + Sync>;
pub type PreciseRegionSignal = Arc<dyn Fn(u64, u64, bool) -> bool + Send + Sync>;
pub(super) struct PreciseAction {
    pub signal: PreciseRegionSignal,
    pub _registration: Option<super::resource::RegistrationGuard>,
}

pub type DirtySignal = Arc<dyn Fn() + Send + Sync>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegionFlags(u8);
impl RegionFlags {
    pub const NONE: Self = Self(0);
    pub const ADAPTIVE_VOLATILE: Self = Self(2);
    /// For an owner that reads the handle's bytes at a later point of its own, not at the
    /// signal: an announced write marks the handle only when its bytes intersect the handle's,
    /// and marks it again once the writer reports them in memory
    /// ([`MemoryTracker::landed`](super::MemoryTracker::landed)).
    pub const MARKED_ON_LANDING: Self = Self(4);
    /// Tracks only managed writes (`signal_memory_tracking`, `signal_untracked_write`, `landed`)
    /// without installing host page protection for guest CPU faults.
    pub const MANAGED_ONLY: Self = Self(8);
    /// Starts the handle with write notices: while it is write-tracked for CPU writes only, a
    /// writer that knows of notices reports a write to its pages by marking them written
    /// instead of raising the tracking event; the owner takes the marks with
    /// [`MultiRegionHandle::take_written`]. Unaware writers fault as for any tracked page.
    pub const WRITE_NOTICES: Self = Self(16);
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}
impl std::ops::BitOr for RegionFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// Region state is retained by its virtual regions during signal dispatch. The
/// owner count describes public Rust handles, independently of those snapshots.
pub(super) struct RegionState {
    pub id: i32,
    pub range: MemoryRange,
    pub aligned: Range<u64>,
    /// `RegionFlags::MARKED_ON_LANDING`.
    pub(super) marked_on_landing: bool,
    /// `RegionFlags::MANAGED_ONLY`.
    pub(super) managed_only: bool,
    /// `RegionFlags::WRITE_NOTICES`.
    write_notices: bool,
    pub children: super::regions::ChildRegions,
    pub dirty: DirtyFlag,
    pub unmapped: AtomicBool,
    pub pending: AtomicBool,
    /// The action ran for a neighbour's access before this handle was
    /// reached; the next write counts as following that action.
    pub(super) served: AtomicBool,
    pub action: Mutex<Option<FallibleRegionSignal>>,
    pub precise: Mutex<Option<PreciseAction>>,
    pub(super) resource: Mutex<Option<super::resource_action::ResourceBinding>>,
    pub pre_action: super::monitor::Monitor,
    dirty_events: Mutex<Vec<DirtySignal>>,
    pub adaptive: super::adaptive::Adaptive,
    owners: AtomicUsize,
    disposed: AtomicBool,
}
impl RegionState {
    /// The state of a new handle `id` of `range`, whose pages are `aligned`, with `flags` and
    /// `dirty`; `mapped` when guest memory maps all of `range`.
    fn new(
        id: i32,
        range: MemoryRange,
        aligned: Range<u64>,
        flags: RegionFlags,
        dirty: DirtyFlag,
        mapped: bool,
    ) -> Self {
        Self {
            id,
            range,
            aligned,
            marked_on_landing: flags.contains(RegionFlags::MARKED_ON_LANDING),
            managed_only: flags.contains(RegionFlags::MANAGED_ONLY),
            write_notices: flags.contains(RegionFlags::WRITE_NOTICES),
            children: super::regions::ChildRegions::default(),
            dirty,
            unmapped: AtomicBool::new(!mapped),
            pending: AtomicBool::new(false),
            served: AtomicBool::new(false),
            action: Mutex::new(None),
            precise: Mutex::new(None),
            resource: Mutex::new(None),
            pre_action: super::monitor::Monitor::default(),
            dirty_events: Mutex::new(Vec::new()),
            adaptive: super::adaptive::Adaptive::new(
                flags.contains(RegionFlags::ADAPTIVE_VOLATILE),
            ),
            owners: AtomicUsize::new(1),
            disposed: AtomicBool::new(false),
        }
    }
    /// Whether `event` reaches the handle when it selects the handle's region: a handle marked
    /// on landing only when the event's bytes intersect its own. A fault's event covers its whole
    /// page, so faults reach every handle on the page.
    pub(super) fn reached_by(&self, event: super::AccessEvent) -> bool {
        !self.marked_on_landing
            || self
                .range
                .overlaps(MemoryRange::new(event.address, event.size))
    }
    pub(super) fn resource_action(
        &self,
    ) -> Option<(Arc<super::resource_action::ResourceAction>, usize)> {
        self.resource
            .lock()
            .unwrap()
            .as_ref()
            .and_then(super::resource_action::ResourceBinding::source)
    }

    /// `resource_action`, unless it is of `known`.
    pub(super) fn resource_action_beside(
        &self,
        known: Option<&super::resource_action::ResourceAction>,
    ) -> Option<Arc<super::resource_action::ResourceAction>> {
        let resource = self.resource.lock().unwrap();
        let binding = resource.as_ref()?;
        if known.is_some_and(|known| binding.matches(known)) {
            return None;
        }
        Some(binding.source()?.0)
    }

    pub(super) fn has_write_notices(&self) -> bool {
        self.write_notices
    }
    pub fn required_permission(&self) -> Permission {
        if self.unmapped.load(Ordering::Acquire) {
            Permission::ReadWrite
        } else if self.pending.load(Ordering::Acquire) {
            Permission::None
        } else if self.dirty.load(Ordering::Acquire) {
            Permission::ReadWrite
        } else {
            Permission::Read
        }
    }
    /// Marks the handle written. Its dirty events run when it was clean, so a handle is never
    /// dirty without an event since its owner last cleared it.
    pub fn signal_write(&self, had_action: bool) {
        if !self.dirty.raise(Ordering::AcqRel) {
            let actions = self.dirty_events.lock().unwrap().clone();
            for action in actions {
                action();
            }
            if !had_action {
                self.adaptive.note_rewrite();
            }
        }
        self.dirty.signal_parent();
    }
    pub fn mapping_changed(&self, mapped: bool) {
        if self.unmapped.swap(!mapped, Ordering::AcqRel) == mapped && !mapped {
            self.adaptive.clear();
            self.dirty.store(false, Ordering::Release);
        }
    }
}

/// Owns one real range, its dirty bit, and its synchronous one-shot actions.
pub struct RegionHandle {
    pub(super) inner: Arc<RegionState>,
    pub(super) tracker: MemoryTracker,
}
impl Clone for RegionHandle {
    fn clone(&self) -> Self {
        self.inner.owners.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: self.inner.clone(),
            tracker: self.tracker.clone(),
        }
    }
}
impl Drop for RegionHandle {
    fn drop(&mut self) {
        if self.inner.owners.fetch_sub(1, Ordering::AcqRel) == 1 {
            // A protection failure cannot be ignored: stale restrictions would
            // leave native memory inaccessible after its last owner has gone.
            self.dispose()
                .expect("failed to remove native region protection");
        }
    }
}
impl MemoryTracker {
    pub fn begin_tracking(
        &self,
        address: u64,
        size: u64,
        id: i32,
        flags: RegionFlags,
    ) -> Result<RegionHandle, GuestMemoryError> {
        self.begin_region(address, size, id, flags, Bitmap::new(1), 0)
    }
    /// Begins tracking every `(address, size)` range in `ranges` under one tracker monitor
    /// acquisition and one lock acquisition per region map.
    pub fn begin_tracking_batch(
        &self,
        ranges: &[(u64, u64)],
        id: i32,
        flags: RegionFlags,
    ) -> Result<Vec<RegionHandle>, GuestMemoryError> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let mut aligned_ranges = Vec::with_capacity(ranges.len());
        for &(address, size) in ranges {
            if size == 0 {
                return Err(GuestMemoryError::OutOfRange);
            }
            aligned_ranges.push((
                address,
                size,
                self.0.byte_range(self.0.range(address, size)?),
            ));
        }
        let marked_on_landing = flags.contains(RegionFlags::MARKED_ON_LANDING);
        let managed_only = flags.contains(RegionFlags::MANAGED_ONLY);
        let tracking = self.0.gate.enter();
        if marked_on_landing {
            self.0
                .landing_handles
                .fetch_add(aligned_ranges.len(), Ordering::Relaxed);
        }
        let mut batch = Vec::with_capacity(aligned_ranges.len());
        let mut handles = Vec::with_capacity(aligned_ranges.len());
        for (address, size, aligned) in aligned_ranges {
            let mapped = self.is_range_mapped(address, size);
            let state = Arc::new(RegionState::new(
                id,
                MemoryRange::new(address, size),
                aligned.clone(),
                flags,
                DirtyFlag::new(Bitmap::new(1), 0, mapped),
                mapped,
            ));
            batch.push((aligned, state.clone()));
            handles.push(RegionHandle {
                inner: state,
                tracker: self.clone(),
            });
        }
        self.0
            .regions
            .lock()
            .unwrap()
            .insert_batch(&batch, RegionTarget::Managed, &tracking);
        if !managed_only {
            self.0.guest_regions.lock().unwrap().insert_batch(
                &batch,
                RegionTarget::Guest,
                &tracking,
            );
        }
        Ok(handles)
    }
    fn begin_region(
        &self,
        address: u64,
        size: u64,
        id: i32,
        flags: RegionFlags,
        bitmap: Arc<Bitmap>,
        index: usize,
    ) -> Result<RegionHandle, GuestMemoryError> {
        if size == 0 {
            return Err(GuestMemoryError::OutOfRange);
        }
        let aligned = self.0.byte_range(self.0.range(address, size)?);
        let tracking = self.0.gate.enter();
        let mapped = self.is_range_mapped(address, size);
        let marked_on_landing = flags.contains(RegionFlags::MARKED_ON_LANDING);
        let managed_only = flags.contains(RegionFlags::MANAGED_ONLY);
        if marked_on_landing {
            self.0.landing_handles.fetch_add(1, Ordering::Relaxed);
        }
        let state = Arc::new(RegionState::new(
            id,
            MemoryRange::new(address, size),
            aligned.clone(),
            flags,
            DirtyFlag::new(bitmap, index, mapped),
            mapped,
        ));
        self.0.regions.lock().unwrap().insert(
            aligned.clone(),
            &state,
            RegionTarget::Managed,
            &tracking,
        );
        if !managed_only {
            self.0.guest_regions.lock().unwrap().insert(
                aligned,
                &state,
                RegionTarget::Guest,
                &tracking,
            );
        }
        let result = RegionHandle {
            inner: state,
            tracker: self.clone(),
        };
        Ok(result)
    }
    /// The handles of `size` bytes tracked at `granularity`: a power of two
    /// of at least a page, so handle selection shifts instead of dividing.
    pub(super) fn granular_handle_count(
        &self,
        size: u64,
        granularity: u64,
    ) -> Result<usize, GuestMemoryError> {
        if !granularity.is_power_of_two() || granularity < self.0.page_size as u64 {
            return Err(GuestMemoryError::Unaligned);
        }
        usize::try_from(size.div_ceil(granularity)).map_err(|_| GuestMemoryError::OutOfRange)
    }
    pub fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        inherited: Vec<RegionHandle>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> Result<MultiRegionHandle, GuestMemoryError> {
        if inherited
            .iter()
            .any(|handle| !Arc::ptr_eq(&self.0, &handle.tracker.0))
        {
            return Err(GuestMemoryError::UnsupportedAccess);
        }
        self.0.range(address, size)?;
        let count = self.granular_handle_count(size, granularity)?;
        let bitmap = Bitmap::new(count);
        let mut handles = Vec::with_capacity(count);
        if inherited.is_empty() && count > 0 {
            let marked_on_landing = flags.contains(RegionFlags::MARKED_ON_LANDING);
            let managed_only = flags.contains(RegionFlags::MANAGED_ONLY);
            let mut batch = Vec::with_capacity(count);
            let tracking = self.0.gate.enter();
            if marked_on_landing {
                self.0.landing_handles.fetch_add(count, Ordering::Relaxed);
            }
            for index in 0..count {
                let start = address + index as u64 * granularity;
                let aligned = self.0.byte_range(self.0.range(start, granularity)?);
                let mapped = self.is_range_mapped(start, granularity);
                let state = Arc::new(RegionState::new(
                    id,
                    MemoryRange::new(start, granularity),
                    aligned.clone(),
                    flags,
                    DirtyFlag::new(bitmap.clone(), index, mapped),
                    mapped,
                ));
                batch.push((aligned, state.clone()));
                handles.push(RegionHandle {
                    inner: state,
                    tracker: self.clone(),
                });
            }
            self.0
                .regions
                .lock()
                .unwrap()
                .insert_batch(&batch, RegionTarget::Managed, &tracking);
            if !managed_only {
                self.0.guest_regions.lock().unwrap().insert_batch(
                    &batch,
                    RegionTarget::Guest,
                    &tracking,
                );
            }
        } else {
            for index in 0..count {
                let start = address + index as u64 * granularity;
                let length = granularity;
                let old = inherited.iter().find(|old| {
                    old.real_address() <= start
                        && old.real_address() + old.real_size() >= start + length
                });
                let handle = match old {
                    Some(old) if old.real_address() == start && old.real_size() == length => {
                        let _tracking = self.0.gate.enter();
                        old.inner.dirty.bind(bitmap.clone(), index);
                        old.inner.adaptive.version.fetch_add(1, Ordering::AcqRel);
                        old.clone()
                    }
                    old => {
                        let handle =
                            self.begin_region(start, length, id, flags, bitmap.clone(), index)?;
                        if let Some(old) = old {
                            handle.reprotect(old.dirty())?;
                            // The slot is a leaf lock: release it before the
                            // registration enters the monitors.
                            let action = old.inner.action.lock().unwrap().clone();
                            handle.register_fallible_action(action)?;
                        }
                        handle
                    }
                };
                handles.push(handle);
            }
            for old in inherited {
                if !handles
                    .iter()
                    .any(|handle| Arc::ptr_eq(&handle.inner, &old.inner))
                {
                    old.dispose()?;
                }
            }
        }
        let words = count.div_ceil(64);
        Ok(MultiRegionHandle {
            handles,
            bitmap,
            address,
            size,
            granularity_shift: granularity.trailing_zeros(),
            checked: (0..words).map(|_| AtomicU64::new(0)).collect(),
            unchecked: AtomicUsize::new(count),
        })
    }
}
impl RegionHandle {
    /// Creates an owner-only flush registration for this region's lifetime.
    pub fn resource_registration(
        &self,
        action: FallibleRegionSignal,
        unflushed: UnflushedQuery,
    ) -> super::ResourceRegistration {
        super::ResourceRegistration::new(
            self.tracker.clone(),
            Box::new([self.inner.clone()]),
            action,
            unflushed,
            None,
        )
    }

    pub fn real_address(&self) -> u64 {
        self.inner.range.address
    }
    pub fn real_size(&self) -> u64 {
        self.inner.range.size
    }
    pub fn dirty(&self) -> bool {
        self.inner.dirty.load(Ordering::Acquire)
    }
    pub fn unmapped(&self) -> bool {
        self.inner.unmapped.load(Ordering::Acquire)
    }
    pub fn force_dirty(&self) {
        self.inner.dirty.store(true, Ordering::Release);
        self.invalidate_copy();
    }
    /// Makes the owner's copy of the region stale. An owner that loads part
    /// of the region by another path than this handle calls it: the copy then
    /// differs from the loaded data, and a volatile region compared with it
    /// could skip a later write that restores the copied bytes.
    pub fn invalidate_copy(&self) {
        self.inner.adaptive.version.fetch_add(1, Ordering::AcqRel);
    }
    /// Whether the region needs synchronizing: dirty, or volatile and so never
    /// protected. Counts the check for the volatility policy.
    pub fn dirty_or_volatile(&self) -> bool {
        self.inner.adaptive.checked();
        self.inner.adaptive.volatile.load(Ordering::Acquire) || self.dirty()
    }
    fn update(&self, tracking: &super::monitor::Guard<'_>) -> Result<bool, GuestMemoryError> {
        self.inner.children.update(&self.tracker.0, tracking)
    }
    /// Marks `handles`, all of one tracker, clean and protects them again, as `reprotect(false)`
    /// does for each, with one protection call per run of adjacent regions.
    pub fn reprotect_all_clean<'a>(
        handles: impl IntoIterator<Item = &'a RegionHandle>,
    ) -> Result<(), GuestMemoryError> {
        Self::reprotect_clean(&mut handles.into_iter().map(|handle| (handle, false)))
    }
    /// Applies the protection that `handles`, all of one tracker, require as they are now, with
    /// one protection call per run of adjacent regions. A dirty handle stays dirty.
    pub fn protect_as_required<'a>(
        handles: impl IntoIterator<Item = &'a RegionHandle>,
    ) -> Result<(), GuestMemoryError> {
        let mut handles = handles.into_iter().peekable();
        let Some(tracker) = handles.peek().map(|first| &first.tracker.0) else {
            return Ok(());
        };
        let tracking = tracker.gate.enter();
        let mut batch = ProtectionBatch::default();
        for handle in handles {
            handle.inner.children.collect(&mut batch, &tracking);
        }
        batch.apply(tracker, &tracking)
    }
    pub fn reprotect(&self, as_dirty: bool) -> Result<(), GuestMemoryError> {
        if !as_dirty {
            return Self::reprotect_clean(&mut std::iter::once((self, false)));
        }
        let policy = &self.inner.adaptive;
        if policy.volatile.load(Ordering::Acquire) {
            return Ok(());
        }
        self.inner.dirty.store(true, Ordering::Release);
        let changed = {
            let tracking = self.tracker.0.gate.enter();
            self.update(&tracking)?
        };
        if !changed {
            policy.reprotected_consecutive(
                false,
                false,
                self.inner.pending.load(Ordering::Acquire),
            );
        }
        Ok(())
    }
    pub fn register_action(&self, action: Option<RegionSignal>) -> Result<(), GuestMemoryError> {
        self.register_fallible_action(action.map(fallible))
    }
    /// A failed action remains pending and leaves the range protected.
    pub fn register_fallible_action(
        &self,
        action: Option<FallibleRegionSignal>,
    ) -> Result<(), GuestMemoryError> {
        let retired;
        let result;
        {
            let _pre_action = self.inner.pre_action.enter();
            let arm;
            (retired, arm) = self.swap_action(action);
            result = if arm {
                let tracking = self.tracker.0.gate.enter();
                self.update(&tracking)
            } else {
                Ok(false)
            };
        }
        drop(retired);
        result.map(|_| ())
    }
    /// Registers fallible actions on `actions`, all handles of one tracker, under one tracker
    /// monitor acquisition and coalescing protection updates into one call per contiguous run.
    /// A failed action remains pending and leaves the range protected. As in
    /// [`Self::register_fallible_action`], only a handle that had no action protects again.
    ///
    /// Each handle's pre-action monitor is released before the protection update. The update
    /// only tightens protection to what the handle requires when it is collected, and skips a
    /// handle whose action already ran, so an action that runs in between leaves no access
    /// unprotected.
    pub fn register_fallible_actions_batch<'a>(
        actions: impl IntoIterator<Item = (&'a RegionHandle, Option<FallibleRegionSignal>)>,
    ) -> Result<(), GuestMemoryError> {
        let mut iter = actions.into_iter();
        let Some((first_handle, first_action)) = iter.next() else {
            return Ok(());
        };
        let (lower, _) = iter.size_hint();
        let mut to_arm: Vec<&RegionHandle> = Vec::with_capacity(lower + 1);
        let mut retired: Vec<FallibleRegionSignal> = Vec::new();
        for (handle, action) in std::iter::once((first_handle, first_action)).chain(iter) {
            debug_assert!(
                Arc::ptr_eq(&handle.tracker.0, &first_handle.tracker.0),
                "handles of one tracker"
            );
            let (old, arm) = {
                let _pre_action = handle.inner.pre_action.enter();
                handle.swap_action(action)
            };
            if let Some(old) = old {
                retired.push(old);
            }
            if arm {
                to_arm.push(handle);
            }
        }
        let result = if !to_arm.is_empty() {
            let tracking = first_handle.tracker.0.gate.enter();
            let mut batch = ProtectionBatch::with_capacity(to_arm.len());
            for handle in to_arm {
                if handle.inner.pending.load(Ordering::Acquire) {
                    handle.inner.children.collect_tighten(
                        handle.inner.required_permission(),
                        &mut batch,
                        &tracking,
                    );
                }
            }
            batch.apply(&first_handle.tracker.0, &tracking)
        } else {
            Ok(())
        };
        drop(retired);
        result
    }
    /// Replaces the action under the caller's pre-action monitor. Returns the
    /// retired action and whether protection must change to arm the new one.
    fn swap_action(
        &self,
        action: Option<FallibleRegionSignal>,
    ) -> (Option<FallibleRegionSignal>, bool) {
        self.inner.resource.lock().unwrap().take();
        self.inner.adaptive.clear();
        let pending = action.is_some();
        let retired = std::mem::replace(&mut *self.inner.action.lock().unwrap(), action);
        self.inner.pending.store(pending, Ordering::Release);
        self.inner.served.store(false, Ordering::Release);
        let arm = retired.is_none() && pending;
        (retired, arm)
    }
    pub(super) fn register_precise_action(&self, action: Option<PreciseRegionSignal>) {
        self.set_precise(action.map(|signal| PreciseAction {
            signal,
            _registration: None,
        }));
    }
    pub(super) fn set_precise(&self, action: Option<PreciseAction>) {
        let retired = std::mem::replace(&mut *self.inner.precise.lock().unwrap(), action);
        drop(retired);
    }
    pub fn register_dirty_event(&self, action: DirtySignal) {
        self.inner.dirty_events.lock().unwrap().push(action);
    }
    /// Disposes `handles`, all of one tracker, under one tracker monitor acquisition, coalescing
    /// protection updates into one call per contiguous run.
    pub fn dispose_all<'a>(
        handles: impl IntoIterator<Item = &'a RegionHandle>,
    ) -> Result<(), GuestMemoryError> {
        let all: Vec<&RegionHandle> = handles.into_iter().collect();
        let Some(first) = all.first() else {
            return Ok(());
        };
        debug_assert!(
            all.iter()
                .all(|handle| Arc::ptr_eq(&handle.tracker.0, &first.tracker.0)),
            "handles of one tracker"
        );
        let tracking = first.tracker.0.gate.enter();
        let items: Vec<&Arc<RegionState>> = all
            .iter()
            .filter(|handle| !handle.inner.disposed.load(Ordering::Acquire))
            .map(|handle| &handle.inner)
            .collect();
        if items.is_empty() {
            return Ok(());
        }
        let mut batch = ProtectionBatch::with_capacity(items.len());
        first
            .tracker
            .0
            .regions
            .lock()
            .unwrap()
            .remove_batch(&items, &mut batch, &tracking);
        let guest_items: Vec<_> = items
            .iter()
            .filter(|state| !state.managed_only)
            .cloned()
            .collect();
        if !guest_items.is_empty() {
            first.tracker.0.guest_regions.lock().unwrap().remove_batch(
                &guest_items,
                &mut batch,
                &tracking,
            );
        }
        let apply_result = batch.apply(&first.tracker.0, &tracking);
        let mut landing_count = 0usize;
        let mut retired = Vec::new();
        for state in &items {
            state.disposed.store(true, Ordering::Release);
            if state.marked_on_landing {
                landing_count += 1;
            }
            if let Some(action) = state.precise.lock().unwrap().take() {
                retired.push(action);
            }
        }
        if landing_count != 0 {
            first
                .tracker
                .0
                .landing_handles
                .fetch_sub(landing_count, Ordering::Relaxed);
        }
        drop(tracking);
        drop(retired);
        apply_result
    }
    pub fn dispose(&self) -> Result<(), GuestMemoryError> {
        let tracking = self.tracker.0.gate.enter();
        if self.inner.disposed.load(Ordering::Acquire) {
            return Ok(());
        }
        self.tracker.0.regions.lock().unwrap().remove(
            &self.inner,
            &self.tracker.0,
            self.inner.aligned.clone(),
            &tracking,
        )?;
        if !self.inner.managed_only {
            self.tracker.0.guest_regions.lock().unwrap().remove(
                &self.inner,
                &self.tracker.0,
                self.inner.aligned.clone(),
                &tracking,
            )?;
        }
        self.inner.disposed.store(true, Ordering::Release);
        if self.inner.marked_on_landing {
            self.tracker
                .0
                .landing_handles
                .fetch_sub(1, Ordering::Relaxed);
        }
        let retired = self.inner.precise.lock().unwrap().take();
        drop(tracking);
        drop(retired);
        Ok(())
    }
}

fn selection(
    address: u64,
    size: u64,
    base: u64,
    length: u64,
    granularity_shift: u32,
) -> Result<Range<usize>, GuestMemoryError> {
    let end = address
        .checked_add(size)
        .ok_or(GuestMemoryError::OutOfRange)?;
    if address < base || end > base + length {
        return Err(GuestMemoryError::OutOfRange);
    }
    let first = ((address - base) >> granularity_shift) as usize;
    let offset_end = end - base;
    let partial = offset_end & ((1 << granularity_shift) - 1) != 0;
    Ok(first..if size == 0 {
        first
    } else {
        ((offset_end >> granularity_shift) + u64::from(partial)) as usize
    })
}
/// Modified handles of one contiguous range. The run is protected again as a
/// whole, then reported, before the next run starts; neither step retains a
/// query-wide monitor.
#[derive(Default)]
struct ModifiedRun<'a> {
    /// Each handle, and whether it was also modified at the previous check.
    handles: Vec<(&'a RegionHandle, bool)>,
}
impl<'a> ModifiedRun<'a> {
    fn push(
        &mut self,
        handle: &'a RegionHandle,
        consecutive: bool,
        callback: &mut impl FnMut(u64, u64),
    ) -> Result<(), GuestMemoryError> {
        if let Some((last, _)) = self.handles.last()
            && last.real_address() + last.real_size() != handle.real_address()
        {
            self.finish(callback)?;
        }
        self.handles.push((handle, consecutive));
        Ok(())
    }
    fn finish(&mut self, callback: &mut impl FnMut(u64, u64)) -> Result<(), GuestMemoryError> {
        let (Some((first, _)), Some((last, _))) = (self.handles.first(), self.handles.last())
        else {
            return Ok(());
        };
        let address = first.real_address();
        let end = last.real_address() + last.real_size();
        RegionHandle::reprotect_clean(&mut self.handles.iter().copied())?;
        self.handles.clear();
        callback(address, end - address);
        Ok(())
    }
}

impl RegionHandle {
    /// Marks handles of one tracker clean and protects them again, with one
    /// protection call per run of adjacent regions. Volatile handles are
    /// skipped. The flag beside each handle says whether it was also modified
    /// at the previous check, for the adaptive policy.
    fn reprotect_clean(
        handles: &mut dyn Iterator<Item = (&RegionHandle, bool)>,
    ) -> Result<(), GuestMemoryError> {
        let protected: Vec<_> = handles
            .filter(|(handle, _)| !handle.inner.adaptive.volatile.load(Ordering::Acquire))
            .collect();
        let Some((first, _)) = protected.first() else {
            return Ok(());
        };
        for (handle, _) in &protected {
            handle.inner.dirty.store(false, Ordering::Release);
            handle.inner.adaptive.protected();
        }
        let changed: Vec<bool> = {
            let tracking = first.tracker.0.gate.enter();
            let mut batch = ProtectionBatch::default();
            let changed = protected
                .iter()
                .map(|(handle, _)| {
                    handle.inner.children.collect_tighten(
                        handle.inner.required_permission(),
                        &mut batch,
                        &tracking,
                    )
                })
                .collect();
            batch.apply(&first.tracker.0, &tracking)?;
            changed
        };
        for ((handle, consecutive), changed) in protected.into_iter().zip(changed) {
            handle.inner.adaptive.reprotected_consecutive(
                changed,
                consecutive,
                handle.inner.pending.load(Ordering::Acquire),
            );
        }
        Ok(())
    }
}

/// Children are constructed directly in the shared push bitmap. Queries scan
/// atomic words; only each child's protection update takes the tracking monitor.
pub struct MultiRegionHandle {
    handles: Vec<RegionHandle>,
    bitmap: Arc<Bitmap>,
    address: u64,
    size: u64,
    /// Log2 of the handle size.
    granularity_shift: u32,
    /// The handles checked at the owner's sequence number. `force_dirty`
    /// clears bits on other threads.
    checked: Box<[AtomicU64]>,
    /// The number of clear bits in `checked`.
    unchecked: AtomicUsize,
}
impl MultiRegionHandle {
    /// Creates one owner-only flush registration for these contiguous regions. Untracked writers
    /// that ask for it (`MemoryTracker::unsaved_writes_below`) write over `unsaved`, the
    /// registration's GPU writes.
    pub fn resource_registration(
        &self,
        action: FallibleRegionSignal,
        unflushed: UnflushedQuery,
        unsaved: Option<Arc<dyn super::UnsavedWrites>>,
    ) -> Result<super::ResourceRegistration, GuestMemoryError> {
        let first = self.handles.first().ok_or(GuestMemoryError::OutOfRange)?;
        Ok(super::ResourceRegistration::new(
            first.tracker.clone(),
            self.handles
                .iter()
                .map(|handle| handle.inner.clone())
                .collect(),
            action,
            unflushed,
            unsaved,
        ))
    }

    pub fn handles(&self) -> &[RegionHandle] {
        &self.handles
    }
    /// Attaches a shared summary flag set whenever any handle in this group reports a write.
    pub fn attach_dirty_summary(&self, summary: Arc<AtomicBool>) {
        self.bitmap.attach_summary(summary);
    }
    /// Posts `key` in `notices` at the first write the group reports after the owner took
    /// its key, and now when the group is dirty.
    pub fn attach_dirty_notice(&self, notices: Arc<DirtyNotices>, key: u64) {
        self.bitmap.attach_notice(notices, key);
    }
    /// Lets the group's next write post its key again, for the owner that took it.
    pub fn rearm_dirty_notice(&self) {
        self.bitmap.rearm_notice();
    }
    /// Whether any handle in this group has reported a dirty write since the flag was last cleared.
    pub fn has_any_dirty(&self) -> bool {
        self.bitmap.dirty.load(Ordering::Acquire)
    }
    /// Clears and returns the group-wide dirty summary flag.
    pub fn take_dirty_flag(&self) -> bool {
        self.bitmap.dirty.swap(false, Ordering::AcqRel)
    }
    /// Clears the group-wide dirty summary flag.
    pub fn clear_dirty_flag(&self) {
        self.bitmap.dirty.store(false, Ordering::Release);
    }
    /// Returns the 64-handle dirty bitmap word at `word_index`.
    pub fn dirty_word(&self, word_index: usize) -> u64 {
        self.bitmap.words[word_index].load(Ordering::Acquire)
    }
    fn selection(&self, address: u64, size: u64) -> Result<Range<usize>, GuestMemoryError> {
        selection(
            address,
            size,
            self.address,
            self.size,
            self.granularity_shift,
        )
    }
    /// The bitmap words of `selection`, each with the mask of its selected
    /// bits.
    pub(super) fn words(selection: Range<usize>) -> impl Iterator<Item = (usize, u64)> {
        let mut cursor = selection.start;
        std::iter::from_fn(move || {
            if cursor >= selection.end {
                return None;
            }
            let word = cursor / 64;
            let end = selection.end.min((word + 1) * 64);
            let mask = (u64::MAX << (cursor % 64)) & (u64::MAX >> (64 - (end - word * 64)));
            cursor = end;
            Some((word, mask))
        })
    }
    /// Marks the handles of the range dirty: they report modified at the next
    /// query, even for a sequence number they checked.
    pub fn force_dirty(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.bitmap.signal();
        for index in self.selection(address, size)? {
            let bit = 1 << (index % 64);
            if self.checked[index / 64].fetch_and(!bit, Ordering::AcqRel) & bit != 0 {
                self.unchecked.fetch_add(1, Ordering::AcqRel);
            }
            self.handles[index].force_dirty();
        }
        Ok(())
    }
    /// Makes the owners' copies of the range's handles stale; see
    /// [`RegionHandle::invalidate_copy`].
    pub fn invalidate_copies(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        for index in self.selection(address, size)? {
            self.handles[index].invalidate_copy();
        }
        Ok(())
    }
    /// Reports every modified handle, when a write reached the handle since
    /// the last call.
    pub fn query_modified(
        &self,
        mut callback: impl FnMut(u64, u64),
    ) -> Result<(), GuestMemoryError> {
        if !self.bitmap.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let mut run = ModifiedRun::default();
        for (word, mask) in Self::words(0..self.handles.len()) {
            let mut bits = self.bitmap.words[word].load(Ordering::Acquire) & mask;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= !(1 << bit);
                run.push(&self.handles[word * 64 + bit], false, &mut callback)?;
            }
        }
        run.finish(&mut callback)
    }
    pub fn register_precise_action(
        &self,
        address: u64,
        size: u64,
        action: Option<PreciseRegionSignal>,
    ) -> Result<(), GuestMemoryError> {
        for index in self.selection(address, size)? {
            self.handles[index].register_precise_action(action.clone());
        }
        Ok(())
    }
    /// Disposes every handle in this group under one tracker monitor acquisition, coalescing
    /// protection updates into one call per contiguous run.
    pub fn dispose(&self) -> Result<(), GuestMemoryError> {
        RegionHandle::dispose_all(&self.handles)
    }
    /// The tracker and the pages of its notice tables that hold `address..address + size`.
    fn notice_pages(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(&super::Inner, Range<u64>), GuestMemoryError> {
        self.selection(address, size)?;
        let tracker = &*self
            .handles
            .first()
            .ok_or(GuestMemoryError::OutOfRange)?
            .tracker
            .0;
        Ok((
            tracker,
            super::WriteNotices::pages(address - tracker.address, size),
        ))
    }
    /// The index of the handle that holds page `page` of the tracker's notice tables.
    fn handle_of_page(&self, tracker: &super::Inner, page: u64) -> usize {
        ((tracker.address + (page << crate::PAGE_BITS) - self.address) >> self.granularity_shift)
            as usize
    }
    /// Clears the written marks of the pages of the range, which noticed stores set once their
    /// bytes were in memory, and calls `visit` with the index of each handle that held one; a
    /// handle larger than a page may be visited once a marked page. The owner reads a visited
    /// handle's bytes after this returns: a store that lands after that read marks its page
    /// again.
    pub fn take_written(
        &self,
        address: u64,
        size: u64,
        mut visit: impl FnMut(usize),
    ) -> Result<(), GuestMemoryError> {
        let (tracker, pages) = self.notice_pages(address, size)?;
        if let Some(notices) = tracker.notices() {
            notices.take_written(pages, |page| visit(self.handle_of_page(tracker, page)));
        }
        Ok(())
    }
    /// Clears the announcements of the pages of the range and calls `visit` with the index of
    /// each handle that held one: a noticed store on it may not have landed yet. Called after
    /// the range was armed, which ends its notices, it finds every store that can still land
    /// without a tracking event.
    pub fn take_announced(
        &self,
        address: u64,
        size: u64,
        mut visit: impl FnMut(usize),
    ) -> Result<(), GuestMemoryError> {
        let (tracker, pages) = self.notice_pages(address, size)?;
        if let Some(notices) = tracker.notices() {
            notices.take_announced(pages, |page| visit(self.handle_of_page(tracker, page)));
        }
        Ok(())
    }
    /// Calls `visit` with each part of the range, at most [`super::WRITTEN_GROUP_BYTES`] long
    /// and aligned to it, that may hold written marks; it changes nothing.
    pub fn written_groups(
        &self,
        address: u64,
        size: u64,
        mut visit: impl FnMut(Range<u64>),
    ) -> Result<(), GuestMemoryError> {
        let (tracker, pages) = self.notice_pages(address, size)?;
        let Some(notices) = tracker.notices() else {
            return Ok(());
        };
        let end = address + size;
        notices.written_groups(pages, |page| {
            let start = tracker.address + (page << crate::PAGE_BITS);
            visit(start.max(address)..(start + super::WRITTEN_GROUP_BYTES).min(end));
        });
        Ok(())
    }
}

impl MultiRegionQuery {
    /// Reports the modified handles of the range not checked yet at `number`.
    /// The synchronizing owner borrows its query state exclusively.
    pub fn query_modified_sequence(
        &mut self,
        address: u64,
        size: u64,
        number: i32,
        mut callback: impl FnMut(u64, u64),
    ) -> Result<(), GuestMemoryError> {
        let selection = self.handle.selection(address, size)?;
        self.begin_sequence(number);
        let shared = &self.handle;
        if selection.len() == 1 {
            let index = selection.start;
            let bit = 1 << (index % 64);
            let checked = &shared.checked[index / 64];
            if checked.load(Ordering::Acquire) & bit == 0
                && checked.fetch_or(bit, Ordering::AcqRel) & bit == 0
            {
                shared.unchecked.fetch_sub(1, Ordering::AcqRel);
                let handle = &shared.handles[index];
                if handle.dirty_or_volatile()
                    && !handle.skip_unchanged(&*self.memory, &mut self.shadows[index])?
                {
                    handle.reprotect(false)?;
                    callback(handle.real_address(), handle.real_size());
                }
            }
            return Ok(());
        }
        if shared.unchecked.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut run = ModifiedRun::default();
        for (word, mask) in MultiRegionHandle::words(selection) {
            let unchecked = mask & !shared.checked[word].load(Ordering::Acquire);
            if unchecked == 0 {
                continue;
            }
            let dirty = shared.bitmap.words[word].load(Ordering::Acquire);
            let mut clean = self.clean[word];
            let mut bits = dirty & unchecked;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let bit_mask = 1 << bit;
                bits &= !bit_mask;
                let handle = &shared.handles[word * 64 + bit];
                if handle.skip_unchanged(&*self.memory, &mut self.shadows[word * 64 + bit])? {
                    clean |= bit_mask;
                    continue;
                }
                run.push(handle, clean & bit_mask == 0, &mut callback)?;
                clean &= !bit_mask;
            }
            clean |= !dirty & unchecked;
            self.clean[word] = clean;
            let previous = shared.checked[word].fetch_or(mask, Ordering::AcqRel);
            shared
                .unchecked
                .fetch_sub((mask & !previous).count_ones() as usize, Ordering::AcqRel);
        }
        run.finish(&mut callback)
    }
    /// A new sequence number clears the checked handles, unless none was
    /// checked.
    fn begin_sequence(&mut self, number: i32) {
        let changed = std::mem::replace(&mut self.number, number) != number;
        let shared = &self.handle;
        if changed && shared.unchecked.load(Ordering::Acquire) != shared.handles.len() {
            for word in &shared.checked {
                word.store(0, Ordering::Release);
            }
            shared
                .unchecked
                .store(shared.handles.len(), Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[test]
    fn batched_fallible_actions_arm_fire_and_preserve_failures() {
        let page = crate::HostMemoryLayout::query().page_size as u64;
        let base = 0x10_0000;
        let tracker = MemoryTracker::new(base, page * 4).unwrap();
        tracker.notify_map(base, page * 3).unwrap();
        let handles = tracker
            .begin_tracking_batch(
                &[(base, page), (base + page, page), (base + page * 2, page)],
                1,
                RegionFlags::NONE,
            )
            .unwrap();
        RegionHandle::reprotect_all_clean(&handles).unwrap();

        let hits0 = Arc::new(AtomicUsize::new(0));
        let hits1 = Arc::new(AtomicUsize::new(0));
        let hits2 = Arc::new(AtomicUsize::new(0));
        let a0: FallibleRegionSignal = {
            let hits = hits0.clone();
            Arc::new(move |_, _| {
                hits.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        };
        let a1: FallibleRegionSignal = {
            let hits = hits1.clone();
            Arc::new(move |_, _| {
                if hits.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err(Box::new(io::Error::other("transient")))
                } else {
                    Ok(())
                }
            })
        };
        let a2: FallibleRegionSignal = {
            let hits = hits2.clone();
            Arc::new(move |_, _| {
                hits.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        };

        RegionHandle::register_fallible_actions_batch([
            (&handles[0], Some(a0)),
            (&handles[1], Some(a1)),
            (&handles[2], Some(a2)),
        ])
        .unwrap();

        for index in 0..3 {
            assert!(tracker.reads_signal(base + page * index, page).unwrap());
        }

        // Page 0 succeeds once and clears pending read protection.
        tracker.signal_memory_tracking(base, 4, false).unwrap();
        assert_eq!(hits0.load(Ordering::SeqCst), 1);
        assert!(!tracker.reads_signal(base, page).unwrap());

        // Page 1 fails first and stays pending until a later attempt succeeds.
        assert!(
            tracker
                .signal_memory_tracking(base + page, 4, false)
                .is_err()
        );
        assert_eq!(hits1.load(Ordering::SeqCst), 1);
        assert!(tracker.reads_signal(base + page, page).unwrap());
        tracker
            .signal_memory_tracking(base + page, 4, false)
            .unwrap();
        assert_eq!(hits1.load(Ordering::SeqCst), 2);
        assert!(!tracker.reads_signal(base + page, page).unwrap());

        // Clearing page 2 in a batch retires its action without running it on access.
        RegionHandle::register_fallible_actions_batch([(&handles[2], None)]).unwrap();
        tracker
            .signal_memory_tracking(base + page * 2, 4, false)
            .unwrap();
        assert_eq!(hits2.load(Ordering::SeqCst), 0);

        RegionHandle::dispose_all(&handles).unwrap();
    }
}
