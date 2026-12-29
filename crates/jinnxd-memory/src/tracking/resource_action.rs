use super::{
    AccessEvent, MAX_ACTION_RUN_HANDLES, MemoryTracker, MultiRegionHandle,
    monitor::Monitor,
    region::{FallibleRegionSignal, RegionState, UnflushedQuery},
    regions::ProtectionBatch,
};
use crate::GuestMemoryError;
use std::{
    cell::{Cell, RefCell},
    ops::Range,
    sync::{Arc, Weak, atomic::Ordering},
};

/// One buffer lifetime's changed pages, accessible only to its resource owner.
/// Recording and publication reuse the storage allocated at construction.
/// Stop publishing this registration before its regions are handed to another
/// source or assigned a single-region action.
pub struct ResourceRegistration {
    source: Arc<ResourceAction>,
    modified: Box<[Cell<u64>]>,
    any_modified: Cell<bool>,
    bound: Box<[Cell<u64>]>,
    selected: RefCell<Vec<(usize, u64)>>,
    protection: RefCell<ProtectionBatch>,
    _owner: std::marker::PhantomData<std::rc::Rc<()>>,
}

/// Keeps a registration's action from running while it lives: an access that reaches an armed
/// page of the registration waits until the hold drops. Taken on the owner's thread through
/// [`ResourceRegistration::hold_actions`]; it holds the registration's source monitor, so the
/// owner takes it before any tracking owner lock or the tracking monitor.
#[must_use = "the action runs again once the hold drops"]
pub struct ActionHold {
    source: Arc<ResourceAction>,
    _owner: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for ActionHold {
    fn drop(&mut self) {
        self.source.gate.release();
    }
}

/// Writes to the guest addresses it is given.
pub type WriteAddresses<'a> = dyn FnMut(Range<u64>) -> Result<(), GuestMemoryError> + 'a;

/// Calls its second argument with each run of guest addresses that an untracked writer wrote in the
/// range it is given.
pub type WrittenRuns<'a> = dyn FnMut(Range<u64>, &mut dyn FnMut(Range<u64>)) + 'a;

/// GPU writes to a registration's pages that guest memory lacks until its action or its owner
/// saves them.
pub trait UnsavedWrites: Send + Sync {
    /// Has `write` write the guest range `range`, in parts and in ascending order, without
    /// signalling tracking, so that no save of the GPU writes replaces the bytes.
    fn write_over(
        &self,
        range: Range<u64>,
        write: &mut WriteAddresses<'_>,
    ) -> Result<(), GuestMemoryError>;

    /// Keeps the bytes an untracked writer just wrote in guest range `range` from the saves of the
    /// GPU writes that came while it wrote, and returns whether an unsaved one is there. `written`
    /// tells the bytes, and is asked only about pages with an unsaved GPU write.
    fn keep_written(&self, range: Range<u64>, written: &mut WrittenRuns<'_>) -> bool;
}

/// The registrations whose pages in a range of guest memory had a GPU write, saved or not, for an
/// untracked writer whose bytes follow the unsaved ones.
pub struct UnsavedWritesBelow(pub(super) Vec<Arc<dyn UnsavedWrites>>);

impl UnsavedWritesBelow {
    /// Whether no registration had a GPU write to a page of the range.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Has `write` write the guest range `range` over all of them, in parts and in ascending
    /// order.
    pub fn write_over(
        &self,
        range: Range<u64>,
        write: &mut WriteAddresses<'_>,
    ) -> Result<(), GuestMemoryError> {
        fn over(
            owners: &[Arc<dyn UnsavedWrites>],
            range: Range<u64>,
            write: &mut WriteAddresses<'_>,
        ) -> Result<(), GuestMemoryError> {
            match owners {
                [] => write(range),
                [owner, rest @ ..] => {
                    owner.write_over(range, &mut |part| over(rest, part, &mut *write))
                }
            }
        }
        over(&self.0, range, write)
    }

    /// Keeps the bytes just written in guest range `range`, which `written` tells, from the saves
    /// of the GPU writes that came while they were written. True when an unsaved GPU write is
    /// there. The writer signals its write and asks the tracker again for `self` first, which then
    /// has the registrations of those writes; on true it signals again.
    pub fn keep_written(&self, range: &Range<u64>, written: &mut WrittenRuns<'_>) -> bool {
        let mut kept = false;
        for owner in &self.0 {
            kept |= owner.keep_written(range.clone(), written);
        }
        kept
    }
}

pub(super) struct ResourceBinding {
    source: Weak<ResourceAction>,
    index: usize,
}

pub(super) struct ResourceAction {
    tracker: MemoryTracker,
    handles: Box<[Arc<RegionState>]>,
    action: FallibleRegionSignal,
    unflushed: UnflushedQuery,
    /// What an untracked writer writes over (`MemoryTracker::unsaved_writes_below`).
    unsaved: Option<Arc<dyn UnsavedWrites>>,
    gate: Monitor,
}

impl ResourceBinding {
    pub(super) fn source(&self) -> Option<(Arc<ResourceAction>, usize)> {
        Some((self.source.upgrade()?, self.index))
    }

    pub(super) fn matches(&self, source: &ResourceAction) -> bool {
        std::ptr::eq(self.source.as_ptr(), source)
    }
}

impl ResourceRegistration {
    pub(super) fn new(
        tracker: MemoryTracker,
        handles: Box<[Arc<RegionState>]>,
        action: FallibleRegionSignal,
        unflushed: UnflushedQuery,
        unsaved: Option<Arc<dyn UnsavedWrites>>,
    ) -> Self {
        let words = handles.len().div_ceil(64);
        let protection = {
            let tracking = tracker.0.gate.enter();
            let children = handles
                .iter()
                .map(|handle| handle.children.len(&tracking))
                .sum();
            ProtectionBatch::with_capacity(children)
        };
        Self {
            source: Arc::new(ResourceAction {
                tracker,
                handles,
                action,
                unflushed,
                unsaved,
                gate: Monitor::default(),
            }),
            modified: (0..words).map(|_| Cell::new(0)).collect(),
            any_modified: Cell::new(false),
            bound: (0..words).map(|_| Cell::new(0)).collect(),
            selected: RefCell::new(Vec::with_capacity(words)),
            protection: RefCell::new(protection),
            _owner: std::marker::PhantomData,
        }
    }

    fn selection(&self, address: u64, size: u64) -> Result<Range<usize>, GuestMemoryError> {
        let end = address
            .checked_add(size)
            .ok_or(GuestMemoryError::OutOfRange)?;
        let handles = &self.source.handles;
        let (Some(first), Some(last)) = (handles.first(), handles.last()) else {
            return Err(GuestMemoryError::OutOfRange);
        };
        if address < first.range.address || end > last.range.end_address() {
            return Err(GuestMemoryError::OutOfRange);
        }
        let start = handles.partition_point(|handle| handle.range.end_address() <= address);
        let end = if size == 0 {
            start
        } else {
            handles.partition_point(|handle| handle.range.address < end)
        };
        Ok(start..end)
    }

    /// Records pages written by the resource owner for the next publication.
    pub fn mark_modified(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        let selection = self.selection(address, size)?;
        if selection.is_empty() {
            return Ok(());
        }
        self.any_modified.set(true);
        for (word, mask) in MultiRegionHandle::words(selection) {
            self.modified[word].set(self.modified[word].get() | mask);
        }
        Ok(())
    }

    /// Visits changed page runs without consuming them, before their marker.
    pub fn visit_modified<E>(
        &self,
        mut visit: impl FnMut(u64, u64) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut run: Option<Range<u64>> = None;
        for (word, modified) in self.modified.iter().enumerate() {
            let mut bits = modified.get();
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let handle = &self.source.handles[word * 64 + bit];
                if let Some(previous) = &mut run {
                    if previous.end == handle.range.address {
                        previous.end = handle.range.end_address();
                        continue;
                    }
                    visit(previous.start, previous.end - previous.start)?;
                }
                run = Some(handle.range.address..handle.range.end_address());
            }
        }
        if let Some(run) = run {
            visit(run.start, run.end - run.start)?;
        }
        Ok(())
    }

    /// Publishes the recorded page debt after its renderer marker was issued.
    pub fn publish(&self) -> Result<(), GuestMemoryError> {
        if !self.any_modified.replace(false) {
            return Ok(());
        }
        self.arm_words(self.modified.iter().enumerate().filter_map(|(word, bits)| {
            let bits = bits.replace(0);
            (bits != 0).then_some((word, bits))
        }))
    }

    /// Keeps the action from running until the returned hold drops, so the owner can arm pages
    /// and bring its own state up to date before an access to them is served. The action
    /// already running finishes first.
    pub fn hold_actions(&self) -> ActionHold {
        self.source.gate.acquire();
        ActionHold {
            source: self.source.clone(),
            _owner: std::marker::PhantomData,
        }
    }

    /// Arms an inherited range whose marker was already published.
    pub fn arm(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.arm_words(MultiRegionHandle::words(self.selection(address, size)?))
    }

    /// Lifts the trap of the armed pages of `address..address + size` that hold no unflushed
    /// data, as the action does once it served an access: the owner flushed them itself. A
    /// page with unflushed data stays armed.
    pub fn release(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        let selection = self.selection(address, size)?;
        let _source = self.source.gate.enter();
        let mut selected = self.selected.borrow_mut();
        selected.clear();
        // The owner's query runs before the tracking monitor is entered.
        for (word, bits) in MultiRegionHandle::words(selection) {
            let mut bits = bits & self.bound[word].get();
            let mut flushed = 0;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let handle = &self.source.handles[word * 64 + bit as usize];
                if !(self.source.unflushed)(handle.range.address, handle.range.size) {
                    flushed |= 1 << bit;
                }
            }
            if flushed != 0 {
                selected.push((word, flushed));
            }
        }
        let tracking = self.source.tracker.0.gate.enter();
        let mut batch = self.protection.borrow_mut();
        for &(word, mut bits) in &*selected {
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let handle = &self.source.handles[word * 64 + bit];
                let bound = handle
                    .resource
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|binding| binding.matches(&self.source));
                if bound && handle.pending.swap(false, Ordering::AcqRel) {
                    handle.children.collect(&mut batch, &tracking);
                }
            }
        }
        batch.apply(&self.source.tracker.0, &tracking)
    }

    fn arm_words(&self, words: impl Iterator<Item = (usize, u64)>) -> Result<(), GuestMemoryError> {
        let mut retired = Vec::new();
        let result = {
            let _source = self.source.gate.enter();
            let mut selected = self.selected.borrow_mut();
            selected.clear();
            selected.extend(words);
            for &(word, bits) in &*selected {
                let mut bits = bits & !self.bound[word].get();
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    let mask = 1 << bit;
                    bits &= bits - 1;
                    let index = word * 64 + bit;
                    let handle = &self.source.handles[index];
                    let _pre_action = handle.pre_action.enter();
                    let _tracking = self.source.tracker.0.gate.enter();
                    retired.extend(handle.action.lock().unwrap().take());
                    *handle.resource.lock().unwrap() = Some(ResourceBinding {
                        source: Arc::downgrade(&self.source),
                        index,
                    });
                    self.bound[word].set(self.bound[word].get() | mask);
                }
            }
            let tracking = self.source.tracker.0.gate.enter();
            let mut batch = self.protection.borrow_mut();
            for &(word, mut bits) in &*selected {
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let handle = &self.source.handles[word * 64 + bit];
                    handle.adaptive.clear();
                    handle.served.store(false, Ordering::Release);
                    if !handle.pending.swap(true, Ordering::AcqRel) {
                        handle.children.collect(&mut batch, &tracking);
                    }
                }
            }
            batch.apply(&self.source.tracker.0, &tracking)
        };
        drop(retired);
        result
    }
}

impl ResourceAction {
    pub(super) fn unsaved(&self) -> Option<&Arc<dyn UnsavedWrites>> {
        self.unsaved.as_ref()
    }

    fn continues(&self, handle: &RegionState) -> bool {
        !handle.unmapped.load(Ordering::Acquire)
            && handle.pending.load(Ordering::Acquire)
            && handle
                .resource
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|binding| binding.matches(self))
    }

    /// Runs on the accessing thread, without a tracking guard or owner borrow.
    pub(super) fn call(
        &self,
        reached: usize,
        event: AccessEvent,
    ) -> Result<bool, GuestMemoryError> {
        let _source = self.gate.enter();
        let mut guards: [_; MAX_ACTION_RUN_HANDLES] = std::array::from_fn(|_| None);
        guards[0] = Some(self.handles[reached].pre_action.enter());
        if !self.continues(&self.handles[reached]) {
            return Ok(false);
        }
        let mut indices = [0; MAX_ACTION_RUN_HANDLES];
        indices[0] = reached;
        let mut count = 1;
        let mut first = reached;
        let mut last = reached;
        while count < MAX_ACTION_RUN_HANDLES && last + 1 < self.handles.len() {
            let next = &self.handles[last + 1];
            let Some(guard) = next.pre_action.try_enter() else {
                break;
            };
            if !self.continues(next) || self.handles[last].range.end_address() != next.range.address
            {
                break;
            }
            last += 1;
            guards[count] = Some(guard);
            indices[count] = last;
            count += 1;
        }
        while count < MAX_ACTION_RUN_HANDLES && first > 0 {
            let previous = &self.handles[first - 1];
            let Some(guard) = previous.pre_action.try_enter() else {
                break;
            };
            if !self.continues(previous)
                || previous.range.end_address() != self.handles[first].range.address
            {
                break;
            }
            first -= 1;
            guards[count] = Some(guard);
            indices[count] = first;
            count += 1;
        }
        let handle = &self.handles[reached];
        let start = if first == reached {
            event.address.max(handle.range.address)
        } else {
            self.handles[first].range.address
        };
        let end = if last == reached {
            event
                .address
                .saturating_add(event.size)
                .min(handle.range.end_address())
        } else {
            self.handles[last].range.end_address()
        };
        (self.action)(start, end.saturating_sub(start)).map_err(GuestMemoryError::Tracking)?;
        let mut flushed = [false; MAX_ACTION_RUN_HANDLES];
        flushed[0] = true;
        for (position, &index) in indices[..count].iter().enumerate().skip(1) {
            let handle = &self.handles[index];
            flushed[position] = !(self.unflushed)(handle.range.address, handle.range.size);
        }
        let tracking = self.tracker.0.gate.enter();
        let mut batch = ProtectionBatch::default();
        for (position, &index) in indices[..count].iter().enumerate() {
            let handle = &self.handles[index];
            if flushed[position]
                && handle
                    .resource
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|binding| binding.matches(self))
            {
                handle.pending.store(false, Ordering::Release);
                if index != reached {
                    handle.served.store(true, Ordering::Release);
                }
                handle.children.collect(&mut batch, &tracking);
            }
        }
        batch.apply(&self.tracker.0, &tracking)?;
        Ok(true)
    }
}
