//! Region-owned tracking signals run synchronously on the accessing thread.
use crate::{AccessKind, GuestMemoryError, HostMemoryLayout, MemoryRange};
use std::{
    io,
    ops::Range,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

mod adaptive;
mod bitmap;
mod mirror;
mod monitor;
mod notices;
pub(crate) use notices::{ANNOUNCED_BIT, LEVEL_BITS, LEVELS, NOTICE_BIT};
mod owner;
mod page_flags;
pub(crate) use page_flags::{PAGE_PAIR_BITS, WORD_PAGE_BITS, WRITE_TRACKED_BIT};
mod region;
mod resource;
mod resource_action;
pub use resource::{PreciseQuery, PreciseRegistration, ResourceTrackingOwner};
pub use resource_action::{
    ActionHold, ResourceRegistration, UnsavedWrites, UnsavedWritesBelow, WriteAddresses,
    WrittenRuns,
};
mod regions;
pub use bitmap::DirtyNotices;
pub use mirror::UntrackedMemory;
pub use monitor::{Guard as MemoryMonitorGuard, Monitor as MemoryMonitor};
use notices::WRITTEN_GROUP_BYTES;
pub(crate) use notices::WriteNotices;
pub use owner::{MultiRegionQuery, RegionQuery};
use page_flags::{ManagedAccess, ManagedPageFlags};
pub use region::{
    DirtySignal, FallibleRegionSignal, MultiRegionHandle, PreciseRegionSignal, RegionFlags,
    RegionHandle, RegionSignal, UnflushedQuery,
};

/// Bounds the neighbouring data one fault flushes beyond its reached handle.
const MAX_ACTION_RUN_HANDLES: usize = 16;

/// The tracking id of write watches: guest shader code pages, and the pages
/// whose device copy table entries are holes. No writer exempts it, so
/// every tracked write marks the watches it overlaps, and a writer that
/// bypasses tracking marks them with [`MemoryTracker::signal_untracked_write`].
pub const WATCH_RESOURCE: i32 = 4;
/// The tracking id of host driver images' storage, which the GPU writes through imported
/// memory, outside tracking. The host driver's texel writes exempt it, as the image already
/// holds the texels they write.
pub const HOST_DRIVER_IMAGE_RESOURCE: i32 = 5;
/// The tracking id of host driver pool buffers whose authoritative copy lives in device
/// memory and is synchronized on demand between guest RAM and VRAM. Host driver readbacks
/// exempt it so writing GPU results back into guest RAM does not mark the buffer CPU-dirty.
pub const HOST_DRIVER_BUFFER_RESOURCE: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessEvent {
    pub address: u64,
    pub size: u64,
    pub access: AccessKind,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionTarget {
    Managed,
    Guest,
}
/// Tracking protection of a range, for host pages and managed page flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Permission {
    None,
    Read,
    ReadWrite,
}
impl Permission {
    fn intersection(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, _) | (_, Self::None) => Self::None,
            (Self::Read, _) | (_, Self::Read) => Self::Read,
            _ => Self::ReadWrite,
        }
    }
}
/// The applied tracking state of a virtual region: its protection, and on the managed target
/// whether its write-tracked pages are notice pages (`noticed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegionProtection {
    pub permission: Permission,
    pub noticed: bool,
}

type InvalidAccessHandler = Arc<dyn Fn(u64) + Send + Sync>;

/// A precise action and the handle it belongs to, collected under the
/// tracking monitor and run after it is released.
struct PreciseCall {
    handle: Arc<region::RegionState>,
    action: PreciseRegionSignal,
}

pub(crate) struct Inner {
    pub address: u64,
    pub size: u64,
    pub page_size: usize,
    resource_owner: AtomicBool,
    pub pages: ManagedPageFlags,
    /// The write notice tables, allocated when a handle with write notices first makes a notice
    /// page, so a tracker whose handles take none allocates none.
    notices: std::sync::OnceLock<WriteNotices>,
    /// The tracking monitor. Locks are taken in this order, and none of an
    /// earlier kind while one of a later kind is held:
    ///
    /// 1. a resource source's monitor, then the pre-action monitors of its
    ///    regions;
    /// 2. the locks of tracking owners: a buffer's modified ranges and their
    ///    migration links, a texture's flush state and the texture cache's
    ///    lists, a channel wait event's watch list, and any other lock held
    ///    while calling into this tracker;
    /// 3. this monitor;
    /// 4. leaf locks: the region lists, a region's action, precise, resource
    ///    and dirty event slots, the dirty flag's inherited bindings, the
    ///    precise registry, and the locks dirty events take (a texture group
    ///    handle's `overlaps`, `disposed_textures` and `deferred_copy`, a
    ///    channel wait event's state).
    ///
    /// The tracker does not call owner code under this monitor: fault and
    /// resource actions, precise actions, unflushed queries and the invalid
    /// access handler run after it is released, provided the caller does not
    /// already own it, and retired actions drop after it. Dirty events run
    /// under it, so they take only leaf locks and call neither the tracker
    /// nor an owner. No leaf lock is held while entering this monitor.
    pub gate: monitor::Monitor,
    pub base: AtomicUsize,
    regions: Mutex<regions::Regions>,
    guest_regions: Mutex<regions::Regions>,
    invalid_access: Mutex<Option<InvalidAccessHandler>>,
    memory: std::sync::OnceLock<Weak<dyn UntrackedMemory>>,
    /// Counts the unmappings that reached a managed handle.
    unmaps: AtomicU64,
    /// Counts the live handles marked on landing, so that `landed` costs one load while there
    /// are none. A handle counts once it is armed, before any write it must see is announced.
    landing_handles: AtomicUsize,
}

/// Mapping presence and managed tracking protection are packed page flags.
/// Virtual regions own host protection independently; their permission cache
/// is range-sized.
#[derive(Clone)]
pub struct MemoryTracker(pub(crate) Arc<Inner>);
impl MemoryTracker {
    pub fn new(address: u64, size: u64) -> Result<Self, GuestMemoryError> {
        let page_size = HostMemoryLayout::query().page_size;
        if size == 0
            || !address.is_multiple_of(page_size as u64)
            || !size.is_multiple_of(page_size as u64)
        {
            return Err(GuestMemoryError::Unaligned);
        }
        if address.checked_add(size).is_none_or(|end| end > 1 << 39) {
            return Err(GuestMemoryError::OutOfRange);
        }
        Ok(Self(Arc::new(Inner {
            address,
            size,
            page_size,
            resource_owner: AtomicBool::new(false),
            pages: ManagedPageFlags::new(size),
            notices: std::sync::OnceLock::new(),
            gate: monitor::Monitor::default(),
            base: AtomicUsize::new(0),
            regions: Mutex::new(regions::Regions::default()),
            guest_regions: Mutex::new(regions::Regions::default()),
            invalid_access: Mutex::new(None),
            memory: std::sync::OnceLock::new(),
            unmaps: AtomicU64::new(0),
            landing_handles: AtomicUsize::new(0),
        })))
    }
    pub fn address(&self) -> u64 {
        self.0.address
    }
    pub fn size(&self) -> u64 {
        self.0.size
    }
    /// Calls `visit` with the guest range of each group of pages whose noticed stores may have
    /// marked them written, in time proportional to the marked groups. One owner scans at a
    /// time, and takes no written marks during the scan: the scan clears and restores the
    /// levels above the groups, and a group marked again by a take meanwhile could be missed.
    pub fn written_groups(&self, mut visit: impl FnMut(Range<u64>)) {
        let inner = &self.0;
        let Some(notices) = inner.notices() else {
            return;
        };
        let end = inner.address + inner.size;
        notices.marked_groups(|page| {
            let start = inner.address + (page << crate::PAGE_BITS);
            visit(start..(start + WRITTEN_GROUP_BYTES).min(end));
        });
    }
    pub fn set_invalid_access_handler(&self, handler: Arc<dyn Fn(u64) + Send + Sync>) {
        *self.0.invalid_access.lock().unwrap() = Some(handler);
    }
    #[inline]
    pub fn virtual_memory_event(
        &self,
        event: AccessEvent,
        target: RegionTarget,
        exempt_id: Option<i32>,
    ) -> Result<bool, GuestMemoryError> {
        self.event(event, target, exempt_id)
    }
    /// Signals a precise write: the precise actions of the mapped handles it
    /// reaches, except those of `exempt_id`, run after the tracking monitor
    /// is released, and the other handles are signalled as for any write.
    /// `calls` is storage for the actions, left holding them.
    ///
    /// The actions run without the monitor only when the caller does not
    /// already own it; the resource writer never calls this from a tracking
    /// callback.
    fn precise_event(
        &self,
        event: AccessEvent,
        target: RegionTarget,
        exempt_id: Option<i32>,
        calls: &mut Vec<PreciseCall>,
    ) -> Result<bool, GuestMemoryError> {
        let range = event.address..event.address + event.size;
        let tracking = self.0.gate.enter();
        let selected = self
            .0
            .list(target)
            .lock()
            .unwrap()
            .select(range.clone(), &tracking);
        let mut complete = true;
        for region in &selected {
            let mut index = 0;
            while let Some(handle) = region.handle(&tracking, index) {
                index += 1;
                if exempt_id == Some(handle.id) {
                    continue;
                }
                let action = if handle.unmapped.load(Ordering::Acquire) {
                    None
                } else {
                    handle
                        .precise
                        .lock()
                        .unwrap()
                        .as_ref()
                        .map(|action| action.signal.clone())
                };
                match action {
                    Some(action) => calls.push(PreciseCall { handle, action }),
                    None => complete = false,
                }
            }
        }
        if calls.is_empty() {
            return self.signal(event, exempt_id, Some(&[]), tracking, selected);
        }
        drop(tracking);
        drop(selected);
        let reached = calls.len();
        let write = event.access == AccessKind::Write;
        calls.retain(|call| (call.action)(event.address, event.size, write));
        if complete && calls.len() == reached {
            return Ok(true);
        }
        // The regions may have changed while the monitor was released.
        let tracking = self.0.gate.enter();
        let selected = self.0.list(target).lock().unwrap().select(range, &tracking);
        self.signal(event, exempt_id, Some(calls), tracking, selected)
    }
    fn event(
        &self,
        event: AccessEvent,
        target: RegionTarget,
        exempt_id: Option<i32>,
    ) -> Result<bool, GuestMemoryError> {
        // An address outside the tracked space, such as the base view's
        // guard, is out of range, as `signal_memory_tracking` reports it.
        if let Err(error) = self.0.offset(event.address, event.size) {
            self.invalid_access(event.address);
            return Err(error);
        }
        let tracking = self.0.gate.enter();
        let selected = self
            .0
            .list(target)
            .lock()
            .unwrap()
            .select(event.address..event.address + event.size, &tracking);
        if selected.is_empty() {
            if self.is_range_mapped(event.address, event.size) {
                let address = event.address & !(self.0.page_size as u64 - 1);
                self.0.reprotect_range(
                    address..address + self.0.page_size as u64,
                    Permission::ReadWrite,
                    target,
                )?;
                return Ok(true);
            }
            drop(tracking);
            self.invalid_access(event.address);
            return Err(GuestMemoryError::Unmapped {
                address: event.address,
            });
        }
        self.signal(event, exempt_id, None, tracking, selected)
    }
    /// Signals an access to the selected regions' handles under `tracking`,
    /// which it releases around actions. A precise event passes the handles
    /// whose precise action took the write; they are skipped.
    fn signal(
        &self,
        event: AccessEvent,
        exempt_id: Option<i32>,
        precise: Option<&[PreciseCall]>,
        tracking: monitor::Guard<'_>,
        selected: Vec<Arc<regions::VirtualRegion>>,
    ) -> Result<bool, GuestMemoryError> {
        let mut retired = Vec::new();
        let mut tracking = Some(tracking);
        for region in selected {
            let mut snapshot: Option<Vec<Arc<region::RegionState>>> = None;
            let mut index = 0;
            let mut all_precise = true;
            loop {
                let handle = match &snapshot {
                    Some(handles) => handles.get(index).cloned(),
                    None => region.handle(tracking.as_ref().unwrap(), index),
                };
                let Some(handle) = handle else {
                    break;
                };
                index += 1;
                if exempt_id == Some(handle.id) || !handle.reached_by(event) {
                    continue;
                }
                if precise.is_some_and(|taken| {
                    taken.iter().any(|call| Arc::ptr_eq(&call.handle, &handle))
                }) {
                    continue;
                }
                all_precise = false;
                if handle.unmapped.load(Ordering::Acquire) {
                    if let Some(action) = handle.action.lock().unwrap().take() {
                        retired.push(action);
                    }
                    handle.pending.store(false, Ordering::Release);
                    continue;
                }
                let had_action = handle.pending.load(Ordering::Acquire);
                if had_action {
                    if snapshot.is_none() {
                        snapshot = Some(region.handles(tracking.as_ref().unwrap()));
                    }
                    if let Some((source, handle_index)) = handle.resource_action() {
                        drop(tracking.take());
                        let served = source.call(handle_index, event)?;
                        tracking = Some(self.0.gate.enter());
                        if !served {
                            index -= 1;
                            continue;
                        }
                        if event.access == AccessKind::Write {
                            handle.served.store(false, Ordering::Release);
                            handle.signal_write(true);
                        }
                        continue;
                    }
                    drop(tracking.take());
                    let rebound;
                    {
                        let _pre_action = handle.pre_action.enter();
                        rebound = handle.resource_action().is_some();
                        if !rebound {
                            let action = handle.action.lock().unwrap().clone();
                            if let Some(action) = action {
                                let start = event.address.max(handle.range.address);
                                let end = event
                                    .address
                                    .saturating_add(event.size)
                                    .min(handle.range.end_address());
                                action(start, end.saturating_sub(start))
                                    .map_err(GuestMemoryError::Tracking)?;
                                retired.push(action);
                            }
                            if let Some(action) = handle.action.lock().unwrap().take() {
                                retired.push(action);
                            }
                            handle.pending.store(false, Ordering::Release);
                        }
                    }
                    tracking = Some(self.0.gate.enter());
                    if rebound {
                        index -= 1;
                        continue;
                    }
                }
                if event.access == AccessKind::Write {
                    let served = handle.served.swap(false, Ordering::AcqRel);
                    handle.signal_write(had_action || served);
                }
            }
            if precise.is_none() || !all_precise {
                region.update(&self.0, tracking.as_ref().unwrap())?;
            }
        }
        drop(tracking);
        drop(retired);
        Ok(true)
    }
    pub(crate) fn invalid_access(&self, address: u64) {
        let action = self.0.invalid_access.lock().unwrap().clone();
        if let Some(action) = action {
            action(address);
        }
    }
    pub(crate) fn native_event(&self, offset: usize, write: bool) -> Result<(), GuestMemoryError> {
        let address = self
            .address()
            .saturating_add((offset / self.0.page_size * self.0.page_size) as u64);
        self.virtual_memory_event(
            AccessEvent {
                address,
                size: self.0.page_size as u64,
                access: if write {
                    AccessKind::Write
                } else {
                    AccessKind::Read
                },
            },
            RegionTarget::Guest,
            None,
        )
        .map(|_| ())
    }
    /// Validates that the range is mapped and signals tracking when its pages
    /// are protected for this access, in one pass over the page flags.
    pub fn signal_memory_tracking(
        &self,
        address: u64,
        size: u64,
        write: bool,
    ) -> Result<(), GuestMemoryError> {
        let offset = self.0.offset(address, size)?;
        match self.0.pages.signal_memory_tracking(offset, size, write) {
            ManagedAccess::Untracked => Ok(()),
            ManagedAccess::Unmapped => Err(GuestMemoryError::Unmapped { address }),
            ManagedAccess::Tracked => self
                .virtual_memory_event(
                    AccessEvent {
                        address,
                        size,
                        access: if write {
                            AccessKind::Write
                        } else {
                            AccessKind::Read
                        },
                    },
                    RegionTarget::Managed,
                    None,
                )
                .map(|_| ()),
        }
    }
    /// Writes `size` bytes at `address` with `store`, which stores them through the mirror, as a
    /// tracked writer does, and reports them landed ([`Self::landed`]). A range of notice pages
    /// takes the noticed store (`notices`): `store` runs between the announcement and the
    /// written marks, with no tracking event. Any other tracked range signals the write first.
    pub fn tracked_write<R>(
        &self,
        address: u64,
        size: u64,
        store: impl FnOnce() -> R,
    ) -> Result<R, GuestMemoryError> {
        let offset = self.0.offset(address, size)?;
        match self.0.pages.signal_memory_tracking(offset, size, true) {
            ManagedAccess::Untracked => {}
            ManagedAccess::Unmapped => return Err(GuestMemoryError::Unmapped { address }),
            ManagedAccess::Tracked => {
                let pages = WriteNotices::pages(offset, size);
                if let Some(notices) = self.0.notices()
                    && notices.begin_store(pages.clone())
                {
                    let result = store();
                    if !notices.stored(pages) {
                        self.virtual_memory_event(
                            AccessEvent {
                                address,
                                size,
                                access: AccessKind::Write,
                            },
                            RegionTarget::Managed,
                            None,
                        )?;
                        self.landed(address, size)?;
                    }
                    return Ok(result);
                }
                self.virtual_memory_event(
                    AccessEvent {
                        address,
                        size,
                        access: AccessKind::Write,
                    },
                    RegionTarget::Managed,
                    None,
                )?;
            }
        }
        let result = store();
        self.landed(address, size)?;
        Ok(result)
    }
    /// Marks the handles of `id` that overlap the range as written and runs
    /// no tracking action, for a writer that changed the bytes without
    /// signalling tracking. The writer calls it after the write. The owner of
    /// such a handle protects it and then reads the range. A signal that
    /// marks the handle before the owner clears its dirty flag has its bytes
    /// in memory when the owner reads; a later one leaves the handle dirty.
    pub fn signal_untracked_write(
        &self,
        address: u64,
        size: u64,
        id: i32,
    ) -> Result<(), GuestMemoryError> {
        let tracking = self.0.gate.enter();
        let range = address..address.saturating_add(size);
        // Dirty events run after the list is unlocked.
        let regions = self
            .0
            .list(RegionTarget::Managed)
            .lock()
            .unwrap()
            .select_tracking(range, id, &tracking);
        for region in regions {
            let mut index = 0;
            while let Some(handle) = region.handle(&tracking, index) {
                index += 1;
                if handle.id == id && !handle.unmapped.load(Ordering::Acquire) {
                    handle.signal_write(false);
                }
            }
            region.update(&self.0, &tracking)?;
        }
        Ok(())
    }
    /// The GPU writes to the range that the resource registrations over the handles of `id` may
    /// not have saved. An untracked writer whose bytes follow them writes through the result.
    pub fn unsaved_writes_below(&self, address: u64, size: u64, id: i32) -> UnsavedWritesBelow {
        let mut below: Vec<Arc<dyn UnsavedWrites>> = Vec::new();
        let mut last = None;
        let tracking = self.0.gate.enter();
        let range = address..address.saturating_add(size);
        let regions = self
            .0
            .list(RegionTarget::Managed)
            .lock()
            .unwrap()
            .select_tracking(range, id, &tracking);
        for region in regions {
            let mut index = 0;
            while let Some(handle) = region.handle(&tracking, index) {
                index += 1;
                if handle.id != id {
                    continue;
                }
                let Some(source) = handle.resource_action_beside(last.as_deref()) else {
                    continue;
                };
                if let Some(unsaved) = source.unsaved()
                    && !below.iter().any(|known| Arc::ptr_eq(known, unsaved))
                {
                    below.push(unsaved.clone());
                }
                last = Some(source);
            }
        }
        // Two writers over the same registrations lock them in one order.
        below.sort_unstable_by_key(|unsaved| Arc::as_ptr(unsaved).cast::<()>().addr());
        UnsavedWritesBelow(below)
    }
    /// Reports that the bytes of an announced write are in memory: marks the handles armed with
    /// [`RegionFlags::MARKED_ON_LANDING`] whose bytes intersect the range and runs no tracking
    /// action. The writer calls it after the write its announcement signalled.
    pub fn landed(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        if self.0.landing_handles.load(Ordering::Relaxed) == 0 {
            return Ok(());
        }
        // The page flags are read after the write's byte stores. An owner arms a handle's pages
        // before it reads the handle's bytes, so a flag read that moved ahead of the stores could
        // see the pages unarmed while the owner arms them and reads the old bytes: the store-load
        // order that only a full fence keeps.
        std::sync::atomic::fence(Ordering::SeqCst);
        // A handle the write left dirty takes no new mark, and an armed handle keeps its pages
        // protected for writes, so only a write over protected pages looks for handles. Notice
        // pages take written marks instead.
        let offset = self.0.offset(address, size)?;
        if self.0.pages.signal_memory_tracking(offset, size, true) != ManagedAccess::Tracked {
            return Ok(());
        }
        let pages = WriteNotices::pages(offset, size);
        if let Some(notices) = self.0.notices()
            && notices.all_notice(pages.clone())
        {
            // `stored`'s second check needs no event here: the bytes were in memory before
            // the check above, so an owner that ends the notices afterwards reads them.
            notices.stored(pages);
            return Ok(());
        }
        let written = MemoryRange::new(address, size);
        let tracking = self.0.gate.enter();
        // Dirty events run after the list is unlocked.
        let regions = self
            .0
            .list(RegionTarget::Managed)
            .lock()
            .unwrap()
            .select(address..address.saturating_add(size), &tracking);
        for region in regions {
            let mut index = 0;
            let mut marked = false;
            while let Some(handle) = region.handle(&tracking, index) {
                index += 1;
                if handle.marked_on_landing
                    && handle.range.overlaps(written)
                    && !handle.unmapped.load(Ordering::Acquire)
                {
                    handle.signal_write(false);
                    marked = true;
                }
            }
            if marked {
                region.update(&self.0, &tracking)?;
            }
        }
        Ok(())
    }
    /// Whether a read of the range signals tracking: some page of it is
    /// protected for reads. Signals nothing.
    pub fn reads_signal(&self, address: u64, size: u64) -> Result<bool, GuestMemoryError> {
        let offset = self.0.offset(address, size)?;
        match self.0.pages.signal_memory_tracking(offset, size, false) {
            ManagedAccess::Untracked => Ok(false),
            ManagedAccess::Unmapped => Err(GuestMemoryError::Unmapped { address }),
            ManagedAccess::Tracked => Ok(true),
        }
    }
    pub fn is_range_mapped(&self, address: u64, size: u64) -> bool {
        self.validate_mapped_range(address, size).is_ok()
    }
    /// Validates an untracked access: the range lies in this space and is
    /// mapped. Either failure reports the range as not mapped.
    pub fn validate_mapped_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        match self.0.offset(address, size) {
            Ok(offset) if self.0.pages.is_range_mapped(offset, size) => Ok(()),
            _ => Err(GuestMemoryError::Unmapped { address }),
        }
    }
    pub fn mapped_size(&self, address: u64, maximum: u64) -> u64 {
        let Some(offset) = address
            .checked_sub(self.address())
            .filter(|&offset| offset < self.size())
        else {
            return 0;
        };
        let length = maximum.min(self.size() - offset);
        let mut mapped = 0;
        while mapped < length {
            let offset = offset + mapped;
            if !self.0.pages.is_mapped(offset) {
                break;
            }
            mapped +=
                (self.0.page_size as u64 - offset % self.0.page_size as u64).min(length - mapped);
        }
        mapped
    }
    pub fn notify_map(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        let tracking = self.0.gate.enter();
        self.0.map_locked(address, size, &tracking)
    }
    /// The count of unmappings that reached a managed handle. An unmapping
    /// leaves its handles clean and runs no dirty event, and memory mapped
    /// there again holds other bytes: an owner that keeps a handle across
    /// unmappings reads its range again when the count differs. The count
    /// advances after the handles are marked unmapped.
    pub fn unmap_count(&self) -> u64 {
        self.0.unmaps.load(Ordering::Acquire)
    }
    pub fn notify_unmap(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        let tracking = self.0.gate.enter();
        self.0.unmap_locked(address, size, &tracking)
    }
}
impl Inner {
    fn list(&self, target: RegionTarget) -> &Mutex<regions::Regions> {
        match target {
            RegionTarget::Managed => &self.regions,
            RegionTarget::Guest => &self.guest_regions,
        }
    }
    /// Returns the offset of a range that lies within this space.
    fn offset(&self, address: u64, size: u64) -> Result<u64, GuestMemoryError> {
        let offset = address
            .checked_sub(self.address)
            .ok_or(GuestMemoryError::OutOfRange)?;
        offset
            .checked_add(size)
            .filter(|end| *end <= self.size)
            .ok_or(GuestMemoryError::OutOfRange)?;
        Ok(offset)
    }
    fn range(&self, address: u64, size: u64) -> Result<Range<usize>, GuestMemoryError> {
        let offset = self.offset(address, size)?;
        let end = offset + size;
        let first = offset as usize / self.page_size;
        Ok(first..if size == 0 {
            first
        } else {
            end.div_ceil(self.page_size as u64) as usize
        })
    }
    pub(crate) fn aligned_range(
        &self,
        address: u64,
        size: u64,
    ) -> Result<Range<usize>, GuestMemoryError> {
        if !address.is_multiple_of(self.page_size as u64)
            || !size.is_multiple_of(self.page_size as u64)
        {
            return Err(GuestMemoryError::Unaligned);
        }
        self.range(address, size)
    }
    fn byte_range(&self, pages: Range<usize>) -> Range<u64> {
        self.address + (pages.start * self.page_size) as u64
            ..self.address + (pages.end * self.page_size) as u64
    }
    /// The write notice tables; none before the first notice page.
    pub(crate) fn notices(&self) -> Option<&WriteNotices> {
        self.notices.get()
    }
    /// Makes the pages of `range` notice pages, or ends their notices.
    fn set_notices(&self, range: Range<u64>, noticed: bool) {
        let pages = WriteNotices::pages(range.start - self.address, range.end - range.start);
        if noticed {
            self.notices
                .get_or_init(|| WriteNotices::new(self.size))
                .set(pages, true);
        } else if let Some(notices) = self.notices() {
            notices.set(pages, false);
        }
    }
    fn reprotect_range(
        &self,
        range: Range<u64>,
        permission: Permission,
        target: RegionTarget,
    ) -> Result<(), GuestMemoryError> {
        match target {
            RegionTarget::Managed => {
                let size = range.end - range.start;
                let offset = self.offset(range.start, size)?;
                self.pages.tracking_reprotect(offset, size, permission);
            }
            RegionTarget::Guest => {
                let base = self.base.load(Ordering::Acquire);
                if base != 0 {
                    // SAFETY: the registered owner retains the complete aligned
                    // reservation. Tracking metadata has no guest-byte borrow.
                    let success = unsafe {
                        crate::fault::protect(
                            (base + (range.start - self.address) as usize) as *mut u8,
                            (range.end - range.start) as usize,
                            permission,
                        )
                    };
                    if !success {
                        return Err(GuestMemoryError::Host(io::Error::other(
                            "native tracking protection failed",
                        )));
                    }
                }
            }
        }
        Ok(())
    }
    fn map_locked(
        &self,
        address: u64,
        size: u64,
        tracking: &monitor::Guard<'_>,
    ) -> Result<(), GuestMemoryError> {
        let pages = self.aligned_range(address, size)?;
        self.pages.add_mapping(address - self.address, size);
        let range = self.byte_range(pages);
        let mut protection_failure = None;
        for target in [RegionTarget::Managed, RegionTarget::Guest] {
            let regions = self
                .list(target)
                .lock()
                .unwrap()
                .select(range.clone(), tracking);
            for region in regions {
                let bounds = region.range(tracking);
                let size = bounds.end - bounds.start;
                if self
                    .pages
                    .is_range_mapped(self.offset(bounds.start, size)?, size)
                {
                    region.invalidate(tracking);
                    if target == RegionTarget::Managed {
                        for handle in region.handles(tracking) {
                            handle.mapping_changed(true);
                        }
                    }
                }
                if let Err(error) = region.update(self, tracking) {
                    // Published guest mappings keep updating every selected
                    // region even when a host protection request fails.
                    if target == RegionTarget::Guest {
                        protection_failure.get_or_insert(error);
                    } else {
                        return Err(error);
                    }
                }
            }
        }
        protection_failure.map_or(Ok(()), Err)
    }
    fn unmap_locked(
        &self,
        address: u64,
        size: u64,
        tracking: &monitor::Guard<'_>,
    ) -> Result<(), GuestMemoryError> {
        let range = self.byte_range(self.aligned_range(address, size)?);
        let mut reached_handle = false;
        for target in [RegionTarget::Managed, RegionTarget::Guest] {
            for region in self
                .list(target)
                .lock()
                .unwrap()
                .select(range.clone(), tracking)
            {
                region.invalidate(tracking);
                if target == RegionTarget::Managed {
                    for handle in region.handles(tracking) {
                        handle.mapping_changed(false);
                        reached_handle = true;
                    }
                }
            }
        }
        if reached_handle {
            self.unmaps.fetch_add(1, Ordering::Release);
        }
        self.pages.remove_mapping(address - self.address, size);
        Ok(())
    }
    pub(crate) fn refresh(&self) -> Result<(), GuestMemoryError> {
        let tracking = self.gate.enter();
        for region in self.guest_regions.lock().unwrap().all() {
            region.invalidate(&tracking);
            region.update(self, &tracking)?;
        }
        Ok(())
    }
}
