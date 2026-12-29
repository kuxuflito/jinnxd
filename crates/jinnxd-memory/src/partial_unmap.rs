#![expect(
    unsafe_code,
    reason = "VirtualProtect uses retained reservations and remapped survivors"
)]

use crate::view_spans::{intersecting_spans, lazy_extent};
use std::{
    cell::Cell,
    collections::BTreeMap,
    io,
    mem::MaybeUninit,
    sync::{
        Mutex, RwLock, RwLockWriteGuard,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
    VirtualProtect, VirtualQuery,
};

// Lock order across this module: SPLITS -> PROTECTIONS -> VIEWS -> LAZY_VIEWS.
static SPLITS: RwLock<()> = RwLock::new(());
static COUNT: AtomicU32 = AtomicU32::new(0);
/// Set once a backing with pages that commit on first access exists. Until
/// then faults, protection changes and unmaps never read `LAZY_VIEWS`, so
/// they behave as without such a backing.
static COMMIT_ON_ACCESS: AtomicBool = AtomicBool::new(false);
/// Host address spans of every live mapped native section view, by start to
/// end. `VirtualProtect` cannot cross view boundaries or touch unmapped
/// placeholders; `protect` iterates only the recorded live views.
static VIEWS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
/// The host address spans of section views that map a lazy range, by start
/// to end. Only pages inside them commit on access or protection changes.
/// The access fault handler has only the faulting address, so the record is
/// process-wide; mapping and unmapping such a view write it, which are cold
/// paths, and a fault reads it before any system call.
static LAZY_VIEWS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
static PROTECTIONS: Mutex<BTreeMap<usize, ProtectionRange>> = Mutex::new(BTreeMap::new());
thread_local! {
    static OBSERVED: Cell<u32> = const { Cell::new(0) };
}

#[derive(Clone, Copy)]
struct ProtectionRange {
    end: usize,
    permission: u32,
}

// The writer spans removal, survivor remapping and tracking protection restoration.
pub(crate) struct SplitGuard {
    _writer: RwLockWriteGuard<'static, ()>,
}

pub(crate) fn begin_split() -> SplitGuard {
    let writer = SPLITS.write().unwrap_or_else(|error| error.into_inner());
    COUNT.fetch_add(1, Ordering::Relaxed);
    SplitGuard { _writer: writer }
}

fn overlaps(
    ranges: &BTreeMap<usize, ProtectionRange>,
    start: usize,
    end: usize,
) -> Vec<(usize, ProtectionRange)> {
    let first = ranges
        .range(..=start)
        .next_back()
        .filter(|(_, range)| range.end > start)
        .map_or(start, |(&address, _)| address);
    ranges.range(first..end).map(|(&a, &r)| (a, r)).collect()
}

fn replace(
    ranges: &mut BTreeMap<usize, ProtectionRange>,
    start: usize,
    end: usize,
    permission: Option<u32>,
) {
    for (address, range) in overlaps(ranges, start, end) {
        ranges.remove(&address);
        if address < start {
            ranges.insert(
                address,
                ProtectionRange {
                    end: start,
                    ..range
                },
            );
        }
        if range.end > end {
            ranges.insert(end, range);
        }
    }
    if let Some(permission) = permission {
        let mut start = start;
        let mut end = end;
        if let Some((&address, range)) = ranges.range(..start).next_back()
            && range.end == start
            && range.permission == permission
        {
            start = address;
            ranges.remove(&address);
        }
        if let Some(range) = ranges.get(&end)
            && range.permission == permission
        {
            let next = range.end;
            ranges.remove(&end);
            end = next;
        }
        ranges.insert(start, ProtectionRange { end, permission });
    }
}

/// Applies `permission` to every live mapped native view intersecting
/// `base..base + size`, skipping unmapped placeholders while recording the
/// requested policy for later splits and restorations.
///
/// # Safety
/// The caller retains the complete reservation through this call.
pub(crate) unsafe fn protect(base: *mut u8, size: usize, permission: u32) -> bool {
    if size == 0 {
        return true;
    }
    let start = base as usize;
    let end = start + size;
    let _reader = SPLITS.read().unwrap_or_else(|error| error.into_inner());
    let mut ranges = PROTECTIONS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let views = VIEWS.read().unwrap_or_else(|error| error.into_inner());
    let lazy_views = COMMIT_ON_ACCESS
        .load(Ordering::Acquire)
        .then(|| LAZY_VIEWS.read().unwrap_or_else(|error| error.into_inner()));
    let mut success = true;
    for span in intersecting_spans(&views, start, end) {
        // SAFETY: `span` is a subrange of one live mapped native view while
        // `VIEWS` and `SPLITS` read locks are held.
        if !unsafe { protect_view_span(span.start, span.end, permission, lazy_views.as_deref()) } {
            success = false;
            break;
        }
    }
    replace(&mut ranges, start, end, Some(permission));
    success
}

impl SplitGuard {
    /// Restores one survivor view while the whole-view replacement remains exclusive.
    ///
    /// # Safety
    /// `base..base + size` is one fully remapped, retained survivor view.
    pub(crate) unsafe fn restore(&self, base: *mut u8, size: usize) -> io::Result<()> {
        let ranges = PROTECTIONS
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let lazy_views = COMMIT_ON_ACCESS
            .load(Ordering::Acquire)
            .then(|| LAZY_VIEWS.read().unwrap_or_else(|error| error.into_inner()));
        let start = base as usize;
        let end = start + size;
        for (address, range) in overlaps(&ranges, start, end) {
            let address = address.max(start);
            let sub_end = range.end.min(end);
            // SAFETY: intersection stays inside the caller's one remapped view.
            if !unsafe {
                protect_view_span(address, sub_end, range.permission, lazy_views.as_deref())
            } {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

// A released reservation cannot leave protection policy for a future address owner.
pub(crate) fn forget(base: usize, size: usize) {
    let mut ranges = PROTECTIONS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    replace(&mut ranges, base, base + size, None);
}

// A matching registered fault retries only after a split not yet seen by this thread.
pub(crate) fn retry() -> bool {
    let _guard = SPLITS.read().unwrap_or_else(|error| error.into_inner());
    let current = COUNT.load(Ordering::Relaxed);
    OBSERVED.with(|observed| observed.replace(current) != current)
}

pub(crate) fn enable_commit_on_access() {
    COMMIT_ON_ACCESS.store(true, Ordering::Release);
}

/// Records the span of a newly mapped native section view.
pub(crate) fn add_view(base: usize, size: usize) {
    VIEWS
        .write()
        .unwrap_or_else(|error| error.into_inner())
        .insert(base, base + size);
}

/// Removes a native section view and any lazy spans inside it before the OS
/// unmaps it, so concurrent `protect` and lazy-commit calls finish first.
pub(crate) fn remove_view(base: usize, size: usize) {
    VIEWS
        .write()
        .unwrap_or_else(|error| error.into_inner())
        .remove(&base);
    forget_lazy_views(base, size);
}

/// Records the span of a new view that maps a lazy range.
pub(crate) fn add_lazy_view(span: std::ops::Range<usize>) {
    LAZY_VIEWS
        .write()
        .unwrap_or_else(|error| error.into_inner())
        .insert(span.start, span.end);
}

/// Forgets the lazy spans of a view at `base..base + size` before it is
/// unmapped. A fault that is committing one of its pages finishes first.
fn forget_lazy_views(base: usize, size: usize) {
    if !COMMIT_ON_ACCESS.load(Ordering::Acquire) {
        return;
    }
    let mut views = LAZY_VIEWS
        .write()
        .unwrap_or_else(|error| error.into_inner());
    while let Some((&start, _)) = views.range(base..base + size).next() {
        views.remove(&start);
    }
}

/// The region of the address space that holds `address`.
pub(crate) fn query(address: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info = MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();
    // SAFETY: the output points at a structure of the size passed; a query
    // reads no memory at the address.
    let written = unsafe {
        VirtualQuery(
            address as *const _,
            info.as_mut_ptr(),
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    // SAFETY: a nonzero result filled the whole structure.
    (written != 0).then(|| unsafe { info.assume_init() })
}

/// Commits the page at `address` when it is a reserved page of a view's
/// lazy span; returns whether it did. Other addresses, including reserved
/// pages of other sections, cost one lookup and are left to the other
/// handlers. Committing through one view commits the page in every view of
/// the section, readable and writable, the protection each view gives pages
/// that `protect_view_span` left reserved.
///
/// # Safety
/// `address` is the address of a faulting access.
pub(crate) unsafe fn commit_reserved_view_page(address: usize) -> bool {
    if !COMMIT_ON_ACCESS.load(Ordering::Acquire) {
        return false;
    }
    // Held through the commit, so the view cannot be unmapped meanwhile.
    let views = LAZY_VIEWS.read().unwrap_or_else(|error| error.into_inner());
    if !lazy_extent(&views, address).0 {
        return false;
    }
    let Some(info) = query(address) else {
        return false;
    };
    // SAFETY: the page is reserved in a live view of a lazy span, and
    // committing keeps its view and the bytes of every committed page.
    info.State == MEM_RESERVE
        && !unsafe { VirtualAlloc(address as *const _, 1, MEM_COMMIT, PAGE_READWRITE) }.is_null()
}

/// Changes the protection of a range within one live mapped native view.
///
/// # Safety
/// `base..base + size` lies within one live mapped native view retained by the
/// caller through this call.
pub(crate) unsafe fn protect_view(base: *mut u8, size: usize, permission: u32) -> bool {
    if size == 0 {
        return true;
    }
    let lazy_views = COMMIT_ON_ACCESS
        .load(Ordering::Acquire)
        .then(|| LAZY_VIEWS.read().unwrap_or_else(|error| error.into_inner()));
    let start = base as usize;
    // SAFETY: caller guarantees `start..start + size` is inside one live view.
    unsafe { protect_view_span(start, start + size, permission, lazy_views.as_deref()) }
}

/// Changes the protection of `start..end`, which lies within one live mapped
/// native view.
///
/// Non-lazy sub-spans are already committed and take a single `VirtualProtect`.
/// Lazy sub-spans of a `SEC_RESERVE` section may mix committed and reserved
/// pages: `PAGE_READWRITE` leaves reserved pages uncommitted for their first
/// access, while stricter permissions commit reserved runs first so the
/// protection holds from the first access through any view.
///
/// # Safety
/// `start..end` lies within one live mapped native view retained through this call.
unsafe fn protect_view_span(
    start: usize,
    end: usize,
    permission: u32,
    lazy_views: Option<&BTreeMap<usize, usize>>,
) -> bool {
    let mut old = 0;
    let Some(lazy_views) = lazy_views else {
        // SAFETY: `start..end` lies within one live committed native view.
        return unsafe { VirtualProtect(start as *const _, end - start, permission, &mut old) }
            != 0;
    };
    let mut next = start;
    while next < end {
        let (lazy, boundary) = lazy_extent(lazy_views, next);
        let run_end = end.min(boundary);
        if !lazy {
            // SAFETY: non-lazy sub-span within one live committed native view.
            if unsafe { VirtualProtect(next as *const _, run_end - next, permission, &mut old) }
                == 0
            {
                return false;
            }
        } else if !unsafe { protect_lazy_subspan(next, run_end, permission) } {
            return false;
        }
        next = run_end;
    }
    true
}

/// Changes the protection of `start..end`, which lies within one live view's
/// lazy `SEC_RESERVE` sub-span.
///
/// # Safety
/// `start..end` lies within one live view's lazy sub-span retained through this call.
unsafe fn protect_lazy_subspan(start: usize, end: usize, permission: u32) -> bool {
    let mut old = 0;
    let mut next = start;
    while next < end {
        let Some(info) = query(next) else {
            return false;
        };
        let run_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        let length = run_end - next;
        let committed = info.State == MEM_COMMIT
            || info.State == MEM_RESERVE
                && permission != PAGE_READWRITE
                // SAFETY: reserved pages of one live view's lazy span;
                // committing preserves the view and existing pages.
                && !unsafe { VirtualAlloc(next as *const _, length, MEM_COMMIT, PAGE_READWRITE) }
                    .is_null();
        if committed {
            // SAFETY: committed pages within one live view.
            if unsafe { VirtualProtect(next as *const _, length, permission, &mut old) } == 0 {
                return false;
            }
        } else if !(info.State == MEM_RESERVE && permission == PAGE_READWRITE) {
            return false;
        }
        next = run_end;
    }
    true
}
