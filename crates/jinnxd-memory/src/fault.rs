//! Registered ranges resolve tracking synchronously and retry the faulting access.

use crate::tracking::{Inner, Permission};
use crate::{GuestMemoryError, MemoryTracker};
use std::{
    io, ptr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering},
    },
};

#[cfg(target_os = "linux")]
#[path = "fault/linux.rs"]
mod platform;
#[cfg(target_os = "windows")]
#[path = "fault/windows.rs"]
mod platform;

mod gs;
mod landing;
mod operand;
pub use landing::{
    NativeCodeRange, NativeFailureScope, NativeMemoryAccess, native_landings_available,
};
#[path = "fault/width.rs"]
pub(crate) mod width;
pub use gs::GuestMemoryScope;

const CAPACITY: usize = 16;
// SeqCst gives one order for reader increment -> pointer load and writer
// pointer clear -> count load. A reader that sees the retired pointer must have
// incremented before the clear and therefore before the writer can observe zero.
// Readers admitted after the clear see null (or a newly owned registration).
struct Slot {
    base: AtomicUsize,
    end: AtomicUsize,
    pointer: AtomicPtr<Registration>,
    readers: AtomicUsize,
    retiring: AtomicBool,
}
static SLOTS: [Slot; CAPACITY] = [const {
    Slot {
        base: AtomicUsize::new(0),
        end: AtomicUsize::new(0),
        pointer: AtomicPtr::new(ptr::null_mut()),
        readers: AtomicUsize::new(0),
        retiring: AtomicBool::new(false),
    }
}; CAPACITY];
static REGISTRY: Mutex<()> = Mutex::new(());

struct Registration {
    target: RangeTarget,
    base: usize,
    end: usize,
}

type RangeCallback = dyn Fn(usize, usize, bool) -> usize + Send + Sync;
enum RangeTarget {
    Tracking(Arc<Inner>),
    Callback(Arc<RangeCallback>),
    #[cfg(target_os = "windows")]
    Mirror,
}

/// Retains a host range and its synchronous fault callback until all handlers leave.
pub struct FaultRange {
    _registration: Box<Registration>,
    slot: usize,
    _owner: Arc<dyn Send + Sync>,
}

impl FaultRange {
    /// # Safety
    /// The owner retains the complete range, and native accesses end before the
    /// registration drops. The callback executes inside the platform fault handler
    /// and must resolve the access before returning a nonzero address to retry.
    /// It cannot destroy this registration or retain a borrow into interrupted data.
    pub unsafe fn new<T: Send + Sync + 'static>(
        base: *mut u8,
        size: usize,
        owner: Arc<T>,
        callback: impl Fn(usize, usize, bool) -> usize + Send + Sync + 'static,
    ) -> io::Result<Self> {
        Self::register(base, size, owner, RangeTarget::Callback(Arc::new(callback)))
    }

    fn register(
        base: *mut u8,
        size: usize,
        owner: Arc<dyn Send + Sync>,
        target: RangeTarget,
    ) -> io::Result<Self> {
        let base = base as usize;
        let end = base
            .checked_add(size)
            .filter(|_| size != 0 && base != 0)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid fault range"))?;
        let _registry = REGISTRY.lock().unwrap();
        platform::install()?;
        let mut registration = Box::new(Registration { target, base, end });
        let slot = available_slot(base, end)?;
        publish_range(slot, &mut registration);
        Ok(Self {
            _registration: registration,
            slot,
            _owner: owner,
        })
    }
}

impl Drop for FaultRange {
    fn drop(&mut self) {
        retire_range(self.slot, || {});
    }
}

// REGISTRY excludes publication and retirement while bounds are checked.
fn available_slot(base: usize, end: usize) -> io::Result<usize> {
    for slot in &SLOTS {
        if !slot.pointer.load(Ordering::SeqCst).is_null()
            && slot.base.load(Ordering::Acquire) < end
            && base < slot.end.load(Ordering::Acquire)
        {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "native fault registrations overlap",
            ));
        }
    }
    SLOTS
        .iter()
        .position(|slot| {
            slot.pointer.load(Ordering::SeqCst).is_null() && !slot.retiring.load(Ordering::SeqCst)
        })
        .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "native fault registry is full"))
}
fn publish_range(slot: usize, registration: &mut Box<Registration>) {
    SLOTS[slot]
        .pointer
        .store(&mut **registration, Ordering::SeqCst);
    SLOTS[slot].end.store(registration.end, Ordering::Release);
    SLOTS[slot].base.store(registration.base, Ordering::Release);
}
fn retire_range(slot: usize, cleanup: impl FnOnce()) {
    {
        let _registry = REGISTRY.lock().unwrap();
        SLOTS[slot].retiring.store(true, Ordering::SeqCst);
        SLOTS[slot].base.store(0, Ordering::Release);
        SLOTS[slot].end.store(0, Ordering::Release);
        SLOTS[slot].pointer.store(ptr::null_mut(), Ordering::SeqCst);
    }
    // Callbacks may register another range. Drain without either metadata lock;
    // the retired slot cannot be reused until cleanup finishes.
    while SLOTS[slot].readers.load(Ordering::SeqCst) != 0 {
        std::thread::yield_now();
    }
    cleanup();
    let _registry = REGISTRY.lock().unwrap();
    SLOTS[slot].retiring.store(false, Ordering::SeqCst);
}

/// A native mapping registration retaining the caller's mapping owner. The
/// mapping address remains stable even when individual pages are unmapped.
/// Handler lookup is bounded and never waits: each slot admits a reader before
/// loading its pointer; retirement clears the pointer then drains admitted readers.
/// Metadata and retained storage therefore outlive every handler using them.
/// The mirror uses the same retained owner and participates in Windows view
/// replacement fault handling.
pub struct FaultMapping {
    tracker: MemoryTracker,
    /// The writable mirror's guest address zero.
    mirror: usize,
    registration: Box<Registration>,
    slot: usize,
    _owner: Arc<dyn Send + Sync>,
    #[cfg(target_os = "windows")]
    _mirror_range: Option<FaultRange>,
}

/// A retained capability for accesses emitted by a trusted native compiler.
/// Clones retain the reservation and fault registration through compilation,
/// queued publication, executable lifetime, and the outer execution scope.
/// `base()` is an address, not a safe dereference API. A native compiler must
/// retain this capability while using derived pointers and implement its
/// declared address policy. The production compiler adds guest addresses to
/// the base unchecked; it adds no bounds masking. An access outside the
/// space faults as a guest access when its host address faults: in the
/// registration, through the tracker; elsewhere, including a non-canonical
/// host address, through `landing::recover_outside`. One whose host address
/// is mapped host memory, or inside another view's registration, is not
/// detected (see there).
#[derive(Clone)]
pub struct NativeMemoryView {
    mapping: Arc<FaultMapping>,
}
impl std::fmt::Debug for NativeMemoryView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeMemoryView")
            .field("base", &self.base())
            .field("size", &self.size())
            .finish()
    }
}
impl PartialEq for NativeMemoryView {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.mapping, &other.mapping)
    }
}
impl Eq for NativeMemoryView {}
impl NativeMemoryView {
    pub fn base(&self) -> usize {
        self.mapping.registration.base
    }
    fn size(&self) -> u64 {
        self.mapping.tracker.size()
    }
    pub(crate) fn report_invalid_access(&self, address: u64) {
        self.mapping.tracker.invalid_access(address);
    }
    /// Where a noticed store finds the tracker's page state; none before the tracker's first
    /// notice page, when no store has the noticed form.
    pub fn notice_tables(&self) -> Option<NoticeTables> {
        let inner = &self.mapping.tracker.0;
        let (notices, written, levels) = inner.notices()?.tables();
        Some(NoticeTables {
            page_flags: inner.pages.table(),
            page_flag_word_mask: inner.pages.word_mask(),
            notices,
            written,
            levels,
            mirror: self.mapping.mirror,
            pages: inner.size >> crate::PAGE_BITS,
        })
    }
}

/// The addresses of a native view's page state, for generated code that performs the noticed
/// store of `tracking::notices`. Every table is a bit string indexed by guest page; the
/// associated constants give their layout.
#[derive(Clone, Copy, Debug)]
pub struct NoticeTables {
    /// The page flags: bit `(page << PAGE_PAIR_BITS) + WRITE_TRACKED_BIT` is set while the page
    /// is write-tracked.
    pub page_flags: usize,
    /// Bounds a word index of `page_flags`; the words past the space's pages are zero.
    pub page_flag_word_mask: u64,
    /// Bit `(page << PAGE_PAIR_BITS) + NOTICE_BIT` is set while the page is a notice page; a
    /// store announces itself by setting bit `(page << PAGE_PAIR_BITS) + ANNOUNCED_BIT`.
    pub notices: usize,
    /// A landed noticed store sets bit `page`.
    pub written: usize,
    /// The levels above `written`, lowest first: bit `index >> LEVEL_BITS` of a level is set
    /// when bit `index` of the table below may be set.
    pub levels: [usize; Self::LEVELS],
    /// The always-writable mirror's guest address zero.
    pub mirror: usize,
    /// The pages of the space.
    pub pages: u64,
}

impl NoticeTables {
    /// Each page owns two bits of the page flags and of the notice table, from bit
    /// `page << PAGE_PAIR_BITS`.
    pub const PAGE_PAIR_BITS: u32 = crate::tracking::PAGE_PAIR_BITS;
    /// The pages of one page-flags word, as a shift.
    pub const PAGE_FLAG_WORD_PAGE_BITS: u32 = crate::tracking::WORD_PAGE_BITS;
    /// The bit of a page's page-flags pair set while writes to the page are tracked.
    pub const WRITE_TRACKED_BIT: u32 = crate::tracking::WRITE_TRACKED_BIT;
    /// The bit of a page's notice-table pair set while the page is a notice page.
    pub const NOTICE_BIT: u32 = crate::tracking::NOTICE_BIT;
    /// The bit of a page's notice-table pair a noticed store sets to announce itself.
    pub const ANNOUNCED_BIT: u32 = crate::tracking::ANNOUNCED_BIT;
    /// The marks of the table below that one mark of a level covers, as a shift.
    pub const LEVEL_BITS: u32 = crate::tracking::LEVEL_BITS;
    /// The levels above the written marks.
    pub const LEVELS: usize = crate::tracking::LEVELS;
}

impl FaultMapping {
    /// Only zero-based guarded registrations support generated guest offsets.
    pub fn native_view(self: &Arc<Self>) -> Option<NativeMemoryView> {
        (self.tracker.address() == 0
            && self.registration.end - self.registration.base
                >= self.tracker.size() as usize + crate::guest::BASE_GUARD as usize)
            .then(|| NativeMemoryView {
                mapping: self.clone(),
            })
    }

    /// # Safety
    /// Both views cover the complete guest interval and remain reserved through
    /// the retained owner. Mapping changes publish tracker flags and preserve
    /// aliases before admitting accesses; no conflicting Rust references survive.
    pub unsafe fn new_guarded_with_mirror<T: Send + Sync + 'static>(
        tracker: MemoryTracker,
        base: *mut u8,
        mirror: *mut u8,
        owner: Arc<T>,
    ) -> Result<Self, GuestMemoryError> {
        let base = base as usize;
        let _gate = tracker.0.gate.enter();
        let _registry = REGISTRY.lock().unwrap();
        if tracker.0.base.load(Ordering::Acquire) != 0 {
            return Err(GuestMemoryError::Host(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "tracker already has a native mapping",
            )));
        }
        let size = usize::try_from(tracker.size()).map_err(|_| GuestMemoryError::OutOfRange)?;
        if size > isize::MAX as usize {
            return Err(GuestMemoryError::OutOfRange);
        }
        if base == 0 || !base.is_multiple_of(tracker.0.page_size) {
            return Err(GuestMemoryError::Unaligned);
        }
        let end = base
            .checked_add(size)
            .and_then(|end| end.checked_add(crate::guest::BASE_GUARD as usize))
            .ok_or(GuestMemoryError::OutOfRange)?;
        platform::install().map_err(GuestMemoryError::Host)?;
        let slot = available_slot(base, end).map_err(GuestMemoryError::Host)?;
        if tracker
            .0
            .base
            .compare_exchange(0, base, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(GuestMemoryError::Host(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "tracker already has a native mapping",
            )));
        }
        if let Err(error) = tracker.0.refresh() {
            // SAFETY: publication has not occurred and the constructor retains
            // the complete reservation. Only mapped spans regain RW access.
            let restored = unsafe { restore_mapped(&tracker.0, base) };
            tracker.0.base.store(0, Ordering::Release);
            restored.map_err(GuestMemoryError::Host)?;
            return Err(error);
        }
        let mut registration = Box::new(Registration {
            target: RangeTarget::Tracking(tracker.0.clone()),
            base,
            end,
        });
        publish_range(slot, &mut registration);
        drop(_registry);
        drop(_gate);
        let mapping = Self {
            tracker,
            mirror: mirror as usize,
            registration,
            slot,
            _owner: owner,
            #[cfg(target_os = "windows")]
            _mirror_range: None,
        };
        #[cfg(target_os = "windows")]
        {
            mapping.register_mirror(mirror as usize)
        }
        #[cfg(not(target_os = "windows"))]
        {
            Ok(mapping)
        }
    }

    #[cfg(target_os = "windows")]
    fn register_mirror(mut self, base: usize) -> Result<Self, GuestMemoryError> {
        self._mirror_range = Some(
            FaultRange::register(
                base as *mut u8,
                self.tracker.size() as usize,
                self._owner.clone(),
                RangeTarget::Mirror,
            )
            .map_err(GuestMemoryError::Host)?,
        );
        Ok(self)
    }
}

impl Drop for FaultMapping {
    fn drop(&mut self) {
        retire_range(self.slot, || {
            let _tracking = self.tracker.0.gate.enter();
            // SAFETY: all admitted handlers have left and native users retain
            // this owner. The complete reservation remains live during restore.
            unsafe { restore_mapped(&self.tracker.0, self.registration.base) }
                .expect("failed to restore native mapping protection");
            self.tracker.0.base.store(0, Ordering::Release);
        });
        // Keep the process handler installed; an empty registry chains normally.
    }
}

unsafe fn restore_mapped(inner: &Inner, base: usize) -> io::Result<()> {
    let mut result = Ok(());
    inner.pages.for_each_mapped_run(|run| {
        // SAFETY: the caller retains this aligned mapped reservation span.
        if !unsafe {
            protect(
                (base + run.start as usize) as *mut u8,
                (run.end - run.start) as usize,
                Permission::ReadWrite,
            )
        } {
            result = Err(io::Error::other("native protection restore failed"));
        }
    });
    result
}

/// Lets accesses to the reserved pages of views' lazy spans commit them, as
/// a backing with a lazily committed range needs.
#[cfg(target_os = "windows")]
pub(crate) fn enable_commit_on_access() -> io::Result<()> {
    platform::enable_commit_on_access()
}

pub(crate) unsafe fn protect(base: *mut u8, size: usize, permission: Permission) -> bool {
    // SAFETY: the registration contract retains the aligned reservation span.
    unsafe { platform::protect(base, size, permission) }
}

// Range callbacks resolve tracking synchronously on the faulting native thread.
// Reader admission retains callback ownership through the complete invocation.
unsafe fn recover(address: usize, write: bool) -> Recovery {
    for slot in &SLOTS {
        // Nonmatching slots require only bounds loads. Admission is reserved
        // for a possible match, then bounds are checked again on the owner.
        let base = slot.base.load(Ordering::Acquire);
        if base == 0 || address < base || address >= slot.end.load(Ordering::Acquire) {
            continue;
        }
        slot.readers.fetch_add(1, Ordering::SeqCst);
        let pointer = slot.pointer.load(Ordering::SeqCst);
        if pointer.is_null() {
            slot.readers.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        // SAFETY: retirement clears the pointer then drains admitted readers
        // before releasing this registration or its retained callback owner.
        let registration = unsafe { &*pointer };
        if address < registration.base || address >= registration.end {
            slot.readers.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let offset = address - registration.base;
        // A write to a notice page names a store the CPU may compile in its noticed form.
        let noticed = write
            && matches!(&registration.target, RangeTarget::Tracking(inner)
            if inner.notices().is_some_and(|notices| {
                notices.is_notice((offset >> crate::PAGE_BITS) as u64)
            }));
        let resolved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let resolved = match &registration.target {
                RangeTarget::Callback(callback) => Ok(callback(offset, 1, write) != 0),
                RangeTarget::Tracking(inner) => MemoryTracker(inner.clone())
                    .native_event(offset, write)
                    .map(|()| true),
                #[cfg(target_os = "windows")]
                RangeTarget::Mirror => Ok(false),
            };
            #[cfg(target_os = "windows")]
            let resolved = resolved.map(|resolved| resolved || crate::partial_unmap::retry());
            resolved
        }));
        let mapping = registration.base;
        slot.readers.fetch_sub(1, Ordering::SeqCst);
        return match resolved {
            Ok(Ok(true)) => Recovery::Retry { mapping, noticed },
            // A guest or tracking failure ends the access at its landing; for an
            // unmapped address the tracker has run the invalid-access
            // diagnostics. A host failure takes the fatal chain.
            Ok(Err(error)) if error.access_failure() != crate::AccessFailure::Host => {
                Recovery::Failed {
                    mapping,
                    address: offset as u64,
                    error,
                }
            }
            Ok(Ok(false) | Err(_)) | Err(_) => Recovery::Unhandled,
        };
    }
    Recovery::Unregistered
}

/// Runs the invalid-access diagnostics of the tracker whose native view has
/// guest address zero at `mapping`, for a guest access outside the view's
/// registration (`landing::recover_outside`). False when no tracking
/// registration has that base or the diagnostics panicked: the fault then
/// takes the host crash chain, as a failed resolution in `recover` does.
fn report_outside(mapping: usize, address: u64) -> bool {
    for slot in &SLOTS {
        if slot.base.load(Ordering::Acquire) != mapping {
            continue;
        }
        slot.readers.fetch_add(1, Ordering::SeqCst);
        let pointer = slot.pointer.load(Ordering::SeqCst);
        let mut reported = false;
        if !pointer.is_null() {
            // SAFETY: as in `recover`, retirement drains admitted readers
            // before releasing the registration.
            let registration = unsafe { &*pointer };
            if registration.base == mapping
                && let RangeTarget::Tracking(inner) = &registration.target
            {
                reported = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    MemoryTracker(inner.clone()).invalid_access(address);
                }))
                .is_ok();
            }
        }
        slot.readers.fetch_sub(1, Ordering::SeqCst);
        return reported;
    }
    false
}

enum Recovery {
    Failed {
        mapping: usize,
        address: u64,
        error: GuestMemoryError,
    },
    /// A registration matched, but its owner could not resolve the fault.
    Unhandled,
    /// No registration covers the address.
    Unregistered,
    /// The access may run again; `noticed` when it was a write to a notice page of the
    /// tracker whose native view has guest address zero at `mapping`.
    Retry { mapping: usize, noticed: bool },
}
