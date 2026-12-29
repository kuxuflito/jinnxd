//! Terminal landings for failed guest accesses in admitted generated code.
use crate::GuestMemoryError;
use std::{
    cell::Cell,
    io,
    marker::PhantomData,
    ptr,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering},
    },
};

#[cfg(target_os = "windows")]
#[path = "landing_windows.rs"]
mod platform;

/// Offsets within an immutable generated body. Only the memory instruction is admitted.
#[derive(Clone, Copy, Debug)]
pub struct NativeMemoryAccess {
    pub start: u32,
    pub end: u32,
    pub landing: u32,
    pub pc: u64,
    pub bytes: u8,
    pub write: bool,
}

/// One admission slot. `start..end` repeats the bounds of the code range last registered in it,
/// so a fault handler passes every other slot with two plain loads; admission through `readers`
/// and the registration's own bounds decide a match.
struct Slot {
    registration: AtomicPtr<Registration>,
    readers: AtomicUsize,
    start: AtomicUsize,
    end: AtomicUsize,
}
impl Slot {
    const fn new() -> Self {
        Self {
            registration: AtomicPtr::new(ptr::null_mut()),
            readers: AtomicUsize::new(0),
            start: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
        }
    }
    /// Whether the code range last registered here may hold `instruction`.
    fn may_hold(&self, instruction: usize) -> bool {
        (self.start.load(Ordering::Relaxed)..self.end.load(Ordering::Relaxed))
            .contains(&instruction)
    }
}
struct Chunk {
    next: AtomicPtr<Chunk>,
    slots: [Slot; 256],
}
static CHUNKS: AtomicPtr<Chunk> = AtomicPtr::new(ptr::null_mut());
static FREE: Mutex<Vec<&'static Slot>> = Mutex::new(Vec::new());

struct Registration {
    base: usize,
    length: usize,
    accesses: Box<[NativeMemoryAccess]>,
    /// Set once an instruction of this range entered [`REPORTED`].
    reported: AtomicBool,
    _owner: Arc<dyn Send + Sync>,
    #[cfg(target_os = "windows")]
    continuations: platform::Continuations,
}

/// Keeps landing admission and platform continuation targets alive with their code.
pub struct NativeCodeRange {
    registration: Box<Registration>,
    slot: &'static Slot,
}
impl NativeCodeRange {
    /// # Safety
    /// `owner` retains the immutable code range. Every admitted access and landing
    /// uses the same native frame, and the landing returns through its ordinary
    /// epilogue. Running callers retain this registration until that return,
    /// including across a fault handler's selection of a landing.
    pub unsafe fn new<T: Send + Sync + 'static>(
        base: *const u8,
        length: usize,
        accesses: &[NativeMemoryAccess],
        owner: Arc<T>,
    ) -> io::Result<Self> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid native memory landing metadata",
            )
        };
        if accesses.is_empty() {
            return Err(invalid());
        }
        let base = base as usize;
        if base == 0 || base.checked_add(length).is_none() {
            return Err(invalid());
        }
        let mut previous = 0;
        for access in accesses {
            if access.start < previous
                || access.start >= access.end
                || access.end as usize > length
                || access.landing as usize >= length
                || !matches!(access.bytes, 1 | 2 | 4 | 8 | 16)
            {
                return Err(invalid());
            }
            previous = access.end;
        }
        #[cfg(target_os = "windows")]
        let continuations = platform::Continuations::register(base, accesses, owner.clone())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "native continuation registration unavailable",
                )
            })?;
        let mut registration = Box::new(Registration {
            base,
            length,
            accesses: accesses.into(),
            reported: AtomicBool::new(false),
            _owner: owner,
            #[cfg(target_os = "windows")]
            continuations,
        });
        let mut free = FREE.lock().unwrap();
        if free.is_empty() {
            // Chunks retain only reusable admission slots at the live-code high
            // water mark. Their addresses cannot move under a signal handler.
            let chunk = Box::leak(Box::new(Chunk {
                next: AtomicPtr::new(CHUNKS.load(Ordering::SeqCst)),
                slots: [const { Slot::new() }; 256],
            }));
            let pointer = chunk as *mut Chunk;
            for slot in &chunk.slots {
                free.push(slot);
            }
            CHUNKS.store(pointer, Ordering::SeqCst);
        }
        let slot = free.pop().unwrap();
        // The bounds precede admission: generated code runs, and faults, only after this returns.
        slot.start.store(base, Ordering::Relaxed);
        slot.end.store(base + length, Ordering::Relaxed);
        slot.registration
            .store(&mut *registration, Ordering::SeqCst);
        Ok(Self { registration, slot })
    }
}
impl Drop for NativeCodeRange {
    fn drop(&mut self) {
        self.slot
            .registration
            .store(ptr::null_mut(), Ordering::SeqCst);
        while self.slot.readers.load(Ordering::SeqCst) != 0 {
            std::thread::yield_now();
        }
        let registration = &*self.registration;
        if registration.reported.load(Ordering::SeqCst) {
            forget_reported(registration.base..registration.base + registration.length);
        }
        #[cfg(target_os = "windows")]
        if !self.registration.continuations.retire() {
            // A registered target must never name an interval the allocator reuses.
            std::mem::forget(self.registration._owner.clone());
        }
        FREE.lock().unwrap().push(self.slot);
    }
}

#[derive(Clone, Copy)]
struct Active {
    mapping: usize,
    context: *mut (),
    fail: unsafe fn(*mut (), NativeMemoryAccess, u64, GuestMemoryError),
    notice: unsafe fn(*mut (), NativeMemoryAccess) -> bool,
}
thread_local! {
    static ACTIVE: Cell<Option<Active>> = const { Cell::new(None) };
}

/// One native invocation's terminal error destination, never moved between threads.
pub struct NativeFailureScope {
    previous: Option<Active>,
    _thread: PhantomData<Rc<()>>,
}
impl NativeFailureScope {
    /// # Safety
    /// The raw context remains live and exclusively admitted until this scope
    /// drops. `fail` cannot unwind, borrow interrupted Rust state, retire its code
    /// registration, or resume the failed instruction. It stores a terminal error
    /// only; the selected generated landing performs the normal frame return.
    /// `notice` receives an admitted store whose write fault on a notice page was
    /// resolved, before the store runs again, and returns whether it recorded the store;
    /// it cannot unwind, borrow interrupted Rust state or retire running code.
    pub unsafe fn enter(
        mapping: usize,
        context: *mut (),
        fail: unsafe fn(*mut (), NativeMemoryAccess, u64, GuestMemoryError),
        notice: unsafe fn(*mut (), NativeMemoryAccess) -> bool,
    ) -> Self {
        let previous = ACTIVE.with(|active| {
            active.replace(Some(Active {
                mapping,
                context,
                fail,
                notice,
            }))
        });
        Self {
            previous,
            _thread: PhantomData,
        }
    }
}
impl Drop for NativeFailureScope {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.set(self.previous));
    }
}

pub(super) fn recover(
    instruction: usize,
    mapping: usize,
    address: u64,
    error: GuestMemoryError,
) -> Option<usize> {
    select(instruction, Some(mapping), |_, _, _, _| {
        Some((address, error))
    })
    .map(Selected::fail)
}

/// Reports the admitted store at `instruction` of the running invocation, whose view is
/// `mapping`, to the invocation's notice callback: its write fault on a notice page was
/// resolved and it runs again. The callback runs after the code registration's reader is
/// released. A fault outside admitted code reports nothing. A store whose callback recorded
/// it enters [`REPORTED`], and its later faults cost one lookup there: the code that holds it
/// belongs to one engine, which has its PC. A store whose callback did not record it is
/// reported again at its next fault.
pub(super) fn notice(instruction: usize, mapping: usize) {
    if is_reported(instruction) {
        return;
    }
    let Some(selected) = select(instruction, Some(mapping), |_, _, _, _| Some(())) else {
        return;
    };
    // SAFETY: admission matched an immutable generated store and the current invocation's
    // exact mapping, whose scope retains the context.
    let recorded = unsafe { (selected.active.notice)(selected.active.context, selected.access) };
    if recorded {
        select(instruction, Some(mapping), |registration, _, _, _| {
            report(instruction, registration);
            Some(())
        });
    }
}

/// A host fault outside every fault registration.
#[derive(Clone, Copy)]
pub(super) enum OutsideFault {
    /// A page fault at this host address.
    Page(usize),
    /// A general protection fault, which reports no address.
    GeneralProtection,
}

/// Lands a host fault outside every registration when `instruction` is an
/// admitted guest access of the running invocation, whose view is the only
/// memory it addresses: its guest address is then outside the space.
///
/// The guest address is the host address less guest address zero, modulo
/// 2^64, the inverse of how generated code forms the host address. A page
/// fault reports that host address; for a general protection fault it is
/// decoded from the instruction and its registers, and the fault is taken only
/// when that address is non-canonical, the one cause a guest access has. The
/// error is `OutOfRange`, as the checked path reports an address outside the
/// space, after the tracker's invalid-access diagnostics. The diagnostics run
/// after the code registration's reader is released, as on the registered
/// path, so they cannot stall a thread retiring code.
///
/// A fault this cannot attribute, because the decoder refuses the instruction
/// or the diagnostics fail, takes the host crash chain like any other host
/// fault; the signal context cannot log why.
///
/// Not detected: an out-of-range address whose host address is mapped host
/// memory, which the access reads or writes without a fault, and one inside
/// another view's registration, which that view's owner resolves. The view's
/// guards (`guest::LOWER_GUARD`, `guest::UPPER_GUARD`) exclude both for
/// addresses up to 4 GiB below and past the space. Also not detected: under
/// the Windows convention a guest access has no segment override, so one
/// based on RBP uses the stack segment, and a non-canonical address raises a
/// stack fault, whose report as an access violation is not established; such
/// an access takes the crash path. RSP is never a guest base: it is not an
/// allocatable host register. Closing them entirely
/// needs a compare of every access's address with the space's size before
/// the access, which costs 4 to 8% of guest-thread cycles; it is not done.
pub(super) fn recover_outside(
    instruction: usize,
    fault: OutsideFault,
    registers: &super::operand::Registers,
) -> Option<usize> {
    let selected = select(instruction, None, |_, access, mapping, remaining| {
        let host = match fault {
            OutsideFault::Page(address) => address as u64,
            OutsideFault::GeneralProtection => {
                // SAFETY: admission matched an immutable generated instruction
                // at `instruction`, and the admitted range's `remaining` bytes
                // from it lie inside the retained code range.
                let code = unsafe {
                    std::slice::from_raw_parts(
                        instruction as *const u8,
                        remaining.min(super::operand::LONGEST),
                    )
                };
                let operand = super::operand::decode(code, registers)?;
                let segment = if operand.guest_segment {
                    mapping as u64
                } else {
                    0
                };
                let host = segment.wrapping_add(operand.address);
                if super::operand::canonical(host, access.bytes) {
                    return None;
                }
                host
            }
        };
        Some((
            host.wrapping_sub(mapping as u64),
            GuestMemoryError::OutOfRange,
        ))
    })?;
    super::report_outside(selected.active.mapping, selected.resolved.0).then(|| selected.fail())
}

/// An admitted access selected for a fault, with what `select`'s caller
/// resolved for it.
struct Selected<T> {
    active: Active,
    access: NativeMemoryAccess,
    landing: usize,
    resolved: T,
}

impl Selected<(u64, GuestMemoryError)> {
    /// Records the fault at the resolved guest address with the resolved error
    /// for the running invocation and returns its landing.
    fn fail(self) -> usize {
        let (address, error) = self.resolved;
        // SAFETY: admission matched an immutable generated memory instruction
        // and the current invocation's exact mapping. The running caller
        // retains the code registration, and so the landing, until it returns.
        unsafe { (self.active.fail)(self.active.context, self.access, address, error) };
        self.landing
    }
}

/// Selects the admitted access at `instruction` in the running invocation,
/// whose view must be `mapping` when given, with what `resolve` gives for it
/// from the code registration, the access, the view's guest address zero and
/// the admitted bytes from `instruction` on; None leaves the fault unhandled.
/// `resolve` runs while the code registration's reader is held.
fn select<T>(
    instruction: usize,
    mapping: Option<usize>,
    resolve: impl FnOnce(&Registration, NativeMemoryAccess, usize, usize) -> Option<T>,
) -> Option<Selected<T>> {
    let active = ACTIVE.try_with(Cell::get).ok().flatten()?;
    if active.mapping == 0 || mapping.is_some_and(|mapping| mapping != active.mapping) {
        return None;
    }
    let mut chunk = CHUNKS.load(Ordering::SeqCst);
    while !chunk.is_null() {
        // SAFETY: published chunks and their reusable slots live for the process.
        let current = unsafe { &*chunk };
        for slot in &current.slots {
            if !slot.may_hold(instruction) {
                continue;
            }
            slot.readers.fetch_add(1, Ordering::SeqCst);
            let pointer = slot.registration.load(Ordering::SeqCst);
            if !pointer.is_null() {
                // SAFETY: retirement clears admission and drains these readers.
                let registration = unsafe { &*pointer };
                if let Some(offset) = instruction.checked_sub(registration.base)
                    && offset < registration.length
                {
                    let selected = registration
                        .accesses
                        .partition_point(|access| access.end as usize <= offset);
                    let selected = registration
                        .accesses
                        .get(selected)
                        .filter(|access| access.start as usize <= offset)
                        .and_then(|access| {
                            let access = *access;
                            let remaining = access.end as usize - offset;
                            let resolved =
                                resolve(registration, access, active.mapping, remaining)?;
                            Some(Selected {
                                active,
                                access,
                                landing: registration.base + access.landing as usize,
                                resolved,
                            })
                        });
                    slot.readers.fetch_sub(1, Ordering::SeqCst);
                    return selected;
                }
            }
            slot.readers.fetch_sub(1, Ordering::SeqCst);
        }
        chunk = current.next.load(Ordering::SeqCst);
    }
    None
}

/// The store instructions of live code ranges whose notice was reported, so that their later
/// faults skip [`select`]: an open-addressed set of host instruction addresses probed from
/// [`reported_home`]. [`EMPTY`] ends a probe; a forgotten entry becomes [`FORGOTTEN`], which a
/// report may reuse. A report that finds no free entry within [`REPORTED_PROBES`] is not kept,
/// and the instruction's next fault selects it again.
static REPORTED: [AtomicUsize; REPORTED_ENTRIES] =
    [const { AtomicUsize::new(EMPTY) }; REPORTED_ENTRIES];
const REPORTED_ENTRIES: usize = 4096;
const REPORTED_PROBES: usize = 8;
/// A [`REPORTED`] entry never used. No instruction lies at address 0 or 1.
const EMPTY: usize = 0;
/// A [`REPORTED`] entry whose code range was retired.
const FORGOTTEN: usize = 1;

/// The first [`REPORTED`] entry probed for `instruction`.
fn reported_home(instruction: usize) -> usize {
    // Fibonacci hashing spreads nearby instructions over the table.
    (instruction as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize % REPORTED_ENTRIES
}

/// The [`REPORTED`] entries probed for `instruction`, in order.
fn reported_probes(instruction: usize) -> impl Iterator<Item = &'static AtomicUsize> {
    let home = reported_home(instruction);
    (0..REPORTED_PROBES).map(move |probe| &REPORTED[(home + probe) % REPORTED_ENTRIES])
}

/// Whether the store at `instruction` was reported and its code range is live.
fn is_reported(instruction: usize) -> bool {
    for entry in reported_probes(instruction) {
        match entry.load(Ordering::SeqCst) {
            EMPTY => return false,
            value if value == instruction => return true,
            _ => {}
        }
    }
    false
}

/// Records that the store at `instruction` of `registration`, whose reader the caller holds,
/// is reported.
fn report(instruction: usize, registration: &Registration) {
    registration.reported.store(true, Ordering::SeqCst);
    for entry in reported_probes(instruction) {
        let current = entry.load(Ordering::SeqCst);
        if (current == EMPTY || current == FORGOTTEN)
            && entry
                .compare_exchange(current, instruction, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            return;
        }
    }
}

/// Forgets the reported stores in `code`, a retired code range, before its addresses can be
/// reused.
fn forget_reported(code: std::ops::Range<usize>) {
    // Only this retirement replaces an entry inside its live range.
    for entry in &REPORTED {
        if code.contains(&entry.load(Ordering::SeqCst)) {
            entry.store(FORGOTTEN, Ordering::SeqCst);
        }
    }
}

/// Whether new direct-access bodies may attempt platform landing registration.
pub fn native_landings_available() -> bool {
    #[cfg(target_os = "windows")]
    {
        platform::available()
    }
    #[cfg(target_os = "linux")]
    {
        true
    }
}
