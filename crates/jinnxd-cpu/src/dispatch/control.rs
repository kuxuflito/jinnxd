use crate::x86_64::compiler::link::ChainContext;
use std::cell::UnsafeCell;
use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// The armed counter value. Polls only test the counter for zero, so any nonzero value lets running
/// code continue.
const ARMED_COUNTER: u32 = 4000;
const INTERRUPT: u8 = 1;
const STEP: u8 = 2;
const HOST_RETURN: u8 = 4;

pub(super) enum ControlAction {
    Run,
    Interrupted,
    HostReturn,
    Step,
}

/// One guest context's stop state, coalescing notifications and native storage. Requests come from
/// any thread; the native storage belongs to the single `ExecutionContext` that claims this
/// control.
#[repr(C)]
pub struct ExecutionControl {
    native: UnsafeCell<ChainContext>,
    /// The poll counter: zero asks running code to synchronize. It directly follows the native
    /// storage, inside the code pointer's one-byte window, but outside the storage, because other
    /// threads write it while the owner borrows the architecture.
    counter: AtomicU32,
    stopped: AtomicBool,
    requests: AtomicU8,
    claimed: AtomicBool,
}
/// Offset of the synchronization counter from the start of the native storage.
pub(crate) const NATIVE_COUNTER: usize =
    offset_of!(ExecutionControl, counter) - offset_of!(ExecutionControl, native);
const _: () = assert!(NATIVE_COUNTER == std::mem::size_of::<ChainContext>());
// SAFETY: other threads touch only the atomics. The native storage is
// accessed by its claiming `ExecutionContext` alone, under the execution
// owner's protocol, and by the code that context runs.
unsafe impl Sync for ExecutionControl {}
// SAFETY: as above; the raw pointers in the native storage name capabilities
// of a running invocation and are cleared when it returns.
unsafe impl Send for ExecutionControl {}
/// Native storage exists only inside an `ExecutionControl`, as the native
/// callbacks rely on (`ExecutionControl::of_native`): only this module makes
/// the value `ChainContext::new` requires.
pub(crate) struct StorageOwner(());
impl Default for ExecutionControl {
    fn default() -> Self {
        Self {
            native: UnsafeCell::new(ChainContext::new(StorageOwner(()))),
            counter: AtomicU32::new(ARMED_COUNTER),
            stopped: AtomicBool::new(false),
            requests: AtomicU8::new(0),
            claimed: AtomicBool::new(false),
        }
    }
}
impl ExecutionControl {
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.request_synchronization();
    }
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
    /// Return an interrupt notification at a runnable dispatch boundary.
    /// An active native invocation acknowledges it at a synchronization point.
    pub fn request_interrupt(&self) {
        self.requests.fetch_or(INTERRUPT, Ordering::Release);
        self.request_synchronization();
    }
    /// The next runnable dispatch acknowledges an interrupt; the following runnable dispatch
    /// executes one instruction. Multiple pending step requests coalesce.
    pub fn request_step(&self) {
        self.requests.fetch_or(STEP | INTERRUPT, Ordering::Release);
        self.request_synchronization();
    }
    /// Return to the host at the next dispatch boundary without a guest-visible
    /// interrupt, so the host can release resources it lent to the invocation.
    /// The host resumes the same context afterwards.
    pub fn request_host_return(&self) {
        self.requests.fetch_or(HOST_RETURN, Ordering::Release);
        self.request_synchronization();
    }
    /// Drop a host-return request that an earlier exit made unnecessary.
    pub fn cancel_host_return(&self) {
        self.requests.fetch_and(!HOST_RETURN, Ordering::AcqRel);
    }
    /// Cancel an unclaimed step; its interrupt notification remains pending.
    pub fn cancel_step(&self) {
        self.requests.fetch_and(!STEP, Ordering::AcqRel);
    }
    /// Makes the next poll synchronize, after the request is visible: the counter swaps to zero
    /// with a full fence. Engine shutdown also calls it without a request.
    pub(super) fn request_synchronization(&self) {
        self.counter.swap(0, Ordering::SeqCst);
    }
    pub(crate) fn synchronization_pending(&self) -> bool {
        self.counter.load(Ordering::Acquire) == 0
    }
    /// Re-arms with a full fence before the causes are read, so a request from then on zeroes the
    /// counter again.
    pub(crate) fn rearm_counter(&self) {
        self.counter.swap(ARMED_COUNTER, Ordering::SeqCst);
    }
    pub(super) fn has_requests(&self) -> bool {
        self.requests.load(Ordering::Acquire) != 0
    }
    /// Claims a pending interrupt for in-frame delivery: the request is cleared before the
    /// interrupt callback runs.
    pub(crate) fn claim_native_interrupt(&self) -> bool {
        self.requests.fetch_and(!INTERRUPT, Ordering::AcqRel) & INTERRUPT != 0
    }
    /// Host return and step remain pending for the dispatch boundary.
    pub(crate) fn native_boundary_pending(&self) -> bool {
        self.requests.load(Ordering::Acquire) & (HOST_RETURN | STEP) != 0
    }
    /// The native storage, accessed only by the claiming context.
    pub(crate) fn native(&self) -> *mut ChainContext {
        // Derived from the whole control, so `of_native` can step back to it.
        let control = std::ptr::from_ref(self);
        // SAFETY: the projection stays inside this live control.
        unsafe { UnsafeCell::raw_get(&raw const (*control).native) }
    }
    /// The control holding `native`.
    ///
    /// # Safety
    /// `native` names the storage of a live control, as every native context does.
    pub(crate) unsafe fn of_native<'a>(native: *const ChainContext) -> &'a Self {
        // SAFETY: the storage sits at a fixed offset inside its control.
        unsafe {
            &*native
                .byte_sub(offset_of!(ExecutionControl, native))
                .cast::<Self>()
        }
    }
    /// Claims the native storage for one `ExecutionContext`.
    pub(super) fn claim(&self) -> bool {
        !self.claimed.swap(true, Ordering::AcqRel)
    }
    pub(super) fn release(&self) {
        self.claimed.store(false, Ordering::Release);
    }
    pub(super) fn take_native_boundary(&self) -> ControlAction {
        let mut pending = self.requests.load(Ordering::Acquire);
        loop {
            let (action, consumed) = if pending & HOST_RETURN != 0 {
                (ControlAction::HostReturn, HOST_RETURN)
            } else if pending & STEP != 0 {
                (ControlAction::Step, STEP)
            } else {
                return ControlAction::Run;
            };
            match self.requests.compare_exchange_weak(
                pending,
                pending & !consumed,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return action,
                Err(actual) => pending = actual,
            }
        }
    }
    pub(super) fn take_control(&self) -> ControlAction {
        let mut pending = self.requests.load(Ordering::Acquire);
        loop {
            // A later request remains pending for the next boundary or native poll.
            if pending == 0 {
                return ControlAction::Run;
            }
            let (action, remaining) = if pending & INTERRUPT != 0 {
                // The interrupted invocation returns to the host too.
                (
                    ControlAction::Interrupted,
                    pending & !(INTERRUPT | HOST_RETURN),
                )
            } else if pending & HOST_RETURN != 0 {
                (ControlAction::HostReturn, pending & !HOST_RETURN)
            } else if pending & STEP != 0 {
                (ControlAction::Step, pending & !STEP)
            } else {
                (ControlAction::Run, pending)
            };
            // One transition decides both interrupt priority and step ownership.
            // A changed request word forces a retry; requests after this CAS stay pending.
            match self.requests.compare_exchange_weak(
                pending,
                remaining,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return action,
                Err(actual) => pending = actual,
            }
        }
    }
    pub(super) fn restore_step(&self) {
        // An unexecuted claim also preserves any newer coalesced step request.
        self.requests.fetch_or(STEP, Ordering::Release);
    }
}

#[cfg(test)]
mod counter_tests {
    use super::*;

    #[test]
    fn native_interrupt_ack_preserves_host_return_and_step() {
        let control = ExecutionControl::default();
        control.request_step();
        control.request_host_return();
        assert!(control.claim_native_interrupt());
        assert!(control.native_boundary_pending());
        assert!(matches!(
            control.take_native_boundary(),
            ControlAction::HostReturn
        ));
        assert!(matches!(
            control.take_native_boundary(),
            ControlAction::Step
        ));
        assert!(matches!(control.take_native_boundary(), ControlAction::Run));
    }

    #[test]
    fn boundary_claim_leaves_new_interrupt_for_in_frame_delivery() {
        let control = ExecutionControl::default();
        control.request_interrupt();
        assert!(control.claim_native_interrupt());
        assert!(!control.native_boundary_pending());
        control.request_host_return();
        control.request_interrupt();
        assert!(matches!(
            control.take_native_boundary(),
            ControlAction::HostReturn
        ));
        assert!(matches!(control.take_native_boundary(), ControlAction::Run));
        assert_eq!(control.requests.load(Ordering::Acquire), INTERRUPT);
        assert!(control.claim_native_interrupt());
        assert_eq!(control.requests.load(Ordering::Acquire), 0);
    }

    #[test]
    fn rearming_before_reading_causes_does_not_lose_requests() {
        let control = ExecutionControl::default();
        std::thread::scope(|scope| {
            let producer = scope.spawn(|| {
                for _ in 0..1000 {
                    control.request_interrupt();
                    while control.requests.load(Ordering::Acquire) != 0 {
                        std::hint::spin_loop();
                    }
                }
            });
            for _ in 0..1000 {
                while !control.synchronization_pending() {
                    std::hint::spin_loop();
                }
                control.rearm_counter();
                assert!(matches!(control.take_control(), ControlAction::Interrupted));
            }
            producer.join().unwrap();
        });
        control.stop();
        assert!(control.synchronization_pending());
        assert!(control.is_stopped());
    }
}
