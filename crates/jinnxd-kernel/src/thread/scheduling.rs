use std::sync::{
    Condvar, Mutex,
    atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering},
};

const NOT_READY: u8 = 0;
const AVAILABLE: u8 = 1;
const OWNED: u8 = 2;
const FINISHED: u8 = 3;

const CLEAR: u8 = 0;
const SIGNALED: u8 = 1;
/// Clear, with a thread asleep on the event or about to sleep.
const AWAITED: u8 = 2;

/// A thread's scheduler event latches a signal until its owner resets it.
#[derive(Default)]
pub(crate) struct SchedulerEvent {
    state: AtomicU8,
    wait: Mutex<()>,
    changed: Condvar,
}
impl SchedulerEvent {
    /// Signals the event. Only an awaited event costs a system call.
    pub(crate) fn set(&self) {
        if self.state.swap(SIGNALED, Ordering::AcqRel) == AWAITED {
            // The waiter marks the event under this lock and sleeps by
            // releasing it, so taking it once means the waiter is asleep. The
            // wake follows the release: the woken thread finds the lock free.
            drop(self.wait.lock().unwrap());
            self.changed.notify_all();
        }
    }
    /// Clears a signal; an awaited event stays awaited.
    pub(crate) fn reset(&self) {
        // A failed exchange leaves an event that was already clear.
        let _already_clear =
            self.state
                .compare_exchange(SIGNALED, CLEAR, Ordering::AcqRel, Ordering::Acquire);
    }
    pub(crate) fn is_signaled(&self) -> bool {
        self.state.load(Ordering::Acquire) == SIGNALED
    }
    pub(crate) fn wait(&self) {
        if self.is_signaled() {
            return;
        }
        let mut wait = self.wait.lock().unwrap();
        while self
            .state
            .compare_exchange(CLEAR, AWAITED, Ordering::AcqRel, Ordering::Acquire)
            != Err(SIGNALED)
        {
            wait = self.changed.wait(wait).unwrap();
        }
    }
}

/// Scheduler ownership is independent of borrowing architectural registers.
pub(crate) struct SchedulingContext {
    ownership: AtomicU8,
    pub(crate) event: SchedulerEvent,
    pub(crate) current_core: AtomicI32,
    halted: AtomicBool,
    /// Whether the scheduler holds a pause request for the thread, readable
    /// without its lock. Written under the lock.
    pause_requested: AtomicBool,
}
impl Default for SchedulingContext {
    fn default() -> Self {
        Self {
            ownership: AtomicU8::new(NOT_READY),
            event: SchedulerEvent::default(),
            current_core: AtomicI32::new(-1),
            halted: AtomicBool::new(true),
            pause_requested: AtomicBool::new(false),
        }
    }
}
impl SchedulingContext {
    pub(crate) fn make_ready(&self) -> bool {
        self.ownership
            .compare_exchange(NOT_READY, AVAILABLE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
    pub(crate) fn try_acquire(&self) -> bool {
        self.ownership
            .compare_exchange(AVAILABLE, OWNED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
    pub(crate) fn unlock(&self) {
        assert_eq!(self.ownership.swap(AVAILABLE, Ordering::Release), OWNED);
    }
    pub(crate) fn is_owned(&self) -> bool {
        self.ownership.load(Ordering::Acquire) == OWNED
    }
    pub(crate) fn pause_requested(&self) -> bool {
        self.pause_requested.load(Ordering::Acquire)
    }
    pub(crate) fn set_pause_requested(&self, requested: bool) {
        self.pause_requested.store(requested, Ordering::Release);
    }
    pub(crate) fn is_halted(&self) -> bool {
        self.halted.load(Ordering::Acquire)
    }
    pub(crate) fn halt(&self) {
        self.halted.store(true, Ordering::Release);
    }
    pub(crate) fn resume(&self) {
        self.halted.store(false, Ordering::Release);
    }
    pub(crate) fn finish(&self) {
        self.ownership.store(FINISHED, Ordering::Release);
        self.current_core.store(-1, Ordering::Release);
        self.halt();
    }
}
