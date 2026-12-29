use jinnxd_cpu::dispatch::lifecycle::ExecutionContext;
use std::cell::UnsafeCell;

/// One stable architectural record, shared with generated code by raw pointer.
///
/// The bound native thread alone executes or changes this record. Its Rust
/// borrows end before generated code, kernel entries, memory helpers or other
/// reentrant callbacks run. A foreign reader first pauses the target, observes
/// its native halt acknowledgement, and retains the scheduler transaction
/// through the entire access. That transaction prevents resume or selection.
/// Created threads are accessed before publication; completed native threads
/// cannot execute again. Neither path requires a published architectural copy.
pub(crate) struct ArchitecturalContext {
    value: UnsafeCell<ExecutionContext>,
}

// SAFETY: All accesses follow the native-owner/paused-scheduler protocol above.
// The cell's allocation stays inside the retained Thread until native completion.
unsafe impl Sync for ArchitecturalContext {}

impl ArchitecturalContext {
    pub(crate) fn new(value: ExecutionContext) -> Self {
        Self {
            value: UnsafeCell::new(value),
        }
    }
    pub(crate) fn as_ptr(&self) -> *mut ExecutionContext {
        self.value.get()
    }
    /// # Safety
    /// The caller must own this native context or hold the paused target's
    /// scheduler transaction after native halt. No architectural reference may
    /// survive `access`, and `access` must not execute reentrant callbacks.
    pub(crate) unsafe fn with<R>(&self, access: impl FnOnce(&mut ExecutionContext) -> R) -> R {
        // SAFETY: The caller establishes the exclusive access protocol.
        access(unsafe { &mut *self.value.get() })
    }
}
