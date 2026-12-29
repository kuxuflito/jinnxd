use super::GuestEvent;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeCallbackResult {
    Continue = 0,
    Stop = 1,
}

/// Kernel entries use the native caller's bound thread and its one architectural
/// context. Generated code stores that context before calling and reloads it
/// afterwards; no architectural reference is borrowed across this call.
pub trait NativeEventHandler: Send + Sync {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult;
    fn synchronize(&self) -> NativeCallbackResult;
}

/// Borrowed for one synchronous CPU invocation. A generated frame retains only
/// a pointer to this capability; the invocation keeps both it and its handler
/// alive until every generated frame has returned, including blocked callbacks.
pub struct NativeKernelCallbacks<'a> {
    handler: &'a dyn NativeEventHandler,
    panicked: AtomicBool,
}
impl<'a> NativeKernelCallbacks<'a> {
    pub fn new(handler: &'a dyn NativeEventHandler) -> Self {
        Self {
            handler,
            panicked: AtomicBool::new(false),
        }
    }
    /// A panic cannot unwind through generated code. The ordinary native
    /// epilogue consumes Stop and restores the host frame.
    pub fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        catch_unwind(AssertUnwindSafe(|| self.handler.handle_guest_event(event)))
            .unwrap_or_else(|_| self.record_panic())
    }
    pub fn synchronize(&self) -> NativeCallbackResult {
        catch_unwind(AssertUnwindSafe(|| self.handler.synchronize()))
            .unwrap_or_else(|_| self.record_panic())
    }
    fn record_panic(&self) -> NativeCallbackResult {
        self.panicked.store(true, Ordering::Release);
        NativeCallbackResult::Stop
    }
    pub fn panicked(&self) -> bool {
        self.panicked.load(Ordering::Acquire)
    }
}
