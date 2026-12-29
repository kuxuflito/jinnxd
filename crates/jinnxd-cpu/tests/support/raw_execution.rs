// Every including test module defines `cpu` as its jinnxd-cpu crate alias.
use super::cpu::{
    dispatch::lifecycle::{CpuEngine, ExecutionContext, ExecutionExit},
    guest::{
        GuestEvent, NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks,
        SystemRegisterSource,
    },
};
use jinnxd_memory::GuestMemory;
use std::sync::Mutex;

enum Boundary {
    Event(GuestEvent),
    Interrupt,
}
struct Capture(Mutex<Option<Boundary>>);
impl Capture {
    fn stop(&self, boundary: Boundary) -> NativeCallbackResult {
        let mut recorded = self.0.lock().unwrap();
        assert!(
            recorded.is_none(),
            "native entry repeated a stopped callback"
        );
        *recorded = Some(boundary);
        NativeCallbackResult::Stop
    }
}
impl NativeEventHandler for Capture {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        self.stop(Boundary::Event(event))
    }
    fn synchronize(&self) -> NativeCallbackResult {
        self.stop(Boundary::Interrupt)
    }
}

#[expect(
    unsafe_code,
    reason = "the test retains exclusive architecture and callback capabilities until native return"
)]
pub(crate) fn run_native(
    engine: &CpuEngine,
    context: &mut ExecutionContext,
    memory: &dyn GuestMemory,
    system: &dyn SystemRegisterSource,
) -> ExecutionExit {
    let capture = Capture(Mutex::new(None));
    let callbacks = NativeKernelCallbacks::new(&capture);
    // SAFETY: The caller's exclusive context allocation, memory/source borrows,
    // engine and callback record stay live through the synchronous invocation.
    // Callbacks touch only their event record and never access architecture.
    // The production entry retains its code/descriptor pin until return.
    let exit = unsafe {
        engine.run_until_interrupt_raw_with_memory_and_system_source(
            context, memory, system, &callbacks,
        )
    };
    assert!(!callbacks.panicked(), "native test callback panicked");
    let boundary = capture.0.into_inner().unwrap();
    match (exit, boundary) {
        (ExecutionExit::Stopped, Some(Boundary::Event(event))) => {
            if let GuestEvent::InvalidateCacheLine { address } = event {
                // The event entry applies the same post-return range invalidation.
                engine.invalidate(address, super::cpu::DCZ_SIZE_IN_BYTES);
            }
            ExecutionExit::Event(event)
        }
        (ExecutionExit::Stopped, Some(Boundary::Interrupt)) => ExecutionExit::Interrupted,
        (exit, _) => exit,
    }
}
