//! Test harness: the production raw entry with a handler that stops at the
//! first event, as the kernel's raw entry does for its own callbacks.
use super::*;
use crate::guest::NativeKernelCallbacks;

impl CpuEngine {
    /// Sources without a native capability use host stepping.
    pub(crate) fn run_until_interrupt_with_memory_and_system_source(
        &self,
        context: &mut ExecutionContext,
        memory: &dyn GuestMemory,
        system: &dyn SystemRegisterSource,
    ) -> ExecutionExit {
        run_standalone(self, context, memory, system)
    }
}

struct StandaloneEvents<'a> {
    control: &'a ExecutionControl,
    shutdown: &'a AtomicBool,
    event: Mutex<Option<GuestEvent>>,
}
impl crate::guest::NativeEventHandler for StandaloneEvents<'_> {
    fn handle_guest_event(&self, event: GuestEvent) -> crate::guest::NativeCallbackResult {
        *self.event.lock().unwrap() = Some(event);
        crate::guest::NativeCallbackResult::Stop
    }
    fn synchronize(&self) -> crate::guest::NativeCallbackResult {
        if self.shutdown.load(Ordering::Acquire)
            || self.control.is_stopped()
            || self.control.has_requests()
        {
            crate::guest::NativeCallbackResult::Stop
        } else {
            crate::guest::NativeCallbackResult::Continue
        }
    }
}

fn run_standalone(
    engine: &CpuEngine,
    context: &mut ExecutionContext,
    memory: &dyn GuestMemory,
    system: &dyn SystemRegisterSource,
) -> ExecutionExit {
    let native = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| system.native_source()))
        .ok()
        .flatten()
        .is_some();
    if !native {
        // Explicit standalone sources without a native capability use the same
        // host single-instruction path as finite diagnostic limits. This path
        // installs no kernel callbacks and has no generated instruction budget.
        return engine
            .run_with_inputs(
                context,
                memory,
                u64::MAX,
                super::super::common::SystemInputs::Live(system),
            )
            .exit;
    }
    let control = context.control.clone();
    let events = StandaloneEvents {
        control: &control,
        shutdown: &engine.shutdown,
        event: Mutex::new(None),
    };
    let callbacks = NativeKernelCallbacks::new(&events);
    // SAFETY: this API owns an exclusive standalone context borrow and installs
    // only the stopping handler above. It exposes no architecture access or
    // kernel reentry while the raw invocation runs.
    let exit = unsafe {
        engine.run_until_interrupt_raw_with_memory_and_system_source(
            context, memory, system, &callbacks,
        )
    };
    let event = events.event.lock().unwrap().take();
    event.map_or(exit, ExecutionExit::Event)
}
