//! Raw architectural admission for a synchronous native CPU invocation.
use super::*;
use crate::{
    dispatch::control::ControlAction,
    guest::NativeKernelCallbacks,
    x86_64::compiler::link::{
        Capabilities, ChainContext, Installed, NativeCodeResolver, NativeInputs, NativeReturnReason,
    },
};

struct Resolver<'a> {
    engine: &'a CpuEngine,
    memory: &'a dyn GuestMemory,
}
impl NativeCodeResolver for Resolver<'_> {
    fn resolve(
        &self,
        address: u64,
        mode: ExecutionMode,
    ) -> Result<Arc<dyn ExecutableTranslation>, ExecutionExit> {
        if let Some(code) = self.engine.host_call(self.memory, address, mode) {
            return code;
        }
        if let Some(unit) = self.engine.published(self.memory, address, mode) {
            return Ok(unit.code.clone());
        }
        let acquired = self.engine.translate(self.memory, address, mode)?;
        if let Acquired::Cached(unit) = &acquired {
            self.engine.speculated(self.memory, unit);
        }
        let code = match &acquired {
            Acquired::Cached(unit) => unit.code.clone(),
            Acquired::Once(code) | Acquired::Resident(code) => code.clone(),
        };
        acquired.release(&self.engine.shared);
        Ok(code)
    }
    fn retire_call_flags(&self) {
        super::retire_call_flags(&self.engine.shared);
    }
    fn promote(&self, address: u64, mode: ExecutionMode) {
        self.engine.promote_native(address, mode);
    }
    fn notice_store(&self, pc: u64) -> bool {
        super::notice_store(&self.engine.shared, pc);
        true
    }
}

impl CpuEngine {
    /// Runs against the execution owner's single architectural cell. Kernel
    /// callbacks may block, hand off, or admit paused debugger access to it.
    ///
    /// # Safety
    /// `context` has a stable address until return. Its owner admits this native
    /// execution and serializes every other access with its current/quiescence
    /// protocol. No Rust architectural reference is live across this invocation,
    /// its memory/system helpers, or its kernel callbacks. All borrowed inputs
    /// and the callback capability remain alive through blocked generated calls.
    pub unsafe fn run_until_interrupt_raw_with_memory_and_system_source(
        &self,
        context: *mut ExecutionContext,
        memory: &dyn GuestMemory,
        system: &dyn SystemRegisterSource,
        callbacks: &NativeKernelCallbacks<'_>,
    ) -> ExecutionExit {
        // SAFETY: admission permits this short metadata read. The Arc owns the
        // control, and with it the native storage, independently of this borrow.
        let control = unsafe { Arc::clone((*context).control()) };
        let native = control.native();
        self.shared.register_control(&control);
        let engine_view = self.memory.native_view();
        let view = memory.native_view();
        if engine_view.is_some() && view != engine_view {
            return ExecutionExit::Compile(TranslationError(
                "production native memory owner differs from the engine owner".into(),
            ));
        }
        let _memory = match jinnxd_memory::GuestMemoryScope::enter(view) {
            Ok(scope) => scope,
            Err(error) => {
                return ExecutionExit::Compile(TranslationError(format!(
                    "guest memory base: {error}"
                )));
            }
        };
        // SAFETY: the invocation owner admits this short entry read before any
        // generated entry or callback. Startup itself borrows no architecture.
        let (entry, mode) = unsafe {
            let state = ChainContext::architecture(native);
            ((*state).pc, (*state).mode)
        };
        let thread = precompile::GuestThread {
            control: &control,
            callbacks,
        };
        match self.begin_native_execution(&thread, entry, mode) {
            Ok(startup::Startup::Execute) => {}
            Ok(startup::Startup::Precompiled) => return ExecutionExit::Stopped,
            Err(error) => {
                return ExecutionExit::Compile(TranslationError(format!(
                    "CPU cache startup: {error}"
                )));
            }
        }
        let resolver = Resolver {
            engine: self,
            memory,
        };
        let capabilities = Capabilities {
            memory: Some(memory),
            system_source: Some(system),
            resolver: Some(&resolver),
            callbacks: Some(callbacks),
        };
        let inputs = NativeInputs {
            bindings: &self.shared.native_bindings,
            shutdown: Some(&self.shutdown),
            debugging: self.shared.provider.debugging(),
        };
        // SAFETY: the owner admits the native storage for this invocation;
        // no Rust reference to it survives installation.
        let installed =
            match unsafe { ChainContext::install(&control, &capabilities, inputs, None) } {
                Ok(installed) => installed,
                Err(error) => {
                    return ExecutionExit::Compile(TranslationError(format!(
                        "native stack bounds: {error}"
                    )));
                }
            };
        let mut first_entry = true;
        loop {
            if self.shutdown.load(Ordering::Acquire) {
                return ExecutionExit::Shutdown;
            }
            if control.is_stopped() {
                return ExecutionExit::Stopped;
            }
            let step = match control.take_native_boundary() {
                ControlAction::Run => false,
                ControlAction::Interrupted => {
                    unreachable!("native interrupts synchronize in-frame")
                }
                ControlAction::HostReturn => return ExecutionExit::HostReturn,
                ControlAction::Step => true,
            };
            // SAFETY: this read of PC and mode ends before capture, compilation or any native
            // callback. The execution owner admits the architectural cell.
            let (address, mode) = unsafe { ((*installed.state()).pc, (*installed.state()).mode) };
            if first_entry {
                if !step {
                    installed.reset_call_depth();
                }
                first_entry = false;
            } else if address == 0 {
                // The dispatch loop enters once, then stops at address 0.
                return ExecutionExit::Stopped;
            }
            let alignment = if mode == ExecutionMode::Thumb { 1 } else { 3 };
            if address & alignment != 0 {
                return ExecutionExit::MisalignedPc(address);
            }
            if step {
                // The step installs its own invocation on this storage.
                drop(installed);
                // SAFETY: step retains raw admission through reentrant memory
                // and system callbacks just as the ordinary native entry does.
                return unsafe { self.step_raw(memory, system, &control) };
            }
            let code = match resolver.resolve(address, mode) {
                Ok(code) => code,
                Err(error) => return error,
            };
            let Some(entry) = code.native_entry() else {
                return ExecutionExit::Compile(TranslationError(
                    "provider returned no native entry".into(),
                ));
            };
            // SAFETY: current and replaced code and bindings are retained by
            // this engine; admission keeps the raw cell and capability live.
            let next = unsafe { installed.invoke(&entry, &self.shared.native_stub) };
            if let Some(exit) = self.finish_entry(&installed, next, callbacks) {
                return exit;
            }
        }
    }
    /// Executes one unpublished single-instruction entry: a debugger step translates and runs one
    /// instruction. Its event is returned to the caller with the step completion.
    unsafe fn step_raw(
        &self,
        memory: &dyn GuestMemory,
        system: &dyn SystemRegisterSource,
        control: &ExecutionControl,
    ) -> ExecutionExit {
        let native = control.native();
        // SAFETY: this metadata read ends before acquisition or any callback.
        let (address, mode) = unsafe {
            let state = ChainContext::architecture(native);
            ((*state).pc, (*state).mode)
        };
        let acquired = match self.tail(memory, address, mode, 1) {
            Ok(acquired) => acquired,
            Err(error) => {
                control.restore_step();
                return error;
            }
        };
        let code = match &acquired {
            Acquired::Cached(unit) => unit.code.clone(),
            Acquired::Once(code) | Acquired::Resident(code) => code.clone(),
        };
        acquired.release(&self.shared);
        // SAFETY: the owner admits the stable raw state through this retained
        // entry. No architectural Rust reference spans its callbacks.
        let Some(result) = (unsafe { code.execute_step_raw(memory, control, system) }) else {
            control.restore_step();
            return ExecutionExit::Compile(TranslationError(
                "provider returned no raw step entry".into(),
            ));
        };
        match result {
            Ok(run) => {
                // A stepped IC IVAU invalidates before the step completes.
                if let Some(GuestEvent::InvalidateCacheLine { address }) = run.event {
                    self.invalidate(address, crate::guest::system::DCZ_SIZE_IN_BYTES);
                }
                ExecutionExit::StepComplete { event: run.event }
            }
            Err(fault) => ExecutionExit::Fault(fault.fault),
        }
    }
    /// Classifies a returned native entry; None continues the dispatch loop.
    fn finish_entry(
        &self,
        frame: &Installed<'_>,
        next: u64,
        callbacks: &NativeKernelCallbacks<'_>,
    ) -> Option<ExecutionExit> {
        if let Some(fault) = frame.take_fault() {
            return Some(ExecutionExit::Fault(fault));
        }
        if let Some(error) = frame.take_resolution_failure() {
            return Some(error);
        }
        if callbacks.panicked() {
            return Some(ExecutionExit::Stopped);
        }
        let failure =
            |message: &str| Some(ExecutionExit::Compile(TranslationError(message.into())));
        match frame.return_reason() {
            NativeReturnReason::Control if frame.take_boundary_request() => None,
            NativeReturnReason::Control if self.shutdown.load(Ordering::Acquire) => {
                Some(ExecutionExit::Shutdown)
            }
            NativeReturnReason::Control => Some(ExecutionExit::Stopped),
            NativeReturnReason::UnitComplete if next == 0 => Some(ExecutionExit::Stopped),
            NativeReturnReason::UnitComplete => None,
            NativeReturnReason::ResolutionFailed => {
                failure("native resolver failed without an error")
            }
            NativeReturnReason::Fault => failure("native helper failed without a fault"),
            NativeReturnReason::Event => failure("native event returned outside its callback"),
        }
    }
}
