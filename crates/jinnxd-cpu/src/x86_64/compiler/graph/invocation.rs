//! Standalone native-body invocation. Instruction limits belong to host stepping.
use super::*;
use crate::{
    dispatch::{
        function_table::NativeBindings,
        lifecycle::{ExecutionControl, ExecutionExit, ProcessArchitecture},
    },
    guest::{NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks, SemanticFault},
    x86_64::compiler::link::{Capabilities, ChainContext, NativeCodeResolver, NativeInputs},
};
use std::sync::Mutex;

#[derive(Debug)]
pub struct GraphRun {
    pub next: u64,
    pub event: Option<GuestEvent>,
}
#[derive(Debug)]
pub struct GraphFault {
    pub fault: SemanticFault,
}

// This standalone owner admits one body. Reaching an unpublished external
// destination returns to the tool; it never silently compiles a callee.
struct BodyBoundary;
impl NativeCodeResolver for BodyBoundary {
    fn resolve(
        &self,
        _address: u64,
        _mode: ExecutionMode,
    ) -> Result<Arc<dyn crate::dispatch::provider::ExecutableTranslation>, ExecutionExit> {
        Err(ExecutionExit::HostReturn)
    }
    fn promote(&self, _address: u64, _mode: ExecutionMode) {}
}
#[derive(Default)]
struct StopAtEvent(Mutex<Option<GuestEvent>>);
impl NativeEventHandler for StopAtEvent {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        *self.0.lock().unwrap() = Some(event);
        NativeCallbackResult::Stop
    }
    fn synchronize(&self) -> NativeCallbackResult {
        NativeCallbackResult::Continue
    }
}

impl CompiledGraph {
    /// Invokes this exact executable body until its return, event or external
    /// destination. No instruction count is inferred from its static plan.
    pub fn execute(&self, state: &mut GuestState) -> Result<GraphRun, GraphFault> {
        self.run_body(state, None, None, None)
    }
    pub fn execute_with_memory(
        &self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
    ) -> Result<GraphRun, GraphFault> {
        self.run_body(state, Some(memory), None, None)
    }
    pub fn execute_with_system(
        &self,
        state: &mut GuestState,
        system: SystemRegisters,
    ) -> Result<GraphRun, GraphFault> {
        self.run_body(state, None, Some(system), None)
    }
    pub fn execute_with_memory_and_system(
        &self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
        system: SystemRegisters,
    ) -> Result<GraphRun, GraphFault> {
        self.run_body(state, Some(memory), Some(system), None)
    }
    pub fn execute_with_system_source(
        &self,
        state: &mut GuestState,
        system: &dyn SystemRegisterSource,
    ) -> Result<GraphRun, GraphFault> {
        self.run_body(state, None, None, Some(system))
    }
    pub fn execute_with_memory_and_system_source(
        &self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
        system: &dyn SystemRegisterSource,
    ) -> Result<GraphRun, GraphFault> {
        self.run_body(state, Some(memory), None, Some(system))
    }
    fn run_body(
        &self,
        state: &mut GuestState,
        memory: Option<&dyn GuestMemory>,
        system: Option<SystemRegisters>,
        source: Option<&dyn SystemRegisterSource>,
    ) -> Result<GraphRun, GraphFault> {
        // A standalone body runs on native storage of its own, without the
        // requests of an execution context.
        let control = Box::new(ExecutionControl::default());
        let native = control.native();
        // SAFETY: this call exclusively owns the new storage and the state
        // borrow; no callback it installs can reach either.
        unsafe {
            core::ptr::swap(ChainContext::architecture(native), state);
            let result = self.run_body_raw(&control, memory, system, source);
            core::ptr::swap(ChainContext::architecture(native), state);
            result
        }
    }
    /// Runs on the storage of `control`, a context the caller admits.
    ///
    /// # Safety
    /// The admitting owner retains the storage without a Rust reference across
    /// generated code or reentrant memory/system callbacks.
    pub(in crate::x86_64::compiler) unsafe fn run_body_raw(
        &self,
        control: &ExecutionControl,
        memory: Option<&dyn GuestMemory>,
        system: Option<SystemRegisters>,
        source: Option<&dyn SystemRegisterSource>,
    ) -> Result<GraphRun, GraphFault> {
        let native = control.native();
        assert_eq!(
            // SAFETY: admission permits only this short read before any callback.
            unsafe {
                let state = ChainContext::architecture(native);
                ((*state).pc, (*state).mode)
            },
            (self.entry, self.mode)
        );
        let _memory = jinnxd_memory::GuestMemoryScope::enter(self.plan.native_memory.clone())
            .expect("standalone graph memory admission");
        let bindings = match &self.plan.bindings {
            Some(bindings) => bindings.clone(),
            None => NativeBindings::new(
                ProcessArchitecture::running(self.mode),
                false,
                Arc::new(super::super::link::NativeDispatchStub::new_for_abi(self.abi).unwrap()),
            )
            .unwrap(),
        };
        let events = StopAtEvent::default();
        let callbacks = NativeKernelCallbacks::new(&events);
        let system = system.or_else(|| source.is_none().then_some(SystemRegisters::default()));
        let capabilities = Capabilities {
            memory,
            system_source: source,
            resolver: Some(&BodyBoundary),
            callbacks: Some(&callbacks),
        };
        let inputs = NativeInputs {
            bindings: &bindings,
            shutdown: None,
            debugging: false,
        };
        // SAFETY: the caller admits `native`; no reference survives installation.
        let context = unsafe { ChainContext::install(control, &capabilities, inputs, system) }
            .expect("standalone graph stack bounds");
        if !self.plan.bounded && !context.admit_native_system() {
            return Err(GraphFault {
                fault: SemanticFault::UnsupportedSystemRegisterSource {
                    address: self.entry,
                },
            });
        }
        // SAFETY: this body, its bindings and all helpers remain retained through
        // return. The event collector cannot access or reenter architectural state.
        let next = unsafe {
            context.invoke_code(
                self.code.ptr(dynasmrt::AssemblyOffset(0)),
                self.abi,
                &self.host_entry,
            )
        };
        if let Some(fault) = context.take_fault() {
            return Err(GraphFault { fault });
        }
        assert!(
            !callbacks.panicked(),
            "standalone graph event collector panicked"
        );
        assert!(matches!(
            context.take_resolution_failure(),
            None | Some(ExecutionExit::HostReturn)
        ));
        let event = events
            .0
            .lock()
            .unwrap()
            .take()
            .or_else(|| context.take_event());
        Ok(GraphRun { next, event })
    }
}
