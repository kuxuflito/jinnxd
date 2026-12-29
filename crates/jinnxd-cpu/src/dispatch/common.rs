//! Explicit host instruction limits, implemented as single-instruction entries.
use super::{
    control::ControlAction,
    lifecycle::{ExecutionExit, ExecutionOutcome},
    provider::*,
};
use crate::guest::{
    ExecutionMode, GuestEvent, GuestState, SemanticFault, SystemRegisterSource, SystemRegisters,
};
use jinnxd_memory::GuestMemory;

pub(crate) struct ChunkRun {
    pub executed: u64,
    pub event: Option<GuestEvent>,
}
pub(crate) struct ChunkFault {
    pub executed: u64,
    pub fault: SemanticFault,
}
pub(crate) enum ExecutionChunk {
    Completed(ChunkRun),
    Fault(ChunkFault),
    Invalid(TranslationError),
}
pub(super) fn provider_chunk(
    result: Result<NativeRun, NativeFault>,
    allowance: u32,
) -> ExecutionChunk {
    let error = match &result {
        Ok(run) if run.executed == 0 || run.executed > allowance => {
            Some("provider returned invalid completed instruction count")
        }
        Err(fault) if fault.executed > allowance => {
            Some("provider returned invalid fault instruction count")
        }
        _ => None,
    };
    error.map_or_else(
        || result.into(),
        |message| ExecutionChunk::Invalid(TranslationError(message.into())),
    )
}
impl From<Result<NativeRun, NativeFault>> for ExecutionChunk {
    fn from(result: Result<NativeRun, NativeFault>) -> Self {
        match result {
            Ok(run) => Self::Completed(ChunkRun {
                executed: u64::from(run.executed),
                event: run.event,
            }),
            Err(fault) => Self::Fault(ChunkFault {
                executed: u64::from(fault.executed),
                fault: fault.fault,
            }),
        }
    }
}

pub(super) trait Runtime {
    fn native_memory(
        &self,
        memory: &dyn GuestMemory,
    ) -> Result<Option<jinnxd_memory::NativeMemoryView>, TranslationError> {
        Ok(memory.native_view())
    }
    type Unit: std::ops::Deref<Target = dyn ExecutableTranslation>;
    fn is_shutdown(&self) -> bool {
        false
    }
    fn is_stopped(&self) -> bool;
    fn take_control(&self) -> ControlAction {
        ControlAction::Run
    }
    fn restore_step(&self) {}
    fn has_pending_control(&self) -> bool {
        false
    }
    fn acquire_prefix(
        &mut self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
        bound: u32,
    ) -> Result<Self::Unit, ExecutionExit>;
    fn discard(&mut self, unit: Self::Unit) {
        drop(unit);
    }
    fn execute(
        &mut self,
        unit: Self::Unit,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        system: SystemInputs<'_>,
    ) -> ExecutionChunk {
        let result = match system {
            SystemInputs::Snapshot(snapshot) => unit.execute(memory, state, snapshot, 1),
            SystemInputs::Live(source) => unit.execute_with_system_source(memory, state, source, 1),
        };
        provider_chunk(result, 1)
    }
    fn invalidate(&mut self, _address: u64, _size: u64) {}
}
#[derive(Clone, Copy)]
pub(super) enum SystemInputs<'a> {
    Snapshot(SystemRegisters),
    Live(&'a dyn SystemRegisterSource),
}

/// Tooling owns an exclusive standalone state borrow. It installs no kernel
/// callback capability; each native entry completes at most one instruction.
/// Production kernel execution uses the separate raw owning entry.
pub(super) fn run(
    runtime: &mut impl Runtime,
    memory: &dyn GuestMemory,
    state: &mut GuestState,
    budget: u64,
    system: SystemInputs<'_>,
) -> ExecutionOutcome {
    let scope = runtime.native_memory(memory).and_then(|view| {
        jinnxd_memory::GuestMemoryScope::enter(view)
            .map_err(|error| TranslationError(format!("guest memory base: {error}")))
    });
    let _memory_scope = match scope {
        Ok(scope) => scope,
        Err(error) => {
            return ExecutionOutcome {
                executed: 0,
                exit: ExecutionExit::Compile(error),
            };
        }
    };
    let mut executed = 0;
    let exit = loop {
        if runtime.is_shutdown() {
            break ExecutionExit::Shutdown;
        }
        if runtime.is_stopped() {
            break ExecutionExit::Stopped;
        }
        if executed >= budget {
            break ExecutionExit::Budget;
        }
        let step = match runtime.take_control() {
            ControlAction::Run => false,
            ControlAction::Step => true,
            ControlAction::Interrupted => break ExecutionExit::Interrupted,
            ControlAction::HostReturn => break ExecutionExit::HostReturn,
        };
        let code = match runtime.acquire_prefix(memory, state.pc, state.mode, 1) {
            Ok(code) => code,
            Err(error) => {
                if step {
                    runtime.restore_step();
                }
                break error;
            }
        };
        if runtime.is_shutdown() || runtime.is_stopped() {
            runtime.discard(code);
            if step {
                runtime.restore_step();
            }
            break if runtime.is_shutdown() {
                ExecutionExit::Shutdown
            } else {
                ExecutionExit::Stopped
            };
        }
        if runtime.has_pending_control() {
            runtime.discard(code);
            if step {
                runtime.restore_step();
            }
            continue;
        }
        match runtime.execute(code, memory, state, system) {
            ExecutionChunk::Invalid(error) => break ExecutionExit::Compile(error),
            ExecutionChunk::Completed(result) => {
                if result.executed != 1 {
                    break ExecutionExit::Compile(TranslationError(
                        "single-instruction entry returned an invalid count".into(),
                    ));
                }
                executed += 1;
                if let Some(GuestEvent::InvalidateCacheLine { address }) = result.event {
                    runtime.invalidate(address, crate::guest::system::DCZ_SIZE_IN_BYTES);
                }
                if step {
                    break ExecutionExit::StepComplete {
                        event: result.event,
                    };
                }
                if let Some(event) = result.event {
                    break ExecutionExit::Event(event);
                }
            }
            ExecutionChunk::Fault(failure) => {
                if failure.executed > 1 {
                    break ExecutionExit::Compile(TranslationError(
                        "single-instruction entry returned an invalid fault count".into(),
                    ));
                }
                executed += failure.executed;
                break ExecutionExit::Fault(failure.fault);
            }
        }
    };
    ExecutionOutcome { executed, exit }
}

#[cfg(test)]
mod tests;
