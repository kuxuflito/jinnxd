use super::*;
use crate::{dispatch::control::ExecutionControl, x86_64::compiler::OptimizingProvider};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::cell::Cell;

struct BoundaryRuntime {
    control: ExecutionControl,
    before_decision: bool,
    injected: Cell<bool>,
    provider: OptimizingProvider,
}
impl Runtime for BoundaryRuntime {
    type Unit = std::sync::Arc<dyn ExecutableTranslation>;
    fn is_stopped(&self) -> bool {
        self.control.is_stopped()
    }
    fn take_control(&self) -> ControlAction {
        let inject = !self.injected.replace(true);
        if inject && self.before_decision {
            self.control.request_step();
        }
        let action = self.control.take_control();
        if inject && !self.before_decision {
            // Deterministically publish a completed request after the prior decision.
            self.control.request_step();
        }
        action
    }
    fn restore_step(&self) {
        self.control.restore_step();
    }
    fn acquire_prefix(
        &mut self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
        _bound: u32,
    ) -> Result<Self::Unit, ExecutionExit> {
        let request = capture_instruction(memory, pc, mode, self.provider.compatibility()).unwrap();
        Ok(self
            .provider
            .compile_prefix(&request, CompilationTier::Baseline)
            .unwrap())
    }
}
fn run_at_boundary(before_decision: bool) {
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    // ADD X0,X0,#1; ADD X0,X0,#1.
    memory
        .write(PAGE_SIZE, &0x91000400u32.to_le_bytes())
        .unwrap();
    memory
        .write(PAGE_SIZE + 4, &0x91000400u32.to_le_bytes())
        .unwrap();
    let mut state = GuestState {
        pc: PAGE_SIZE,
        ..Default::default()
    };
    let mut runtime = BoundaryRuntime {
        control: ExecutionControl::default(),
        before_decision,
        injected: Cell::new(false),
        provider: OptimizingProvider::default(),
    };
    let expected_prefix = u64::from(!before_decision);
    let interrupt = run(
        &mut runtime,
        &memory,
        &mut state,
        2,
        SystemInputs::Snapshot(SystemRegisters::default()),
    );
    assert_eq!(interrupt.executed, expected_prefix);
    assert!(
        matches!(interrupt.exit, ExecutionExit::Interrupted),
        "{:?}",
        interrupt.exit
    );
    assert_eq!(state.pc, PAGE_SIZE + expected_prefix * 4);
    assert_eq!(state.registers.x[0], expected_prefix);
    let step = run(
        &mut runtime,
        &memory,
        &mut state,
        2,
        SystemInputs::Snapshot(SystemRegisters::default()),
    );
    assert_eq!(step.executed, 1);
    assert!(matches!(
        step.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(state.pc, PAGE_SIZE + (expected_prefix + 1) * 4);
    assert_eq!(state.registers.x[0], expected_prefix + 1);
}

#[test]
fn step_after_boundary_decision_waits_for_interrupt_ack() {
    run_at_boundary(false);
}
#[test]
fn step_before_boundary_decision_acks_without_execution() {
    run_at_boundary(true);
}

#[test]
fn a_provider_cannot_claim_zero_or_more_than_one_instruction() {
    for executed in [0, 2] {
        assert!(matches!(
            provider_chunk(
                Ok(NativeRun {
                    executed,
                    event: None
                }),
                1
            ),
            ExecutionChunk::Invalid(_)
        ));
    }
    assert!(matches!(
        provider_chunk(
            Ok(NativeRun {
                executed: 1,
                event: None
            }),
            1
        ),
        ExecutionChunk::Completed(ChunkRun {
            executed: 1,
            event: None
        })
    ));
}

#[test]
fn a_step_fault_cannot_claim_instructions_beyond_its_entry() {
    let fault = || crate::guest::SemanticFault::UnsupportedSystemRegisterSource { address: 0x1000 };
    assert!(matches!(
        provider_chunk(
            Err(NativeFault {
                executed: 2,
                fault: fault()
            }),
            1
        ),
        ExecutionChunk::Invalid(_)
    ));
    assert!(matches!(
        provider_chunk(
            Err(NativeFault {
                executed: 0,
                fault: fault()
            }),
            1
        ),
        ExecutionChunk::Fault(ChunkFault { executed: 0, .. })
    ));
}
