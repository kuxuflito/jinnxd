//! Explicit host stepping never preserves a private native continuation.
use super::*;
use crate::x86_64::compiler::OptimizingProvider;
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};

fn engine(words: &[u32]) -> (CpuEngine, Arc<GuestAddressSpace>) {
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for (index, word) in words.iter().enumerate() {
        memory
            .write(PAGE_SIZE + index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let memory = Arc::new(memory);
    (
        CpuEngine::new(
            memory.clone(),
            Arc::new(OptimizingProvider::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        ),
        memory,
    )
}
fn step(engine: &CpuEngine, context: &mut ExecutionContext) -> ExecutionOutcome {
    context.control.request_step();
    let acknowledgement = engine.run(context, 16, SystemRegisters::default());
    assert_eq!(acknowledgement.executed, 0);
    assert!(matches!(acknowledgement.exit, ExecutionExit::Interrupted));
    let run = engine.run(context, 16, SystemRegisters::default());
    assert_eq!(run.executed, 1);
    run
}

#[test]
fn single_step_call_returns_target_without_entering_callee() {
    let (engine, _) = engine(&[0x94000003, 0x91000800, 0xd4000001, 0x91000400, 0xd65f03c0]);
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    assert!(matches!(
        step(&engine, &mut context).exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(
        (
            context.state.pc,
            context.state.registers.x[0],
            context.state.registers.x[30]
        ),
        (PAGE_SIZE + 12, 0, PAGE_SIZE + 4)
    );
    assert_eq!(engine.cached_count(), 0, "step code is never published");
    assert!(matches!(
        step(&engine, &mut context).exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE + 16, 1)
    );
    assert!(matches!(
        step(&engine, &mut context).exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.pc, PAGE_SIZE + 4);
    let exit = engine.run_until_interrupt_with_memory_and_system_source(
        &mut context,
        &*engine.memory,
        &SystemRegisters::default(),
    );
    assert!(matches!(exit, ExecutionExit::Event(_)));
    assert_eq!(context.state.registers.x[0], 3);
}

#[test]
fn stepped_event_observes_new_code_on_the_next_entry() {
    let (engine, memory) = engine(&[0xd503201f, 0xd4000001, 0x91000400, 0xd4000001]);
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    assert!(matches!(
        step(&engine, &mut context).exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert!(
        matches!(step(&engine, &mut context).exit, ExecutionExit::StepComplete {
        event: Some(GuestEvent::SupervisorCall { address, .. })
    } if address == PAGE_SIZE + 4)
    );
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE + 8, 0)
    );
    memory
        .write(PAGE_SIZE + 8, &0x91000800u32.to_le_bytes())
        .unwrap();
    let exit = engine.run_until_interrupt_with_memory_and_system_source(
        &mut context,
        &*memory,
        &SystemRegisters::default(),
    );
    assert!(matches!(exit, ExecutionExit::Event(_)));
    assert_eq!(context.state.registers.x[0], 2);
}

#[test]
fn host_budget_counts_fresh_single_instruction_entries() {
    let (engine, _) = engine(&[0x91000400, 0x91000421, 0x17fffffe]);
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    for count in [0, 1, 2, 3, 7] {
        context.state.pc = PAGE_SIZE;
        context.state.registers.x[0] = 0;
        context.state.registers.x[1] = 0;
        let run = engine.run(&mut context, count, SystemRegisters::default());
        assert_eq!(run.executed, count);
        assert!(matches!(run.exit, ExecutionExit::Budget));
        assert_eq!(context.state.registers.x[0], count.div_ceil(3));
        assert_eq!(context.state.registers.x[1], (count + 1) / 3);
        assert_eq!(engine.cached_count(), 0);
    }
}

#[test]
fn native_step_over_ic_ivau_invalidates_the_translated_line() {
    // 0x1000: IC IVAU,X1; BRK. 0x1040: ADD X0,X0,#1; BRK.
    let mut words = vec![0xd50b7521, 0xd4200000];
    words.resize(16, 0xd503201f);
    words.extend([0x91000400, 0xd4200000]);
    let (engine, memory) = engine(&words);
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    let run = |engine: &CpuEngine, context: &mut ExecutionContext| {
        engine.run_until_interrupt_with_memory_and_system_source(
            context,
            &*memory,
            &SystemRegisters::default(),
        )
    };
    context.state.pc = PAGE_SIZE + 0x40;
    assert!(matches!(
        run(&engine, &mut context),
        ExecutionExit::Event(_)
    ));
    assert_eq!(context.state.registers.x[0], 1);
    // ADD X0,X0,#2 replaces the translated line without a write observer.
    memory
        .write(PAGE_SIZE + 0x40, &0x91000800u32.to_le_bytes())
        .unwrap();
    context.state.pc = PAGE_SIZE;
    context.state.registers.x[1] = PAGE_SIZE + 0x40;
    context.control.request_step();
    let stepped = run(&engine, &mut context);
    assert!(
        matches!(
            stepped,
            ExecutionExit::StepComplete {
                event: Some(GuestEvent::InvalidateCacheLine { .. })
            }
        ),
        "{stepped:?}"
    );
    // A stepped IC IVAU invalidates before the step completes.
    context.state.pc = PAGE_SIZE + 0x40;
    assert!(matches!(
        run(&engine, &mut context),
        ExecutionExit::Event(_)
    ));
    assert_eq!(context.state.registers.x[0], 3);
}
