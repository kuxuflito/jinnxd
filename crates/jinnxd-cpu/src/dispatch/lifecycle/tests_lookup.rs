//! Publication, import and invalidation through actual native code-pointer cells.
use super::*;
use crate::x86_64::compiler::OptimizingProvider;
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::time::Duration;
fn memory(words: &[u32]) -> Arc<dyn GuestMemory + Send + Sync> {
    let mut space =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for (index, word) in words.iter().enumerate() {
        space
            .write(PAGE_SIZE + index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    Arc::new(space)
}
fn context() -> ExecutionContext {
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    context
}
fn run(engine: &CpuEngine, context: &mut ExecutionContext) -> ExecutionExit {
    engine.run_until_interrupt_with_memory_and_system_source(
        context,
        &*engine.memory,
        &SystemRegisters::default(),
    )
}

#[test]
fn publication_resets_cell_and_keeps_invalidated_code() {
    let engine = CpuEngine::new(
        memory(&[0x91000400, 0xd40000a1]),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut execution = context();
    assert!(matches!(
        run(&engine, &mut execution),
        ExecutionExit::Event(_)
    ));
    assert_eq!(execution.state.registers.x[0], 1);
    let unit = engine
        .shared
        .table
        .get(&(PAGE_SIZE, ExecutionMode::A64))
        .unwrap();
    let entry = unit.code.native_entry().unwrap().code() as usize;
    assert_eq!(
        crate::dispatch::function_table::tests::load_cell(
            engine.shared.native_bindings.cell(PAGE_SIZE).unwrap()
        ),
        entry
    );
    let owner = Arc::downgrade(&unit.code);
    drop(unit);
    engine.invalidate(PAGE_SIZE, 8);
    assert_eq!(engine.cached_count(), 0);
    assert_ne!(
        crate::dispatch::function_table::tests::load_cell(
            engine.shared.native_bindings.cell(PAGE_SIZE).unwrap()
        ),
        entry
    );
    assert!(owner.upgrade().is_some());
    engine.shutdown();
    assert!(owner.upgrade().is_some());
    drop(engine);
    assert!(owner.upgrade().is_none());
}

#[test]
fn cached_unit_runs_while_other_thread_holds_engine_lock() {
    let engine = Arc::new(CpuEngine::new(
        memory(&[0x91000400, 0xd4000001]),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    ));
    assert!(matches!(
        run(&engine, &mut context()),
        ExecutionExit::Event(_)
    ));
    let held = engine.shared.state.lock().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let guest_engine = engine.clone();
    let guest = std::thread::spawn(move || {
        let mut execution = context();
        let exit = run(&guest_engine, &mut execution);
        sender
            .send((
                matches!(exit, ExecutionExit::Event(_)),
                execution.state.registers.x[0],
            ))
            .unwrap();
    });
    let completed = receiver.recv_timeout(Duration::from_secs(10));
    drop(held);
    guest.join().unwrap();
    assert_eq!(completed.ok(), Some((true, 1)));
}
