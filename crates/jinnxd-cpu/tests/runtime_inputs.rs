use jinnxd_cpu as cpu;
use jinnxd_cpu::{
    dispatch::lifecycle::{
        CpuEngine, CpuOptions, ExecutionContext, ExecutionControl, ExecutionExit,
        ProcessArchitecture,
    },
    guest::{
        GuestEvent, GuestState, NativeSystemRegisterSource, NativeSystemRegisters,
        SystemRegisterSource, SystemRegisters,
    },
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::{
    cell::Cell,
    sync::{Arc, Condvar, Mutex},
};
#[path = "support/raw_execution.rs"]
mod raw_execution;
use raw_execution::run_native;

/// The native run ends at the undefined word after the two-instruction program.
fn ends_after_the_program(exit: &ExecutionExit) -> bool {
    matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, word: 0 }) if *address == PAGE_SIZE + 8)
}

fn memory(words: &[u32]) -> Arc<GuestAddressSpace> {
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for (index, word) in words.iter().enumerate() {
        memory
            .write(PAGE_SIZE + index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    Arc::new(memory)
}

fn context() -> ExecutionContext {
    context_on(Arc::default())
}
fn context_on(control: Arc<ExecutionControl>) -> ExecutionContext {
    ExecutionContext::with_control(
        control,
        GuestState {
            pc: PAGE_SIZE,
            ..Default::default()
        },
    )
}

#[test]
fn counter_stream_samples_each_executed_instruction() {
    // MRS X0,CNTPCT_EL0; MRS X1,CNTVCT_EL0.
    let memory = memory(&[0xd53be020, 0xd53be041]);
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let counter = Counter(Cell::new(100));
    let mut running = context();
    let exit = run_native(&engine, &mut running, memory.as_ref(), &counter);
    assert!(ends_after_the_program(&exit), "{exit:?}");
    assert_eq!(&running.state.registers.x[..2], &[100, 101]);
    assert_eq!(
        engine.cached_count(),
        1,
        "ordinary counter reads share one capture"
    );
}

struct Counter(Cell<u64>);
impl SystemRegisterSource for Counter {
    fn counter(&self) -> u64 {
        let value = self.0.get();
        self.0.set(value.wrapping_add(1));
        value
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
    fn native_source(&self) -> Option<NativeSystemRegisters<'_>> {
        Some(NativeSystemRegisters::new(self))
    }
}
// SAFETY: the counter neither unwinds nor changes FP controls, and the native
// callbacks retain no pointer past their return.
unsafe impl NativeSystemRegisterSource for Counter {}

#[derive(Default)]
struct Gate {
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}
impl Gate {
    fn entered(&self) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut state = self.state.lock().unwrap();
        while !state.0 {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(!remaining.is_zero(), "native counter read did not enter");
            state = self.changed.wait_timeout(state, remaining).unwrap().0;
        }
    }
    fn release(&self) {
        self.state.lock().unwrap().1 = true;
        self.changed.notify_all();
    }
}
impl SystemRegisterSource for Gate {
    fn counter(&self) -> u64 {
        let mut state = self.state.lock().unwrap();
        state.0 = true;
        self.changed.notify_all();
        while !state.1 {
            state = self.changed.wait(state).unwrap();
        }
        123
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
    fn native_source(&self) -> Option<NativeSystemRegisters<'_>> {
        Some(NativeSystemRegisters::new(self))
    }
}
// SAFETY: the gate wait neither unwinds nor changes FP controls, and the
// native callbacks retain no pointer past their return.
unsafe impl NativeSystemRegisterSource for Gate {}

#[test]
fn entry_survives_invalidation_and_stops_after_captured_block() {
    let memory = memory(&[0xd53be020, 0x91000421]);
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let control = Arc::<ExecutionControl>::default();
    let mut context = context_on(control.clone());
    let gate = Gate::default();
    std::thread::scope(|scope| {
        let executing = scope.spawn(|| run_native(&engine, &mut context, memory.as_ref(), &gate));
        gate.entered();
        control.stop();
        memory
            .write(PAGE_SIZE + 4, &0x91000821u32.to_le_bytes())
            .unwrap();
        engine.invalidate(PAGE_SIZE, 8);
        assert_eq!(engine.cached_count(), 0);
        gate.release();
        let exit = executing.join().unwrap();
        // The retained block, including its trailing trap, finishes before
        // the stop is observed.
        assert!(ends_after_the_program(&exit), "{exit:?}");
    });
    let mut expected = GuestState {
        pc: PAGE_SIZE + 8,
        ..Default::default()
    };
    expected.registers.x[0] = 123;
    expected.registers.x[1] = 1;
    assert_eq!(context.state, expected);
    let exit = run_native(
        &engine,
        &mut context,
        memory.as_ref(),
        &Counter(Cell::new(0)),
    );
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    assert_eq!(context.state, expected);
    // A new context runs the rewritten code.
    let mut rewritten = context_on(Arc::default());
    rewritten.state.registers.x[1] = 1;
    let exit = run_native(
        &engine,
        &mut rewritten,
        memory.as_ref(),
        &Counter(Cell::new(456)),
    );
    assert!(ends_after_the_program(&exit), "{exit:?}");
    expected.registers.x[0] = 456;
    expected.registers.x[1] = 3;
    assert_eq!(rewritten.state, expected);
}

#[test]
fn shutdown_releases_cached_code_after_an_active_entry_returns() {
    let memory = memory(&[0xd53be020, 0x91000421]);
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = context();
    let gate = Gate::default();
    std::thread::scope(|scope| {
        let executing = scope.spawn(|| run_native(&engine, &mut context, memory.as_ref(), &gate));
        gate.entered();
        engine.shutdown();
        assert_eq!(engine.cached_count(), 0);
        gate.release();
        let exit = executing.join().unwrap();
        // Shutdown retires the cache while the active block keeps its code alive.
        assert!(matches!(exit, ExecutionExit::Shutdown), "{exit:?}");
    });
    let mut expected = GuestState {
        pc: PAGE_SIZE + 8,
        ..Default::default()
    };
    expected.registers.x[0] = 123;
    expected.registers.x[1] = 1;
    assert_eq!(context.state, expected);
    let before = context.state.clone();
    let exit = run_native(
        &engine,
        &mut context,
        memory.as_ref(),
        &Counter(Cell::new(999)),
    );
    assert!(matches!(exit, ExecutionExit::Shutdown), "{exit:?}");
    assert_eq!(context.state, before);
}

#[test]
fn cached_translation_accepts_distinct_contexts_and_sources() {
    let engine = CpuEngine::native(
        memory(&[0xd53be020, 0xd53be041]),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    std::thread::scope(|scope| {
        let runs: Vec<_> = [100, 1000]
            .into_iter()
            .map(|start| {
                let engine = &engine;
                scope.spawn(move || {
                    let mut context = context();
                    let source = Counter(Cell::new(start));
                    let outcome = engine.run_with_system_source(&mut context, 2, &source);
                    assert!(matches!(outcome.exit, ExecutionExit::Budget));
                    let mut expected = GuestState {
                        pc: PAGE_SIZE + 8,
                        ..Default::default()
                    };
                    expected.registers.x[0] = start;
                    expected.registers.x[1] = start + 1;
                    assert_eq!(context.state, expected);
                })
            })
            .collect();
        for run in runs {
            run.join().unwrap();
        }
    });
    let mut context = context();
    let outcome = engine.run(
        &mut context,
        2,
        SystemRegisters {
            counter: 999,
            frequency: 1,
        },
    );
    assert!(matches!(outcome.exit, ExecutionExit::Budget));
    assert_eq!(&context.state.registers.x[..2], &[999, 999]);
}
