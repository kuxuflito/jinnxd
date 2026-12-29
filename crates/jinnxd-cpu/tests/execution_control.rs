#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use jinnxd_cpu as cpu;
#[path = "support/raw_execution.rs"]
mod raw_execution;
use jinnxd_cpu::{
    dispatch::lifecycle::*,
    guest::{ExecutionMode, GuestEvent, GuestState, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, PAGE_SIZE};
use std::sync::Arc;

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
fn make_engine(memory: Arc<dyn GuestMemory + Send + Sync>) -> CpuEngine {
    make_engine_for(memory, ProcessArchitecture::Aarch64)
}
fn make_engine_for(
    memory: Arc<dyn GuestMemory + Send + Sync>,
    architecture: ProcessArchitecture,
) -> CpuEngine {
    CpuEngine::new(
        memory,
        Arc::new(OptimizingProvider::default()),
        architecture,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
}
fn make_context(control: &Arc<ExecutionControl>, mode: ExecutionMode) -> ExecutionContext {
    ExecutionContext::with_control(
        control.clone(),
        GuestState {
            pc: PAGE_SIZE,
            mode,
            ..Default::default()
        },
    )
}
fn request_step(engine: &CpuEngine, control: &ExecutionControl, context: &mut ExecutionContext) {
    control.request_step();
    let before = context.state.clone();
    let interrupt = engine.run(context, 64, SystemRegisters::default());
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    assert_eq!(context.state, before);
}

#[test]
fn interrupt_acks_once_without_executing_or_stopping() {
    let engine = make_engine(memory(&[0x91000400, 0x91000400, 0x14000000]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    control.request_interrupt();
    control.request_interrupt();
    let outcome = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(outcome.executed, 0);
    assert!(matches!(outcome.exit, ExecutionExit::Interrupted));
    assert_eq!(context.state.pc, PAGE_SIZE);
    assert_eq!(context.state.registers.x[0], 0);
    assert!(!control.is_stopped());
    control.request_interrupt();
    let requested_again = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(requested_again.executed, 0);
    assert!(matches!(requested_again.exit, ExecutionExit::Interrupted));
    let resumed = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(resumed.executed, 2);
    assert!(matches!(resumed.exit, ExecutionExit::Budget));
    assert_eq!(context.state.registers.x[0], 2);
}

#[test]
fn a_host_return_never_hides_an_interrupt_or_consumes_a_step() {
    let engine = make_engine(memory(&[0x91000400, 0x91000400, 0x14000000]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    // The interrupt wins and also ends the invocation the host asked for.
    control.request_host_return();
    control.request_interrupt();
    let interrupted = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(interrupted.executed, 0);
    assert!(matches!(interrupted.exit, ExecutionExit::Interrupted));
    request_step(&engine, &control, &mut context);
    let resumed = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(resumed.executed, 1);
    assert!(matches!(
        resumed.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    control.request_step();
    let interrupt = engine.run(&mut context, 1, SystemRegisters::default());
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    control.request_host_return();
    let returned = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(returned.executed, 0);
    assert!(matches!(returned.exit, ExecutionExit::HostReturn));
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE + 4, 1)
    );
    let stepped = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(
        stepped.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.registers.x[0], 2);
}

#[test]
fn step_acks_interrupt_before_completing_instruction() {
    use jinnxd_cpu::dispatch::provider::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Default)]
    struct Counted {
        inner: OptimizingProvider,
        compiled: AtomicUsize,
    }
    impl CompileProvider for Counted {
        fn compatibility(&self) -> Compatibility {
            self.inner.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            pc: u64,
            mode: ExecutionMode,
            count: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.inner.capture_for_tier(memory, pc, mode, count, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            self.compiled.fetch_add(1, Ordering::Relaxed);
            self.inner.compile(captured, tier)
        }
        fn compile_prefix(
            &self,
            request: &TranslationRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            self.compiled.fetch_add(1, Ordering::Relaxed);
            self.inner.compile_prefix(request, tier)
        }
    }
    // ADD X0, X0, #1; ADD X0, X0, #1.
    let provider = Arc::new(Counted::default());
    let engine = CpuEngine::new(
        memory(&[0x91000400, 0x91000400, 0x14000000]),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let warm = engine.run(
        &mut make_context(&Arc::default(), ExecutionMode::A64),
        2,
        SystemRegisters::default(),
    );
    assert_eq!(warm.executed, 2);
    let compiled = provider.compiled.load(Ordering::Relaxed);
    let cached = engine.cached_count();
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    control.request_step();
    control.request_step();
    let interrupt = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    assert_eq!(context.state.pc, PAGE_SIZE);
    assert_eq!(context.state.registers.x[0], 0);
    let stepped = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(
        stepped.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.pc, PAGE_SIZE + 4);
    assert_eq!(context.state.registers.x[0], 1);
    assert_eq!(
        provider.compiled.load(Ordering::Relaxed),
        compiled + 1,
        "step compiles a fresh instruction even with cached native code"
    );
    assert_eq!(engine.cached_count(), cached, "the step prefix is uncached");
    let resumed = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(resumed.executed, 1);
    assert!(matches!(resumed.exit, ExecutionExit::Budget));
    assert_eq!(context.state.registers.x[0], 2);
}

#[test]
fn budget_and_shutdown_preserve_a_pending_step_or_interrupt() {
    let engine = make_engine(memory(&[0x91000400, 0x91000400, 0x14000000]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    control.request_step();
    let no_budget = engine.run(&mut context, 0, SystemRegisters::default());
    assert_eq!(no_budget.executed, 0);
    assert!(matches!(no_budget.exit, ExecutionExit::Budget));
    let interrupt = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    let stepped = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(stepped.exit, ExecutionExit::StepComplete { .. }));
    control.request_step();
    engine.shutdown();
    let shutdown = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(shutdown.executed, 0);
    assert!(matches!(shutdown.exit, ExecutionExit::Shutdown));
    let replacement = make_engine(memory(&[0x91000400, 0x91000400, 0x14000000]));
    let interrupt = replacement.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    let stepped = replacement.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(
        stepped.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.registers.x[0], 2);
}

#[test]
fn cancelling_a_step_keeps_the_interrupt_pending() {
    let engine = make_engine(memory(&[0x91000400, 0x91000400, 0x14000000]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    control.request_step();
    control.cancel_step();
    let cancelled = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(cancelled.executed, 0);
    assert!(matches!(cancelled.exit, ExecutionExit::Interrupted));
    control.request_step();
    let interrupt = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    let stepped = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(stepped.exit, ExecutionExit::StepComplete { .. }));
}

#[test]
fn stepped_branches_and_thumb_it_commit_the_next_state() {
    // B +8; skipped ADD; ADD. No guest instruction at the target runs during the step.
    let engine = make_engine(memory(&[0x14000002, 0x91000400, 0x91000800]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    request_step(&engine, &control, &mut context);
    let stepped = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(
        stepped.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE + 8, 0)
    );

    // Thumb ADD R0,#1; ADD R0,#1, under an EQ IT predicate which fails.
    let engine = make_engine_for(memory(&[0x30013001]), ProcessArchitecture::Aarch32);
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::Thumb);
    context.state.a32.it = 0x08;
    request_step(&engine, &control, &mut context);
    let stepped = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(
        stepped.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.pc, PAGE_SIZE + 2);
    assert_eq!(context.state.registers.x[0], 0);
    assert_eq!(context.state.a32.it, 0);

    // ARM ADD R0,R0,#1; ADD R0,R0,#1.
    let engine = make_engine_for(
        memory(&[0xe2800001, 0xe2800001]),
        ProcessArchitecture::Aarch32,
    );
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::Arm);
    request_step(&engine, &control, &mut context);
    let stepped = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(stepped.executed, 1);
    assert!(matches!(
        stepped.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.pc, PAGE_SIZE + 4);
    assert_eq!(context.state.registers.x[0], 1);
}

#[test]
fn completed_step_retains_exception_operands_and_resume_pc() {
    for (word, event, next) in [
        (
            0xd40000e1,
            GuestEvent::SupervisorCall {
                address: PAGE_SIZE,
                immediate: 7,
            },
            PAGE_SIZE + 4,
        ),
        (
            0xd42000e0,
            GuestEvent::Breakpoint {
                address: PAGE_SIZE,
                immediate: 7,
            },
            PAGE_SIZE,
        ),
        (
            0u32,
            GuestEvent::Undefined {
                address: PAGE_SIZE,
                word: 0,
            },
            PAGE_SIZE,
        ),
    ] {
        let engine = make_engine(memory(&[word]));
        let control = Arc::<ExecutionControl>::default();
        let mut context = make_context(&control, ExecutionMode::A64);
        request_step(&engine, &control, &mut context);
        let stepped = engine.run(&mut context, 64, SystemRegisters::default());
        assert_eq!(stepped.executed, 1);
        assert!(
            matches!(stepped.exit, ExecutionExit::StepComplete { event: Some(actual) } if actual == event)
        );
        assert_eq!(context.state.pc, next);
        // The event handler can request a fresh interrupt before acknowledging completion.
        control.request_interrupt();
        let interrupt = engine.run(&mut context, 1, SystemRegisters::default());
        assert_eq!(interrupt.executed, 0);
        assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    }
}

#[test]
fn acquisition_failure_preserves_step_until_caller_corrects_pc() {
    let engine = make_engine(memory(&[0x91000400]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    context.state.pc += 1;
    request_step(&engine, &control, &mut context);
    let failed = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(failed.executed, 0);
    assert!(matches!(failed.exit, ExecutionExit::MisalignedPc(pc) if pc == PAGE_SIZE + 1));
    assert_eq!(context.state.registers.x[0], 0);
    context.state.pc = PAGE_SIZE;
    let resumed = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(resumed.executed, 1);
    assert!(matches!(
        resumed.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.pc, PAGE_SIZE + 4);
    assert_eq!(context.state.registers.x[0], 1);
}

#[test]
fn step_requested_during_native_execution_survives_ack() {
    use jinnxd_memory::GuestMemoryError;
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    use std::time::Duration;
    struct RequestDuringRead {
        memory: Arc<GuestAddressSpace>,
        entered: mpsc::Sender<()>,
        requested: Mutex<mpsc::Receiver<()>>,
        first: AtomicBool,
    }
    impl GuestMemory for RequestDuringRead {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
            if self.first.swap(false, Ordering::AcqRel) {
                self.entered.send(()).unwrap();
                self.requested
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            }
            self.memory.read(address, bytes)
        }
        fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
            self.memory.write(address, bytes)
        }
        fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
            self.memory.fetch_word(address)
        }
    }
    // LDR X0,[X1]; ADD X0,X0,#1; ADD X0,X0,#1.
    let memory = memory(&[0xf9400020, 0x91000400, 0x91000400]);
    memory
        .write(PAGE_SIZE + 0x800, &7u64.to_le_bytes())
        .unwrap();
    let (entered, entry) = mpsc::channel();
    let (requested, request) = mpsc::channel();
    let owner = Arc::new(RequestDuringRead {
        memory,
        entered,
        requested: Mutex::new(request),
        first: AtomicBool::new(true),
    });
    let engine = make_engine(owner);
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    context.state.registers.x[1] = PAGE_SIZE + 0x800;
    request_step(&engine, &control, &mut context);
    let control = control.clone();
    let worker = std::thread::spawn(move || {
        entry.recv_timeout(Duration::from_secs(5)).unwrap();
        control.request_step();
        requested.send(()).unwrap();
    });
    let first = engine.run(&mut context, 64, SystemRegisters::default());
    worker.join().unwrap();
    assert_eq!(first.executed, 1);
    assert!(matches!(
        first.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.registers.x[0], 7);
    let interrupt = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    let second = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(second.executed, 1);
    assert!(matches!(
        second.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(context.state.registers.x[0], 8);
    assert_eq!(context.state.pc, PAGE_SIZE + 8);
}

#[test]
fn access_interrupt_reports_committed_prefix() {
    use jinnxd_cpu::dispatch::lifecycle::ExecutionControl;
    use jinnxd_memory::GuestMemoryError;
    struct InterruptOnRead {
        memory: Arc<GuestAddressSpace>,
        control: Arc<ExecutionControl>,
    }
    impl GuestMemory for InterruptOnRead {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
            let result = self.memory.read(address, bytes);
            self.control.request_interrupt();
            result
        }
        fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
            self.memory.write(address, bytes)
        }
        fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
            self.memory.fetch_word(address)
        }
    }
    let memory = memory(&[0xf9400020, 0x91000400, 0x14000000]);
    memory
        .write(PAGE_SIZE + 0x800, &7u64.to_le_bytes())
        .unwrap();
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    context.state.registers.x[1] = PAGE_SIZE + 0x800;
    let owner = Arc::new(InterruptOnRead {
        memory,
        control: control.clone(),
    });
    let engine = make_engine(owner);
    let interrupted = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(interrupted.executed, 1);
    assert!(matches!(interrupted.exit, ExecutionExit::Interrupted));
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE + 4, 7)
    );
    let resumed = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(resumed.executed, 1);
    assert!(matches!(resumed.exit, ExecutionExit::Budget));
    assert_eq!(context.state.registers.x[0], 8);
}

#[test]
fn a_stop_during_acquisition_executes_nothing_of_the_step() {
    use jinnxd_memory::GuestMemoryError;
    use std::{
        sync::{
            Mutex,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        time::Duration,
    };
    struct StopDuringFetch {
        memory: Arc<GuestAddressSpace>,
        entered: mpsc::Sender<()>,
        stopped: Mutex<mpsc::Receiver<()>>,
        first: AtomicBool,
    }
    impl GuestMemory for StopDuringFetch {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
            self.memory.read(address, bytes)
        }
        fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
            self.memory.write(address, bytes)
        }
        fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
            if self.first.swap(false, Ordering::AcqRel) {
                self.entered.send(()).unwrap();
                self.stopped
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            }
            self.memory.fetch_word(address)
        }
    }
    let (entered, entry) = mpsc::channel();
    let (stopped, stop) = mpsc::channel();
    let engine = make_engine(Arc::new(StopDuringFetch {
        memory: memory(&[0x91000400]),
        entered,
        stopped: Mutex::new(stop),
        first: AtomicBool::new(true),
    }));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    request_step(&engine, &control, &mut context);
    let control = control.clone();
    let worker = std::thread::spawn(move || {
        entry.recv_timeout(Duration::from_secs(5)).unwrap();
        control.stop();
        stopped.send(()).unwrap();
    });
    let outcome = engine.run(&mut context, 64, SystemRegisters::default());
    worker.join().unwrap();
    assert_eq!(outcome.executed, 0);
    assert!(matches!(outcome.exit, ExecutionExit::Stopped));
    assert_eq!(context.state.pc, PAGE_SIZE);
    assert_eq!(context.state.registers.x[0], 0);
}

#[test]
fn live_inputs_sample_steps_and_returns_inside_units() {
    use jinnxd_cpu::guest::SystemRegisterSource;
    use std::cell::Cell;
    struct Counter {
        next: Cell<u64>,
        request: Option<(Arc<ExecutionControl>, u64, bool)>,
    }
    impl SystemRegisterSource for Counter {
        fn counter(&self) -> u64 {
            let next = self.next.get() + 1;
            self.next.set(next);
            if let Some((control, at, host_return)) = &self.request
                && next == *at
            {
                if *host_return {
                    control.request_host_return();
                } else {
                    control.request_interrupt();
                }
            }
            next
        }
        fn frequency(&self) -> u64 {
            panic!("counter instructions must not sample frequency")
        }
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
    }
    // SAFETY: the counter neither unwinds nor changes FP controls (a frequency
    // read fails the test), and the native callbacks retain no pointer past
    // their return.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Counter {}
    // MRS X0,CNTPCT_EL0; MRS X1,CNTPCT_EL0.
    let engine = make_engine(memory(&[0xd53be020, 0xd53be021, 0x14000000]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    let source = Counter {
        next: Cell::new(0),
        request: None,
    };
    control.request_step();
    let interrupt = engine.run_with_system_source(&mut context, 64, &source);
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    assert_eq!(source.next.get(), 0);
    let stepped = engine.run_with_system_source(&mut context, 64, &source);
    assert_eq!(stepped.executed, 1);
    assert!(matches!(
        stepped.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(source.next.get(), 1);
    assert_eq!(context.state.registers.x[0], 1);
    assert_eq!(context.state.registers.x[1], 0);
    assert_eq!(context.state.pc, PAGE_SIZE + 4);
    control.request_interrupt();
    let interrupt = engine.run_with_system_source(&mut context, 64, &source);
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    assert_eq!(source.next.get(), 1);
    let resumed = engine.run_with_system_source(&mut context, 1, &source);
    assert_eq!(resumed.executed, 1);
    assert!(matches!(resumed.exit, ExecutionExit::Budget));
    assert_eq!(source.next.get(), 2);
    assert_eq!(context.state.registers.x[1], 2);

    // The callback deterministically publishes IRQ at the third executed read inside one captured
    // loop; the poll before the backward branch stops there. The poll stores the registers and
    // its address before the callback, so the context holds the loop's state at the branch.
    let memory_words = memory(&[0xd53be020, 0x91000421, 0x17fffffe]);
    let engine = make_engine(memory_words.clone());
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    let source = Counter {
        next: Cell::new(0),
        request: Some((control.clone(), 3, false)),
    };
    let interrupted =
        raw_execution::run_native(&engine, &mut context, memory_words.as_ref(), &source);
    let mut expected = GuestState {
        pc: PAGE_SIZE + 8,
        ..Default::default()
    };
    expected.registers.x[..2].copy_from_slice(&[3, 3]);
    assert_eq!(context.state, expected);
    assert!(
        matches!(interrupted, ExecutionExit::Interrupted),
        "{interrupted:?}"
    );
    assert_eq!(source.next.get(), 3);
    assert_eq!(engine.cached_count(), 1);

    // Forward paths have no 256-instruction poll. A mid-block HostReturn
    // remains pending until the SVC returns the complete forward block.
    let mut words = vec![0x91000421; 129];
    words.push(0xd53be020);
    words.extend(std::iter::repeat_n(0x91000421, 171));
    words.push(0xd4000001);
    let memory_words = memory(&words);
    let engine = make_engine(memory_words.clone());
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    let source = Counter {
        next: Cell::new(0),
        request: Some((control.clone(), 1, true)),
    };
    let returned = raw_execution::run_native(&engine, &mut context, memory_words.as_ref(), &source);
    expected = GuestState {
        pc: PAGE_SIZE + 302 * 4,
        ..Default::default()
    };
    expected.registers.x[..2].copy_from_slice(&[1, 300]);
    assert_eq!(context.state, expected);
    assert!(
        matches!(returned, ExecutionExit::Event(GuestEvent::SupervisorCall { address, immediate: 0 }) if address == PAGE_SIZE + 301 * 4),
        "{returned:?}"
    );
    assert_eq!(engine.cached_count(), 1);
    let resumed = raw_execution::run_native(&engine, &mut context, memory_words.as_ref(), &source);
    assert_eq!(context.state, expected);
    assert!(matches!(resumed, ExecutionExit::HostReturn), "{resumed:?}");
    assert_eq!(
        source.next.get(),
        1,
        "resume does not repeat the counter read"
    );
}

#[test]
fn stepped_cache_invalidation_precedes_completion() {
    // IC IVAU X0 targets the currently retained instruction's cache line.
    let engine = make_engine(memory(&[0xd50b7520]));
    let control = Arc::<ExecutionControl>::default();
    let mut context = make_context(&control, ExecutionMode::A64);
    context.state.registers.x[0] = PAGE_SIZE;
    request_step(&engine, &control, &mut context);
    let completed = engine.run(&mut context, 64, SystemRegisters::default());
    assert_eq!(completed.executed, 1);
    assert!(matches!(
        completed.exit,
        ExecutionExit::StepComplete {
            event: Some(GuestEvent::InvalidateCacheLine { address: PAGE_SIZE })
        }
    ));
    assert_eq!(context.state.pc, PAGE_SIZE + 4);
    assert_eq!(engine.cached_count(), 0);
}

/// clang 22 -O2 --target=aarch64-none-elf: X0 = mix(0x1234, 4000); BRK #0.
/// mix keeps 26 accumulators live through one loop, so the host allocation
/// spills across the loop's backward-branch poll.
const PRESSURE: &[u32] = &[
    0xd2824680, 0xd281f401, 0x94000002, 0xd4200000, 0xa9ba7bfd, 0x5280016d, 0xa90457f6, 0x528001b0,
    0x9b0d7c15, 0x528ab54d, 0x52824691, 0xca0d000f, 0x52800272, 0x52878783, 0x9b107c0d, 0x8b110010,
    0x529e1e11, 0x528002e5, 0xa9054ff4, 0xca110002, 0x9b127c11, 0xca030004, 0x528eeef3, 0xa9035ff8,
    0xd37df009, 0x8b000408, 0x9b057c03, 0xca130005, 0x52886433, 0x8b130017, 0x529579b3, 0xa90267fa,
    0xd341fc0b, 0x8b00080e, 0x8b001018, 0xca130016, 0x52822233, 0x529fddba, 0x91001c0a, 0xaa2003ec,
    0x8b000127, 0x91018c12, 0xd1000406, 0x91000c19, 0xca130014, 0x8b1a0013, 0xa9016ffc, 0xb4000861,
    0x5293c6fb, 0xaa1f03fa, 0xca1b001b, 0xca1b027c, 0xca0a029e, 0xca08007d, 0x8b00039c, 0xca090220,
    0x8b1b03bb, 0x8b0a000a, 0xca0c0320, 0xca0e031d, 0x8b090009, 0xca0b02c0, 0x8b0b03ab, 0x8b0c000c,
    0xca0f02e0, 0xca0701bd, 0x8b0e000e, 0xca1000a0, 0x8b0803c8, 0x8b0f000f, 0xca0200c0, 0x8b1003b0,
    0x8b070007, 0xca120080, 0xca15039d, 0x8b020002, 0xca040360, 0x8b1203b2, 0x8b150015, 0xca060100,
    0xca0d015d, 0x8b040004, 0xca050120, 0x8b0603a6, 0x8b0d000d, 0xca170180, 0xca18017d, 0x8b050005,
    0xca0e02c0, 0x8b1703b7, 0x8b180018, 0xca0f0320, 0xca10023d, 0x8b160016, 0xca070280, 0x8b1903b9,
    0x8b110011, 0xca020060, 0x92400b5d, 0x8b140014, 0x93dce780, 0xf1000fbf, 0xca13025d, 0x9a9f035e,
    0x9100075a, 0x9a9c0000, 0xca1c02bc, 0xeb1a003f, 0x8b0303a3, 0x8b130393, 0xca1503d5, 0x54fff881,
    0xca000360, 0x14000002, 0x5293c6e0, 0xca0a000a, 0xca0c0129, 0xca0e016b, 0xca080148, 0xca07020a,
    0xca0f016b, 0xca090108, 0xca1802e9, 0xca02014a, 0xca0b0108, 0xca160129, 0xca0d00cb, 0xca0a0108,
    0xca190129, 0xca0402aa, 0xca120108, 0xca110129, 0xca0a0108, 0xca05016a, 0xca140129, 0xca0a0108,
    0xca030129, 0xca090108, 0xa94457f6, 0xca130100, 0xa9454ff4, 0xa9435ff8, 0xa94267fa, 0xa9416ffc,
    0xa8c67bfd, 0xd65f03c0,
];

fn mix(seed: u64, rounds: u64) -> u64 {
    let mut v = [
        seed,
        seed ^ 0x9e37,
        seed.wrapping_mul(3),
        seed.wrapping_add(7),
        seed << 3,
        !seed,
        seed >> 1,
        seed.wrapping_mul(5),
        seed ^ 0x55aa,
        seed.wrapping_add(0x1234),
        seed.wrapping_mul(9),
        seed ^ 0xf0f0,
        seed.wrapping_add(99),
        seed.wrapping_mul(11),
        seed ^ 0x3c3c,
        seed.wrapping_sub(1),
        seed.wrapping_mul(13),
        seed ^ 0x7777,
        seed.wrapping_add(0x4321),
        seed.wrapping_mul(17),
        seed ^ 0xabcd,
        seed.wrapping_add(3),
        seed.wrapping_mul(19),
        seed ^ 0x1111,
        seed.wrapping_mul(23),
        seed.wrapping_add(0xfeed),
    ];
    for round in 0..rounds {
        // a += b ^ z; b += c ^ y; ... z += a ^ n, in source order.
        for (index, (left, right)) in [
            (1, 25),
            (2, 24),
            (3, 23),
            (4, 22),
            (5, 21),
            (6, 20),
            (7, 19),
            (8, 18),
            (9, 17),
            (10, 16),
            (11, 15),
            (12, 14),
            (13, 0),
            (14, 1),
            (15, 2),
            (16, 3),
            (17, 4),
            (18, 5),
            (19, 6),
            (20, 7),
            (21, 8),
            (22, 9),
            (23, 10),
            (24, 11),
            (25, 12),
            (0, 13),
        ]
        .into_iter()
        .enumerate()
        {
            v[index] = v[index].wrapping_add(v[left] ^ v[right]);
        }
        if round & 7 == 3 {
            v[0] = v[0].rotate_left(7);
            v[13] ^= round;
        }
    }
    v.iter().fold(0, |sum, value| sum ^ value)
}

#[test]
fn interrupted_spilling_loop_retains_values() {
    use jinnxd_cpu::guest::{NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks};
    use std::sync::atomic::{AtomicU64, Ordering};
    struct Clock;
    // SAFETY: constant integer callbacks neither unwind nor change FP controls.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Clock {}
    impl jinnxd_cpu::guest::SystemRegisterSource for Clock {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            0
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    // Every poll finds a fresh interrupt, so every iteration's poll takes its
    // slow path and the kernel synchronization continues execution.
    struct Interrupting {
        control: Arc<ExecutionControl>,
        polls: AtomicU64,
        interrupting: bool,
    }
    impl NativeEventHandler for Interrupting {
        fn handle_guest_event(&self, _: GuestEvent) -> NativeCallbackResult {
            NativeCallbackResult::Stop
        }
        fn synchronize(&self) -> NativeCallbackResult {
            self.polls.fetch_add(1, Ordering::Relaxed);
            if self.interrupting {
                self.control.request_interrupt();
            }
            NativeCallbackResult::Continue
        }
    }
    use jinnxd_cpu::dispatch::provider::*;
    /// Compiles every unit at one tier.
    struct AtTier(OptimizingProvider, CompilationTier);
    impl CompileProvider for AtTier {
        fn compatibility(&self) -> Compatibility {
            self.0.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            budget: u32,
            _: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.0.capture_for_tier(memory, entry, mode, budget, self.1)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            _: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            self.0.compile(captured, self.1)
        }
    }
    let expected = mix(0x1234, 4000);
    for (tier, interrupting) in [CompilationTier::Baseline, CompilationTier::Optimized]
        .into_iter()
        .flat_map(|tier| [(tier, false), (tier, true)])
    {
        let memory = memory(PRESSURE);
        let engine = CpuEngine::new(
            memory.clone(),
            Arc::new(AtTier(OptimizingProvider::default(), tier)),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        );
        let control = Arc::<ExecutionControl>::default();
        let mut context = make_context(&control, ExecutionMode::A64);
        context.state.registers.sp = 2 * PAGE_SIZE - 0x100;
        let handler = Interrupting {
            control: control.clone(),
            polls: AtomicU64::new(0),
            interrupting,
        };
        if interrupting {
            control.request_interrupt();
        }
        let callbacks = NativeKernelCallbacks::new(&handler);
        #[expect(unsafe_code, reason = "the test runs the production raw native entry")]
        // SAFETY: the context, memory, clock and callbacks outlive the call;
        // the handler touches only its own counters and the shared control.
        let exit = unsafe {
            engine.run_until_interrupt_raw_with_memory_and_system_source(
                &mut context,
                memory.as_ref(),
                &Clock,
                &callbacks,
            )
        };
        assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
        let polls = handler.polls.load(Ordering::Relaxed);
        assert_eq!(
            context.state.registers.x[0], expected,
            "{tier:?}, interrupting {interrupting}, {polls} polls"
        );
        if interrupting {
            assert!(polls >= 4000, "{polls}");
        }
    }
}
