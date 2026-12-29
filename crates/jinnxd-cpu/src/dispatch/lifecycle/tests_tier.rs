use super::*;
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
fn heat(unit: &Unit) -> u64 {
    unit.code
        .native_call_count()
        .map(u64::from)
        .unwrap_or_else(|| unit.metadata.hits.load(Ordering::Relaxed))
}
fn run_native(engine: &CpuEngine, context: &mut ExecutionContext) -> ExecutionExit {
    engine.run_until_interrupt_with_memory_and_system_source(
        context,
        &*engine.memory,
        &SystemRegisters::default(),
    )
}

#[test]
fn acquired_baseline_accounting_preserves_the_optimized_profile() {
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    memory
        .write(PAGE_SIZE, &0x14000258u32.to_le_bytes())
        .unwrap();
    memory
        .write(PAGE_SIZE + 600 * 4, &0x91000400u32.to_le_bytes())
        .unwrap();
    memory
        .write(PAGE_SIZE + 601 * 4, &0xd4000001u32.to_le_bytes())
        .unwrap();
    let engine = CpuEngine::native(
        Arc::new(memory),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    )
    .unwrap();
    engine.prepare_code_range(PAGE_SIZE, PAGE_SIZE).unwrap();
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    assert!(matches!(
        run_native(&engine, &mut context),
        ExecutionExit::Event(_)
    ));
    // Stage the shared runtime's acquire/accounting boundary: one context
    // retains the baseline unit while other calls trigger its promotion.
    let old = engine
        .published(&*engine.memory, PAGE_SIZE, ExecutionMode::A64)
        .unwrap();
    assert_eq!(old.tier, CompilationTier::Baseline);
    for _ in 1..PROMOTION_CALLS {
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = PAGE_SIZE;
        assert!(matches!(
            run_native(&engine, &mut context),
            ExecutionExit::Event(_)
        ));
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    // The branch target heats too; wait for this entry's own promotion.
    while !engine
        .profile()
        .iter()
        .any(|entry| entry.address == PAGE_SIZE && entry.tier == CompilationTier::Optimized)
    {
        assert!(engine.worker_failures().is_empty());
        assert!(
            std::time::Instant::now() < deadline,
            "optimized code did not publish"
        );
        std::thread::yield_now();
    }
    let entry = || {
        engine
            .profile()
            .into_iter()
            .find(|entry| entry.address == PAGE_SIZE)
            .unwrap()
    };
    let expected = entry();
    assert_eq!(expected.tier, CompilationTier::Optimized);
    // The retained unit's first accounting comes after its replacement.
    old.metadata.set_unprofiled(true);
    engine.speculated(&*engine.memory, &old);
    assert_eq!(entry(), expected);
    assert_eq!(engine.cached_count(), 2);
}

#[test]
fn linked_target_threshold_promotes_without_recompiling_caller() {
    use crate::x86_64::compiler::OptimizingProvider;
    use std::sync::{atomic::AtomicUsize, mpsc};
    use std::time::{Duration, Instant};
    const TARGET: u64 = PAGE_SIZE + 0x20;
    const EVENT_PC: u64 = TARGET + 4;
    struct GatedProvider {
        native: OptimizingProvider,
        baseline: AtomicUsize,
        optimized: AtomicUsize,
        entered: mpsc::Sender<u64>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    impl CompileProvider for GatedProvider {
        fn compatibility(&self) -> Compatibility {
            self.native.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            maximum: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.native
                .capture_for_tier(memory, entry, mode, maximum, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            if tier == CompilationTier::Optimized {
                self.optimized.fetch_add(1, Ordering::Relaxed);
                self.entered.send(captured.request.entry).unwrap();
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
            } else {
                self.baseline.fetch_add(1, Ordering::Relaxed);
            }
            self.native.compile(captured, tier)
        }
    }
    struct ReleaseOnDrop(mpsc::Sender<()>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    memory
        .write(PAGE_SIZE, &0x94000008u32.to_le_bytes())
        .unwrap(); // BL TARGET.
    memory.write(TARGET, &0x91000800u32.to_le_bytes()).unwrap(); // ADD X0,#2.
    memory
        .write(TARGET + 4, &0xd40000a1u32.to_le_bytes())
        .unwrap(); // SVC #5.
    let (entered, entry) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let provider = Arc::new(GatedProvider {
        native: OptimizingProvider::default(),
        baseline: AtomicUsize::new(0),
        optimized: AtomicUsize::new(0),
        entered,
        release: Mutex::new(released),
    });
    let engine = CpuEngine::new(
        Arc::new(memory),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    );
    // Release the worker before engine shutdown even if an assertion fails.
    let _release_on_drop = ReleaseOnDrop(release.clone());
    engine.prepare_code_range(PAGE_SIZE, PAGE_SIZE).unwrap();
    let acquire = |pc| match engine
        .translate(&*engine.memory, pc, ExecutionMode::A64)
        .unwrap()
    {
        Acquired::Cached(unit) => unit,
        Acquired::Once(_) | Acquired::Resident(_) => panic!("published linked unit"),
    };
    let caller = acquire(PAGE_SIZE);
    let baseline = acquire(TARGET);
    for _ in 0..PROMOTION_CALLS - 1 {
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = TARGET;
        assert!(matches!(
            run_native(&engine, &mut context),
            ExecutionExit::Event(_)
        ));
    }
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    let run = run_native(&engine, &mut context);
    assert!(matches!(
        run,
        ExecutionExit::Event(GuestEvent::SupervisorCall {
            address: EVENT_PC,
            immediate: 5
        })
    ));
    assert_eq!(
        (
            context.state.pc,
            context.state.registers.x[0],
            context.state.registers.x[30]
        ),
        (TARGET + 8, 2, PAGE_SIZE + 4)
    );
    assert_eq!(heat(&baseline), PROMOTION_CALLS);
    assert_eq!(heat(&caller), 1);
    assert_eq!(entry.recv_timeout(Duration::from_secs(10)).unwrap(), TARGET);
    assert!(Arc::ptr_eq(
        &baseline,
        &engine
            .shared
            .table
            .get(&(TARGET, ExecutionMode::A64))
            .unwrap()
    ));
    release.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let optimized = loop {
        let unit = engine
            .shared
            .table
            .get(&(TARGET, ExecutionMode::A64))
            .unwrap();
        if unit.tier == CompilationTier::Optimized {
            let profiled = engine
                .profile()
                .iter()
                .any(|entry| entry.address == TARGET && entry.tier == CompilationTier::Optimized);
            assert!(profiled);
            break unit;
        }
        assert!(engine.worker_failures().is_empty());
        assert!(
            Instant::now() < deadline,
            "linked target promotion did not publish"
        );
        std::thread::yield_now();
    };
    assert!(!Arc::ptr_eq(&baseline.code, &optimized.code));
    context.state.pc = PAGE_SIZE;
    context.state.registers.x[0] = 0;
    let next = run_native(&engine, &mut context);
    assert!(matches!(
        next,
        ExecutionExit::Event(GuestEvent::SupervisorCall {
            address: EVENT_PC,
            immediate: 5
        })
    ));
    assert_eq!(
        (
            context.state.pc,
            context.state.registers.x[0],
            context.state.registers.x[30]
        ),
        (TARGET + 8, 2, PAGE_SIZE + 4)
    );
    assert_eq!(
        heat(&baseline),
        PROMOTION_CALLS,
        "caller entered the retired baseline target"
    );
    assert_eq!(heat(&optimized), 0);
    let current_caller = engine
        .shared
        .table
        .get(&(PAGE_SIZE, ExecutionMode::A64))
        .unwrap();
    assert!(Arc::ptr_eq(&caller, &current_caller));
    assert!(Arc::ptr_eq(&caller.code, &current_caller.code));
    assert_eq!(provider.baseline.load(Ordering::Relaxed), 2);
    assert_eq!(provider.optimized.load(Ordering::Relaxed), 1);
}

#[test]
fn failed_promotions_retry_only_after_fresh_native_entries() {
    use crate::x86_64::compiler::OptimizingProvider;
    use std::{
        sync::atomic::AtomicUsize,
        time::{Duration, Instant},
    };
    struct Failing {
        native: OptimizingProvider,
        capture_failure: bool,
        attempts: AtomicUsize,
    }
    impl CompileProvider for Failing {
        fn compatibility(&self) -> Compatibility {
            self.native.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            maximum: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            if tier == CompilationTier::Optimized
                && self.capture_failure
                && self.attempts.fetch_add(1, Ordering::Relaxed) < 2
            {
                return Err(CaptureError::Fetch {
                    address: entry,
                    error: GuestMemoryError::Unmapped { address: entry },
                });
            }
            self.native
                .capture_for_tier(memory, entry, mode, maximum, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            if tier == CompilationTier::Optimized
                && !self.capture_failure
                && self.attempts.fetch_add(1, Ordering::Relaxed) < 2
            {
                return Err(TranslationError("transient compiler failure".into()));
            }
            self.native.compile(captured, tier)
        }
    }
    for capture_failure in [true, false] {
        let mut memory =
            GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
        memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        memory
            .write(PAGE_SIZE, &0xd4000001u32.to_le_bytes())
            .unwrap();
        let provider = Arc::new(Failing {
            native: Default::default(),
            capture_failure,
            attempts: AtomicUsize::new(0),
        });
        let engine = CpuEngine::new(
            Arc::new(memory),
            provider.clone(),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 1,
                ..Default::default()
            },
        );
        let run = || {
            let mut context =
                ExecutionContext::with_control(Default::default(), Default::default());
            context.state.pc = PAGE_SIZE;
            assert!(matches!(
                run_native(&engine, &mut context),
                ExecutionExit::Event(_)
            ));
        };
        for attempt in 0..3 {
            for _ in 0..PROMOTION_CALLS - 1 {
                run();
            }
            assert_eq!(
                provider.attempts.load(Ordering::Relaxed),
                attempt,
                "promotion before the 101st entry"
            );
            run();
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut state = engine.shared.state.lock().unwrap();
            while !state.queued_optimized.is_empty() {
                assert!(Instant::now() < deadline, "promotion did not finish");
                state = engine
                    .shared
                    .changed
                    .wait_timeout(state, Duration::from_millis(10))
                    .unwrap()
                    .0;
            }
            let unit = engine
                .shared
                .table
                .get(&(PAGE_SIZE, ExecutionMode::A64))
                .unwrap();
            assert_eq!(provider.attempts.load(Ordering::Relaxed), attempt + 1);
            if attempt < 2 {
                assert_eq!(unit.tier, CompilationTier::Baseline);
                assert_eq!(heat(&unit), 0);
            } else {
                assert_eq!(unit.tier, CompilationTier::Optimized);
            }
        }
        assert_eq!(engine.worker_failures().len(), 2);
    }
}

#[test]
fn failed_promotion_rearms_only_consumed_baseline_trigger() {
    use crate::x86_64::compiler::OptimizingProvider;
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };
    struct Gated {
        native: OptimizingProvider,
        started: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    impl CompileProvider for Gated {
        fn compatibility(&self) -> Compatibility {
            self.native.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            maximum: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.native
                .capture_for_tier(memory, entry, mode, maximum, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            if tier == CompilationTier::Optimized {
                self.started.send(()).unwrap();
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
                return Err(TranslationError("old compile failed".into()));
            }
            self.native.compile(captured, tier)
        }
    }
    for replacement_calls in [7, PROMOTION_CALLS] {
        let mut memory =
            GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
        memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        memory
            .write(PAGE_SIZE, &0xd4000001u32.to_le_bytes())
            .unwrap();
        let (started, compiling) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let engine = CpuEngine::new(
            Arc::new(memory),
            Arc::new(Gated {
                native: Default::default(),
                started,
                release: Mutex::new(released),
            }),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 1,
                ..Default::default()
            },
        );
        let run = || {
            let mut context =
                ExecutionContext::with_control(Default::default(), Default::default());
            context.state.pc = PAGE_SIZE;
            assert!(matches!(
                run_native(&engine, &mut context),
                ExecutionExit::Event(_)
            ));
        };
        for _ in 0..PROMOTION_CALLS {
            run();
        }
        compiling.recv_timeout(Duration::from_secs(10)).unwrap();
        let old = engine
            .shared
            .table
            .get(&(PAGE_SIZE, ExecutionMode::A64))
            .unwrap();
        engine.invalidate(PAGE_SIZE, 4);
        for _ in 0..replacement_calls {
            run();
        }
        let replacement = engine
            .shared
            .table
            .get(&(PAGE_SIZE, ExecutionMode::A64))
            .unwrap();
        assert!(!Arc::ptr_eq(&old, &replacement));
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut state = engine.shared.state.lock().unwrap();
        while !state.queued_optimized.is_empty() {
            assert!(Instant::now() < deadline);
            state = engine
                .shared
                .changed
                .wait_timeout(state, Duration::from_millis(10))
                .unwrap()
                .0;
        }
        assert_eq!(
            heat(&replacement),
            if replacement_calls == PROMOTION_CALLS {
                0
            } else {
                replacement_calls
            }
        );
        assert_eq!(heat(&old), PROMOTION_CALLS);
    }
}
