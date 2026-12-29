use jinnxd_cpu as cpu;
#[path = "support/persistence.rs"]
mod persistence_support;
#[path = "support/raw_execution.rs"]
mod raw_execution;
use jinnxd_cpu::{
    dispatch::{lifecycle::*, provider::*},
    guest::{ExecutionMode, GuestState, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, PAGE_SIZE};
use persistence_support::Cache;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[path = "support/lifecycle.rs"]
mod fixtures;
use fixtures::*;

/// Counts the native compiler's translations and imports; an optional gate
/// blocks the selected tier's compile.
struct CountingProvider {
    native: OptimizingProvider,
    baseline: AtomicUsize,
    optimized: AtomicUsize,
    imports: AtomicUsize,
    /// Entries compiled at the baseline tier, in order.
    entries: Mutex<Vec<u64>>,
    gate: Option<Arc<Gate>>,
    block_tier: CompilationTier,
}
impl CountingProvider {
    fn new() -> Self {
        Self {
            native: OptimizingProvider::default(),
            baseline: AtomicUsize::new(0),
            optimized: AtomicUsize::new(0),
            imports: AtomicUsize::new(0),
            entries: Mutex::new(Vec::new()),
            gate: None,
            block_tier: CompilationTier::Optimized,
        }
    }
}
impl CompileProvider for CountingProvider {
    fn compatibility(&self) -> Compatibility {
        self.native.compatibility()
    }
    fn capture(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max: u32,
    ) -> Result<CapturedRequest, CaptureError> {
        self.native.capture(memory, entry, mode, max)
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.native.capture_for_tier(memory, entry, mode, max, tier)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        match tier {
            CompilationTier::Baseline => {
                self.baseline.fetch_add(1, Ordering::Relaxed);
                self.entries.lock().unwrap().push(captured.request.entry);
            }
            CompilationTier::Optimized => {
                self.optimized.fetch_add(1, Ordering::Relaxed);
            }
        }
        if tier == self.block_tier
            && let Some(gate) = &self.gate
        {
            gate.enter();
        }
        self.native.compile(captured, tier)
    }
    fn import(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
        artifact: &[u8],
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.imports.fetch_add(1, Ordering::Relaxed);
        self.native.import(request, tier, artifact)
    }
}

/// Production execution: native entries until an event, fault or control exit.
fn run_native(
    engine: &CpuEngine,
    memory: &dyn GuestMemory,
    context: &mut ExecutionContext,
) -> ExecutionExit {
    raw_execution::run_native(engine, context, memory, &SystemRegisters::default())
}
/// Runs `context` from `pc` to its supervisor call and returns X0.
fn run_to_event(
    engine: &CpuEngine,
    memory: &dyn GuestMemory,
    context: &mut ExecutionContext,
    pc: u64,
) -> u64 {
    context.state.pc = pc;
    let exit = run_native(engine, memory, context);
    assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
    context.state.registers.x[0]
}

fn create_engine(
    memory: Arc<dyn GuestMemory + Send + Sync>,
    provider: Arc<dyn CompileProvider>,
    workers: usize,
    cache_capacity: usize,
    lookahead_capacity: usize,
) -> CpuEngine {
    create_engine_for(
        memory,
        provider,
        ProcessArchitecture::Aarch64,
        workers,
        cache_capacity,
        lookahead_capacity,
    )
}
fn create_engine_for(
    memory: Arc<dyn GuestMemory + Send + Sync>,
    provider: Arc<dyn CompileProvider>,
    architecture: ProcessArchitecture,
    workers: usize,
    cache_capacity: usize,
    lookahead_capacity: usize,
) -> CpuEngine {
    CpuEngine::new(
        memory,
        provider,
        architecture,
        CpuOptions {
            workers,
            cache_capacity: Some(cache_capacity),
            lookahead_capacity,
            ..Default::default()
        },
    )
}
fn engine(memory: Arc<GuestAddressSpace>) -> CpuEngine {
    engine_for(memory, ProcessArchitecture::Aarch64)
}
fn engine_for(memory: Arc<GuestAddressSpace>, architecture: ProcessArchitecture) -> CpuEngine {
    create_engine_for(
        memory,
        Arc::new(OptimizingProvider::default()),
        architecture,
        1,
        64,
        8,
    )
}

#[test]
fn host_instruction_budgets_continue_and_a_stop_runs_nothing() {
    let memory = memory(&[0x91000400, 0x91000400, 0x91000400, 0xd40000a1]);
    let engine = engine(memory);
    let control = Arc::<ExecutionControl>::default();
    let mut context = context_on(control.clone());
    let result = engine.run(&mut context, 2, SystemRegisters::default());
    assert!(matches!(result.exit, ExecutionExit::Budget));
    assert_eq!(result.executed, 2);
    assert_eq!(context.state.pc, PAGE_SIZE + 8);
    assert_eq!(context.state.registers.x[0], 2);
    let result = engine.run(&mut context, 99, SystemRegisters::default());
    assert_eq!(result.executed, 2);
    assert!(matches!(result.exit, ExecutionExit::Event(_)));
    assert_eq!(context.state.pc, PAGE_SIZE + 16);
    assert_eq!(context.state.registers.x[0], 3);
    control.stop();
    let result = engine.run(&mut context, 99, SystemRegisters::default());
    assert!(matches!(result.exit, ExecutionExit::Stopped));
    assert_eq!(result.executed, 0);
    assert_eq!(context.state.pc, PAGE_SIZE + 16);
}
#[test]
fn code_alias_writes_execute_after_alias_invalidation() {
    let memory = memory(&[0x91000400, 0xd4000001]);
    let engine = engine(memory.clone());
    let mut context = context();
    assert_eq!(
        engine
            .run(&mut context, 9, SystemRegisters::default())
            .executed,
        2
    );
    assert_eq!(context.state.registers.x[0], 1);
    memory
        .write(3 * PAGE_SIZE, &0x91000800u32.to_le_bytes())
        .unwrap();
    engine.invalidate(PAGE_SIZE, 4);
    context.state.pc = PAGE_SIZE;
    assert_eq!(
        engine
            .run(&mut context, 9, SystemRegisters::default())
            .executed,
        2
    );
    assert_eq!(context.state.registers.x[0], 3);
    engine.invalidate(PAGE_SIZE + 1, 1);
    assert_eq!(engine.cached_count(), 0);
}
#[test]
fn thumb_final_halfword_requires_decoder_lookahead() {
    let memory = memory(&[]);
    memory
        .write(2 * PAGE_SIZE - 2, &0xdf01u16.to_le_bytes())
        .unwrap();
    let engine = engine_for(memory, ProcessArchitecture::Aarch32);
    assert!(
        matches!(engine.capture(2 * PAGE_SIZE - 2, ExecutionMode::Thumb, 64),
        Err(ExecutionExit::Fetch { address, .. }) if address == 2 * PAGE_SIZE - 2)
    );
    let mut context = context();
    context.state.mode = ExecutionMode::Thumb;
    context.state.pc = 2 * PAGE_SIZE - 2;
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Fetch { address, .. } if address == 2 * PAGE_SIZE - 2
    ));
    assert_eq!(context.state.pc, 2 * PAGE_SIZE - 2);
}

#[test]
fn independent_contexts_join_one_foreground_compile() {
    let memory = memory(&[0x91000400, 0xd4000001]);
    let gate = Arc::new(Gate::default());
    let mut provider = CountingProvider::new();
    provider.gate = Some(gate.clone());
    provider.block_tier = CompilationTier::Baseline;
    let provider = Arc::new(provider);
    let engine = Arc::new(create_engine(memory.clone(), provider.clone(), 0, 64, 8));
    std::thread::scope(|scope| {
        let (first, memory_a) = (engine.clone(), memory.clone());
        let a = scope.spawn(move || run_to_event(&first, &*memory_a, &mut context(), PAGE_SIZE));
        gate.entered();
        let (second, memory_b) = (engine.clone(), memory.clone());
        let b = scope.spawn(move || run_to_event(&second, &*memory_b, &mut context(), PAGE_SIZE));
        gate.release();
        assert_eq!(a.join().unwrap(), 1);
        assert_eq!(b.join().unwrap(), 1);
    });
    assert_eq!(provider.baseline.load(Ordering::Relaxed), 1);
}
fn gated_baseline_engine(
    memory: Arc<GuestAddressSpace>,
) -> (Arc<CpuEngine>, Arc<CountingProvider>, Arc<Gate>) {
    let gate = Arc::new(Gate::default());
    let mut provider = CountingProvider::new();
    provider.gate = Some(gate.clone());
    provider.block_tier = CompilationTier::Baseline;
    let provider = Arc::new(provider);
    let engine = Arc::new(create_engine(memory, provider.clone(), 0, 64, 8));
    (engine, provider, gate)
}
/// Runs ADD X0,X0,#n; SVC on another thread while `during` runs at the gated
/// foreground compile, then returns X0.
fn run_during_compile(
    engine: &Arc<CpuEngine>,
    memory: &Arc<GuestAddressSpace>,
    gate: &Gate,
    during: impl FnOnce(),
) -> u64 {
    std::thread::scope(|scope| {
        let (cloned, memory) = (engine.clone(), memory.clone());
        let running =
            scope.spawn(move || run_to_event(&cloned, &*memory, &mut context(), PAGE_SIZE));
        gate.entered();
        during();
        gate.release();
        running.join().unwrap()
    })
}
#[test]
fn overlapping_invalidation_retries_compile_with_new_code() {
    let memory = memory(&[0x91000400, 0xd4000001]);
    let (engine, provider, gate) = gated_baseline_engine(memory.clone());
    let result = run_during_compile(&engine, &memory, &gate, || {
        memory
            .write(PAGE_SIZE, &0x91000800u32.to_le_bytes())
            .unwrap();
        engine.invalidate(PAGE_SIZE, 4);
    });
    assert_eq!(result, 2);
    assert_eq!(provider.baseline.load(Ordering::Relaxed), 2);
    // The retried translation was published.
    assert_eq!(
        run_to_event(&engine, &*memory, &mut context(), PAGE_SIZE),
        2
    );
    assert_eq!(engine.cached_count(), 1);
    assert_eq!(provider.baseline.load(Ordering::Relaxed), 2);
}
#[test]
fn unrelated_compile_publishes_during_other_cores_ic_ivau() {
    use jinnxd_cpu::{guest::GuestEvent, x86_64::compiler::OptimizingProvider};
    /// Blocks the compile of one entry on the gate.
    struct EntryGate {
        native: OptimizingProvider,
        entry: u64,
        gate: Arc<Gate>,
    }
    impl CompileProvider for EntryGate {
        fn compatibility(&self) -> Compatibility {
            self.native.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            max: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.native.capture_for_tier(memory, entry, mode, max, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            if captured.request.entry == self.entry {
                self.gate.enter();
            }
            self.native.compile(captured, tier)
        }
    }
    // ADD X0,X0,#1; SVC at PAGE_SIZE; IC IVAU,X3; SVC at PAGE_SIZE + 0x100.
    let mut words = vec![0; 0x42];
    words[..2].copy_from_slice(&[0x91000400, 0xd4000001]);
    words[0x40..].copy_from_slice(&[0xd50b7523, 0xd4000001]);
    let gate = Arc::new(Gate::default());
    let memory = memory(&words);
    let engine = Arc::new(create_engine(
        memory.clone(),
        Arc::new(EntryGate {
            native: OptimizingProvider::default(),
            entry: PAGE_SIZE,
            gate: gate.clone(),
        }),
        0,
        64,
        8,
    ));
    let mut maintenance = None;
    let result = run_during_compile(&engine, &memory, &gate, || {
        let mut other = context();
        other.state.pc = PAGE_SIZE + 0x100;
        other.state.registers.x[3] = PAGE_SIZE + 0x200;
        let exit = run_native(&engine, &*memory, &mut other);
        // The host applies the line invalidation, as the kernel callback does.
        if let ExecutionExit::Event(GuestEvent::InvalidateCacheLine { address }) = exit {
            engine.invalidate(address, jinnxd_cpu::DCZ_SIZE_IN_BYTES);
        }
        maintenance = Some(exit);
    });
    assert!(
        matches!(
            maintenance,
            Some(ExecutionExit::Event(GuestEvent::InvalidateCacheLine { address }))
                if address == PAGE_SIZE + 0x200
        ),
        "{maintenance:?}"
    );
    assert_eq!(result, 1);
    // Both units stay cached: the line invalidated neither.
    assert_eq!(engine.cached_count(), 2);
}
#[test]
fn overflowed_invalidation_log_compares_captured_code() {
    for changed in [false, true] {
        let memory = memory(&[0x91000400, 0xd4000001]);
        let (engine, provider, gate) = gated_baseline_engine(memory.clone());
        let result = run_during_compile(&engine, &memory, &gate, || {
            if changed {
                memory
                    .write(PAGE_SIZE, &0x91000800u32.to_le_bytes())
                    .unwrap();
                engine.invalidate(PAGE_SIZE, 4);
            }
            // A guest JIT maintaining unrelated lines pushes that entry out.
            for line in 0..4096 {
                engine.invalidate(2 * PAGE_SIZE + line * 64, 64);
            }
        });
        let (value, compilations) = if changed { (2, 2) } else { (1, 1) };
        assert_eq!(result, value, "changed={changed}");
        assert_eq!(engine.cached_count(), 1);
        assert_eq!(provider.baseline.load(Ordering::Relaxed), compilations);
    }
}
#[test]
fn alias_writes_execute_after_ic_ivau_on_code_alias() {
    // The executable alias runs ADD X0,X0,#1; SVC. The writer runs
    // STR W1,[X2]; IC IVAU,X3; SVC, storing through the alias at 3 * PAGE_SIZE.
    let memory = memory(&[0x91000400, 0xd4000001, 0xb9000041, 0xd50b7523, 0xd4000001]);
    let engine = create_engine(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        0,
        64,
        8,
    );
    let mut target = context();
    let mut run_target = |expected| {
        assert_eq!(
            run_to_event(&engine, &*memory, &mut target, PAGE_SIZE),
            expected
        );
    };
    run_target(1);
    let mut writer = context();
    writer.state.pc = PAGE_SIZE + 8;
    writer.state.registers.x[1] = 0x91000800; // ADD X0,X0,#2
    writer.state.registers.x[2] = 3 * PAGE_SIZE;
    writer.state.registers.x[3] = PAGE_SIZE;
    let store = engine.run(&mut writer, 1, SystemRegisters::default());
    assert_eq!((store.executed, writer.state.pc), (1, PAGE_SIZE + 12));
    // Without cache maintenance the translated code keeps running.
    run_target(2);
    let maintenance = engine.run(&mut writer, 1, SystemRegisters::default());
    assert!(matches!(
        maintenance.exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::InvalidateCacheLine {
            address: PAGE_SIZE
        })
    ));
    run_target(4);
}
#[test]
fn invalidation_and_shutdown_cancel_background_publication() {
    let memory = memory(&[0x91000400, 0xd4000001]);
    let gate = Arc::new(Gate::default());
    let mut provider = CountingProvider::new();
    provider.gate = Some(gate.clone());
    let provider = Arc::new(provider);
    let engine = Arc::new(create_engine(memory.clone(), provider, 1, 64, 8));
    let mut context = context();
    for _ in 0..101 {
        run_to_event(&engine, &*memory, &mut context, PAGE_SIZE);
    }
    gate.entered();
    engine.invalidate(PAGE_SIZE, 8);
    assert_eq!(engine.cached_count(), 0);
    std::thread::scope(|scope| {
        let cloned = engine.clone();
        let ending = scope.spawn(move || cloned.shutdown());
        gate.release();
        ending.join().unwrap();
    });
    assert_eq!(engine.cached_count(), 0);
    context.state.pc = PAGE_SIZE;
    assert!(matches!(
        run_native(&engine, &*memory, &mut context),
        ExecutionExit::Shutdown
    ));
}
#[test]
fn persistent_units_install_and_invalidation_removes_index() {
    let cache = Cache::new("first_call");
    let memory = memory(&[0x91000400, 0xd4000001]);
    let provider = Arc::new(CountingProvider::new());
    let engine = create_engine(memory.clone(), provider.clone(), 0, 64, 8);
    let (engine, mut persistence) = cache.start(engine, PAGE_SIZE..PAGE_SIZE * 2);
    run_to_event(&engine, &*memory, &mut context(), PAGE_SIZE);
    persistence.close().unwrap();
    drop(persistence);
    engine.shutdown();

    let warm = create_engine(memory.clone(), provider.clone(), 0, 64, 8);
    let (warm, _warm_persistence) = cache.start(warm, PAGE_SIZE..PAGE_SIZE * 2);
    assert_eq!(warm.cached_count(), 0);
    assert_eq!(provider.imports.load(Ordering::Relaxed), 0);
    assert_eq!(run_to_event(&warm, &*memory, &mut context(), PAGE_SIZE), 1);
    assert_eq!(provider.baseline.load(Ordering::Relaxed), 1);
    assert_eq!(provider.imports.load(Ordering::Relaxed), 1);
    warm.invalidate(PAGE_SIZE, 4);
    warm.shutdown();

    let restarted = create_engine(memory.clone(), provider.clone(), 0, 64, 8);
    let (restarted, _restart_persistence) = cache.start(restarted, PAGE_SIZE..PAGE_SIZE * 2);
    run_to_event(&restarted, &*memory, &mut context(), PAGE_SIZE);
    assert_eq!(provider.imports.load(Ordering::Relaxed), 2);
    restarted.shutdown();

    memory
        .write(PAGE_SIZE, &0x91000800u32.to_le_bytes())
        .unwrap();
    let changed = create_engine(memory.clone(), provider.clone(), 0, 64, 8);
    let (changed, _changed_persistence) = cache.start(changed, PAGE_SIZE..PAGE_SIZE * 2);
    assert_eq!(
        run_to_event(&changed, &*memory, &mut context(), PAGE_SIZE),
        2
    );
    assert_eq!(provider.imports.load(Ordering::Relaxed), 2);
    assert_eq!(provider.baseline.load(Ordering::Relaxed), 2);
    changed.shutdown();
}

#[test]
fn promotion_waits_for_the_hot_call_threshold() {
    let memory = memory(&[0x91000400, 0xd4000001]);
    let gate = Arc::new(Gate::default());
    let mut provider = CountingProvider::new();
    provider.gate = Some(gate.clone());
    let provider = Arc::new(provider);
    let engine = create_engine(memory.clone(), provider.clone(), 1, 64, 8);
    let mut context = context();
    for _ in 0..100 {
        run_to_event(&engine, &*memory, &mut context, PAGE_SIZE);
    }
    assert_eq!(provider.optimized.load(Ordering::Relaxed), 0);
    run_to_event(&engine, &*memory, &mut context, PAGE_SIZE);
    gate.entered();
    assert_eq!(provider.optimized.load(Ordering::Relaxed), 1);
    gate.release();
    engine.shutdown();
    assert_eq!(provider.baseline.load(Ordering::Relaxed), 1);
}

#[test]
fn lookahead_compiles_callees_before_first_guest_call() {
    // CBNZ X2,ret; BL callee; ret: SVC; NOP; callee: ADD X0,#1; RET.
    let memory = memory(&[
        0xb5000042, 0x94000003, 0xd4000001, 0xd503201f, 0x91000400, 0xd65f03c0,
    ]);
    let provider = Arc::new(CountingProvider::new());
    let engine = CpuEngine::new(
        memory.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            cache_capacity: Some(64),
            lookahead_capacity: 8,
            translate_ahead: true,
            ..Default::default()
        },
    );
    engine.prepare_code_range(PAGE_SIZE, 24).unwrap();
    // The first entry branches around its call, so only lookahead can compile
    // the callee.
    let mut context = context();
    context.state.registers.x[2] = 1;
    assert_eq!(run_to_event(&engine, &*memory, &mut context, PAGE_SIZE), 0);
    let callee = PAGE_SIZE + 16;
    let compiled = |entry| {
        let entries = provider.entries.lock().unwrap();
        entries
            .iter()
            .filter(|compiled| **compiled == entry)
            .count()
    };
    let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
    // Wait until every compile, including the callee's, has published.
    while compiled(callee) == 0 || engine.cached_count() < provider.entries.lock().unwrap().len() {
        assert!(
            std::time::Instant::now() < until,
            "lookahead callee never compiled: {:x?}",
            provider.entries.lock().unwrap()
        );
        std::thread::yield_now();
    }
    context.state.registers.x[2] = 0;
    assert_eq!(run_to_event(&engine, &*memory, &mut context, PAGE_SIZE), 1);
    // The call used the lookahead translation.
    assert_eq!(compiled(callee), 1);
    assert_eq!(compiled(PAGE_SIZE), 1);
}

#[test]
fn lookahead_skips_thumb_successors_that_are_not_word_aligned() {
    // Thumb: CBNZ R2,svc; NOP; BL a; BL b; svc: SVC; NOPs;
    // a (0x1014): ADDS R0,#1; BX LR; NOP; b (0x101a): ADDS R0,#1; BX LR.
    let memory = memory(&[
        0xbf00b922, 0xf806f000, 0xf807f000, 0xbf00df00, 0xbf00bf00, 0x47703001, 0x3001bf00,
        0xbf004770,
    ]);
    let provider = Arc::new(CountingProvider::new());
    let engine = CpuEngine::new(
        memory.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch32,
        CpuOptions {
            workers: 1,
            cache_capacity: Some(64),
            lookahead_capacity: 8,
            translate_ahead: true,
            ..Default::default()
        },
    );
    engine.prepare_code_range(PAGE_SIZE, 32).unwrap();
    let mut context = context();
    context.state.mode = ExecutionMode::Thumb;
    context.state.registers.x[2] = 1;
    run_to_event(&engine, &*memory, &mut context, PAGE_SIZE);
    let (aligned, unaligned) = (PAGE_SIZE + 0x14, PAGE_SIZE + 0x1a);
    let compiled = |entry| provider.entries.lock().unwrap().contains(&entry);
    // The lookahead lane pops its newest job first, so the unaligned callee,
    // queued after the aligned one, would compile before it.
    let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !compiled(aligned) {
        assert!(
            std::time::Instant::now() < until,
            "aligned callee never compiled"
        );
        std::thread::yield_now();
    }
    assert!(!compiled(unaligned));
    engine.shutdown();
}

struct HeldProvider {
    native: OptimizingProvider,
    drops: Arc<AtomicUsize>,
}
struct HeldTranslation {
    native: Arc<dyn ExecutableTranslation>,
    drops: Arc<AtomicUsize>,
}
impl Drop for HeldTranslation {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}
impl ExecutableTranslation for HeldTranslation {
    fn fixed_length(&self) -> Option<u32> {
        self.native.fixed_length()
    }
    fn native_entry(&self) -> Option<jinnxd_cpu::dispatch::native_entry::NativeEntryCode<'_>> {
        self.native.native_entry()
    }
    fn execute(
        &self,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        system: SystemRegisters,
        bound: u32,
    ) -> Result<NativeRun, NativeFault> {
        self.native.execute(memory, state, system, bound)
    }
}
impl CompileProvider for HeldProvider {
    fn compatibility(&self) -> Compatibility {
        self.native.compatibility()
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.native.capture_for_tier(memory, entry, mode, max, tier)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        Ok(Arc::new(HeldTranslation {
            native: self.native.compile(captured, tier)?,
            drops: self.drops.clone(),
        }))
    }
}
/// A counter read parks the running native unit on the gate.
struct GatedCounter(Arc<Gate>);
impl jinnxd_cpu::guest::SystemRegisterSource for GatedCounter {
    fn counter(&self) -> u64 {
        self.0.enter();
        0
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
    fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
        Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
    }
}
// SAFETY: the gate wait neither unwinds nor changes FP controls, and the
// callbacks retain no pointer past their return.
unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for GatedCounter {}
#[test]
fn invalidated_code_outlives_in_flight_execution_lease() {
    // MRS X1,CNTVCT_EL0; ADD X0,X0,#1; SVC.
    let memory = memory(&[0xd53be041, 0x91000400, 0xd4000001]);
    let gate = Arc::new(Gate::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(create_engine(
        memory.clone(),
        Arc::new(HeldProvider {
            native: OptimizingProvider::default(),
            drops: drops.clone(),
        }),
        0,
        64,
        8,
    ));
    std::thread::scope(|scope| {
        let (cloned, memory, counter) =
            (engine.clone(), memory.clone(), GatedCounter(gate.clone()));
        let running = scope.spawn(move || {
            let mut context = context();
            let exit = raw_execution::run_native(&cloned, &mut context, &*memory, &counter);
            assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
            context.state.registers.x[0]
        });
        gate.entered();
        engine.invalidate(PAGE_SIZE, 12);
        assert_eq!(engine.cached_count(), 0);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        gate.release();
        assert_eq!(running.join().unwrap(), 1);
    });
    // Replaced native code stays owned until engine teardown.
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    engine.shutdown();
    drop(engine);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
}

#[test]
fn remapped_code_retains_old_code_until_new_backing_dispatch() {
    use std::sync::RwLock;
    struct Owner(RwLock<GuestAddressSpace>);
    impl GuestMemory for Owner {
        fn read(
            &self,
            address: u64,
            output: &mut [u8],
        ) -> Result<(), jinnxd_memory::GuestMemoryError> {
            self.0.read().unwrap().read(address, output)
        }
        fn write(&self, address: u64, input: &[u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
            self.0.read().unwrap().write(address, input)
        }
        fn fetch_word(&self, address: u64) -> Result<u32, jinnxd_memory::GuestMemoryError> {
            self.0.read().unwrap().fetch_word(address)
        }
        fn fetch_halfword(&self, address: u64) -> Result<u16, jinnxd_memory::GuestMemoryError> {
            self.0.read().unwrap().fetch_halfword(address)
        }
    }
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    let mut space = GuestAddressSpace::new(backing, 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    space
        .write(PAGE_SIZE, &0x91000400u32.to_le_bytes())
        .unwrap();
    space
        .write(PAGE_SIZE + 4, &0xd4000001u32.to_le_bytes())
        .unwrap();
    let owner = Arc::new(Owner(RwLock::new(space)));
    let engine = create_engine(
        owner.clone(),
        Arc::new(OptimizingProvider::default()),
        0,
        64,
        8,
    );
    let mut context = context();
    engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(context.state.registers.x[0], 1);
    let replacement = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    replacement.write(0, &0x91000800u32.to_le_bytes()).unwrap();
    replacement.write(4, &0xd4000001u32.to_le_bytes()).unwrap();
    engine.invalidate(PAGE_SIZE, PAGE_SIZE);
    owner
        .0
        .write()
        .unwrap()
        .map_backing(PAGE_SIZE, replacement, 0, PAGE_SIZE)
        .unwrap();
    context.state.pc = PAGE_SIZE;
    engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(context.state.registers.x[0], 3);
}

struct CaptureGateProvider {
    native: OptimizingProvider,
    gate: Arc<Gate>,
}
impl CompileProvider for CaptureGateProvider {
    fn compatibility(&self) -> Compatibility {
        self.native.compatibility()
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        let request = self
            .native
            .capture_for_tier(memory, entry, mode, max, tier)?;
        self.gate.enter();
        Ok(request)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.native.compile(captured, tier)
    }
}
#[test]
fn invalidation_during_capture_recaptures_new_code() {
    let memory = memory(&[0x91000400, 0xd4000001]);
    let gate = Arc::new(Gate::default());
    let engine = Arc::new(create_engine(
        memory.clone(),
        Arc::new(CaptureGateProvider {
            native: OptimizingProvider::default(),
            gate: gate.clone(),
        }),
        0,
        64,
        8,
    ));
    let result = run_during_compile(&engine, &memory, &gate, || {
        memory
            .write(PAGE_SIZE, &0x91000800u32.to_le_bytes())
            .unwrap();
        engine.invalidate(PAGE_SIZE, 8);
    });
    assert_eq!(result, 2);
    assert_eq!(engine.cached_count(), 1);
}

#[test]
fn unsupported_background_tier_keeps_baseline_and_shutdown() {
    /// Refuses the optimized tier.
    struct BaselineOnly(OptimizingProvider);
    impl CompileProvider for BaselineOnly {
        fn compatibility(&self) -> Compatibility {
            self.0.compatibility()
        }
        fn capture(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            max: u32,
        ) -> Result<CapturedRequest, CaptureError> {
            self.0.capture(memory, entry, mode, max)
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            max: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.0.capture_for_tier(memory, entry, mode, max, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            if tier == CompilationTier::Optimized {
                return Err(TranslationError("optimized tier unsupported".into()));
            }
            self.0.compile(captured, tier)
        }
    }
    let memory = memory(&[0x91000400, 0xd4000001]);
    let engine = create_engine(
        memory.clone(),
        Arc::new(BaselineOnly(OptimizingProvider::default())),
        1,
        64,
        8,
    );
    let mut context = context();
    for _ in 0..101 {
        run_to_event(&engine, &*memory, &mut context, PAGE_SIZE);
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while engine.worker_failures().is_empty() {
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert!(engine.worker_failures()[0].contains("optimized tier unsupported"));
    run_to_event(&engine, &*memory, &mut context, PAGE_SIZE);
    engine.shutdown();
    assert_eq!(engine.cached_count(), 0);
}

#[test]
fn default_retains_all_translated_entries() {
    // One SVC per word: every address is a separate one-instruction unit.
    let memory = memory(&vec![0xd4000001; 70]);
    let provider = Arc::new(CountingProvider::new());
    let options = CpuOptions {
        workers: 0,
        ..Default::default()
    };
    assert_eq!(options.cache_capacity, None);
    let engine = CpuEngine::new(
        memory.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        options.clone(),
    );
    for index in 0..70 {
        run_to_event(&engine, &*memory, &mut context(), PAGE_SIZE + index * 4);
    }
    assert_eq!(engine.cached_count(), 70);
    let compiled = provider.baseline.load(Ordering::Relaxed);
    run_to_event(&engine, &*memory, &mut context(), PAGE_SIZE);
    assert_eq!(provider.baseline.load(Ordering::Relaxed), compiled);
    engine.shutdown();
}

// Independent review regressions. Compiler wrappers return real native code;
// gates make cancellation and lane conflicts deterministic.
struct ReviewProvider {
    native: OptimizingProvider,
    blocked_entry: u64,
    blocked_tier: CompilationTier,
    gate: Arc<Gate>,
    blocked_once: std::sync::atomic::AtomicBool,
    compiled: Mutex<Vec<(u64, CompilationTier)>>,
}
impl ReviewProvider {
    fn new(entry: u64, tier: CompilationTier) -> Self {
        Self {
            native: OptimizingProvider::default(),
            blocked_entry: entry,
            blocked_tier: tier,
            gate: Arc::new(Gate::default()),
            blocked_once: std::sync::atomic::AtomicBool::new(false),
            compiled: Mutex::new(vec![]),
        }
    }
    fn wait_optimized(&self, address: u64) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !self
            .compiled
            .lock()
            .unwrap()
            .contains(&(address, CompilationTier::Optimized))
        {
            assert!(
                std::time::Instant::now() < deadline,
                "sentinel optimization did not finish"
            );
            std::thread::yield_now();
        }
    }
}
impl CompileProvider for ReviewProvider {
    fn compatibility(&self) -> Compatibility {
        self.native.compatibility()
    }
    fn capture(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max: u32,
    ) -> Result<CapturedRequest, CaptureError> {
        self.native.capture(memory, entry, mode, max)
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.native.capture_for_tier(memory, entry, mode, max, tier)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        if captured.request.entry == self.blocked_entry
            && tier == self.blocked_tier
            && !self.blocked_once.swap(true, Ordering::SeqCst)
        {
            self.gate.enter();
        }
        let result = self.native.compile(captured, tier);
        self.compiled
            .lock()
            .unwrap()
            .push((captured.request.entry, tier));
        result
    }
}
fn run_at(engine: &CpuEngine, memory: &dyn GuestMemory, address: u64, count: usize) {
    for _ in 0..count {
        run_to_event(engine, memory, &mut context(), address);
    }
}
#[test]
fn review_invalidation_must_rearm_surviving_promotion() {
    let mem = memory(&[0xd4000001, 0xd4000001, 0xd4000001]);
    let provider = Arc::new(ReviewProvider::new(PAGE_SIZE, CompilationTier::Optimized));
    let engine = create_engine(mem.clone(), provider.clone(), 1, 64, 8);
    run_at(&engine, &*mem, PAGE_SIZE, 101);
    provider.gate.entered();
    run_at(&engine, &*mem, PAGE_SIZE + 4, 101);
    engine.invalidate(PAGE_SIZE, 4);
    provider.gate.release();
    run_at(&engine, &*mem, PAGE_SIZE + 4, 1000);
    run_at(&engine, &*mem, PAGE_SIZE + 8, 101);
    provider.wait_optimized(PAGE_SIZE + 8);
    engine.shutdown();
    let compiled = provider.compiled.lock().unwrap();
    assert!(
        compiled.contains(&(PAGE_SIZE + 4, CompilationTier::Optimized)),
        "surviving B never re-promoted: {compiled:?}"
    );
}
#[test]
fn review_lookahead_must_not_suppress_foreground_promotion() {
    // CBNZ X2,ret; BL B; ret: SVC; B: SVC; C: SVC.
    let mem = memory(&[0xb5000042, 0x94000002, 0xd4000001, 0xd4000001, 0xd4000001]);
    let (b, c) = (PAGE_SIZE + 12, PAGE_SIZE + 16);
    let provider = Arc::new(ReviewProvider::new(b, CompilationTier::Baseline));
    let engine = CpuEngine::new(
        mem.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            translate_ahead: true,
            ..Default::default()
        },
    );
    engine.prepare_code_range(PAGE_SIZE, 20).unwrap();
    // The first entry branches around its call; B's lookahead compile blocks.
    let mut first = context();
    first.state.registers.x[2] = 1;
    run_to_event(&engine, &*mem, &mut first, PAGE_SIZE);
    provider.gate.entered();
    run_at(&engine, &*mem, b, 101);
    provider.gate.release();
    run_at(&engine, &*mem, b, 1000);
    run_at(&engine, &*mem, c, 101);
    provider.wait_optimized(c);
    engine.shutdown();
    let compiled = provider.compiled.lock().unwrap();
    assert!(
        compiled.contains(&(b, CompilationTier::Optimized)),
        "foreground B never promoted: {compiled:?}"
    );
}

#[test]
fn repeated_compile_invalidation_executes_without_caching() {
    /// Invalidates its own entry from inside every compile.
    struct SelfInvalidating {
        native: OptimizingProvider,
        compiles: AtomicUsize,
        engine: std::sync::OnceLock<std::sync::Weak<CpuEngine>>,
    }
    impl CompileProvider for SelfInvalidating {
        fn compatibility(&self) -> Compatibility {
            self.native.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            max: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.native.capture_for_tier(memory, entry, mode, max, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            self.compiles.fetch_add(1, Ordering::SeqCst);
            if let Some(engine) = self.engine.get().and_then(std::sync::Weak::upgrade) {
                engine.invalidate(captured.request.entry, 4);
            }
            self.native.compile(captured, tier)
        }
    }
    let provider = Arc::new(SelfInvalidating {
        native: OptimizingProvider::default(),
        compiles: AtomicUsize::new(0),
        engine: Default::default(),
    });
    let memory = memory(&[0x91000400, 0xd4000001]);
    let engine = Arc::new(create_engine(memory.clone(), provider.clone(), 0, 64, 8));
    provider.engine.set(Arc::downgrade(&engine)).unwrap();
    assert_eq!(
        run_to_event(&engine, &*memory, &mut context(), PAGE_SIZE),
        1
    );
    // The first compile and three retries; the last one ran uncached.
    assert_eq!(provider.compiles.load(Ordering::SeqCst), 4);
    assert_eq!(engine.cached_count(), 0);
}

#[test]
fn ic_ivau_invalidates_the_64_bytes_from_its_address() {
    // ADD X0,X0,#1; SVC at a line start; IC IVAU,X3; SVC on a later line.
    let mut words = vec![0; 0x42];
    words[..2].copy_from_slice(&[0x91000400, 0xd4000001]);
    words[0x40..].copy_from_slice(&[0xd50b7523, 0xd4000001]);
    let memory = memory(&words);
    let engine = create_engine(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        0,
        64,
        8,
    );
    let mut target = context();
    let mut run_target = |expected| {
        assert_eq!(
            run_to_event(&engine, &*memory, &mut target, PAGE_SIZE),
            expected
        );
    };
    run_target(1);
    memory
        .write(3 * PAGE_SIZE, &0x91000800u32.to_le_bytes())
        .unwrap();
    let invalidate = |address| {
        let mut maintenance = context();
        maintenance.state.pc = PAGE_SIZE + 0x100;
        maintenance.state.registers.x[3] = address;
        let result = engine.run(&mut maintenance, 1, SystemRegisters::default());
        assert!(matches!(result.exit, ExecutionExit::Event(_)), "{result:?}");
    };
    // The range starts at the address, past the translated code on its line.
    invalidate(PAGE_SIZE + 0x3c);
    run_target(2);
    // The range covers the translation's SVC word.
    invalidate(PAGE_SIZE + 4);
    run_target(4);
}
