use crate::{
    dispatch::{
        lifecycle::{CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture},
        provider::*,
    },
    guest::{ExecutionMode, GuestState, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, GuestMemoryError, PAGE_SIZE};
use std::sync::{Arc, Condvar, Mutex};

const TARGET: u64 = PAGE_SIZE + 600 * 4;

struct Memory(Mutex<GuestAddressSpace>);
impl GuestMemory for Memory {
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        self.0.lock().unwrap().fetch_word(address)
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        self.0.lock().unwrap().fetch_halfword(address)
    }
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        GuestMemory::mapped_size(&*self.0.lock().unwrap(), address, maximum)
    }
    fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.0.lock().unwrap().read(address, bytes)
    }
    fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
        self.0.lock().unwrap().write(address, bytes)
    }
}
fn memory() -> Arc<Memory> {
    let mut space =
        GuestAddressSpace::new(GuestBacking::new((2 * PAGE_SIZE) as usize).unwrap(), 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    space.map(3 * PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    space.map(5 * PAGE_SIZE, PAGE_SIZE, PAGE_SIZE).unwrap();
    // A block created after more than 500 decoded instructions is an exit: the entry block (500
    // NOPs and a branch) excludes the contiguous target at baseline; optimized includes it.
    for (base, add) in [(PAGE_SIZE, 0x91000400u32), (5 * PAGE_SIZE, 0x91000c00u32)] {
        for index in 0..600 {
            space
                .write(base + index * 4, &0xd503201fu32.to_le_bytes())
                .unwrap();
        }
        space
            .write(base + 500 * 4, &0x14000001u32.to_le_bytes())
            .unwrap();
        space.write(base + 600 * 4, &add.to_le_bytes()).unwrap();
        space
            .write(base + 601 * 4, &0xd4000001u32.to_le_bytes())
            .unwrap();
    }
    Arc::new(Memory(Mutex::new(space)))
}
fn context() -> ExecutionContext {
    ExecutionContext::with_control(
        Default::default(),
        GuestState {
            pc: PAGE_SIZE,
            ..Default::default()
        },
    )
}

#[derive(Default)]
struct Gate {
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}
impl Gate {
    fn enter(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 = true;
        self.changed.notify_all();
        while !state.1 {
            state = self.changed.wait(state).unwrap();
        }
    }
    fn entered(&self) {
        let mut state = self.state.lock().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !state.0 {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(!remaining.is_zero(), "promotion did not reach the gate");
            state = self.changed.wait_timeout(state, remaining).unwrap().0;
        }
    }
    fn release(&self) {
        self.state.lock().unwrap().1 = true;
        self.changed.notify_all();
    }
}
struct Provider {
    native: OptimizingProvider,
    gate: Arc<Gate>,
}
struct ReleaseGate(Arc<Gate>);
impl std::ops::Deref for ReleaseGate {
    type Target = Gate;
    fn deref(&self) -> &Gate {
        &self.0
    }
}
impl Drop for ReleaseGate {
    fn drop(&mut self) {
        self.0.release();
    }
}
impl CompileProvider for Provider {
    fn compatibility(&self) -> Compatibility {
        self.native.compatibility()
    }
    fn capture(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        maximum: u32,
    ) -> Result<CapturedRequest, CaptureError> {
        self.native.capture(memory, entry, mode, maximum)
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
        if tier == CompilationTier::Optimized && captured.request.entry == PAGE_SIZE {
            self.gate.enter();
        }
        self.native.compile(captured, tier)
    }
}
fn engine(memory: Arc<Memory>) -> (CpuEngine, ReleaseGate) {
    let gate = Arc::new(Gate::default());
    let engine = CpuEngine::new(
        memory,
        Arc::new(Provider {
            native: OptimizingProvider::default(),
            gate: gate.clone(),
        }),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    );
    engine.prepare_code_range(PAGE_SIZE, PAGE_SIZE).unwrap();
    (engine, ReleaseGate(gate))
}
/// Publishes `captured` through the engine's own provider and code table.
fn install(engine: &CpuEngine, captured: CapturedRequest, tier: CompilationTier) {
    let code = super::compile(&engine.shared, &captured, tier, CompileOrigin::Demand).unwrap();
    let mut state = engine.shared.state.lock().unwrap();
    super::publish(
        &engine.shared,
        &mut state,
        captured.request,
        code,
        tier,
        false,
        engine.shared.native_bindings.notice_generation(),
    )
    .unwrap();
}

fn heat(engine: &CpuEngine, memory: &dyn GuestMemory) {
    for _ in 0..101 {
        let mut context = context();
        let exit = engine.run_until_interrupt_with_memory_and_system_source(
            &mut context,
            memory,
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)));
        assert_eq!(context.state.pc, TARGET + 8);
        assert_eq!(context.state.registers.x[0], 1);
    }
}
fn promoted(engine: &CpuEngine) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while engine.cached_count() == 0
        || !engine
            .profile()
            .iter()
            .any(|entry| entry.address == PAGE_SIZE && entry.tier == CompilationTier::Optimized)
    {
        assert!(
            engine.worker_failures().is_empty(),
            "{:?}",
            engine.worker_failures()
        );
        assert!(
            std::time::Instant::now() < deadline,
            "promotion was not published"
        );
        std::thread::yield_now();
    }
}

#[test]
fn tier_coverage_is_independent_of_execution_budget() {
    let memory = memory();
    let provider = OptimizingProvider::default();
    let baseline = provider
        .capture_for_tier(
            &*memory,
            PAGE_SIZE,
            ExecutionMode::A64,
            capture_limit(CompilationTier::Baseline),
            CompilationTier::Baseline,
        )
        .unwrap();
    let optimized = provider
        .capture_for_tier(
            &*memory,
            PAGE_SIZE,
            ExecutionMode::A64,
            capture_limit(CompilationTier::Optimized),
            CompilationTier::Optimized,
        )
        .unwrap();
    let end = |captured: &CapturedRequest| {
        captured.request.coverage_start + captured.request.bytes.len() as u64
    };
    assert!(end(&baseline) <= TARGET);
    assert!(end(&optimized) > TARGET + 4);
    for (captured, tier) in [
        (baseline, CompilationTier::Baseline),
        (optimized, CompilationTier::Optimized),
    ] {
        assert_eq!(captured.request.instruction_count, capture_limit(tier));
        let engine = CpuEngine::new(
            memory.clone(),
            Arc::new(OptimizingProvider::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        );
        install(&engine, captured, tier);
        let mut context = context();
        let exit = engine.run_until_interrupt_with_memory_and_system_source(
            &mut context,
            &*memory,
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)));
        assert_eq!(context.state.pc, TARGET + 8);
        assert_eq!(context.state.registers.x[0], 1);
        assert_eq!(
            engine.cached_count(),
            if tier == CompilationTier::Baseline {
                2
            } else {
                1
            }
        );
    }
}

#[test]
fn promotion_publishes_expanded_coverage_and_invalidates_it() {
    let memory = memory();
    let (engine, gate) = engine(memory.clone());
    heat(&engine, &*memory);
    gate.entered();
    gate.release();
    promoted(&engine);
    // Heating retains the optimized entry and the baseline continuation.
    assert_eq!(engine.cached_count(), 2);
    memory
        .write(3 * PAGE_SIZE + 600 * 4, &0x91000800u32.to_le_bytes())
        .unwrap();
    engine.invalidate(TARGET, 4);
    assert_eq!(engine.cached_count(), 0);
    let mut context = context();
    let exit = engine.run_until_interrupt_with_memory_and_system_source(
        &mut context,
        &*memory,
        &SystemRegisters::default(),
    );
    assert!(matches!(exit, ExecutionExit::Event(_)));
    assert_eq!(context.state.registers.x[0], 2);
}

#[test]
fn remap_invalidation_drops_expanded_retained_bytes() {
    let memory = memory();
    let (engine, gate) = engine(memory.clone());
    heat(&engine, &*memory);
    gate.entered();
    gate.release();
    promoted(&engine);
    memory
        .0
        .lock()
        .unwrap()
        .map(PAGE_SIZE, PAGE_SIZE, PAGE_SIZE)
        .unwrap();
    // The kernel invalidates a replaced mapping.
    engine.invalidate(PAGE_SIZE, PAGE_SIZE);
    let mut context = context();
    let exit = engine.run_until_interrupt_with_memory_and_system_source(
        &mut context,
        &*memory,
        &SystemRegisters::default(),
    );
    assert!(matches!(exit, ExecutionExit::Event(_)));
    assert_eq!(context.state.registers.x[0], 3);
}

#[test]
fn expanded_only_invalidation_recaptures_in_flight_promotion() {
    let memory = memory();
    let (engine, gate) = engine(memory.clone());
    heat(&engine, &*memory);
    gate.entered();
    memory.write(TARGET, &0x91000800u32.to_le_bytes()).unwrap();
    engine.invalidate(TARGET, 4);
    assert_eq!(engine.cached_count(), 1); // Baseline bytes did not intersect.
    // The blocked promotion captured the old target; publication recaptures it.
    gate.release();
    promoted(&engine);
    assert_eq!(engine.cached_count(), 1);
    let mut context = context();
    let exit = engine.run_until_interrupt_with_memory_and_system_source(
        &mut context,
        &*memory,
        &SystemRegisters::default(),
    );
    assert!(matches!(exit, ExecutionExit::Event(_)));
    // The recaptured target adds 2, the stale capture would add 1.
    assert_eq!(context.state.registers.x[0], 2);
    assert_eq!(engine.cached_count(), 1);
}

#[test]
fn repeated_invalidation_publishes_nothing_and_retries() {
    use std::sync::{
        OnceLock, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    /// Invalidates the target, which only the optimized capture covers, from
    /// every optimized compile while `active` is set. The first compile waits
    /// at `gate` until the heating entries have finished, so no foreground
    /// dispatch translates the target again after an invalidation.
    struct Invalidating {
        native: OptimizingProvider,
        engine: OnceLock<Weak<CpuEngine>>,
        gate: Arc<Gate>,
        active: AtomicBool,
        optimized: AtomicUsize,
    }
    impl CompileProvider for Invalidating {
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
            let promotion =
                tier == CompilationTier::Optimized && captured.request.entry == PAGE_SIZE;
            if promotion {
                self.gate.enter();
            }
            let code = self.native.compile(captured, tier);
            if promotion {
                if self.active.load(Ordering::SeqCst)
                    && let Some(engine) = self.engine.get().and_then(Weak::upgrade)
                {
                    engine.invalidate(TARGET, 4);
                }
                self.optimized.fetch_add(1, Ordering::SeqCst);
            }
            code
        }
    }
    let provider = Arc::new(Invalidating {
        native: OptimizingProvider::default(),
        engine: OnceLock::new(),
        gate: Arc::new(Gate::default()),
        active: AtomicBool::new(true),
        optimized: AtomicUsize::new(0),
    });
    let memory = memory();
    let engine = Arc::new(CpuEngine::new(
        memory.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    ));
    provider.engine.set(Arc::downgrade(&engine)).unwrap();
    let gate = ReleaseGate(provider.gate.clone());
    engine.prepare_code_range(PAGE_SIZE, PAGE_SIZE).unwrap();
    let optimized = || {
        engine
            .profile()
            .iter()
            .any(|entry| entry.address == PAGE_SIZE && entry.tier == CompilationTier::Optimized)
    };
    heat(&engine, &*memory);
    gate.release();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    // The first compile and three retries.
    while provider.optimized.load(Ordering::SeqCst) < 4 {
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    provider.active.store(false, Ordering::SeqCst);
    assert!(engine.worker_failures().is_empty());
    assert_eq!(engine.cached_count(), 1);
    assert!(!optimized());
    // The surviving baseline is promoted again after another 101 calls. A
    // round can overlap the worker re-arming the count; the next one cannot.
    for round in 0.. {
        assert!(round < 5, "the baseline was not promoted again");
        heat(&engine, &*memory);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while !optimized() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        if optimized() {
            break;
        }
    }
    assert_eq!(provider.optimized.load(Ordering::SeqCst), 5);
    assert!(engine.worker_failures().is_empty());
    engine.shutdown();
}

#[test]
fn capture_applies_each_tiers_limit_when_a_block_is_created() {
    // A block is filled to its branch however many instructions it holds; blocks created after the
    // limit are exits.
    let mut space =
        GuestAddressSpace::new(GuestBacking::new((4 * PAGE_SIZE) as usize).unwrap(), 32).unwrap();
    space.map(PAGE_SIZE, 0, 4 * PAGE_SIZE).unwrap();
    for index in 0..2501u64 {
        space
            .write(PAGE_SIZE + index * 4, &0x91000400u32.to_le_bytes())
            .unwrap();
    }
    let branch = PAGE_SIZE + 2501 * 4;
    space.write(branch, &0xb4000040u32.to_le_bytes()).unwrap(); // CBZ X0, +8
    space
        .write(branch + 4, &0xd4000001u32.to_le_bytes())
        .unwrap();
    let space = Arc::new(space);
    let provider = OptimizingProvider::default();
    for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
        let limit = capture_limit(tier);
        let capture = || {
            provider
                .capture_for_tier(&*space, PAGE_SIZE, ExecutionMode::A64, limit, tier)
                .unwrap()
        };
        let captured = capture();
        assert_eq!(captured.request.instruction_count, limit);
        assert_eq!(captured.request.bytes.len(), 2502 * 4);
        let engine = CpuEngine::new(
            space.clone(),
            Arc::new(OptimizingProvider::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        );
        engine.prepare_code_range(PAGE_SIZE, 4 * PAGE_SIZE).unwrap();
        install(&engine, captured, tier);
        let mut context = context();
        let exit = engine.run_until_interrupt_with_memory_and_system_source(
            &mut context,
            &*space,
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)));
        assert_eq!(context.state.pc, branch + 8);
        assert_eq!(context.state.registers.x[0], 2501);
        assert!(
            engine
                .profile()
                .iter()
                .any(|entry| entry.address == branch + 4)
        );
        let mut invalid = capture();
        invalid.request.instruction_count = limit + 1;
        assert!(provider.compile(&invalid, tier).is_err());
    }
}
