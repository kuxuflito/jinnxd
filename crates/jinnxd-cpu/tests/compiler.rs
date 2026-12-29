#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
use jinnxd_cpu as cpu;
#[path = "support/persistence.rs"]
mod persistence_support;
use persistence_support::Cache;

use jinnxd_cpu::{
    a64::Nzcv,
    dispatch::{lifecycle::*, provider::*},
    guest::{ExecutionMode, GuestState, SemanticOptions, SystemRegisterSource, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, PAGE_SIZE};
use std::sync::{Arc, atomic::Ordering};

#[path = "support/compiler.rs"]
mod compiler_support;
use compiler_support::{Observe, context, engine, engine_for};
#[path = "support/raw_execution.rs"]
mod raw_execution;

fn run(
    engine: &CpuEngine,
    memory: &dyn GuestMemory,
    context: &mut ExecutionContext,
) -> ExecutionExit {
    raw_execution::run_native(engine, context, memory, &SystemRegisters::default())
}

/// Compiles every unit at one tier, optionally through its exported artifact.
struct AtTier {
    compiler: OptimizingProvider,
    tier: CompilationTier,
    imported: bool,
}
impl CompileProvider for AtTier {
    fn compatibility(&self) -> Compatibility {
        self.compiler.compatibility()
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        budget: u32,
        _tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.compiler
            .capture_for_tier(memory, entry, mode, budget, self.tier)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        _tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        let code = self.compiler.compile(captured, self.tier)?;
        if !self.imported {
            return Ok(code);
        }
        let artifact = code.export().expect("native export");
        drop(code);
        self.compiler
            .import(&captured.request, self.tier, &artifact)
    }
}
fn tier_engine(
    memory: Arc<dyn GuestMemory + Send + Sync>,
    tier: CompilationTier,
    imported: bool,
) -> CpuEngine {
    tier_engine_for(memory, ProcessArchitecture::Aarch64, tier, imported)
}
fn tier_engine_for(
    memory: Arc<dyn GuestMemory + Send + Sync>,
    architecture: ProcessArchitecture,
    tier: CompilationTier,
    imported: bool,
) -> CpuEngine {
    CpuEngine::new(
        memory,
        Arc::new(AtTier {
            compiler: OptimizingProvider::default(),
            tier,
            imported,
        }),
        architecture,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
}
fn call_address(exit: &ExecutionExit) -> Option<u64> {
    use jinnxd_cpu::guest::GuestEvent::{Breakpoint, SupervisorCall};
    match exit {
        ExecutionExit::Event(SupervisorCall { address, .. } | Breakpoint { address, .. }) => {
            Some(*address)
        }
        _ => None,
    }
}
/// The architecture of a process whose code runs in `mode`.
fn architecture(mode: ExecutionMode) -> ProcessArchitecture {
    match mode {
        ExecutionMode::A64 => ProcessArchitecture::Aarch64,
        ExecutionMode::Arm | ExecutionMode::Thumb => ProcessArchitecture::Aarch32,
    }
}
const TIERS: [CompilationTier; 2] = [CompilationTier::Baseline, CompilationTier::Optimized];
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

#[test]
fn cached_units_reject_different_guest_features() {
    use cpu::guest::{GuestEvent, GuestFeatures};
    let memory = memory(&[0xf8bf_c020, 0xf823_0022, 0x1ee2_2823, 0xd420_0020]);
    let cache = Cache::new("cached_units_reject_different_guest_features");
    for (features, expected_imports) in [
        (GuestFeatures::nx2(), 0),
        (GuestFeatures::nx2(), 1),
        (GuestFeatures::nx1(), 0),
    ] {
        memory
            .write(PAGE_SIZE + 0x800, &123u64.to_le_bytes())
            .unwrap();
        let provider = Arc::new(Observe {
            compiler: OptimizingProvider::with_options(SemanticOptions {
                guest_features: features,
                ..SemanticOptions::SSE2_FAST_FP
            }),
            ..Default::default()
        });
        let (engine, mut persistence) = cache.start(
            engine(memory.clone(), provider.clone()),
            PAGE_SIZE..PAGE_SIZE * 2,
        );
        let mut context = context();
        context.state.registers.x[1] = PAGE_SIZE + 0x800;
        context.state.registers.x[3] = 5;
        context.state.registers.v[1] = [0x3c00, 0];
        context.state.registers.v[2] = [0x4000, 0];
        let exit = run(&engine, memory.as_ref(), &mut context);
        if features == GuestFeatures::nx2() {
            assert!(matches!(
                exit,
                ExecutionExit::Event(GuestEvent::Breakpoint { .. })
            ));
            assert_eq!(context.state.registers.x[0], 123);
            assert_eq!(context.state.registers.x[2], 123);
            assert_eq!(context.state.registers.v[3], [0x4200, 0]);
            assert_eq!(memory.atomic_read(PAGE_SIZE + 0x800, 8).unwrap(), 128);
        } else {
            assert!(matches!(
                exit,
                ExecutionExit::Event(GuestEvent::Undefined {
                    address: PAGE_SIZE,
                    word: 0xf8bf_c020
                })
            ));
            assert_eq!(context.state.registers.x[0], 0);
        }
        assert_eq!(provider.imports.load(Ordering::Relaxed), expected_imports);
        assert_eq!(
            provider.compilations.load(Ordering::Relaxed),
            1 - expected_imports
        );
        persistence.close().unwrap();
        drop(persistence);
        engine.shutdown();
    }
}

#[test]
fn cache_restart_imports_code_without_compiling_guest_inputs() {
    let memory = memory(&[0x9100_0400, 0x9100_0821, 0xd65f_03c0]);
    let cold_provider = Arc::new(Observe::default());
    let cold = engine(memory.clone(), cold_provider.clone());
    let cache =
        Cache::new("native_cache_restart_imports_actual_code_without_compiling_guest_inputs");
    let (cold, mut persistence) = cache.start(cold, PAGE_SIZE..PAGE_SIZE * 3);

    let mut before = context();
    before.state.registers.x[30] = 0;
    let cold_exit = run(&cold, memory.as_ref(), &mut before);
    assert!(matches!(cold_exit, ExecutionExit::Stopped), "{cold_exit:?}");
    assert_eq!(
        (before.state.registers.x[0], before.state.registers.x[1]),
        (1, 2)
    );
    assert_eq!(cold_provider.compilations.load(Ordering::Relaxed), 1);
    persistence.close().unwrap();
    drop(persistence);
    cold.shutdown();
    drop(cold);
    let warm_provider = Arc::new(Observe::default());
    let warm = engine(memory.clone(), warm_provider.clone());
    let (warm, _warm_persistence) = cache.start(warm, PAGE_SIZE..PAGE_SIZE * 3);
    assert_eq!(warm.cached_count(), 0);
    let mut after = context();
    after.state.registers.x[30] = 0;
    let warm_exit = run(&warm, memory.as_ref(), &mut after);
    assert!(matches!(warm_exit, ExecutionExit::Stopped), "{warm_exit:?}");
    assert_eq!(after.state, before.state);
    assert_eq!(warm_provider.compilations.load(Ordering::Relaxed), 0);
    assert_eq!(warm_provider.captures.load(Ordering::Relaxed), 0);
    assert_eq!(warm_provider.imports.load(Ordering::Relaxed), 1);
    warm.shutdown();
}
#[test]
fn a_conditional_a32_return_falls_through_to_its_next_block() {
    // CMP R0,#0; BXNE LR; ADD R1,R1,#1; SVC; BX LR. The return target at
    // 0x1040: ADD R1,R1,#2; SVC; BX LR.
    let mut words = vec![0; 19];
    words[..5].copy_from_slice(&[0xe3500000, 0x112fff1e, 0xe2811001, 0xef000000, 0xe12fff1e]);
    words[16..].copy_from_slice(&[0xe2811002, 0xef000000, 0xe12fff1e]);
    let memory = memory(&words);
    for tier in TIERS {
        let engine = tier_engine_for(memory.clone(), ProcessArchitecture::Aarch32, tier, false);
        for (taken, added, event) in [(0, 1, PAGE_SIZE + 12), (1, 2, PAGE_SIZE + 0x44)] {
            let mut context = context();
            context.state.mode = ExecutionMode::Arm;
            context.state.registers.x[0] = taken;
            context.state.registers.x[14] = PAGE_SIZE + 0x40;
            let exit = run(&engine, memory.as_ref(), &mut context);
            assert_eq!(
                call_address(&exit),
                Some(event),
                "{tier:?}/{taken}: {exit:?}"
            );
            assert_eq!(context.state.registers.x[1], added, "{tier:?}/{taken}");
        }
        engine.shutdown();
    }
}

#[test]
fn arm_register_calls_run_thumb_and_arm_callees() {
    // BLX R1; BLX R2; SVC. R1 names the Thumb callee at 0x1040 (ADDS R0,#1; BX LR), R2 the Arm
    // callee at 0x1060 (ADD R3,R3,#2; BX LR).
    let mut words = vec![0; 26];
    words[..3].copy_from_slice(&[0xe12fff31, 0xe12fff32, 0xef000000]);
    words[16] = 0x4770_3001;
    words[24..].copy_from_slice(&[0xe2833002, 0xe12fff1e]);
    let memory = memory(&words);
    for tier in TIERS {
        let engine = tier_engine_for(memory.clone(), ProcessArchitecture::Aarch32, tier, false);
        let mut context = context();
        context.state.mode = ExecutionMode::Arm;
        context.state.registers.x[1] = (PAGE_SIZE + 0x40) | 1;
        context.state.registers.x[2] = PAGE_SIZE + 0x60;
        let exit = run(&engine, memory.as_ref(), &mut context);
        assert_eq!(
            call_address(&exit),
            Some(PAGE_SIZE + 8),
            "{tier:?}: {exit:?}"
        );
        let registers = &context.state.registers.x;
        assert_eq!(
            (
                context.state.mode,
                registers[0],
                registers[3],
                registers[14]
            ),
            (ExecutionMode::Arm, 1, 2, PAGE_SIZE + 8),
            "{tier:?}"
        );
        engine.shutdown();
    }
}

#[test]
fn a_thumb_block_on_the_last_mapped_halfword_fails_its_fill() {
    // Thumb B to the page's last halfword. The block is created, since its first byte is mapped,
    // but filling it reads a whole word, which crosses into the unmapped page and fails.
    let memory = memory(&[]);
    let (entry, target) = (2 * PAGE_SIZE - 0x100, 2 * PAGE_SIZE - 2);
    memory.write(entry, &0xe07du16.to_le_bytes()).unwrap();
    memory.write(target, &0xbf00u16.to_le_bytes()).unwrap();
    assert!(matches!(
        OptimizingProvider::default().capture(&*memory, entry, ExecutionMode::Thumb, 500),
        Err(CaptureError::Fetch { address, .. }) if address == target
    ));
}

#[test]
fn startup_profile_withholds_an_uninitialized_exlaunch_hook() {
    // The first guest operations initialize the hook and enter it. Startup
    // profile compilation runs before that STR, while the hook still holds Und.
    let memory = memory(&[0xb9000020, 0xd61f0020]); // STR W0,[X1]; BR X1
    let hook = PAGE_SIZE + 0x100;
    let svc = 0xd4000001u32;
    memory.write(hook, &svc.to_le_bytes()).unwrap();
    let options = CpuOptions {
        workers: 0,
        ..Default::default()
    };
    let cache = Cache::new("startup_profile_uninitialized_exlaunch_hook");
    let (cold, mut persistence) = cache.start(
        CpuEngine::native(
            memory.clone(),
            ProcessArchitecture::Aarch64,
            options.clone(),
        )
        .unwrap(),
        PAGE_SIZE..PAGE_SIZE * 2,
    );
    let mut recorded = context();
    recorded.state.pc = hook;
    let exit = run(&cold, &*memory, &mut recorded);
    assert!(
        matches!(exit, ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::SupervisorCall { address, .. }) if address == hook)
    );
    assert_eq!(cold.profile().len(), 1);
    persistence.close().unwrap();
    drop(persistence);
    cold.shutdown();
    drop(cold);
    assert!(cache.paths.profile.is_file());
    // Retain the real session's profile but force the same no-native-cache path
    // as an incompatible compiler identity.
    std::fs::remove_file(&cache.paths.native).unwrap();
    assert!(!cache.paths.native.exists());
    memory.write(hook, &0u32.to_le_bytes()).unwrap();
    let (warm, mut persistence) = cache.start(
        CpuEngine::native(memory.clone(), ProcessArchitecture::Aarch64, options).unwrap(),
        PAGE_SIZE..PAGE_SIZE * 2,
    );
    assert_eq!(memory.fetch_word(hook).unwrap(), 0);
    let mut execution = context();
    execution.state.registers.x[0] = u64::from(svc);
    execution.state.registers.x[1] = hook;
    let mut expected = execution.state.clone();
    expected.pc = hook + 4;
    let exit = run(&warm, &*memory, &mut execution);
    // The guest STR ran, so a captured Und event here is stale startup code,
    // rather than an uninitialized guest branch target at demand time.
    assert_eq!(memory.fetch_word(hook).unwrap(), svc);
    assert!(
        matches!(exit, ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::SupervisorCall { address, .. }) if address == hook),
        "{exit:?}"
    );
    assert_eq!(execution.state, expected);
    persistence.close().unwrap();
    warm.shutdown();
}

#[test]
fn undefined_hook_rechecks_initialized_source() {
    let memory = memory(&[0xb9000020, 0xd61f0020]); // STR W0,[X1]; BR X1
    let hook = PAGE_SIZE + 0x100;
    let svc = 0xd4000001u32;
    let options = CpuOptions {
        workers: 0,
        ..Default::default()
    };
    let cache = Cache::new("indexed_undefined_hook_after_initialization");
    let (cold, mut persistence) = cache.start(
        CpuEngine::native(
            memory.clone(),
            ProcessArchitecture::Aarch64,
            options.clone(),
        )
        .unwrap(),
        PAGE_SIZE..PAGE_SIZE * 2,
    );
    // Produce the existing bad-cache shape through a legitimate demand Undefined
    // entry. Its captured zero bytes and event must remain valid ordinary code.
    let mut recorded = context();
    recorded.state.pc = hook;
    let exit = run(&cold, &*memory, &mut recorded);
    assert!(
        matches!(exit, ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Undefined { address, word: 0 }) if address == hook)
    );
    persistence.close().unwrap();
    drop(persistence);
    cold.shutdown();
    drop(cold);
    assert!(cache.paths.native.is_file() && cache.paths.profile.is_file());
    let (warm, mut persistence) = cache.start(
        CpuEngine::native(memory.clone(), ProcessArchitecture::Aarch64, options).unwrap(),
        PAGE_SIZE..PAGE_SIZE * 2,
    );
    let mut execution = context();
    execution.state.registers.x[0] = u64::from(svc);
    execution.state.registers.x[1] = hook;
    let mut expected = execution.state.clone();
    expected.pc = hook + 4;
    assert_eq!(memory.fetch_word(hook).unwrap(), 0);
    let exit = run(&warm, &*memory, &mut execution);
    assert_eq!(memory.fetch_word(hook).unwrap(), svc);
    assert!(
        matches!(exit, ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::SupervisorCall { address, .. }) if address == hook),
        "{exit:?}"
    );
    assert_eq!(execution.state, expected);
    persistence.close().unwrap();
    warm.shutdown();
}

#[test]
fn detached_backward_tail_retains_source_and_invalidation() {
    let branch = 0x17fffffcu32; // B -16
    for tail in [0, 0xd65f03c0] {
        let bytes: Vec<_> = [tail, 0xd503201f, 0xd503201f, 0xd503201f, branch]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        for tier in [
            cpu::x86_64::compiler::Optimization::Baseline,
            cpu::x86_64::compiler::Optimization::Optimized,
        ] {
            let graph = cpu::x86_64::compiler::CompiledGraph::compile(
                PAGE_SIZE,
                PAGE_SIZE + 0x10,
                ExecutionMode::A64,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
            )
            .unwrap();
            let mut state = GuestState {
                pc: PAGE_SIZE + 0x10,
                ..Default::default()
            };
            let mut expected = state.clone();
            expected.pc = PAGE_SIZE;
            let result = graph.execute(&mut state).unwrap();
            assert_eq!(result.next, PAGE_SIZE);
            assert!(result.event.is_none());
            assert_eq!(state, expected);
        }
    }
    let memory = memory(&[0, 0xd503201f, 0xd503201f, 0xd503201f, branch]);
    let entry = PAGE_SIZE + 0x10;
    let provider = OptimizingProvider::default();
    let request = provider
        .capture_for_tier(
            &*memory,
            entry,
            ExecutionMode::A64,
            16,
            CompilationTier::Baseline,
        )
        .unwrap();
    assert_eq!(request.request.coverage_start, entry);
    assert_eq!(&*request.request.bytes, branch.to_le_bytes());
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut execution = context();
    execution.state.pc = entry;
    let mut expected = execution.state.clone();
    expected.pc = PAGE_SIZE;
    let exit = run(&engine, &*memory, &mut execution);
    assert!(matches!(
        exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Undefined {
            address: PAGE_SIZE,
            word: 0
        })
    ));
    assert_eq!(execution.state, expected);
    memory
        .write(PAGE_SIZE, &0xd4000001u32.to_le_bytes())
        .unwrap();
    engine.invalidate(PAGE_SIZE, 4);
    execution.state.pc = entry;
    expected.pc = PAGE_SIZE + 4;
    let exit = run(&engine, &*memory, &mut execution);
    assert!(matches!(
        exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::SupervisorCall {
            address: PAGE_SIZE,
            ..
        })
    ));
    assert_eq!(execution.state, expected);
    engine.shutdown();
}

#[test]
fn artifact_guest_identity_tier_and_abi_are_checked() {
    let memory = memory(&[0x9100_0400, 0xd65f_03c0]);
    let compiler = OptimizingProvider::default();
    let captured = compiler
        .capture(memory.as_ref(), PAGE_SIZE, ExecutionMode::A64, 64)
        .unwrap();
    let code = compiler
        .compile(&captured, CompilationTier::Optimized)
        .unwrap();
    let request = &captured.request;
    let artifact = code.export().unwrap();
    assert!(
        compiler
            .import(request, CompilationTier::Baseline, &artifact)
            .is_err()
    );
    let mut invalid = artifact.clone();
    invalid[17] ^= 1;
    assert!(
        compiler
            .import(request, CompilationTier::Optimized, &invalid)
            .is_err()
    );
    let mut invalid = artifact.clone();
    invalid[17 + request.bytes.len() + 8] ^= 1;
    assert!(
        compiler
            .import(request, CompilationTier::Optimized, &invalid)
            .is_err()
    );
    let mut changed = request.clone();
    changed.compatibility.schema += 1;
    assert!(
        compiler
            .import(&changed, CompilationTier::Optimized, &artifact)
            .is_err()
    );
}

#[test]
fn thumb_callback_identity_includes_unconsumed_lookahead() {
    let memory = memory(&[0xbe032003, 0x0000bf00]);
    let provider = Arc::new(Observe::default());
    let engine = engine_for(
        memory.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch32,
    );
    let mut context = context();
    context.state.mode = ExecutionMode::Thumb;
    context.state.registers.x[0] = 0x8877665500000000;
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert!(
        matches!(exit, ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Undefined {address, word: 0xbf00be03}) if address == PAGE_SIZE + 2),
        "{exit:?}"
    );
    assert_eq!(context.state.registers.x[0], 0x8877665500000003);
    memory
        .write(PAGE_SIZE + 4, &0xbf01u16.to_le_bytes())
        .unwrap();
    // Invalidating only the lookahead halfword drops the unit that retained it.
    engine.invalidate(PAGE_SIZE + 4, 2);
    context.state.pc = PAGE_SIZE;
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert!(matches!(
        exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Undefined {
            word: 0xbf01be03,
            ..
        })
    ));
    assert_eq!(provider.compilations.load(Ordering::Relaxed), 2);
}

#[test]
fn production_thumb_fetch_fault_preserves_the_completed_prefix() {
    let memory = memory(&[]);
    let entry = 2 * PAGE_SIZE - 4;
    memory.write(entry, &0x30012003u32.to_le_bytes()).unwrap();
    let provider = Arc::new(Observe::default());
    let engine = engine_for(memory, provider, ProcessArchitecture::Aarch32);
    let mut context = context();
    context.state.pc = entry;
    context.state.mode = ExecutionMode::Thumb;
    context.state.registers.x[0] = 0x8877665500000000;
    let result = engine.run(&mut context, 2, SystemRegisters::default());
    assert_eq!(result.executed, 1);
    assert!(matches!(result.exit, ExecutionExit::Fetch {address, ..} if address == entry + 2));
    assert_eq!(
        (context.state.registers.x[0], context.state.pc),
        (0x8877665500000003, entry + 2)
    );
}

#[test]
fn thumb_unconditional_trap_rejects_later_native_operations() {
    let memory = memory(&[0xbe032003, 0xe52effbb]);
    let provider = Arc::new(Observe::default());
    let engine = engine_for(memory, provider, ProcessArchitecture::Aarch32);
    let mut context = context();
    context.state.mode = ExecutionMode::Thumb;
    let result = engine.run(&mut context, 8, SystemRegisters::default());
    assert_eq!(result.executed, 2);
    assert!(matches!(
        result.exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Undefined {
            word: 0xffbbbe03,
            ..
        })
    ));
}

#[test]
fn production_split_return_enters_its_caller_continuation() {
    let memory = memory(&[
        0x94000003, 0x54000060, 0xd4200020, 0xd28000e0, 0xb1000400, 0xd65f03c0,
    ]);
    let provider = Arc::new(Observe::default());
    let engine = engine(memory.clone(), provider.clone());
    let mut context = context();
    let initial = context.state.clone();
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert!(matches!(
        exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Breakpoint {
            address,
            immediate: 1,
        }) if address == PAGE_SIZE + 8
    ));
    assert_eq!(context.state.registers.x[0], 8);
    assert_eq!(
        (context.state.pc, context.state.registers.x[30]),
        (PAGE_SIZE + 8, PAGE_SIZE + 4)
    );
    let expected = context.state.clone();
    let compilations = provider.compilations.load(Ordering::Relaxed);
    assert!(compilations > 0);
    context.state = initial;
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert!(matches!(
        exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Breakpoint {
            address,
            immediate: 1,
        }) if address == PAGE_SIZE + 8
    ));
    assert_eq!(context.state, expected);
    assert_eq!(provider.compilations.load(Ordering::Relaxed), compilations);
}

#[test]
fn semantic_policy_rejects_other_profiles_native_cache() {
    use jinnxd_cpu::guest::SemanticOptions;
    let memory = memory(&[0x91000400, 0xd65f03c0]);
    let baseline = OptimizingProvider::with_options(SemanticOptions::SSE2_FAST_FP);
    let captured = baseline
        .capture(memory.as_ref(), PAGE_SIZE, ExecutionMode::A64, 2)
        .unwrap();
    let request = &captured.request;
    let artifact = baseline
        .compile(&captured, CompilationTier::Optimized)
        .unwrap()
        .export()
        .unwrap();
    let original = SemanticOptions::SSE2_FAST_FP;
    for options in [
        SemanticOptions {
            fast_fp: !original.fast_fp,
            ..original
        },
        SemanticOptions {
            avx: !original.avx,
            ..original
        },
        SemanticOptions {
            fma: !original.fma,
            ..original
        },
        SemanticOptions {
            sse41: !original.sse41,
            ..original
        },
        SemanticOptions {
            f16c: !original.f16c,
            ..original
        },
        SemanticOptions {
            ssse3: !original.ssse3,
            ..original
        },
    ] {
        let other = OptimizingProvider::with_options(options);
        assert_ne!(baseline.compatibility(), other.compatibility());
        assert!(
            other
                .import(request, CompilationTier::Optimized, &artifact)
                .is_err()
        );
    }
}

#[test]
fn native_call_metadata_retains_thumb_halfword_continuations() {
    // Thumb BLX R0, then NOP, NOP and BX LR at the two-byte continuation.
    let memory = memory(&[0xbf004780, 0x4770bf00]);
    let compiler = OptimizingProvider::default();
    let request = compiler
        .capture(memory.as_ref(), PAGE_SIZE, ExecutionMode::Thumb, 8)
        .unwrap();
    for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
        let code = compiler.compile(&request, tier).unwrap();
        assert!(code.successors().contains(&Successor {
            address: PAGE_SIZE + 2,
            kind: SuccessorKind::Continuation,
        }));
    }
}

struct FetchHole {
    memory: Arc<GuestAddressSpace>,
    denied: std::ops::Range<u64>,
}
impl GuestMemory for FetchHole {
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
        self.memory.read(address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
        self.memory.write(address, input)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, jinnxd_memory::GuestMemoryError> {
        if address < self.denied.end && address + 4 > self.denied.start {
            return Err(jinnxd_memory::GuestMemoryError::Unmapped { address });
        }
        self.memory.fetch_word(address)
    }
}

#[test]
fn sparse_captures_execute_prefix_before_fetch_fault() {
    for (entry_offset, first_branch, second_branch) in
        [(0, 0x14000003, 0x17fffffd), (16, 0x14000001, 0x17fffffb)]
    {
        let memory = Arc::new(FetchHole {
            memory: memory(&[0x91000400, first_branch, 0, 0, 0x91000421, second_branch]),
            denied: PAGE_SIZE + 8..PAGE_SIZE + 16,
        });
        for tier in TIERS {
            let engine = tier_engine(memory.clone(), tier, false);
            let mut context = context();
            context.state.pc = PAGE_SIZE + entry_offset;
            let exit = run(&engine, memory.as_ref(), &mut context);
            assert!(
                matches!(exit, ExecutionExit::Fetch { address, .. } if address == PAGE_SIZE + 8),
                "{tier:?}/{exit:?}"
            );
            assert_eq!(context.state.pc, PAGE_SIZE + 8);
            assert_eq!(
                (context.state.registers.x[0], context.state.registers.x[1]),
                (1, 1)
            );
            engine.shutdown();
        }
    }
}

#[test]
fn far_readable_targets_use_external_translations() {
    let memory = memory(&[0x91000400, 0x140002ff]);
    memory
        .write(PAGE_SIZE + 0xc00, &0x91000421u32.to_le_bytes())
        .unwrap();
    memory
        .write(PAGE_SIZE + 0xc04, &0xd4200020u32.to_le_bytes())
        .unwrap();
    let provider = Arc::new(Observe::default());
    let engine = engine(memory.clone(), provider.clone());
    let mut context = context();
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert_eq!(call_address(&exit), Some(PAGE_SIZE + 0xc04), "{exit:?}");
    assert_eq!(
        (context.state.registers.x[0], context.state.registers.x[1]),
        (1, 1)
    );
    // The baseline capture window ends before the far target.
    assert_eq!(provider.compilations.load(Ordering::Relaxed), 2);
    engine.shutdown();
}

#[test]
fn alias_store_runs_changed_code_after_invalidation() {
    // Each case: code, offset of the ADD the store replaces, the replacement,
    // the event address and whether a vector register is stored. A return
    // ends the block after a supervisor call, which continues decoding.
    let a64 = |store: u32| {
        // Pairwise FP forces a graph; the store replaces the captured ADD.
        [0x7e30d840u32, store, 0x91000400, 0xd4200020]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let cases = [
        (
            ExecutionMode::A64,
            a64(0xb9000022),
            8u64,
            0x91002400u32,
            12u64,
            false,
        ),
        (ExecutionMode::A64, a64(0x0d008024), 8, 0x91002400, 12, true),
        (
            ExecutionMode::Arm,
            vec![
                0x05, 0x50, 0xa0, 0xe1, 0x00, 0x20, 0x81, 0xe5, 0x01, 0x00, 0x80, 0xe2, 0x01, 0x00,
                0x00, 0xef, 0x1e, 0xff, 0x2f, 0xe1,
            ],
            8,
            0xe2800009,
            12,
            false,
        ),
        (
            ExecutionMode::Thumb,
            vec![0x00, 0xbf, 0x0a, 0x80, 0x01, 0x30, 0x01, 0xdf, 0x70, 0x47],
            4,
            0x3009,
            6,
            false,
        ),
        (
            ExecutionMode::Arm,
            vec![
                0x05, 0x50, 0xa0, 0xe1, 0x00, 0x0a, 0x81, 0xed, 0x01, 0x00, 0x80, 0xe2, 0x01, 0x00,
                0x00, 0xef, 0x1e, 0xff, 0x2f, 0xe1,
            ],
            8,
            0xe2800009,
            12,
            true,
        ),
        (
            ExecutionMode::Thumb,
            vec![
                0x00, 0xbf, 0x81, 0xed, 0x00, 0x0a, 0x01, 0x30, 0x01, 0xdf, 0x70, 0x47,
            ],
            6,
            0xdf013009,
            8,
            true,
        ),
    ];
    for tier in TIERS {
        for (mode, code, changed_offset, replacement, event_offset, vector_store) in &cases {
            let (mode, changed_offset, replacement) = (*mode, *changed_offset, *replacement);
            let mut memory =
                GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
            memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
            memory.map(0x4000, 0, PAGE_SIZE).unwrap();
            memory.write(PAGE_SIZE, code).unwrap();
            let memory = Arc::new(memory);
            let engine = tier_engine_for(memory.clone(), architecture(mode), tier, false);
            let label = format!("{mode:?}/{tier:?}/{vector_store}");
            // Warm a translation that starts at the ADD.
            let mut context = context();
            context.state.mode = mode;
            context.state.pc = PAGE_SIZE + changed_offset;
            let warm = run(&engine, memory.as_ref(), &mut context);
            assert!(matches!(warm, ExecutionExit::Event(_)), "{label}: {warm:?}");
            assert_eq!(context.state.registers.x[0], 1, "{label}");
            let start = |context: &mut ExecutionContext| {
                context.state.pc = PAGE_SIZE;
                context.state.registers.x[0] = 0;
                context.state.registers.x[1] = 0x4000 + changed_offset;
                context.state.registers.x[2] = u64::from(replacement);
                context.state.registers.v[0][0] = u64::from(replacement);
                context.state.registers.v[4] = [0x1122334491002400, 0x8877665544332211];
                context.state.registers.v[2] = [0x400000003f800000, 0x1122334455667788];
            };
            // The store does not change the captured ADD.
            start(&mut context);
            let stale = run(&engine, memory.as_ref(), &mut context);
            assert_eq!(
                call_address(&stale),
                Some(PAGE_SIZE + event_offset),
                "{label}: {stale:?}"
            );
            assert_eq!(context.state.registers.x[0], 1, "{label}");
            // Invalidation, as IC IVAU applies it, runs the stored ADD.
            engine.invalidate(PAGE_SIZE + changed_offset, 4);
            start(&mut context);
            let changed = run(&engine, memory.as_ref(), &mut context);
            assert_eq!(
                call_address(&changed),
                Some(PAGE_SIZE + event_offset),
                "{label}: {changed:?}"
            );
            assert_eq!(context.state.registers.x[0], 9, "{label}");
            let mut stored = vec![
                0;
                if mode == ExecutionMode::Thumb && !vector_store {
                    2
                } else {
                    4
                }
            ];
            memory
                .read(PAGE_SIZE + changed_offset, &mut stored)
                .unwrap();
            assert_eq!(stored, replacement.to_le_bytes()[..stored.len()], "{label}");
            engine.shutdown();
        }
    }
}

#[test]
fn cache_invalidation_keeps_unaligned_range_and_redispatches() {
    use jinnxd_cpu::guest::GuestEvent;
    let memory = memory(&[0x91000400]);
    memory
        .write(PAGE_SIZE + 64, &0x91000400u32.to_le_bytes())
        .unwrap();
    memory
        .write(PAGE_SIZE + 0x100, &0xd50b7521u32.to_le_bytes())
        .unwrap();
    let provider = Arc::new(Observe::default());
    let engine = engine(memory.clone(), provider.clone());
    let mut target = context();
    target.state.pc = PAGE_SIZE + 64;
    let exit = run(&engine, memory.as_ref(), &mut target);
    assert!(
        matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, .. }) if address == PAGE_SIZE + 68)
    );
    assert_eq!(target.state.registers.x[0], 1);
    assert_eq!(engine.cached_count(), 1);
    let mut cache = context();
    cache.state.pc = PAGE_SIZE + 0x100;
    cache.state.registers.x[1] = PAGE_SIZE + 4;
    let exit = run(&engine, memory.as_ref(), &mut cache);
    assert!(
        matches!(exit, ExecutionExit::Event(GuestEvent::InvalidateCacheLine { address }) if address == PAGE_SIZE + 4)
    );
    // The source range [operand, operand+64) includes the first instruction
    // above the aligned line; that retained translation must be removed.
    assert_eq!(engine.cached_count(), 1);
    let before = provider.compilations.load(Ordering::Relaxed);
    memory
        .write(PAGE_SIZE + 64, &0x91000800u32.to_le_bytes())
        .unwrap();
    let mut target = context();
    target.state.pc = PAGE_SIZE + 64;
    let exit = run(&engine, memory.as_ref(), &mut target);
    assert!(
        matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, .. }) if address == PAGE_SIZE + 68)
    );
    assert_eq!(target.state.registers.x[0], 2);
    assert_eq!(provider.compilations.load(Ordering::Relaxed), before + 1);
    assert_eq!(engine.cached_count(), 2);
    engine.shutdown();
}

#[test]
fn native_provider_consumes_each_supplied_system_snapshot() {
    let memory = memory(&[0xd53be020]);
    let provider = Arc::new(Observe::default());
    let engine = engine(memory.clone(), provider.clone());
    for counter in [123, u64::MAX, 0, 0x123456789abcdef0] {
        let mut context = context();
        let exit = raw_execution::run_native(
            &engine,
            &mut context,
            memory.as_ref(),
            &SystemRegisters {
                counter,
                frequency: 19200000,
            },
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
        assert_eq!(context.state.registers.x[0], counter);
    }
    assert_eq!(provider.compilations.load(Ordering::Relaxed), 1);
    engine.shutdown();
}

#[test]
fn native_ic_ivau_register31_reads_sp() {
    use jinnxd_cpu::guest::GuestEvent;
    let memory = memory(&[0xd50b753f]);
    memory
        .write(PAGE_SIZE + 0x80, &0x91000400u32.to_le_bytes())
        .unwrap();
    let provider = Arc::new(Observe::default());
    let engine = engine(memory.clone(), provider);
    let mut target = context();
    target.state.pc = PAGE_SIZE + 0x80;
    let exit = run(&engine, memory.as_ref(), &mut target);
    assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
    let mut cache = context();
    cache.state.registers.sp = PAGE_SIZE + 0x80;
    let exit = run(&engine, memory.as_ref(), &mut cache);
    assert!(
        matches!(exit, ExecutionExit::Event(GuestEvent::InvalidateCacheLine { address }) if address == PAGE_SIZE + 0x80)
    );
    assert_eq!(engine.cached_count(), 1);
    engine.shutdown();
}

#[test]
fn cache_zero_keeps_captured_code_until_invalidation() {
    use jinnxd_cpu::guest::GuestEvent;
    let memory = memory(&[0xd50b7421, 0x91000400]);
    memory.write(PAGE_SIZE + 64, &[0xa5; 8]).unwrap();
    let provider = Arc::new(Observe::default());
    let engine = engine(memory.clone(), provider.clone());
    let mut context = context();
    context.state.registers.x[1] = PAGE_SIZE;
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert!(
        matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, word: 0 }) if address == PAGE_SIZE + 8),
        "{exit:?}"
    );
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE + 8, 1)
    );
    let mut actual = [0; 64];
    memory.read(PAGE_SIZE, &mut actual).unwrap();
    assert_eq!(actual, [0; 64]);
    let mut boundary = [0; 8];
    memory.read(PAGE_SIZE + 64, &mut boundary).unwrap();
    assert_eq!(boundary, [0xa5; 8]);
    // DC ZVA writes data; only explicit code invalidation replaces this capture.
    assert_eq!(provider.compilations.load(Ordering::Relaxed), 1);
    engine.invalidate(PAGE_SIZE, 64);
    context.state.pc = PAGE_SIZE;
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert!(matches!(exit,
        ExecutionExit::Event(GuestEvent::Undefined { address, word: 0 }) if address == PAGE_SIZE));
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE, 1)
    );
    assert_eq!(provider.compilations.load(Ordering::Relaxed), 2);
    engine.shutdown();
}

#[test]
fn exclusive_store_keeps_captured_code_until_invalidation() {
    use jinnxd_cpu::guest::GuestEvent;
    let memory = memory(&[0x885f7c25, 0x88037c22, 0x91000400]);
    let provider = Arc::new(Observe::default());
    let engine = engine(memory.clone(), provider.clone());
    let mut context = context();
    context.state.registers.x[1] = PAGE_SIZE + 8;
    context.state.registers.x[2] = 0;
    // STXR changes storage, but the captured ADD remains executable until
    // explicit code invalidation, including on the next entry to this unit.
    for (result, loaded) in [(1, 0x91000400), (2, 0)] {
        context.state.pc = PAGE_SIZE;
        let exit = run(&engine, memory.as_ref(), &mut context);
        assert!(
            matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, word: 0 }) if address == PAGE_SIZE + 12),
            "{exit:?}"
        );
        assert_eq!(
            (
                context.state.pc,
                context.state.registers.x[0],
                context.state.registers.x[3],
                context.state.registers.x[5],
            ),
            (PAGE_SIZE + 12, result, 0, loaded)
        );
        assert_eq!(memory.fetch_word(PAGE_SIZE + 8).unwrap(), 0);
        assert_eq!(provider.compilations.load(Ordering::Relaxed), 1);
    }
    engine.invalidate(PAGE_SIZE + 8, 4);
    assert_eq!(engine.cached_count(), 0);
    context.state.pc = PAGE_SIZE;
    let exit = run(&engine, memory.as_ref(), &mut context);
    assert!(
        matches!(exit, ExecutionExit::Event(GuestEvent::Undefined {address,word:0}) if address == PAGE_SIZE+8)
    );
    assert_eq!(
        (
            context.state.pc,
            context.state.registers.x[0],
            context.state.registers.x[3],
            context.state.registers.x[5],
        ),
        (PAGE_SIZE + 8, 2, 0, 0)
    );
    assert_eq!(memory.fetch_word(PAGE_SIZE + 8).unwrap(), 0);
    assert_eq!(provider.compilations.load(Ordering::Relaxed), 2);
    engine.shutdown();
}

#[test]
fn graph_and_helper_cache_restart_executes_saved_native_bodies() {
    // Counted loops end at a breakpoint: SUBS/B.NE/BRK, FADD/BRK,
    // SUBS/BNE/BKPT (Arm) and SUBS/BNE/BKPT (Thumb).
    for (words, mode) in [
        (vec![0xf1000400, 0x54ffffe1, 0xd4200020], ExecutionMode::A64),
        (vec![0x1e222820, 0xd4200020], ExecutionMode::A64),
        (vec![0xe2500001, 0x1afffffd, 0xe1200071], ExecutionMode::Arm),
        (vec![0xd1fd3801, 0x0000be01], ExecutionMode::Thumb),
    ] {
        let memory = memory(&words);
        let cold_provider = Arc::new(Observe {
            compiler: OptimizingProvider::with_options(SemanticOptions {
                fast_fp: false,
                ..SemanticOptions::SSE2_FAST_FP
            }),
            ..Default::default()
        });
        let cold = engine_for(memory.clone(), cold_provider.clone(), architecture(mode));
        let cache = Cache::new("graph_and_helper_cache_restart_executes_saved_native_bodies");
        let (cold, mut persistence) = cache.start(cold, PAGE_SIZE..PAGE_SIZE * 3);

        let mut before = context();
        before.state.mode = mode;
        before.state.registers.x[0] = 3;
        before.state.registers.v[1][0] = 0x3f800000;
        before.state.registers.v[2][0] = 0x40000000;
        let mut after = ExecutionContext::with_control(Default::default(), before.state.clone());
        let cold_exit = run(&cold, memory.as_ref(), &mut before);
        assert!(
            matches!(cold_exit, ExecutionExit::Event(_)),
            "{mode:?}: {cold_exit:?}"
        );
        assert_eq!(cold_provider.compilations.load(Ordering::Relaxed), 1);
        persistence.close().unwrap();
        drop(persistence);
        cold.shutdown();
        drop(cold);
        let warm_provider = Arc::new(Observe {
            compiler: OptimizingProvider::with_options(SemanticOptions {
                fast_fp: false,
                ..SemanticOptions::SSE2_FAST_FP
            }),
            ..Default::default()
        });
        let warm = engine_for(memory.clone(), warm_provider.clone(), architecture(mode));
        let (warm, _warm_persistence) = cache.start(warm, PAGE_SIZE..PAGE_SIZE * 3);
        assert_eq!(warm.cached_count(), 0);
        let warm_exit = run(&warm, memory.as_ref(), &mut after);
        assert_eq!(format!("{warm_exit:?}"), format!("{cold_exit:?}"));
        assert_eq!(after.state, before.state);
        assert_eq!(warm_provider.compilations.load(Ordering::Relaxed), 0);
        assert_eq!(warm_provider.captures.load(Ordering::Relaxed), 0);
        assert_eq!(warm_provider.imports.load(Ordering::Relaxed), 1);
        warm.shutdown();
    }
}

#[test]
fn imported_memory_artifact_rejects_corruption() {
    let memory = memory(&[0x91000400, 0x91000421, 0xf9400043]);
    let compiler = OptimizingProvider::default();
    for tier in TIERS {
        let captured = compiler
            .capture_for_tier(memory.as_ref(), PAGE_SIZE, ExecutionMode::A64, 64, tier)
            .unwrap();
        let bytes = compiler.compile(&captured, tier).unwrap().export().unwrap();
        let request = &captured.request;
        let mut corrupt = bytes.clone();
        *corrupt.last_mut().unwrap() ^= 0x80;
        assert!(compiler.import(request, tier, &corrupt).is_err());
        let mut changed = request.clone();
        changed.instruction_count -= 1;
        assert!(compiler.import(&changed, tier, &bytes).is_err());
    }
}

#[test]
fn native_helper_artifact_is_loaded_in_a_fresh_process() {
    let options = SemanticOptions {
        fast_fp: false,
        ..SemanticOptions::SSE2_FAST_FP
    };
    let provider = Arc::new(Observe {
        compiler: OptimizingProvider::with_options(options),
        ..Default::default()
    });
    let memory = memory(&[0x1e222820, 0xd53be020, 0xd53be041, 0xd4200020]);
    let engine = engine(memory.clone(), provider.clone());
    let mut state = context();
    state.state.registers.v[1][0] = 0x3f800000;
    state.state.registers.v[2][0] = 0x40000000;
    if let Some(path) = std::env::var_os("JINNXD_NATIVE_ARTIFACT_CHILD") {
        let saved = std::env::var("JINNXD_NATIVE_ARTIFACT_ENTRY_COUNT")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        assert!(saved > 0);
        // The child loads the parent's store directly, without a session
        // that would load its own cache at first entry.
        engine.prepare_code_range(PAGE_SIZE, PAGE_SIZE * 2).unwrap();
        engine.load_cache(std::path::Path::new(&path)).unwrap();
        assert_eq!(engine.cached_count(), 0);
        let exit = raw_execution::run_native(
            &engine,
            &mut state,
            memory.as_ref(),
            &ArtifactCounter(std::cell::Cell::new(100)),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
        assert_eq!(state.state.registers.v[0], [0x40400000, 0]);
        assert_eq!(&state.state.registers.x[..2], &[100, 101]);
        assert_eq!(provider.compilations.load(Ordering::Relaxed), 0);
        assert_eq!(provider.captures.load(Ordering::Relaxed), 0);
        assert_eq!(provider.imports.load(Ordering::Relaxed), saved);
    } else {
        let cache = Cache::new("native_helper_artifact_is_loaded_in_a_fresh_process");
        let (engine, mut persistence) = cache.start(engine, PAGE_SIZE..PAGE_SIZE * 3);
        let exit = raw_execution::run_native(
            &engine,
            &mut state,
            memory.as_ref(),
            &ArtifactCounter(std::cell::Cell::new(100)),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
        let path = cache.paths.native.clone();
        let saved = engine.cached_count();
        assert!(saved > 0);
        persistence.close().unwrap();
        drop(persistence);
        engine.shutdown();
        drop(engine);
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "native_helper_artifact_is_loaded_in_a_fresh_process",
                "--nocapture",
            ])
            .env("JINNXD_NATIVE_ARTIFACT_CHILD", &path)
            .env("JINNXD_NATIVE_ARTIFACT_ENTRY_COUNT", saved.to_string())
            .status()
            .unwrap();
        assert!(child.success());
        return;
    }
    engine.shutdown();
}

struct ArtifactCounter(std::cell::Cell<u64>);
impl SystemRegisterSource for ArtifactCounter {
    fn counter(&self) -> u64 {
        let value = self.0.get();
        self.0.set(value + 1);
        value
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
    fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
        Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
    }
}
// SAFETY: the counter neither unwinds nor changes FP controls, and the native
// callbacks retain no pointer past their return.
unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for ArtifactCounter {}

#[test]
fn prior_provider_cannot_import_or_compile_guest_code() {
    let memory = memory(&[0x91000400, 0xd65f03c0]);
    let compiler = OptimizingProvider::default();
    let captured = compiler
        .capture(memory.as_ref(), PAGE_SIZE, ExecutionMode::A64, 64)
        .unwrap();
    let code = compiler
        .compile(&captured, CompilationTier::Optimized)
        .unwrap();
    let request = &captured.request;
    let artifact = code.export().unwrap();
    // Keep the actual captured guest bytes, coverage and native body. Only the
    // pre-correction compatibility identity changes.
    let mut prior = captured.clone();
    let (prefix, versioned) = request.compatibility.compiler.split_once("-cfg-").unwrap();
    let (version, suffix) = versioned.split_once('-').unwrap();
    let previous_version = version.parse::<u32>().unwrap().checked_sub(1).unwrap();
    prior.request.compatibility.compiler = format!("{prefix}-cfg-{previous_version}-{suffix}");
    assert_ne!(prior.request.compatibility, request.compatibility);
    assert!(
        compiler
            .compile(&prior, CompilationTier::Optimized)
            .is_err()
    );
    assert!(
        compiler
            .import(&prior.request, CompilationTier::Optimized, &artifact)
            .is_err()
    );
    let mut prior = request.clone();
    prior.compatibility.schema = 6;
    assert!(
        compiler
            .import(&prior, CompilationTier::Optimized, &artifact)
            .is_err()
    );
    let mut prior = request.clone();
    prior.compatibility.compiler = "jinnxd-x86-chain-3-cfg-9-prior".into();
    assert_ne!(prior.compatibility.compiler, request.compatibility.compiler);
    assert!(
        compiler
            .import(&prior, CompilationTier::Optimized, &artifact)
            .is_err()
    );
}

#[test]
fn prior_provider_cache_restart_recompiles_current_guest_code() {
    struct PriorIdentity(OptimizingProvider);
    impl CompileProvider for PriorIdentity {
        fn compatibility(&self) -> Compatibility {
            let mut identity = self.0.compatibility();
            identity.schema = 6;
            identity.compiler = identity
                .compiler
                .replace("jinnxd-x86-chain-4-cfg-11-", "jinnxd-x86-chain-3-cfg-9-");
            identity
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            budget: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            let mut captured = self.0.capture_for_tier(memory, entry, mode, budget, tier)?;
            captured.request.compatibility = self.compatibility();
            Ok(captured)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            let mut current = captured.clone();
            current.request.compatibility = self.0.compatibility();
            self.0.compile(&current, tier)
        }
    }
    let memory = memory(&[0x91000400, 0xd4200000]);
    let cold = CpuEngine::new(
        memory.clone(),
        Arc::new(PriorIdentity(OptimizingProvider::default())),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let cache = Cache::new("prior_provider_cache_restart_recompiles_current_guest_code");
    let (cold, mut persistence) = cache.start(cold, PAGE_SIZE..PAGE_SIZE * 3);

    let mut initial = context();
    initial.state.registers.x[0] = 41;
    let exit = run(&cold, memory.as_ref(), &mut initial);
    assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
    let path = cache.paths.native.clone();
    persistence.close().unwrap();
    drop(persistence);
    cold.shutdown();
    drop(cold);

    let provider = Arc::new(Observe::default());
    let warm = engine(memory.clone(), provider.clone());
    let (warm, _warm_persistence) = cache.start(warm, PAGE_SIZE..PAGE_SIZE * 3);
    assert_eq!(warm.cached_count(), 0);
    let mut actual = context();
    actual.state.registers.x[0] = 41;
    let exit = run(&warm, memory.as_ref(), &mut actual);
    // A different provider identity discards the incompatible store when the
    // first guest entry loads it.
    assert!(!path.exists());
    assert_eq!(actual.state.registers.x[0], 42);
    assert!(matches!(
        exit,
        ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Breakpoint { .. })
    ));
    assert_eq!(provider.imports.load(Ordering::Relaxed), 0);
    assert_eq!(provider.compilations.load(Ordering::Relaxed), 1);
    warm.shutdown();
}

fn lane_move_state() -> GuestState {
    let mut state = GuestState {
        pc: PAGE_SIZE,
        ..Default::default()
    };
    state.registers.x = std::array::from_fn(|i| 0xabcd_dcba_0000_0000 | i as u64);
    state.registers.sp = 0x0123_4567_89ab_cdef;
    state.registers.set_nzcv(Nzcv::from_bits(0x9000_0000));
    state.registers.v[0] = [0x0000_0048_fff0_0040, 0x58];
    state.registers.v[1] = [0xffff_ffff_8001_00ff, u64::MAX];
    state
}

/// Runs the unit at PAGE_SIZE in both tiers until the undefined word at the
/// expected PC.
fn run_lane_move_unit(
    memory: &Arc<GuestAddressSpace>,
    initial: &GuestState,
    expected: &GuestState,
) {
    for tier in TIERS {
        let engine = tier_engine(memory.clone(), tier, false);
        let mut context = ExecutionContext::with_control(Default::default(), initial.clone());
        let exit = run(&engine, memory.as_ref(), &mut context);
        assert!(
            matches!(exit, ExecutionExit::Event(jinnxd_cpu::guest::GuestEvent::Undefined { address, word: 0 }) if address == expected.pc),
            "{tier:?}: {exit:?}"
        );
        assert_eq!(&context.state, expected, "{tier:?}");
        engine.shutdown();
    }
}

#[test]
fn lane_to_general_moves_reach_graph_reads_and_exits() {
    // MOVZ W8,#5; move; ADD X9,X8,#1; CBNZ X9,+12; MOVZ X11,#1; RET; MOVZ X11,#2; RET.
    // The CBNZ inside the unit makes it a graph. Expected X8, X9 and X11 were
    // measured with Unicorn 2.1.5 from the same initial state.
    let cases = [
        (0x0e0c3c28, 0xffff_ffff, 0x1_0000_0000, 2), // MOV W8, V1.S[1] (UMOV)
        (0x0e013c28, 0xff, 0x100, 2),                // UMOV W8, V1.B[0]
        (0x4e183c28, u64::MAX, 0, 1),                // MOV X8, V1.D[1] (UMOV)
        (0x4e012c28, u64::MAX, 0, 1),                // SMOV X8, V1.B[0]
        (0x0e062c28, 0xffff_8001, 0xffff_8002, 2),   // SMOV W8, V1.H[1]
    ];
    for (lane_move, x8, x9, x11) in cases {
        let memory = memory(&[
            0x528000a8, lane_move, 0x91000509, 0xb5000069, 0xd280002b, 0xd65f03c0, 0xd280004b,
            0xd65f03c0,
        ]);
        let mut initial = lane_move_state();
        initial.registers.x[30] = PAGE_SIZE + 0x20;
        let mut expected = initial.clone();
        expected.registers.x[8] = x8;
        expected.registers.x[9] = x9;
        // The run leaves through RET after the block-end transfer.
        expected.registers.x[11] = x11;
        expected.pc = PAGE_SIZE + 0x20;
        run_lane_move_unit(&memory, &initial, &expected);
    }
}

#[test]
fn lane_move_to_general_feeds_the_address_of_a_memory_unit() {
    // CMP W8,#3; move; ADD X10,X9,X8; LDR X0,[X10]. The CMP gives X8 a home
    // holding the old value.
    // Expected X8 was measured with Unicorn 2.1.5; X0 and X10 follow from it.
    let cases = [
        (0x0e013c08, 0x40),                      // UMOV W8, V0.B[0]
        (0x0e0c3c08, 0x48),                      // MOV W8, V0.S[1] (UMOV)
        (0x4e183c08, 0x58),                      // MOV X8, V0.D[1] (UMOV)
        (0x4e062c08, 0xffff_ffff_ffff_fff0_u64), // SMOV X8, V0.H[1]
    ];
    let base = PAGE_SIZE + 0x800;
    for (lane_move, x8) in cases {
        let memory = memory(&[0x71000d1f, lane_move, 0x8b08012a, 0xf9400140]);
        // Each doubleword holds its own address, so a stale offset loads another value.
        for address in (base - 0x10..base + 0x70).step_by(8) {
            memory
                .write(address, &(0xd000_0000_0000_0000 | address).to_le_bytes())
                .unwrap();
        }
        let mut initial = lane_move_state();
        initial.registers.x[8] = 8;
        initial.registers.x[9] = base;
        let address = base.wrapping_add(x8);
        let mut expected = initial.clone();
        expected.registers.x[0] = 0xd000_0000_0000_0000 | address;
        expected.registers.x[8] = x8;
        expected.registers.x[10] = address;
        expected.registers.set_nzcv(Nzcv::from_bits(0x2000_0000));
        expected.pc = PAGE_SIZE + 0x10;
        run_lane_move_unit(&memory, &initial, &expected);
    }
}

#[test]
fn branch_call_join_preserves_branch_register() {
    // MOVZ X20,#0x2000; CMP X9,X8; B.EQ join; BL ret; join: MOV X0,X20; BRK.
    // The taken branch reaches the join with X20 only in its baseline local,
    // while the call continuation reloads every home from the context. The
    // rtld PLT loop (nnrtld 0x1184-0x1208) has this shape and needs X20 at the
    // join.
    let memory = memory(&[
        0xd2840014, 0xeb08013f, 0x54000040, 0x94000003, 0xaa1403e0, 0xd4200000, 0xd65f03c0,
    ]);
    for tier in TIERS {
        let engine = tier_engine(memory.clone(), tier, false);
        let mut context = context();
        context.state.registers.x[20] = 0x1234;
        let exit = run(&engine, memory.as_ref(), &mut context);
        assert!(matches!(exit, ExecutionExit::Event(_)), "{tier:?}/{exit:?}");
        assert_eq!(context.state.registers.x[0], 0x2000, "{tier:?}");
        engine.shutdown();
    }
}

#[test]
fn native_compare_select_preserves_aliases_widths_and_flags() {
    use jinnxd_cpu::guest::{DecodedInstruction, GuestEvent};

    // Each arm layout makes either a compare input or a distinct live value
    // occupy the false arm, which the native CMOV recipe prepares first.
    for wide in [false, true] {
        for test in [false, true] {
            for condition in 0..14 {
                for (taken, other, destination) in [(0, 1, 4), (2, 0, 1), (1, 2, 0), (2, 2, 4)] {
                    let sf = u32::from(wide) << 31;
                    let compare = sf | if test { 0x6a01001f } else { 0x6b01001f };
                    let select = sf
                        | 0x1a800000
                        | (other << 16)
                        | (condition << 12)
                        | (taken << 5)
                        | destination;
                    // The final ADD keeps the original compare inputs live
                    // beyond the select when it writes a distinct destination.
                    let words = [compare, select, 0x8b01000a];
                    let memory = memory(&words);
                    for tier in TIERS {
                        let engine = tier_engine(memory.clone(), tier, false);
                        for (left, right) in [
                            (0, 0),
                            (u64::MAX, 1),
                            (0x8000000080000000, 0x7fffffff7fffffff),
                            (0x1234567800000000, 0x87654321ffffffff),
                        ] {
                            let mut initial = lane_move_state();
                            initial.registers.x[0] = left;
                            initial.registers.x[1] = right;
                            initial.registers.x[2] = 0xfedcba9887654321;
                            let mut expected = initial.clone();
                            for word in words {
                                let result = DecodedInstruction::decode(ExecutionMode::A64, word)
                                    .unwrap()
                                    .execute(
                                        &mut expected,
                                        memory.as_ref(),
                                        SystemRegisters::default(),
                                    )
                                    .unwrap();
                                assert!(result.event.is_none());
                            }
                            let mut context =
                                ExecutionContext::with_control(Default::default(), initial);
                            let exit = run(&engine, memory.as_ref(), &mut context);
                            assert!(
                                matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, word: 0 }) if address == expected.pc),
                                "{tier:?}: {exit:?}"
                            );
                            assert_eq!(
                                context.state, expected,
                                "wide={wide}/test={test}/cond={condition}/arms={taken},{other}/d={destination}/{tier:?}"
                            );
                        }
                        engine.shutdown();
                    }
                }
            }
        }
    }
}

#[test]
fn multiply_add_preserves_immediate_boundary_values() {
    use jinnxd_cpu::guest::{DecodedInstruction, GuestEvent};

    for value in [
        0,
        0x7fffffff,
        0x80000000,
        0xffffffff,
        0xffffffff80000000,
        u64::MAX,
        0x8000000000000000,
        0x100000000,
    ] {
        for wide in [false, true] {
            // Materialize X7's complete value before MUL W8/X8,X0,X7.
            // Both ADD inputs remain live in later results.
            let words = [
                0xd2800007 | (((value & 0xffff) as u32) << 5),
                0xf2a00007 | ((((value >> 16) & 0xffff) as u32) << 5),
                0xf2c00007 | ((((value >> 32) & 0xffff) as u32) << 5),
                0xf2e00007 | ((((value >> 48) & 0xffff) as u32) << 5),
                (u32::from(wide) << 31) | 0x1b077c08,
                0x8b080029,
                0x8b01000a,
                0x8b07010b,
            ];
            let memory = memory(&words);
            for tier in TIERS {
                let engine = tier_engine(memory.clone(), tier, false);
                for left in [0, 0xffffffffffffffff, 0x1234567887654321] {
                    let mut initial = lane_move_state();
                    initial.registers.x[0] = left;
                    initial.registers.x[1] = 0xfedcba9876543210;
                    let mut expected = initial.clone();
                    for word in words {
                        let result = DecodedInstruction::decode(ExecutionMode::A64, word)
                            .unwrap()
                            .execute(&mut expected, memory.as_ref(), SystemRegisters::default())
                            .unwrap();
                        assert!(result.event.is_none());
                    }
                    let mut context = ExecutionContext::with_control(Default::default(), initial);
                    let exit = run(&engine, memory.as_ref(), &mut context);
                    assert!(
                        matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, word: 0 }) if address == expected.pc),
                        "{tier:?}: {exit:?}"
                    );
                    assert_eq!(context.state, expected, "{value:016x}/{wide}/{tier:?}");
                }
                engine.shutdown();
            }
        }
    }
}

#[test]
fn native_accesses_preserve_short_displacements() {
    use jinnxd_cpu::guest::{DecodedInstruction, GuestEvent};

    for displacement in [-129i32, -128, 127, 128] {
        let immediate = ((displacement as u32) & 0x1ff) << 12;
        // LDUR/STUR X0 and Q2 use the same unaligned source/destination range.
        let words = [
            0xf8400020 | immediate,
            0xf8000040 | immediate,
            0x3cc00022 | immediate,
            0x3c800042 | immediate,
        ];
        let memory = memory(&words);
        let source = (PAGE_SIZE + 0x600).wrapping_add_signed(i64::from(displacement));
        let destination = (PAGE_SIZE + 0xa00).wrapping_add_signed(i64::from(displacement));
        let bytes: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(17) ^ 0xa5);
        memory.write(source, &bytes).unwrap();
        let mut initial = lane_move_state();
        initial.registers.x[1] = PAGE_SIZE + 0x600;
        initial.registers.x[2] = PAGE_SIZE + 0xa00;
        let mut expected = initial.clone();
        for word in words {
            let result = DecodedInstruction::decode(ExecutionMode::A64, word)
                .unwrap()
                .execute(&mut expected, memory.as_ref(), SystemRegisters::default())
                .unwrap();
            assert!(result.event.is_none());
        }
        let mut stored = [0; 16];
        memory.read(destination, &mut stored).unwrap();
        assert_eq!(stored, bytes);
        for tier in TIERS {
            memory.write(destination, &[0; 16]).unwrap();
            let engine = tier_engine(memory.clone(), tier, false);
            let mut context = ExecutionContext::with_control(Default::default(), initial.clone());
            let exit = run(&engine, memory.as_ref(), &mut context);
            assert!(
                matches!(exit, ExecutionExit::Event(GuestEvent::Undefined { address, word: 0 }) if address == expected.pc),
                "{tier:?}: {exit:?}"
            );
            assert_eq!(context.state, expected, "{displacement}/{tier:?}");
            memory.read(destination, &mut stored).unwrap();
            assert_eq!(stored, bytes, "{displacement}/{tier:?}");
            engine.shutdown();
        }
    }
}
