#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
use jinnxd_cpu as cpu;
#[path = "support/persistence.rs"]
mod persistence_support;
#[path = "support/raw_execution.rs"]
mod raw_execution;
use jinnxd_memory as memory_api;
use persistence_support::Cache;
#[path = "../../jinnxd-memory/tests/support/native_memory.rs"]
mod native_memory;

use jinnxd_cpu::{
    dispatch::{
        lifecycle::{CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture},
        provider::{CaptureError, CompilationTier, CompileProvider},
    },
    guest::{
        ExecutionMode, GuestEvent, GuestState, NativeSystemRegisterSource, NativeSystemRegisters,
        SystemRegisterSource,
    },
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{
    GuestBacking, GuestMemory, GuestMemoryError, MemoryTracker, NativeMemoryView, RegionFlags,
};
use native_memory::NativeMemory;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
struct Memory {
    mapping: Arc<NativeMemory>,
    calls: AtomicUsize,
}
impl GuestMemory for Memory {
    fn native_view(&self) -> Option<NativeMemoryView> {
        self.mapping.native_view()
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.mapping.read(address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.mapping.write(address, input)
    }
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.mapping.atomic_read(address, bytes)
    }
    fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.mapping
            .compare_exchange(address, bytes, expected, value)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        self.mapping.fetch_word(address)
    }
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        self.mapping.mapped_size(address, maximum)
    }
}
// Engines over native memory reserve the sparse function table, one fill view per 4 MiB of a 1 TiB
// block (about 262,144 host mappings). Tests hold this lease so a parallel run stays under the
// host's vm.max_map_count.
static SPARSE_TABLES: Mutex<()> = Mutex::new(());
fn sparse_table_lease() -> std::sync::MutexGuard<'static, ()> {
    SPARSE_TABLES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
struct Clock;
// SAFETY: Both callbacks return integer constants, cannot panic or retain data,
// and do not depend on or modify FP control. Production clocks admit this path.
unsafe impl NativeSystemRegisterSource for Clock {}
impl SystemRegisterSource for Clock {
    fn native_source(&self) -> Option<NativeSystemRegisters<'_>> {
        Some(NativeSystemRegisters::new(self))
    }
    fn counter(&self) -> u64 {
        0
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
}
fn memory(words: &[u32]) -> (Arc<Memory>, GuestBacking) {
    let backing = GuestBacking::new(0x3000).unwrap();
    for (i, word) in words.iter().enumerate() {
        backing.write((i * 4) as u64, &word.to_le_bytes()).unwrap();
    }
    let mut space = native_memory::space(backing.clone(), 0x10000).unwrap();
    space.map(0x1000, 0, 0x3000).unwrap();
    let tracker = MemoryTracker::new(0, 0x10000).unwrap();
    tracker.notify_map(0x1000, 0x3000).unwrap();
    let mapping = Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe { NativeMemory::register(tracker, Arc::new(Mutex::new(space))) }.unwrap(),
    );
    (
        Arc::new(Memory {
            mapping,
            calls: AtomicUsize::new(0),
        }),
        backing,
    )
}
#[test]
fn scalar_transfers_keep_allocations_and_skip_checked_calls() {
    let _sparse_table = sparse_table_lease();
    // ADD X5,X5,#1; LDR X0,[X1]; ADD X0,X0,#1; STR X0,[X1,#8]; SVC.
    let (memory, backing) = memory(&[0x910004a5, 0xf9400020, 0x91000400, 0xf9000420, 0xd4000001]);
    backing.write(0x1000, &7u64.to_le_bytes()).unwrap();
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(
        Default::default(),
        GuestState {
            pc: 0x1000,
            mode: ExecutionMode::A64,
            ..Default::default()
        },
    );
    context.state.registers.x[1] = 0x2000;
    let exit = raw_execution::run_native(&engine, &mut context, &*memory, &Clock);
    assert!(
        matches!(
            exit,
            ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
        ),
        "{exit:?}"
    );
    assert_eq!(context.state.registers.x[0], 8);
    assert_eq!(context.state.registers.x[5], 1);
    let mut bytes = [0; 8];
    backing.read(0x1008, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 8);
    assert_eq!(memory.calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        engine.cached_count(),
        1,
        "scalar memory must stay in its native unit"
    );
    let provider = OptimizingProvider::default();
    for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
        let captured = provider
            .capture_for_tier(&*memory, 0x1000, ExecutionMode::A64, 64, tier)
            .unwrap();
        // Discovery also retains the undefined continuation word after SVC.
        assert_eq!(captured.request.bytes.len(), 24, "{tier:?}");
        assert_eq!(captured.request.instruction_count, 64);
        let code = provider.compile(&captured, tier).unwrap();
        assert!(
            code.successors().is_empty(),
            "no continuation at an ordinary load/store"
        );
    }
    let (other, _) = self::memory(&[0xd4000001]);
    let exit = raw_execution::run_native(&engine, &mut context, &*other, &Clock);
    assert!(matches!(exit, ExecutionExit::Compile(error) if error.0.contains("memory owner")));
}

#[test]
fn a_fill_that_reaches_an_unreadable_word_fails_the_translation() {
    let _sparse_table = sparse_table_lease();
    struct FetchHole(Arc<Memory>);
    impl GuestMemory for FetchHole {
        fn native_view(&self) -> Option<NativeMemoryView> {
            self.0.native_view()
        }
        fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
            self.0.read(address, output)
        }
        fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
            self.0.write(address, input)
        }
        fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
            if address == 0x1008 {
                return Err(GuestMemoryError::Unmapped { address });
            }
            self.0.fetch_word(address)
        }
    }
    // LDR; ADD; then a word that cannot be fetched. Filling the block fails on that word, so
    // nothing of the block is translated.
    let (memory, backing) = memory(&[0xf9400020, 0x91000400, 0xd4000001]);
    backing.write(0x1000, &7u64.to_le_bytes()).unwrap();
    let memory = Arc::new(FetchHole(memory));
    let provider = OptimizingProvider::default();
    for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
        assert!(matches!(
            provider.capture_for_tier(&*memory, 0x1000, ExecutionMode::A64, 64, tier),
            Err(CaptureError::Fetch {
                address: 0x1008,
                ..
            })
        ));
    }
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut execution = ExecutionContext::with_control(Default::default(), Default::default());
    execution.state.pc = 0x1000;
    execution.state.registers.x[1] = 0x2000;
    let exit = raw_execution::run_native(&engine, &mut execution, &*memory, &Clock);
    assert!(matches!(
        exit,
        ExecutionExit::Fetch {
            address: 0x1008,
            ..
        }
    ));
    assert_eq!(
        (execution.state.pc, execution.state.registers.x[0]),
        (0x1000, 0)
    );
}

#[test]
fn a_not_implemented_form_fails_the_translation_that_emits_it() {
    let _sparse_table = sparse_table_lease();
    // LDR; ADD; MRS of a system register with no implementation. The decoder fills past it;
    // emitting it fails the whole translation.
    let (memory, backing) = memory(&[0xf9400020, 0x91000400, 0xd53bd080, 0xd4000001]);
    backing.write(0x1000, &7u64.to_le_bytes()).unwrap();
    let provider = OptimizingProvider::default();
    for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
        let captured = provider
            .capture_for_tier(&*memory, 0x1000, ExecutionMode::A64, 64, tier)
            .unwrap();
        assert_eq!(captured.request.bytes.len(), 20);
        assert!(provider.compile(&captured, tier).is_err());
    }
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut execution = ExecutionContext::with_control(Default::default(), Default::default());
    execution.state.pc = 0x1000;
    execution.state.registers.x[1] = 0x2000;
    let exit = raw_execution::run_native(&engine, &mut execution, &*memory, &Clock);
    assert!(matches!(exit, ExecutionExit::Compile(_)));
    assert_eq!(
        (execution.state.pc, execution.state.registers.x[0]),
        (0x1000, 0)
    );
}

#[test]
fn readback_retries_load_before_inline_suffix() {
    let _sparse_table = sparse_table_lease();
    let (memory, backing) = memory(&[0x910004a5, 0xf9400020, 0x91000400, 0xf9000420, 0xd4000001]);
    let handle = memory
        .mapping
        .tracker
        .begin_tracking(0x2000, 0x1000, 0, RegionFlags::NONE)
        .unwrap();
    let callbacks = Arc::new(AtomicUsize::new(0));
    handle
        .register_action(Some(Arc::new({
            let backing = backing.clone();
            let callbacks = callbacks.clone();
            move |_, _| {
                callbacks.fetch_add(1, Ordering::Relaxed);
                backing.write(0x1000, &41u64.to_le_bytes()).unwrap();
            }
        })))
        .unwrap();
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = 0x1000;
    context.state.registers.x[1] = 0x2000;
    context.state.registers.x[2] = 0x9000;
    let exit = raw_execution::run_native(&engine, &mut context, &*memory, &Clock);
    assert!(
        matches!(
            exit,
            ExecutionExit::Event(GuestEvent::SupervisorCall {
                address: 0x1010,
                immediate: 0
            })
        ),
        "{exit:?}"
    );
    assert_eq!(callbacks.load(Ordering::Relaxed), 1);
    let mut bytes = [0; 8];
    backing.read(0x1008, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 42);
    assert_eq!(memory.calls.load(Ordering::Relaxed), 0);
}

#[test]
fn same_pc_retry_preserves_scalar_vector_flags_and_fp_controls() {
    let _sparse_table = sparse_table_lease();
    // Keep computed scalar and vector values live across the protected read.
    // ADD X5; ADD V3.16B,V1,V2; LDR X0; ADD V4.16B,V3,V5;
    // ADD X6,X5,X7; SVC.
    let (memory, backing) = memory(&[
        0x910004a5, 0x4e228423, 0xf9400020, 0x4e258464, 0x8b0700a6, 0xd4000001,
    ]);
    let handle = memory
        .mapping
        .tracker
        .begin_tracking(0x2000, 0x1000, 0, RegionFlags::NONE)
        .unwrap();
    let callbacks = Arc::new(AtomicUsize::new(0));
    handle
        .register_action(Some(Arc::new({
            let backing = backing.clone();
            let callbacks = callbacks.clone();
            move |_, _| {
                callbacks.fetch_add(1, Ordering::Relaxed);
                backing
                    .write(0x1000, &0x123456789abcdef0u64.to_le_bytes())
                    .unwrap();
            }
        })))
        .unwrap();
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            hottest_promotion: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = 0x1000;
    for (index, value) in context.state.registers.x.iter_mut().enumerate() {
        *value = 0xaaaa000000000000 | index as u64;
    }
    context.state.registers.x[1] = 0x2000;
    for (index, value) in context.state.registers.v.iter_mut().enumerate() {
        *value = [
            0x1122334455667700 | index as u64,
            0x8877665544332200 | index as u64,
        ];
    }
    context
        .state
        .registers
        .set_nzcv(jinnxd_cpu::a64::Nzcv::from_bits(0xa0000000));
    context.state.registers.set_fpcr(1 << 22);
    let mut expected = context.state.clone();
    expected.pc = 0x1018;
    expected.registers.x[0] = 0x123456789abcdef0;
    expected.registers.x[5] = expected.registers.x[5].wrapping_add(1);
    expected.registers.x[6] = expected.registers.x[5].wrapping_add(expected.registers.x[7]);
    for (destination, left, right) in [(3, 1, 2), (4, 3, 5)] {
        for lane in 0..2 {
            let a = expected.registers.v[left][lane].to_le_bytes();
            let b = expected.registers.v[right][lane].to_le_bytes();
            expected.registers.v[destination][lane] =
                u64::from_le_bytes(std::array::from_fn(|i| a[i].wrapping_add(b[i])));
        }
    }
    let exit = raw_execution::run_native(&engine, &mut context, &*memory, &Clock);
    assert!(
        matches!(
            exit,
            ExecutionExit::Event(GuestEvent::SupervisorCall {
                address: 0x1014,
                immediate: 0
            })
        ),
        "{exit:?}"
    );
    assert_eq!(context.state, expected);
    assert_eq!(callbacks.load(Ordering::Relaxed), 1);
    assert_eq!(memory.calls.load(Ordering::Relaxed), 0);
}

#[test]
fn exclusive_stores_cannot_reuse_the_loaded_reservation() {
    let _sparse_table = sparse_table_lease();
    for (load, store, bytes) in [
        (0xc85f7c20, 0xc8037c20, 8usize),
        (0xc87f0820, 0xc8230820, 16),
    ] {
        let first_store = (store & !(31 << 16)) | (4 << 16);
        let (memory, backing) = memory(&[load, first_store, store, 0xd4000001]);
        let initial = 7u128 | (11u128 << 64);
        backing.write(0x1000, &initial.to_le_bytes()).unwrap();
        let engine = CpuEngine::native(
            memory.clone(),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = 0x1000;
        context.state.registers.x[1] = 0x2000;
        let exit = raw_execution::run_native(&engine, &mut context, &*memory, &Clock);
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
        assert_eq!(context.state.registers.x[0], 7);
        // Both stores use the loaded bytes; only the first has a reservation.
        assert_eq!(context.state.registers.x[4], 0);
        assert_eq!(context.state.registers.x[3], 1);
        let mut output = [0; 16];
        backing.read(0x1000, &mut output[..bytes]).unwrap();
        assert_eq!(
            u128::from_le_bytes(output),
            if bytes == 16 { initial } else { 7 }
        );
        // 16-byte pairs use the checked helper: the load and the reserved
        // store each call it once.
        assert_eq!(
            memory.calls.load(Ordering::Relaxed),
            if bytes == 16 { 2 } else { 0 }
        );
    }
}
#[test]
fn a32_accesses_preserve_predication_endian_and_pc_control() {
    let _sparse_table = sparse_table_lease();
    for big_endian in [false, true] {
        // LDREQ R3,[R2] is skipped; LDR R0,[R1]; ADD R0,#1; STR R0,[R1,#4];
        // SVC; BX LR ends the block after the call.
        let (memory, backing) = memory(&[
            0x05923000, 0xe5910000, 0xe2800001, 0xe5810004, 0xef000000, 0xe12fff1e,
        ]);
        let initial = if big_endian {
            7u32.to_be_bytes()
        } else {
            7u32.to_le_bytes()
        };
        backing.write(0x1000, &initial).unwrap();
        let engine = CpuEngine::native(
            memory.clone(),
            ProcessArchitecture::Aarch32,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.mode = ExecutionMode::Arm;
        context.state.pc = 0x1000;
        context.state.a32.big_endian = big_endian;
        context.state.registers.x[1] = 0x2000;
        context.state.registers.x[2] = 0x9000;
        let exit = raw_execution::run_native(&engine, &mut context, &*memory, &Clock);
        assert!(
            matches!(
                exit,
                ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
            ),
            "{exit:?}"
        );
        assert_eq!(context.state.registers.x[0], 8);
        let mut bytes = [0; 4];
        backing.read(0x1004, &mut bytes).unwrap();
        assert_eq!(
            if big_endian {
                u32::from_be_bytes(bytes)
            } else {
                u32::from_le_bytes(bytes)
            },
            8
        );
        assert_eq!(memory.calls.load(Ordering::Relaxed), 0);
    }
    // LDR PC,[R1] interworks into Thumb SVC; BX LR at 0x1010.
    let (memory, backing) = memory(&[0xe591f000, 0, 0, 0, 0x4770df00]);
    backing.write(0x1000, &0x1011u32.to_le_bytes()).unwrap();
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch32,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.mode = ExecutionMode::Arm;
    context.state.pc = 0x1000;
    context.state.registers.x[1] = 0x2000;
    let exit = raw_execution::run_native(&engine, &mut context, &*memory, &Clock);
    assert!(
        matches!(
            exit,
            ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
        ),
        "{exit:?}"
    );
    assert_eq!(context.state.mode, ExecutionMode::Thumb);
    assert_eq!(memory.calls.load(Ordering::Relaxed), 0);
}

#[test]
fn dczva_zeros_64_bytes_without_checked_transfers() {
    let _sparse_table = sparse_table_lease();
    let (memory, backing) = memory(&[0xd50b7421, 0xd4000001]);
    backing.write(0x1000, &[0x5a; 128]).unwrap();
    let engine = CpuEngine::native(
        memory.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = 0x1000;
    context.state.registers.x[1] = 0x203f;
    let exit = raw_execution::run_native(&engine, &mut context, &*memory, &Clock);
    assert!(
        matches!(
            exit,
            ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
        ),
        "{exit:?}"
    );
    let mut bytes = [0; 128];
    backing.read(0x1000, &mut bytes).unwrap();
    assert_eq!(&bytes[..0x3f], &[0x5a; 0x3f]);
    assert_eq!(&bytes[0x3f..0x7f], &[0; 64]);
    assert_eq!(bytes[0x7f], 0x5a);
    assert_eq!(memory.calls.load(Ordering::Relaxed), 0);
}

#[test]
fn cache_import_rebinds_memory_and_runs_helpers_and_retry() {
    let _sparse_table = sparse_table_lease();
    use jinnxd_cpu::{
        guest::{SemanticOptions, SystemRegisters},
        x86_64::compiler::OptimizingProvider,
    };
    // ADD X5; LDR X0; software FADD S0; STR X0; SVC.
    let words = [0x910004a5, 0xf9400020, 0x1e222820, 0xf9000420, 0xd4000001];
    let make_engine = |memory: Arc<Memory>| {
        CpuEngine::new(
            memory,
            Arc::new(OptimizingProvider::with_options(SemanticOptions {
                fast_fp: false,
                ..SemanticOptions::SSE2_FAST_FP
            })),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        )
    };
    let initial = || {
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = 0x1000;
        context.state.registers.x[1] = 0x2000;
        context.state.registers.v[1][0] = u64::from(1_f32.to_bits());
        context.state.registers.v[2][0] = u64::from(2_f32.to_bits());
        context
    };
    let system = SystemRegisters::default();
    let (cold_memory, cold_backing) = memory(&words);
    cold_backing.write(0x1000, &7_u64.to_le_bytes()).unwrap();
    let cache = Cache::new("native_memory");
    let (cold, mut persistence) = cache.start(make_engine(cold_memory.clone()), 0x1000..0x2000);
    let mut expected = initial();
    assert!(matches!(
        raw_execution::run_native(&cold, &mut expected, &*cold_memory, &system,),
        ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
    ));
    assert_eq!(expected.state.registers.v[0][0] as u32, 3_f32.to_bits());
    assert_eq!(cold_memory.calls.load(Ordering::Relaxed), 0);
    persistence.close().unwrap();
    drop(persistence);

    // Allocate the new owner while the old guest mapping is still live, so an
    // imported absolute memory-base symbol must resolve to a different mapping.
    let (warm_memory, warm_backing) = memory(&words);
    assert_ne!(
        cold_memory.native_view().unwrap().base(),
        warm_memory.native_view().unwrap().base()
    );
    warm_backing.write(0x1000, &7_u64.to_le_bytes()).unwrap();
    cold.shutdown();
    drop(cold);
    drop(cold_memory);
    drop(cold_backing);
    let warm = make_engine(warm_memory.clone());
    let (warm, _warm_persistence) = cache.start(warm, 0x1000..0x2000);
    assert_eq!(warm.cached_count(), 0);
    let tracked = warm_memory
        .mapping
        .tracker
        .begin_tracking(0x2000, 0x1000, 0, RegionFlags::NONE)
        .unwrap();
    let recoveries = Arc::new(AtomicUsize::new(0));
    tracked
        .register_action(Some(Arc::new({
            let recoveries = recoveries.clone();
            move |_, _| {
                recoveries.fetch_add(1, Ordering::Relaxed);
            }
        })))
        .unwrap();
    let mut actual = initial();
    assert!(matches!(
        raw_execution::run_native(&warm, &mut actual, &*warm_memory, &system,),
        ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
    ));
    assert_eq!(recoveries.load(Ordering::Relaxed), 1);
    assert_eq!(actual.state, expected.state);
    let mut stored = [0; 8];
    warm_backing.read(0x1008, &mut stored).unwrap();
    assert_eq!(u64::from_le_bytes(stored), 7);
    // First-call installation reads guest bytes once to validate the unit.
    // The protected imported load retries without a checked-memory helper call.
    assert_eq!(warm_memory.calls.load(Ordering::Relaxed), 1);

    let mut bounded = initial();
    let run = warm.run(&mut bounded, 2, system);
    assert!(matches!(run.exit, ExecutionExit::Budget));
    assert_eq!(
        (
            run.executed,
            bounded.state.registers.x[0],
            bounded.state.registers.x[5]
        ),
        (2, 7, 1)
    );
    warm.shutdown();
    drop(warm);
}
