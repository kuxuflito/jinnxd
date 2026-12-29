#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
//! The precompile pass through the first guest thread's real entry.
use jinnxd_cpu as cpu;
#[path = "support/persistence.rs"]
mod persistence_support;
use persistence_support::Cache;
#[path = "support/raw_execution.rs"]
mod raw_execution;

use jinnxd_cpu::{
    dispatch::{lifecycle::*, load_state::PtcLoadingState},
    guest::{ExecutionMode, GuestEvent, SystemRegisters},
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, PAGE_SIZE};
use std::sync::{Arc, Mutex};

fn memory(words: &[(u64, u32)]) -> Arc<GuestAddressSpace> {
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for &(at, word) in words {
        memory.write(at, &word.to_le_bytes()).unwrap();
    }
    Arc::new(memory)
}
fn dormant(memory: &Arc<GuestAddressSpace>) -> CpuEngine {
    dormant_for(memory, ProcessArchitecture::Aarch64)
}
fn dormant_for(memory: &Arc<GuestAddressSpace>, architecture: ProcessArchitecture) -> CpuEngine {
    CpuEngine::native_dormant(
        memory.clone(),
        architecture,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    )
    .unwrap()
}
/// Requests the pass and enters the first guest thread at `entry`. The front
/// end answers Precompiled by terminating the thread, an interrupt the
/// waiting thread services. Returns the units the pass reported.
fn precompile(
    engine: &CpuEngine,
    memory: &dyn GuestMemory,
    entry: u64,
    mode: ExecutionMode,
    stopped: bool,
) -> usize {
    engine.request_precompile();
    let control = Arc::<ExecutionControl>::default();
    let mut context = ExecutionContext::with_control(control.clone(), Default::default());
    context.state.pc = entry;
    context.state.mode = mode;
    if stopped {
        control.stop();
    }
    let reported = Arc::new(Mutex::new(None));
    let units = reported.clone();
    let _subscription = engine
        .load_state()
        .subscribe(Arc::new(move |state, current, _| {
            if state == PtcLoadingState::Precompiled {
                *units.lock().unwrap() = Some(current);
                control.request_interrupt();
            }
        }));
    let exit = raw_execution::run_native(engine, &mut context, memory, &SystemRegisters::default());
    if stopped {
        assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    } else {
        assert!(matches!(exit, ExecutionExit::Interrupted), "{exit:?}");
    }
    reported
        .lock()
        .unwrap()
        .take()
        .expect("the pass reports Precompiled")
}

#[test]
fn first_guest_stores_title_and_second_pass_reuses_it() {
    // BL 0x1020; STR X0,[X1]; SVC; ...; 0x1020: ADD X0,X0,#1; RET.
    let memory = memory(&[
        (0x1000, 0x94000008),
        (0x1004, 0xf9000020),
        (0x1008, 0xd4000001),
        (0x1020, 0x91000400),
        (0x1024, 0xd65f03c0),
    ]);
    let cache = Cache::new("precompile_reuse");
    let (cold, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..PAGE_SIZE + 0x100);
    cold.register_text_range(PAGE_SIZE, 0x100);
    assert!(precompile(&cold, &*memory, PAGE_SIZE, ExecutionMode::A64, false) >= 2);
    // The guest never ran: its store did not happen and nothing was published.
    let mut stored = [0; 8];
    memory.read(0x1800, &mut stored).unwrap();
    assert_eq!(stored, [0; 8]);
    assert_eq!(cold.cached_count(), 0);
    persistence.close().unwrap();
    drop(persistence);
    drop(cold);

    let (warm, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..PAGE_SIZE + 0x100);
    warm.register_text_range(PAGE_SIZE, 0x100);
    assert_eq!(
        precompile(&warm, &*memory, PAGE_SIZE, ExecutionMode::A64, false),
        0
    );
    persistence.close().unwrap();
    drop(persistence);
    drop(warm);

    let (run, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..PAGE_SIZE + 0x100);
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = PAGE_SIZE;
    context.state.registers.x[0] = 41;
    context.state.registers.x[1] = 0x1800;
    assert!(matches!(
        raw_execution::run_native(&run, &mut context, &*memory, &SystemRegisters::default()),
        ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
    ));
    memory.read(0x1800, &mut stored).unwrap();
    assert_eq!(u64::from_le_bytes(stored), 42);
    persistence.close().unwrap();
}

#[test]
fn the_pass_seeds_only_from_registered_text() {
    // The code region holds data after the image's text; a call-shaped data
    // word there is not a seed.
    let memory = memory(&[
        (0x1000, 0xd4000001),
        (0x1040, 0xd4000001),
        (0x1800, 0x97fffe10), // BL 0x1040
    ]);
    let cache = Cache::new("precompile_text_only");
    let (engine, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..2 * PAGE_SIZE);
    engine.register_text_range(PAGE_SIZE, 0x100);
    assert_eq!(
        precompile(&engine, &*memory, PAGE_SIZE, ExecutionMode::A64, false),
        1
    );
    persistence.close().unwrap();
}

#[test]
fn cache_activity_distinguishes_restore_from_demand_miss() {
    let memory = memory(&[(0x1000, 0xd4000001)]);
    assert!(!dormant(&memory).enable_cache_activity());
    let cache = Cache::new("cache_activity");
    for (restored, compiled) in [(0, 1), (1, 0)] {
        let (engine, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..2 * PAGE_SIZE);
        assert!(engine.enable_cache_activity());
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = PAGE_SIZE;
        assert!(matches!(
            raw_execution::run_native(&engine, &mut context, &*memory, &SystemRegisters::default()),
            ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
        ));
        persistence.close().unwrap();
        let activity = engine.cache_activity().unwrap();
        assert_eq!(activity.restored, restored);
        assert_eq!(activity.demand_misses, compiled);
        assert_eq!(activity.demand_compiles, compiled);
        assert_eq!(activity.startup_compiles, 0);
    }
}

#[test]
fn a_renamed_version_keeps_the_cache_of_the_same_code() {
    let mut cache = Cache::new("renamed_version");
    // The code the title runs, the version name it starts under and the units it restores.
    for (code, version, restored) in [
        (0xd4000001, "131072", 0),
        (0xd4000001, "1.1.1", 1),
        // Other code under a new name leaves the cache alone, so the old version still has it.
        (0xd4000021, "1.1.2", 0),
        (0xd4000001, "1.1.1", 1),
    ] {
        cache.rename_version(version);
        let memory = memory(&[(PAGE_SIZE, code)]);
        let (engine, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..2 * PAGE_SIZE);
        assert!(engine.enable_cache_activity());
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = PAGE_SIZE;
        assert!(matches!(
            raw_execution::run_native(&engine, &mut context, &*memory, &SystemRegisters::default()),
            ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
        ));
        persistence.close().unwrap();
        assert_eq!(
            engine.cache_activity().unwrap().restored,
            restored,
            "{version}"
        );
    }
}

#[test]
fn refused_and_stopped_passes_store_nothing() {
    let memory = memory(&[(0x1000, 0xd4000001)]);
    // Without a registered cache.
    let engine = dormant(&memory);
    engine.prepare_code_range(PAGE_SIZE, 0x100).unwrap();
    engine.register_text_range(PAGE_SIZE, 0x100);
    assert_eq!(
        precompile(&engine, &*memory, PAGE_SIZE, ExecutionMode::A64, false),
        0
    );
    engine.shutdown();
    let cache = Cache::new("precompile_refusals");
    for (text, architecture, mode, stopped) in [
        (
            false,
            ProcessArchitecture::Aarch64,
            ExecutionMode::A64,
            false,
        ),
        (
            true,
            ProcessArchitecture::Aarch32,
            ExecutionMode::Arm,
            false,
        ),
        (true, ProcessArchitecture::Aarch64, ExecutionMode::A64, true),
    ] {
        let (engine, mut persistence) = cache.start(
            dormant_for(&memory, architecture),
            PAGE_SIZE..PAGE_SIZE + 0x100,
        );
        if text {
            engine.register_text_range(PAGE_SIZE, 0x100);
        }
        assert_eq!(precompile(&engine, &*memory, PAGE_SIZE, mode, stopped), 0);
        persistence.close().unwrap();
        assert!(!cache.paths.native.exists());
    }
}

#[test]
fn startup_rebuilds_missing_profiles_before_discovery() {
    let memory = memory(&[(0x1000, 0xd4000001)]);
    let cache = Cache::new("precompile_profile_order");
    let (cold, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..2 * PAGE_SIZE);
    let mut recorded = ExecutionContext::with_control(Default::default(), Default::default());
    recorded.state.pc = PAGE_SIZE;
    assert!(matches!(
        raw_execution::run_native(&cold, &mut recorded, &*memory, &SystemRegisters::default()),
        ExecutionExit::Event(GuestEvent::SupervisorCall {
            address: PAGE_SIZE,
            ..
        })
    ));
    persistence.close().unwrap();
    drop(persistence);
    drop(cold);
    std::fs::remove_file(&cache.paths.native).unwrap();

    // The startup translation publishes the profiled entry, so the pass has
    // nothing left to store.
    let (prepared, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..2 * PAGE_SIZE);
    prepared.register_text_range(PAGE_SIZE, PAGE_SIZE);
    assert_eq!(
        precompile(&prepared, &*memory, PAGE_SIZE, ExecutionMode::A64, false),
        0
    );
    assert_eq!(prepared.cached_count(), 1);
    persistence.close().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn unarmed_call_flags_refuse_static_and_runtime_stores() {
    const CHILD: &str = "JINNXD_TEST_PRECOMPILE_UNARMED";
    if std::env::var_os(CHILD).is_none() {
        for checks in ["0", "1"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "unarmed_call_flags_refuse_static_and_runtime_stores",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("JINNXD_CPU_CALL_FLAGS", "1")
                .env("JINNXD_CPU_CALL_FLAGS_CHECKS", checks)
                .env("JINNXD_CPU_PACKED_NZCV", "1")
                .status()
                .unwrap();
            assert!(status.success(), "call flag mode {checks}");
        }
        return;
    }
    use jinnxd_cpu::dispatch::call_flags::{Configuration, session};
    let proof = session();
    assert!(matches!(
        proof.configuration(),
        Configuration::Audit | Configuration::Unchecked
    ));
    // BL 0x1020; MRS X1,NZCV; SVC; ...; 0x1020: ADD X0,X0,#1; RET.
    let words = [
        (0x1000, 0x94000008),
        (0x1004, 0xd53b4201),
        (0x1008, 0xd4000001),
        (0x1020, 0x91000400),
        (0x1024, 0xd65f03c0),
    ];
    let memory = memory(&words);
    let cache = Cache::new("precompile_unarmed_call_flags");
    let (prepared, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..2 * PAGE_SIZE);
    prepared.register_text_range(PAGE_SIZE, PAGE_SIZE);
    assert_eq!(
        precompile(&prepared, &*memory, PAGE_SIZE, ExecutionMode::A64, false),
        0
    );
    assert!(!proof.active());
    persistence.close().unwrap();
    drop(persistence);
    drop(prepared);
    assert!(!cache.paths.native.exists());

    let (runtime, mut persistence) = cache.start(dormant(&memory), PAGE_SIZE..2 * PAGE_SIZE);
    let mut execution = ExecutionContext::with_control(Default::default(), Default::default());
    execution.state.pc = PAGE_SIZE;
    assert!(matches!(
        raw_execution::run_native(&runtime, &mut execution, &*memory, &SystemRegisters::default()),
        ExecutionExit::Event(GuestEvent::SupervisorCall { address, .. }) if address == PAGE_SIZE + 8
    ));
    persistence.close().unwrap();
    assert!(!cache.paths.native.exists());
}
