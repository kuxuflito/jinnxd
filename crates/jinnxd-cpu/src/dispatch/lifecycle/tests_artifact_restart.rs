use crate as cpu;
#[path = "../../../tests/support/compiler.rs"]
mod compiler_support;
use super::*;
use crate::persistence_test_support::Cache;
use compiler_support::{Observe, context, engine};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
#[test]
fn expanded_optimized_capture_restarts_with_its_profile() {
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new((PAGE_SIZE * 2) as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE * 2).unwrap();
    for index in 0..1400 {
        memory
            .write(PAGE_SIZE + index * 4, &0x91000400_u32.to_le_bytes())
            .unwrap();
    }
    memory
        .write(PAGE_SIZE + 5600, &0xd4200020_u32.to_le_bytes())
        .unwrap();
    let memory = Arc::new(memory);
    let cold_provider = Arc::new(Observe::default());
    let cold = CpuEngine::new(
        memory.clone(),
        cold_provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            translate_ahead: false,
            ..Default::default()
        },
    );
    let cache = Cache::new("expanded_optimized_capture_restarts_with_its_profile");
    let (cold, mut persistence) = cache.start(cold, PAGE_SIZE..PAGE_SIZE * 3);

    cold.prepare_code_range(PAGE_SIZE, PAGE_SIZE * 2).unwrap();
    let run = |engine: &CpuEngine| {
        let mut context = context();
        let exit = engine.run_until_interrupt_with_memory_and_system_source(
            &mut context,
            &*memory,
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
        context
    };
    let entry = |engine: &CpuEngine| {
        engine
            .profile()
            .into_iter()
            .find(|entry| entry.address == PAGE_SIZE)
    };
    let expected = run(&cold);
    // 1400 increments, then the trap at the BRK address.
    assert_eq!(expected.state.registers.x[0], 1400);
    assert_eq!(expected.state.pc, PAGE_SIZE + 5600);
    assert_eq!(entry(&cold).unwrap().tier, CompilationTier::Baseline);
    // Promotion happens on entry 101, after the initial entry above.
    for _ in 1..101 {
        assert_eq!(run(&cold).state, expected.state);
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let promoted = loop {
        if let Some(entry) = entry(&cold).filter(|entry| entry.tier == CompilationTier::Optimized) {
            break entry;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "promotion failed: {:?}",
            cold.worker_failures()
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    // The optimized capture covers the whole block, so its run translates
    // nothing else.
    let compilations = cold_provider.compilations.load(Ordering::Relaxed);
    assert_eq!(run(&cold).state, expected.state);
    assert_eq!(
        cold_provider.compilations.load(Ordering::Relaxed),
        compilations
    );
    let path = cache.paths.native.clone();
    persistence.close().unwrap();
    drop(persistence);
    cold.shutdown();
    drop(cold);
    let warm_provider = Arc::new(Observe::default());
    let warm = engine(memory.clone(), warm_provider.clone());
    warm.prepare_code_range(PAGE_SIZE, PAGE_SIZE * 2).unwrap();
    warm.load_cache(&path).unwrap();
    assert_eq!(warm.cached_count(), 0);
    assert_eq!(run(&warm).state, expected.state);
    assert_eq!(entry(&warm).unwrap(), promoted);
    assert_eq!(warm_provider.captures.load(Ordering::Relaxed), 0);
    assert_eq!(warm_provider.compilations.load(Ordering::Relaxed), 0);
    assert_eq!(warm_provider.imports.load(Ordering::Relaxed), 1);
    warm.shutdown();
    std::fs::remove_file(path).unwrap();
}
