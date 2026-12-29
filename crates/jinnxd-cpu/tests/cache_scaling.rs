#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
//! Invalidation should retain unrelated native code without copying cache keys.
use jinnxd_cpu as cpu;
use jinnxd_cpu::{
    dispatch::lifecycle::*,
    guest::{GuestState, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
#[path = "support/raw_execution.rs"]
mod raw_execution;
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
struct CountingAllocator;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: Ownership and allocation layouts pass unchanged to System.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
#[test]
fn nonoverlap_invalidation_allocates_nothing_per_native_entry() {
    for count in [256, 512, 1024] {
        let mut memory =
            GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
        memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
        for index in 0..count {
            memory
                .write(PAGE_SIZE + index * 4, &0xd4000001u32.to_le_bytes())
                .unwrap();
        }
        let memory = Arc::new(memory);
        let run = |engine: &CpuEngine, pc: u64| {
            let mut context = ExecutionContext::with_control(
                Default::default(),
                GuestState {
                    pc,
                    ..Default::default()
                },
            );
            let exit = raw_execution::run_native(
                engine,
                &mut context,
                memory.as_ref(),
                &SystemRegisters::default(),
            );
            assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
        };
        let engine = CpuEngine::new(
            memory.clone(),
            Arc::new(OptimizingProvider::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        );
        for index in 0..count {
            run(&engine, PAGE_SIZE + index * 4);
        }
        assert_eq!(engine.cached_count(), count as usize);
        ALLOCATIONS.store(0, Ordering::Relaxed);
        TRACK.store(true, Ordering::SeqCst);
        engine.invalidate(1 << 30, 4);
        TRACK.store(false, Ordering::SeqCst);
        assert_eq!(
            ALLOCATIONS.load(Ordering::Relaxed),
            0,
            "unrelated invalidation allocated at {count} retained entries"
        );
        assert_eq!(engine.cached_count(), count as usize);
        run(&engine, PAGE_SIZE);
        engine.shutdown();
    }
}
