#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
use jinnxd_cpu as cpu;
use jinnxd_cpu::{
    a64::A64State,
    dispatch::lifecycle::{
        CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
    },
    guest::{GuestState, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
#[path = "support/raw_execution.rs"]
mod raw_execution;
use jinnxd_memory::{GuestAddressSpace, GuestBacking};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

struct CountingAllocator;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: Allocation ownership and layouts are passed unchanged to System.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(pointer, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn native_fp_and_vector_memory_execution_allocates_nothing() {
    let mut state = A64State::default();
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x2000).unwrap(), 39).unwrap();
    memory.map(0x1000, 0, 0x1000).unwrap();
    memory.map(0x4000, 0x1000, 0x1000).unwrap();
    for (i, word) in [
        0x1e204020u32,
        0x3d800040,
        0x3dc00043,
        0x9eaf007f,
        0xd4200000,
    ]
    .iter()
    .enumerate()
    {
        memory
            .write(0x1000 + i as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    state.x[2] = 0x4003;
    state.v[1] = [0xfff012347f812345, 0x8877665544332211];
    let memory = Arc::new(memory);
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut context = ExecutionContext::with_control(
        Default::default(),
        GuestState {
            registers: state,
            ..Default::default()
        },
    );
    let run = |context: &mut ExecutionContext| {
        context.state.pc = 0x1000;
        let exit = raw_execution::run_native(
            &engine,
            context,
            memory.as_ref(),
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
    };
    run(&mut context);
    TRACK.store(true, Ordering::SeqCst);
    for _ in 0..1000 {
        run(&mut context);
    }
    TRACK.store(false, Ordering::SeqCst);
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0);
    let state = &context.state.registers;
    assert_eq!(state.v[3], state.v[0]);
    assert_eq!(state.v[31][1], state.x[3]);
}
