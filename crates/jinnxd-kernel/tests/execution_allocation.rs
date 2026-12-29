#[path = "support/process.rs"]
mod process;
use jinnxd_cpu as cpu;
use jinnxd_cpu::{
    dispatch::lifecycle::{
        CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
    },
    guest::SystemRegisters,
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::GuestMemory;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

#[path = "../../jinnxd-cpu/tests/support/raw_execution.rs"]
mod raw_execution;

#[path = "support/executable.rs"]
mod executable;

struct CountingAllocator;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: System receives the caller's allocation layouts and owns each result.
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
fn warm_execution_and_permission_checks_allocate_nothing() {
    // LDR X0,[X1]; ADD X0,X0,#1; STR X0,[X2]; BRK #0.
    let (_registry, process) = process::create(executable::input(&[executable::image(
        false,
        &[0xf9400020, 0x91000400, 0xf9000040, 0xd4200000],
    )]));
    let base = process.entrypoint();
    let engine = CpuEngine::new(
        process.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.registers.x[1] = base + 0x2000;
    context.state.registers.x[2] = base + 0x4000;
    let run = |context: &mut ExecutionContext| {
        context.state.pc = base + 0x80;
        let exit = raw_execution::run_native(
            &engine,
            context,
            process.as_ref(),
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
    };
    run(&mut context);
    TRACK.store(true, Ordering::SeqCst);
    for _ in 0..2500 {
        run(&mut context);
    }
    TRACK.store(false, Ordering::SeqCst);
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0);
    assert_eq!(context.state.registers.x[0], 36);
    let mut bytes = [0; 8];
    process.read(base + 0x4000, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 36);
}
