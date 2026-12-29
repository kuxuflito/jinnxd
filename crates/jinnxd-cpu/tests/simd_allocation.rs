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
use jinnxd_memory::{GuestAddressSpace, GuestBacking};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
#[path = "support/raw_execution.rs"]
mod raw_execution;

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
fn retained_simd_and_warmed_mixed_dispatch_allocate_nothing() {
    let mut state = A64State::default();
    state.v[1] = [0x0101_0101_0101_0101; 2];
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x2000).unwrap(), 39).unwrap();
    memory.map(0x1000, 0, 0x1000).unwrap();
    memory.map(0x4000, 0x1000, 0x1000).unwrap();
    for (i, word) in [
        0x3dc00043u32, // LDR Q3, [X2]
        0x6e211c64,    // EOR V4.16B, V3.16B, V1.16B
        0x0e218485,    // ADD V5.8B, V4.8B, V1.8B
        0x6e1f04a5,    // INS V5.B[15], V5.B[0]
        0x0e1f3ca7,    // UMOV W7, V5.B[15]
        0x4e011cef,    // INS V15.B[0], W7
        0x3d800445,    // STR Q5, [X2, #16]
        0x910004c6,    // ADD X6, X6, #1
        0xd4200000,    // BRK #0
    ]
    .iter()
    .enumerate()
    {
        memory
            .write(0x1000 + i as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    memory.fill(0x4003, 16, 0x33).unwrap();
    state.x[2] = 0x4003;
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
    for _ in 0..1999 {
        run(&mut context);
    }
    TRACK.store(false, Ordering::SeqCst);
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0);
    assert_eq!(context.state.pc, 0x1000 + 32);
    let state = &context.state.registers;
    assert_eq!(state.v[5], [0x3333_3333_3333_3333, 0x3300_0000_0000_0000]);
    assert_eq!(state.v[15], [0x33, 0]);
    assert_eq!(state.x[7], 0x33);
    assert_eq!(state.x[6], 2000);
    let mut bytes = [0; 16];
    memory.read(0x4013, &mut bytes).unwrap();
    assert_eq!(
        bytes,
        [
            0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0, 0, 0, 0, 0, 0, 0, 0x33
        ]
    );
}
