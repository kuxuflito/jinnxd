//! FP execution must remain usable on hosts without native fused arithmetic.
use jinnxd_cpu::guest::{DecodedInstruction, GuestState, SemanticOptions, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

thread_local! { static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) }; }
struct CountingAllocator;
// Delegation preserves System's pointer/layout contract; the thread-local
// counter neither allocates nor changes ownership of any returned allocation.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
        unsafe { System.realloc(pointer, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn fused_and_reciprocal_fp_execute_without_allocating() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut state = GuestState::default();
    let values = [
        0, 1, 0x80000000, 0x00800000, 0x3f800001, 0x7f7fffff, 0x7f800000, 0x7f811111, 0x7fc11111,
    ];
    let doubles = [
        0,
        1,
        0x8000000000000000,
        0x0010000000000000,
        0x3ff0000000000001,
        0x7fefffffffffffff,
        0x7ff0000000000000,
        0x7ff0111111111111,
        0x7ff8111111111111,
    ];
    ALLOCATIONS.with(|count| count.set(Some(0)));
    for fast_fp in [false, true] {
        for (double, values) in [(false, &values), (true, &doubles)] {
            for fpcr in [0, 1 << 22, 2 << 22, 3 << 22, 3 << 24] {
                state.registers.set_fpcr(fpcr);
                let instruction = DecodedInstruction::decode_with_options(
                    state.mode,
                    0x1f020020 | if double { 1 << 22 } else { 0 },
                    SemanticOptions {
                        sse3: false,
                        fast_fp,
                        avx: false,
                        fma: true,
                        sse41: false,
                        f16c: false,
                        ssse3: false,
                        ..SemanticOptions::SSE2_FAST_FP
                    },
                )
                .unwrap();
                for a in values {
                    for n in values {
                        for m in values {
                            state.registers.v[0][0] = *a;
                            state.registers.v[1][0] = *n;
                            state.registers.v[2][0] = *m;
                            instruction
                                .execute(&mut state, &memory, SystemRegisters::default())
                                .unwrap();
                        }
                    }
                }
            }
        }
    }
    for fast_fp in [false, true] {
        for (double, values) in [(false, &values), (true, &doubles)] {
            for word in [0x5ea1d820, 0x7ea1d820, 0x5ea1f820, 0x5e22fc20, 0x5ea2fc20] {
                let instruction = DecodedInstruction::decode_with_options(
                    state.mode,
                    word | if double { 1 << 22 } else { 0 },
                    SemanticOptions {
                        sse3: false,
                        fast_fp,
                        avx: true,
                        fma: true,
                        sse41: true,
                        f16c: true,
                        ssse3: false,
                        ..SemanticOptions::SSE2_FAST_FP
                    },
                )
                .unwrap();
                for value in values {
                    state.registers.set_fpcr(0);
                    state.registers.v[1][0] = *value;
                    state.registers.v[2][0] = *value;
                    instruction
                        .execute(&mut state, &memory, SystemRegisters::default())
                        .unwrap();
                }
            }
        }
    }
    let count = ALLOCATIONS.with(|count| count.replace(None).unwrap());
    assert_eq!(count, 0);
}

#[test]
fn a32_vector_sign_execution_does_not_allocate() {
    use jinnxd_cpu::guest::ExecutionMode;
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut state = GuestState::default();
    state.registers.v = [[0xff8123457f812345, 0x8000000100000001]; 32];
    ALLOCATIONS.with(|count| count.set(Some(0)));
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        state.mode = mode;
        for arm in [0xf3b94704u32, 0xf3b94784, 0xf3b94744, 0xf3b947c4] {
            let word = if mode == ExecutionMode::Thumb {
                ((arm & 0x00ffffff) | 0xff000000).rotate_right(16)
            } else {
                arm
            };
            for fast_fp in [false, true] {
                let instruction = DecodedInstruction::decode_with_options(
                    mode,
                    word,
                    SemanticOptions {
                        fast_fp,
                        ..SemanticOptions::SSE2_FAST_FP
                    },
                )
                .unwrap();
                for _ in 0..1000 {
                    instruction
                        .execute(&mut state, &memory, SystemRegisters::default())
                        .unwrap();
                }
            }
        }
    }
    let count = ALLOCATIONS.with(|count| count.replace(None).unwrap());
    assert_eq!(count, 0);
}

#[test]
fn pair_add_executes_without_allocating_across_profiles() {
    use jinnxd_cpu::guest::ExecutionMode;
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut state = GuestState::default();
    state.registers.v = [[0x7f8123457fc54321, 0x8000000100000001]; 32];
    ALLOCATIONS.with(|count| count.set(Some(0)));
    for (mode, word) in [
        (ExecutionMode::A64, 0x7e30d820),
        (ExecutionMode::A64, 0x7e70d820),
        (ExecutionMode::A64, 0x2e22d420),
        (ExecutionMode::A64, 0x6e22d420),
        (ExecutionMode::A64, 0x6e62d420),
        (ExecutionMode::Arm, 0xf3020d04),
        (ExecutionMode::Thumb, 0x0d04ff02),
    ] {
        state.mode = mode;
        for (fast_fp, sse41) in [(true, true), (true, false), (false, true)] {
            let instruction = DecodedInstruction::decode_with_options(
                mode,
                word,
                SemanticOptions {
                    fast_fp,
                    sse41,
                    ..SemanticOptions::SSE2_FAST_FP
                },
            )
            .unwrap();
            for _ in 0..1000 {
                instruction
                    .execute(&mut state, &memory, SystemRegisters::default())
                    .unwrap();
            }
        }
    }
    let count = ALLOCATIONS.with(|count| count.replace(None).unwrap());
    assert_eq!(count, 0);
}
