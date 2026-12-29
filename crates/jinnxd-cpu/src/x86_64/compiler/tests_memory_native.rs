use super::*;
use crate::guest::GuestState;
use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
use jinnxd_memory::{GuestBacking, MemoryTracker, PAGE_SIZE};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

const PAGE: usize = PAGE_SIZE as usize;

pub(in crate::x86_64::compiler) fn mapping() -> (GuestBacking, MemoryTracker, Arc<NativeMemory>) {
    let backing = GuestBacking::new(3 * PAGE).unwrap();
    let mut owner = native_memory::space(backing.clone(), 8 * PAGE).unwrap();
    owner.map((4 * PAGE) as u64, 0, (2 * PAGE) as u64).unwrap();
    let tracker = MemoryTracker::new(0, 8 * PAGE_SIZE).unwrap();
    tracker.notify_map(4 * PAGE_SIZE, 2 * PAGE_SIZE).unwrap();
    let mapping = Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe { NativeMemory::register(tracker.clone(), Arc::new(Mutex::new(owner))) }.unwrap(),
    );
    (backing, tracker, mapping)
}

fn run(
    word: u32,
    state: &mut GuestState,
    memory: &Arc<NativeMemory>,
    abi: Abi,
    tier: Optimization,
) -> Result<(), super::graph::GraphFault> {
    let view = memory.native_view().expect("owned native mapping");
    let code = CompiledGraph::compile_linked_owned(
        0x1000,
        0x1000,
        state.mode,
        word.to_le_bytes().into(),
        SemanticOptions::SSE2_FAST_FP,
        tier,
        1,
        abi,
        false,
        None,
        Some(view),
    )
    .unwrap();
    code.execute_with_memory_and_system(
        state,
        memory.as_ref(),
        crate::guest::SystemRegisters::default(),
    )
    .map(|_| ())
}

#[test]
fn mapped_transfers_cross_pages_and_report_dirty_callbacks() {
    for (bytes, store, load) in [
        (1, 0x39000020, 0x39400020),
        (2, 0x79000020, 0x79400020),
        (4, 0xb9000020, 0xb9400020),
        (8, 0xf9000020, 0xf9400020),
        (16, 0x3d800020, 0x3dc00020),
    ] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let (backing, tracker, memory) = mapping();
                backing.write(0, &vec![0x5a; 2 * PAGE]).unwrap();
                let handle = tracker
                    .begin_granular_tracking(
                        4 * PAGE_SIZE,
                        2 * PAGE_SIZE,
                        Vec::new(),
                        PAGE_SIZE,
                        0,
                        jinnxd_memory::RegionFlags::NONE,
                    )
                    .unwrap();
                handle.query_modified(|_, _| {}).unwrap();
                let calls = Arc::new(AtomicUsize::new(0));
                for child in handle.handles() {
                    child.register_dirty_event(Arc::new({
                        let calls = calls.clone();
                        let backing = backing.clone();
                        move || {
                            let mut byte = [0];
                            backing.read(0, &mut byte).unwrap();
                            calls.fetch_add(1, Ordering::SeqCst);
                        }
                    }));
                }
                let address = 5 * PAGE_SIZE - (bytes / 2).max(1) as u64;
                let mut initial = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                initial.registers.x[0] = 0x8877665544332211;
                initial.registers.x[1] = address;
                initial.registers.v[0] = [0x0102030405060708, 0x1112131415161718];
                initial.registers.fpsr = 0x0800009f;
                let mut actual = initial.clone();
                run(store, &mut actual, &memory, abi, tier).unwrap();
                let mut expected = initial.clone();
                expected.pc += 4;
                assert_eq!(actual, expected, "store {bytes}/{abi:?}/{tier:?}");
                assert_eq!(calls.load(Ordering::SeqCst), if bytes == 1 { 1 } else { 2 });
                let input = if bytes == 16 {
                    initial.registers.v[0]
                        .into_iter()
                        .flat_map(u64::to_le_bytes)
                        .collect::<Vec<_>>()
                } else {
                    initial.registers.x[0].to_le_bytes()[..bytes].to_vec()
                };
                let mut output = vec![0; bytes];
                backing.read(address - 4 * PAGE_SIZE, &mut output).unwrap();
                assert_eq!(output, input);
                let mut modified = Vec::new();
                handle
                    .query_modified(|address, size| {
                        modified.push(jinnxd_memory::MemoryRange::new(address, size))
                    })
                    .unwrap();
                assert_eq!(
                    modified.iter().map(|range| range.size).sum::<u64>(),
                    if bytes == 1 { PAGE_SIZE } else { 2 * PAGE_SIZE }
                );
                actual = initial.clone();
                run(load, &mut actual, &memory, abi, tier).unwrap();
                if bytes != 16 {
                    expected.registers.x[0] &= if bytes == 8 {
                        u64::MAX
                    } else {
                        (1u64 << (bytes * 8)) - 1
                    };
                }
                assert_eq!(actual, expected, "load {bytes}/{abi:?}/{tier:?}");
                assert_eq!(calls.load(Ordering::SeqCst), if bytes == 1 { 1 } else { 2 });
            }
        }
    }
}

#[test]
fn generated_unmapped_access_ends_with_a_memory_fault() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let (_backing, _tracker, memory) = mapping();
            memory
                .change_mapping(5 * PAGE_SIZE, PAGE_SIZE, false, |owner| {
                    owner.unmap((5 * PAGE) as u64, PAGE as u64)
                })
                .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[1] = 5 * PAGE_SIZE;
            let failure = run(0xf9400020, &mut state, &memory, abi, tier).unwrap_err();
            assert!(
                matches!(
                    failure.fault,
                    crate::guest::SemanticFault::MemoryAccess {
                        address,
                        bytes: 8,
                        write: false,
                        error: jinnxd_memory::GuestMemoryError::Unmapped { .. },
                    } if address == 5 * PAGE_SIZE
                ),
                "{abi:?}/{tier:?}: {:?}",
                failure.fault
            );
            assert_eq!(state.pc, 0x1000, "{abi:?}/{tier:?}: faulting PC");
        }
    }
}

#[test]
fn generated_readback_retries_against_the_remapped_storage() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let (backing, tracker, memory) = mapping();
            backing
                .write(2 * PAGE_SIZE, &0x8877665544332211u64.to_le_bytes())
                .unwrap();
            let handle = tracker
                .begin_tracking(
                    4 * PAGE_SIZE,
                    PAGE_SIZE,
                    0,
                    jinnxd_memory::RegionFlags::NONE,
                )
                .unwrap();
            handle
                .register_action(Some(Arc::new({
                    let memory = memory.clone();
                    let backing = backing.clone();
                    move |_, _| {
                        backing.write(0, &[0x99]).unwrap();
                        memory
                            .change_mapping(4 * PAGE_SIZE, PAGE_SIZE, true, |owner| {
                                owner.map((4 * PAGE) as u64, (2 * PAGE) as u64, PAGE as u64)
                            })
                            .unwrap();
                    }
                })))
                .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[1] = 4 * PAGE_SIZE;
            let mut expected = state.clone();
            expected.pc += 4;
            expected.registers.x[0] = 0x8877665544332211;
            run(0xf9400020, &mut state, &memory, abi, tier).unwrap();
            assert_eq!(state, expected);
            memory
                .change_mapping(4 * PAGE_SIZE, PAGE_SIZE, true, |owner| {
                    owner.map((4 * PAGE) as u64, 0, PAGE as u64)
                })
                .unwrap();
            state.pc = 0x1000;
            run(0xf9400020, &mut state, &memory, abi, tier).unwrap();
            assert_eq!(state.registers.x[0], 0x99);
        }
    }
}

/// Mario Kart 8 Deluxe stopped at code of this shape. With a native mapping,
/// no block-local register is free at `adds`, so both of its operands need
/// spill temporaries. Its result is fixed and the operation clobbers three of
/// them, which leaves one register for the late right operand.
#[test]
fn a32_flag_setting_add_compiles_without_free_local_registers() {
    let words = [
        0xe591600c_u32, // ldr r6, [r1, #0xc]
        0xe89c1180,     // ldm ip, {r7, r8, ip}
        0xe8950026,     // ldm r5, {r1, r2, r5}
        0xe593301c,     // ldr r3, [r3, #0x1c]
        0xe2804024,     // add r4, r0, #0x24
        0xe0951e21,     // adds r1, r5, r1, lsr #28
        0xe2a32000,     // adc r2, r3, #0
        0xe1a031c2,     // asr r3, r2, #3
        0xe3a00001,     // mov r0, #1
        0xe8bd87f0,     // pop {r4-r10, pc}
    ];
    let bytes: Arc<[u8]> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let base = 4 * PAGE_SIZE;
    let mut results = Vec::new();
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let (backing, _tracker, memory) = mapping();
            let pattern: Vec<u8> = (0..(PAGE / 4) as u32)
                .flat_map(|index| index.wrapping_mul(0x0101_0101).to_le_bytes())
                .collect();
            backing.write(0, &pattern).unwrap();
            let write = |address: u64, value: u32| {
                backing.write(address - base, &value.to_le_bytes()).unwrap();
            };
            // `adds` carries out of 0xfffffffe + (0x30000000 >> 28); `adc`
            // adds that carry to the loaded r3, and `pop` returns to 0x2000.
            write(base + 0x300, 0x3000_0000);
            write(base + 0x308, 0xffff_fffe);
            write(base + 0x41c, 0x8000_0000);
            write(base + 0x81c, 0x2000);
            let mut state = GuestState {
                mode: ExecutionMode::Arm,
                pc: 0x1000,
                ..Default::default()
            };
            for (register, value) in [
                (0, 0x1234),
                (1, base + 0x100),
                (3, base + 0x400),
                (5, base + 0x300),
                (12, base + 0x200),
                (13, base + 0x800),
            ] {
                state.registers.x[register] = value;
            }
            let code = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::Arm,
                bytes.clone(),
                SemanticOptions::host(),
                tier,
                500,
                abi,
                false,
                None,
                memory.native_view(),
            )
            .unwrap_or_else(|error| panic!("{abi:?}/{tier:?}: {error}"));
            code.execute_with_memory_and_system(
                &mut state,
                memory.as_ref(),
                crate::guest::SystemRegisters::default(),
            )
            .unwrap();
            let x = &state.registers.x;
            assert_eq!(
                [x[0], x[1], x[2], x[3], x[13], state.pc],
                [1, 1, 0x8000_0001, 0xf000_0000, base + 0x820, 0x2000],
                "{abi:?}/{tier:?}"
            );
            assert!(state.registers.nzcv.carry, "{abi:?}/{tier:?}");
            results.push(state);
        }
    }
    assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
}
