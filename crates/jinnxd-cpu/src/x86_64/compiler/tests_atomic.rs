use super::*;
use crate::guest::{ExclusiveMonitor, GuestState, SemanticOptions, SystemRegisters};
use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn poison() -> Vec<u8> {
    (0..0x1000).map(|i| (i * 37 + 0x81) as u8).collect()
}
fn memory() -> GuestAddressSpace {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 0x1000).unwrap();
    memory
}

#[test]
fn rcpc_loads_preserve_values_and_reservations() {
    use crate::guest::GuestFeatures;
    let memory = memory();
    let data = 0xfedc_ba98_7654_3210u64;
    memory.write(0x4800, &data.to_le_bytes()).unwrap();
    let options = SemanticOptions {
        guest_features: GuestFeatures::nx2(),
        ..SemanticOptions::SSE2_FAST_FP
    };
    for (size, base, destination) in [(0, 1, 0), (1, 1, 1), (2, 31, 2), (3, 1, 31)] {
        let word = 0x38bf_c000u32 | (size << 30) | (base << 5) | destination;
        let bytes = 1u8 << size;
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.x[1] = 0x4800;
        initial.registers.sp = 0x4800;
        initial.registers.x[2] = u64::MAX;
        initial.exclusive.address = 0x4700;
        initial.exclusive.value = 0x1234;
        let mut expected = initial.clone();
        expected.pc += 4;
        if destination != 31 {
            expected.registers.x[destination as usize] = data & (u64::MAX >> (64 - bytes * 8));
        }
        let mut interpreted = initial.clone();
        DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options)
            .unwrap()
            .execute(&mut interpreted, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(interpreted, expected);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                assert!(
                    graph
                        .execute_with_memory(&mut actual, &memory)
                        .unwrap()
                        .event
                        .is_none()
                );
                assert_eq!(actual, expected);
            }
        }
    }
    let mut observed = [0; 8];
    memory.read(0x4800, &mut observed).unwrap();
    assert_eq!(observed, data.to_le_bytes());
}
fn source_case(fields: &[&str]) -> (GuestState, GuestState, Vec<u8>) {
    let mode = match fields[0] {
        "a64" => ExecutionMode::A64,
        "arm" => ExecutionMode::Arm,
        "thumb" => ExecutionMode::Thumb,
        _ => panic!("unknown recorded mode"),
    };
    let ordinary: Vec<_> = fields[..11]
        .iter()
        .chain(&fields[14..27])
        .copied()
        .collect();
    let (mut initial, expected) = super::tests_system::recorded_states(&ordinary, mode);
    let number = |value| u64::from_str_radix(value, 16).unwrap();
    initial.exclusive = ExclusiveMonitor {
        address: number(fields[11]),
        value: u128::from(number(fields[12])) | (u128::from(number(fields[13])) << 64),
    };
    let mut bytes = poison();
    if fields[22] != "-" {
        for change in fields[22].split(',') {
            let (offset, value) = change.split_once(':').unwrap();
            bytes[number(offset) as usize] = number(value) as u8;
        }
    }
    (initial, expected, bytes)
}

// Captured private monitor bookkeeping is not an architectural result.
// Instruction sequences check its observable effect on store status.
fn without_reservation(mut state: GuestState) -> GuestState {
    state.exclusive = ExclusiveMonitor::default();
    state
}

#[test]
fn atomic_boundary_source_states_and_pages() {
    let memory = memory();
    let mut observed = 0;
    let mut compilation_gaps = 0;
    let fixtures = [
        crate::test_fixture("guest-atomic-boundary-source.tsv.zst"),
        crate::test_fixture("guest-atomic-family-source.tsv.zst"),
        crate::test_fixture("guest-atomic-store-pc-source.tsv.zst"),
    ];
    for row in fixtures.iter().flat_map(|fixture| fixture.lines()) {
        let fields: Vec<_> = row.split('\t').collect();
        if fields[23] != "-" {
            assert!(matches!(fields[1], "e1b1ef9f" | "e1b1ff9f" | "efffe8d1"));
            assert_eq!(
                fields[23],
                "ArgumentException:Failed to encode constant 0xFFFFFFFE."
            );
            compilation_gaps += 1;
            continue;
        }
        assert_eq!(fields[21], "-");
        let word = u32::from_str_radix(fields[1], 16).unwrap();
        let (initial, expected, expected_bytes) = source_case(&fields);
        memory.write(0x4000, &poison()).unwrap();
        let mut actual = initial.clone();
        DecodedInstruction::decode(initial.mode, word)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(
            without_reservation(actual),
            without_reservation(expected),
            "guest {}/{word:08x}/{}",
            fields[0],
            fields[2]
        );
        let mut actual_bytes = vec![0; 0x1000];
        memory.read(0x4000, &mut actual_bytes).unwrap();
        assert!(
            actual_bytes == expected_bytes,
            "guest page {}/{word:08x}",
            fields[0]
        );
        observed += 1;
    }
    assert_eq!((observed, compilation_gaps), (295, 6));
}

#[test]
fn native_atomic_admission_and_state_use_current_memory() {
    let memory = memory();
    for (mode, word) in [
        (ExecutionMode::A64, 0xc85f7c20u32),
        (ExecutionMode::A64, 0xc8037c22),
        (ExecutionMode::Arm, 0xe1910f9f),
        (ExecutionMode::Arm, 0xe1813f92),
        (ExecutionMode::Thumb, 0x0fefe8d1),
        (ExecutionMode::Thumb, 0x2fe3e8c1),
    ] {
        for abi in [Abi::SystemV, Abi::Windows] {
            let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .map(|tier| {
                    CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap()
                })
                .collect();
            for graph in &graphs {
                memory.write(0x4000, &poison()).unwrap();
                let mut actual = GuestState {
                    pc: 0x1000,
                    mode,
                    ..Default::default()
                };
                actual.registers.x[1] = 0x4800;
                actual.registers.x[2] = 456;
                actual.exclusive.address = 0x4800;
                actual.exclusive.value =
                    u128::from_le_bytes(poison()[0x800..0x810].try_into().unwrap());
                let mut expected = actual.clone();
                DecodedInstruction::decode(mode, word)
                    .unwrap()
                    .execute(&mut expected, &memory, SystemRegisters::default())
                    .unwrap();
                let mut expected_bytes = vec![0; 0x1000];
                memory.read(0x4000, &mut expected_bytes).unwrap();
                memory.write(0x4000, &poison()).unwrap();
                let run = graph
                    .execute_with_memory(&mut actual, &memory)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!(run, None);
                assert_eq!(actual, expected);
                let mut actual_bytes = vec![0; 0x1000];
                memory.read(0x4000, &mut actual_bytes).unwrap();
                assert_eq!(actual_bytes, expected_bytes);
            }
        }
    }
}

#[test]
fn native_atomic_source_states_and_pages() {
    let memory = memory();
    let mut executions = 0;
    let fixtures = [
        crate::test_fixture("guest-atomic-boundary-source.tsv.zst"),
        crate::test_fixture("guest-atomic-family-source.tsv.zst"),
        crate::test_fixture("guest-atomic-store-pc-source.tsv.zst"),
    ];
    for row in fixtures.iter().flat_map(|fixture| fixture.lines()) {
        let fields: Vec<_> = row.split('\t').collect();
        if fields[23] != "-" {
            assert!(matches!(fields[1], "e1b1ef9f" | "e1b1ff9f" | "efffe8d1"));
            assert_eq!(
                fields[23],
                "ArgumentException:Failed to encode constant 0xFFFFFFFE."
            );
            continue;
        }
        let word = u32::from_str_radix(fields[1], 16).unwrap();
        let (initial, expected, expected_bytes) = source_case(&fields);
        for abi in [Abi::SystemV, Abi::Windows] {
            let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .map(|tier| {
                    CompiledGraph::compile_for_abi(
                        initial.pc,
                        initial.pc,
                        initial.mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap()
                })
                .collect();
            for (path, graph) in graphs.iter().enumerate() {
                memory.write(0x4000, &poison()).unwrap();
                let mut actual = initial.clone();
                let run = graph
                    .execute_with_memory(&mut actual, &memory)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!(run, None);
                assert_eq!(
                    without_reservation(actual),
                    without_reservation(expected.clone()),
                    "recorded {}/{word:08x}/{abi:?}/{path}",
                    fields[0]
                );
                let mut actual_bytes = vec![0; 0x1000];
                memory.read(0x4000, &mut actual_bytes).unwrap();
                assert!(
                    actual_bytes == expected_bytes,
                    "recorded page {}/{word:08x}/{abi:?}/{path}",
                    fields[0]
                );
                executions += 1;
            }
        }
    }
    assert_eq!(executions, 295 * 4);
}

#[test]
fn unsupported_atomic_forms_reject_native_after_a_prefix() {
    for (mode, prefix, words) in [
        (
            ExecutionMode::Arm,
            0xe3a0c007u32,
            &[0xe1b1ef9f, 0xe1b1ff9f][..],
        ),
        (ExecutionMode::Thumb, 0x0707f04f, &[0xefffe8d1][..]),
    ] {
        for &word in words {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let bytes: Vec<_> = [prefix, word]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect();
                assert!(
                    matches!(CompiledGraph::compile(0x1000, 0x1000, mode, &bytes, SemanticOptions::SSE2_FAST_FP, tier), Err(CompileError::UnsupportedAt {address: 0x1004, mode: actual_mode, word: actual_word}) if actual_mode == mode && actual_word == word)
                );
            }
        }
    }
}

#[test]
fn failed_reservations_and_r15_status_skip_memory() {
    struct Deny(std::cell::Cell<usize>);
    impl jinnxd_memory::GuestMemory for Deny {
        fn read(&self, _: u64, _: &mut [u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
            panic!("unexpected ordinary read")
        }
        fn write(&self, _: u64, _: &[u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
            panic!("unexpected ordinary write")
        }
        fn fetch_word(&self, _: u64) -> Result<u32, jinnxd_memory::GuestMemoryError> {
            panic!("unexpected fetch")
        }
        fn compare_exchange(
            &self,
            _: u64,
            _: u8,
            _: u128,
            _: u128,
        ) -> Result<u128, jinnxd_memory::GuestMemoryError> {
            self.0.set(self.0.get() + 1);
            panic!("unexpected atomic store")
        }
    }
    let deny = Deny(std::cell::Cell::new(0));
    for (mode, word, pc_exit) in [
        (ExecutionMode::A64, 0xc8037c22u32, false),
        (ExecutionMode::Arm, 0xe1813f92, false),
        (ExecutionMode::Thumb, 0x2fe3e8c1, false),
        (ExecutionMode::Arm, 0xe181ff92, true),
        (ExecutionMode::Thumb, 0x2fefe8c1, true),
    ] {
        for abi in [Abi::SystemV, Abi::Windows] {
            let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .map(|tier| {
                    CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap()
                })
                .collect();
            for graph in &graphs {
                let initial = GuestState {
                    pc: 0x1000,
                    mode,
                    exclusive: ExclusiveMonitor {
                        address: if pc_exit { 0x4800 } else { 0x4840 },
                        value: 123,
                    },
                    ..Default::default()
                };
                let mut actual = initial.clone();
                actual.registers.x[1] = 0x4800;
                actual.registers.x[2] = 456;
                let mut expected = actual.clone();
                DecodedInstruction::decode(mode, word)
                    .unwrap()
                    .execute(&mut expected, &deny, SystemRegisters::default())
                    .unwrap();
                let run = graph
                    .execute_with_memory(&mut actual, &deny)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!(run, None);
                assert_eq!(actual, expected);
                assert_eq!(deny.0.get(), 0);
                // A missing owner must also be irrelevant to these no-access paths.
                let mut actual = initial;
                actual.registers.x[1] = 0x4800;
                actual.registers.x[2] = 456;
                graph
                    .execute(&mut actual)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

// Each instruction runs through the interpreter and all native tiers/ABIs.
fn atomic_stream(mode: ExecutionMode, words: &[u32], initial: &GuestState) -> Vec<GuestState> {
    let (backing, memory) = native_atomic_memory();
    let mut states = Vec::new();
    for abi in [Abi::SystemV, Abi::Windows] {
        for path in 0..5 {
            backing.write(0, &[0; 4096]).unwrap();
            let mut actual = initial.clone();
            for &word in words {
                let pc = actual.pc;
                if path == 0 {
                    DecodedInstruction::decode(mode, word)
                        .unwrap()
                        .execute(&mut actual, &*memory, SystemRegisters::default())
                        .unwrap();
                } else {
                    let tier = if path == 1 || path == 3 {
                        Optimization::Baseline
                    } else {
                        Optimization::Optimized
                    };
                    let graph = if path >= 3 {
                        CompiledGraph::compile_linked_owned(
                            pc,
                            pc,
                            mode,
                            word.to_le_bytes().into(),
                            SemanticOptions::SSE2_FAST_FP,
                            tier,
                            1,
                            abi,
                            false,
                            None,
                            memory.native_view(),
                        )
                    } else {
                        CompiledGraph::compile_for_abi(
                            pc,
                            pc,
                            mode,
                            &word.to_le_bytes(),
                            SemanticOptions::SSE2_FAST_FP,
                            tier,
                            abi,
                        )
                    }
                    .unwrap();
                    graph.execute_with_memory(&mut actual, &*memory).unwrap();
                }
            }
            states.push(actual);
        }
    }
    states
}

#[test]
fn exclusive_stores_consume_reservations_before_reacquisition() {
    let mut cases = Vec::new();
    for size in 0..4 {
        for (load, store) in [(0x085f7c20, 0x08037c20), (0x085ffc20, 0x0803fc20)] {
            cases.push((
                ExecutionMode::A64,
                load | size << 30,
                store | size << 30,
                Some(0xd5033f5f),
            ));
        }
    }
    for size in 0..2 {
        for (load, store) in [(0x887f0820, 0x88230820), (0x887f8820, 0x88238820)] {
            cases.push((
                ExecutionMode::A64,
                load | size << 30,
                store | size << 30,
                Some(0xd5033f5f),
            ));
        }
    }
    for (load, store) in [
        (0xe1910f9f, 0xe1813f90),
        (0xe1d10f9f, 0xe1c13f90),
        (0xe1f10f9f, 0xe1e13f90),
        (0xe1b40f9f, 0xe1a43f90),
        (0xe1910e9f, 0xe1813e90),
        (0xe1d10e9f, 0xe1c13e90),
        (0xe1f10e9f, 0xe1e13e90),
        (0xe1b40e9f, 0xe1a43e90),
    ] {
        cases.push((ExecutionMode::Arm, load, store, Some(0xf57ff01f)));
    }
    for (load, store) in [
        (0x0fefe8d1, 0x0fe3e8c1),
        (0x0fcfe8d1, 0x0fc3e8c1),
        (0x0fdfe8d1, 0x0fd3e8c1),
        (0x02ffe8d1, 0x02f3e8c1),
    ] {
        cases.push((ExecutionMode::Thumb, load, store, None));
    }
    for (mode, load, store, clear) in cases {
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            ..Default::default()
        };
        initial.registers.x[1] = 0x4800;
        initial.registers.x[4] = 0x4800;
        // Writing the loaded value cannot make a consumed reservation reusable.
        let mut streams = vec![
            (vec![store], 1),
            (vec![load, store], 0),
            (vec![load, store, store], 1),
            (vec![load, store, load, store], 0),
        ];
        if mode == ExecutionMode::Arm {
            // EQ is false in the initial state: the skipped store cannot consume.
            streams.push((vec![load, store & 0x0fffffff, store], 0));
        }
        for (words, status) in streams {
            for actual in atomic_stream(mode, &words, &initial) {
                assert_eq!(
                    actual.registers.x[3], status,
                    "{mode:?}/{load:08x}/{store:08x}/{words:x?}"
                );
            }
        }
        if let Some(clear) = clear {
            for actual in atomic_stream(mode, &[load, clear, store], &initial) {
                assert_eq!(actual.registers.x[3], 1);
            }
        }
    }
}

#[test]
fn misaligned_exclusives_complete_within_reservation_granule() {
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = 0x1122334455667788;
    initial.registers.x[1] = 0x4803;
    initial.registers.x[2] = 0x4805;
    // LDXR X3,[X1]; STXR W4,X0,[X2]; LDXR X5,[X2]
    for actual in atomic_stream(
        ExecutionMode::A64,
        &[0xc85f7c23, 0xc8047c40, 0xc85f7c45],
        &initial,
    ) {
        assert_eq!(
            (actual.registers.x[4], actual.registers.x[5]),
            (0, 0x1122334455667788)
        );
        assert_eq!(actual.exclusive.address, 0x4800);
    }
}

#[test]
fn empty_exclusive_monitor_never_matches_the_sentinel_address() {
    let word = 0x08037c20; // STXRB W3,W0,[X1]
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[1] = u64::MAX;
    for actual in atomic_stream(ExecutionMode::A64, &[word], &initial) {
        assert_eq!(actual.registers.x[3], 1);
        assert_eq!(actual.exclusive.address, u64::MAX);
    }
}

fn native_atomic_memory() -> (GuestBacking, std::sync::Arc<NativeMemory>) {
    native_memory_of(0x1000)
}

/// Native memory with `bytes` mapped at 0x4000.
fn native_memory_of(bytes: usize) -> (GuestBacking, std::sync::Arc<NativeMemory>) {
    const SPACE: usize = 0x100_0000;
    let backing = GuestBacking::new(bytes).unwrap();
    let mut space = native_memory::space(backing.clone(), SPACE as _).unwrap();
    space.map(0x4000, 0, bytes as _).unwrap();
    let tracker = jinnxd_memory::MemoryTracker::new(0, SPACE as _).unwrap();
    tracker.notify_map(0x4000, bytes as _).unwrap();
    let memory = std::sync::Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe {
            NativeMemory::register(tracker, std::sync::Arc::new(std::sync::Mutex::new(space)))
        }
        .unwrap(),
    );
    (backing, memory)
}

#[test]
fn a_load_acquire_stays_behind_an_earlier_store_release() {
    assert_load_stays_behind_store(
        ExecutionMode::A64,
        &words(&[
            0xc89f_fc01, // STLR X1, [X0]
            0xc8df_fc62, // LDAR X2, [X3]
            0xb800_4482, // STR W2, [X4], #4
            0x9100_0421, // ADD X1, X1, #1
            0xf100_04a5, // SUBS X5, X5, #1
            0x54ff_ff61, // B.NE to the first
        ]),
    );
    assert_load_stays_behind_store(
        ExecutionMode::Arm,
        &words(&[
            0xe180_fc91, // STL R1, [R0]
            0xe193_2c9f, // LDA R2, [R3]
            0xe484_2004, // STR R2, [R4], #4
            0xe281_1001, // ADD R1, R1, #1
            0xe255_5001, // SUBS R5, R5, #1
            0x1aff_fff9, // BNE to the first
        ]),
    );
}

#[test]
fn a_load_stays_behind_a_store_before_a_full_barrier() {
    for barrier in [
        0xf57f_f05b, // DMB ISH
        0xf57f_f04b, // DSB ISH
        0xee07_0fba, // MCR p15, 0, R0, c7, c10, 5
    ] {
        assert_load_stays_behind_store(
            ExecutionMode::Arm,
            &words(&[
                0xe580_1000, // STR R1, [R0]
                barrier,
                0xe593_2000, // LDR R2, [R3]
                0xe484_2004, // STR R2, [R4], #4
                0xe281_1001, // ADD R1, R1, #1
                0xe255_5001, // SUBS R5, R5, #1
                0x1aff_fff8, // BNE to the first
            ]),
        );
    }
    for barrier in [
        0x8f5b, // DMB ISH
        0x8f4b, // DSB ISH
    ] {
        let halfwords: [u16; 9] = [
            0x6001, // STR R1, [R0]
            0xf3bf, // The barrier's first half
            barrier, 0x681a, // LDR R2, [R3]
            0xc404, // STMIA R4!, {R2}
            0x3101, // ADDS R1, #1
            0x3d01, // SUBS R5, #1
            0xd1f7, // BNE to the first
            0xbf00, // NOP; the decoder reads the branch as part of a word
        ];
        assert_load_stays_behind_store(
            ExecutionMode::Thumb,
            halfwords.map(u16::to_le_bytes).as_flattened(),
        );
    }
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Runs the loop `code` on two threads. Each round stores X1, the round's
/// number, at X0, then loads the other thread's number from X3 and appends it
/// at X4; X5 counts the rounds. The guest orders the store and the load, so of
/// two rounds that missed each other's store, one ran backwards. The host only
/// keeps that order through a fence between the two, and a single-threaded
/// comparison cannot detect that fence's absence.
fn assert_load_stays_behind_store(mode: ExecutionMode, code: &[u8]) {
    use jinnxd_memory::GuestMemory;
    const ROUNDS: usize = 200_000;
    const SEEN_BYTES: usize = ROUNDS * 4;
    const NUMBERS: u64 = 0x4000;
    const SEEN: u64 = 0x5000;
    for inline in [true, false] {
        let (_backing, memory) =
            native_memory_of(0x1000 + (2 * SEEN_BYTES).next_multiple_of(0x1000));
        let start = std::sync::Barrier::new(2);
        let run = |thread: u64| {
            let code = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                mode,
                code.into(),
                SemanticOptions::SSE2_FAST_FP,
                Optimization::Optimized,
                16,
                if cfg!(windows) {
                    Abi::Windows
                } else {
                    Abi::SystemV
                },
                false,
                None,
                inline.then(|| memory.native_view().unwrap()),
            )
            .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                mode,
                ..Default::default()
            };
            let seen = SEEN + thread * SEEN_BYTES as u64;
            state.registers.x[0] = NUMBERS + thread * 0x40;
            state.registers.x[1] = 1;
            state.registers.x[3] = NUMBERS + (1 - thread) * 0x40;
            state.registers.x[4] = seen;
            state.registers.x[5] = ROUNDS as u64;
            start.wait();
            code.execute_with_memory(&mut state, memory.as_ref())
                .unwrap();
            assert_eq!(state.registers.x[5], 0);
            let mut bytes = vec![0; SEEN_BYTES];
            memory.read(seen, &mut bytes).unwrap();
            bytes
                .chunks_exact(4)
                .map(|number| u32::from_le_bytes(number.try_into().unwrap()) as usize)
                .collect::<Vec<_>>()
        };
        let (first, second) = std::thread::scope(|scope| {
            let second = scope.spawn(|| run(1));
            (run(0), second.join().unwrap())
        });
        for (index, seen) in first.into_iter().enumerate() {
            // The other thread's next round stored after this load, so its
            // load must see this round's store.
            if let Some(later) = second.get(seen) {
                assert!(
                    *later > index,
                    "{mode:?} {code:x?}: round {} saw {seen}",
                    index + 1
                );
            }
        }
    }
}

#[test]
fn inline_atomic_source_states_and_pages_match_both_abis() {
    use jinnxd_memory::GuestMemory;
    let (backing, memory) = native_atomic_memory();
    let mut observed = 0;
    // A32 exclusive stores whose reservation compare width went through
    // native execution.
    let mut a32_exclusive_stores = 0;
    for fixture in [
        crate::test_fixture("guest-atomic-boundary-source.tsv.zst"),
        crate::test_fixture("guest-atomic-family-source.tsv.zst"),
        crate::test_fixture("guest-atomic-store-pc-source.tsv.zst"),
    ] {
        for row in fixture.lines() {
            let fields: Vec<_> = row.split('\t').collect();
            if fields[23] != "-" {
                continue;
            }
            let word = u32::from_str_radix(fields[1], 16).unwrap();
            let (initial, expected, expected_bytes) = source_case(&fields);
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    backing.write(0, &poison()).unwrap();
                    let graph = CompiledGraph::compile_linked_owned(
                        initial.pc,
                        initial.pc,
                        initial.mode,
                        word.to_le_bytes().into(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        1,
                        abi,
                        false,
                        None,
                        memory.native_view(),
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    graph
                        .execute_with_memory_and_system(
                            &mut actual,
                            &*memory,
                            crate::guest::SystemRegisters::default(),
                        )
                        .map(|run| run.event)
                        .map_err(|fault| fault.fault)
                        .unwrap();
                    assert_eq!(
                        without_reservation(actual),
                        without_reservation(expected.clone()),
                        "inline atomic {}/{word:08x}/{}/{abi:?}/{tier:?}",
                        fields[0],
                        fields[2]
                    );
                    let mut actual_bytes = vec![0; 0x1000];
                    memory.read(0x4000, &mut actual_bytes).unwrap();
                    assert_eq!(
                        actual_bytes, expected_bytes,
                        "inline atomic memory {word:08x}/{abi:?}/{tier:?}"
                    );
                }
            }
            observed += 1;
            if initial.mode != ExecutionMode::A64
                && matches!(
                    DecodedInstruction::decode(initial.mode, word).unwrap().semantics(),
                    crate::guest::Semantics::Atomic(atomic) if atomic.exclusive && !atomic.load
                )
            {
                a32_exclusive_stores += 1;
            }
        }
    }
    assert_eq!(observed, 295);
    assert!(a32_exclusive_stores > 0);
}

#[test]
fn false_atomic_predicates_keep_state_and_it_without_owner() {
    use crate::a64::Nzcv;
    struct Missing;
    impl jinnxd_memory::GuestMemory for Missing {
        fn read(&self, _: u64, _: &mut [u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
            Err(jinnxd_memory::GuestMemoryError::UnsupportedAccess)
        }
        fn write(&self, _: u64, _: &[u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
            Err(jinnxd_memory::GuestMemoryError::UnsupportedAccess)
        }
        fn fetch_word(&self, _: u64) -> Result<u32, jinnxd_memory::GuestMemoryError> {
            Err(jinnxd_memory::GuestMemoryError::UnsupportedAccess)
        }
    }
    for (mode, words, conditions, its) in [
        (
            ExecutionMode::Arm,
            [0x01940f9fu32, 0x01843f92],
            &[0u32, 1, 14][..],
            &[0u8][..],
        ),
        (
            ExecutionMode::Thumb,
            [0x0fefe8d4, 0x2fe3e8c4],
            &[0u32][..],
            &[0x08u8, 0x18, 0x0c, 0x1c][..],
        ),
    ] {
        for raw in words {
            for &condition in conditions {
                let word = raw
                    | if mode == ExecutionMode::Arm {
                        condition << 28
                    } else {
                        0
                    };
                for abi in [Abi::SystemV, Abi::Windows] {
                    let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                        .into_iter()
                        .map(|tier| {
                            CompiledGraph::compile_for_abi(
                                0x1000,
                                0x1000,
                                mode,
                                &word.to_le_bytes(),
                                SemanticOptions::SSE2_FAST_FP,
                                tier,
                                abi,
                            )
                            .unwrap()
                        })
                        .collect();
                    for flags in 0..16 {
                        for &it in its {
                            for (path, graph) in graphs.iter().enumerate() {
                                let mut actual = GuestState {
                                    pc: 0x1000,
                                    mode,
                                    ..Default::default()
                                };
                                actual.registers.x =
                                    std::array::from_fn(|i| 0xabcdef0100000000 + i as u64);
                                actual.registers.x[4] = 0x4800;
                                actual.registers.set_nzcv(Nzcv::from_bits(flags << 28));
                                actual.a32.it = it;
                                actual.exclusive.address = 0x4800;
                                actual.exclusive.value = 123;
                                let decoded = DecodedInstruction::decode(mode, word).unwrap();
                                let predicate = if mode == ExecutionMode::Thumb {
                                    it >> 4
                                } else {
                                    decoded.condition()
                                };
                                if crate::a64::condition_holds(predicate, actual.registers.nzcv()) {
                                    continue;
                                }
                                let mut expected = actual.clone();
                                let source = DecodedInstruction::decode(mode, word)
                                    .unwrap()
                                    .execute(&mut expected, &Missing, SystemRegisters::default());
                                let result = graph
                                    .execute(&mut actual)
                                    .map(|run| run.event)
                                    .map_err(|fault| fault.fault);
                                source.unwrap();
                                result.unwrap();
                                assert_eq!(
                                    actual, expected,
                                    "predicate {mode:?}/{word:08x}/{flags}/{it}/{abi:?}/{path}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
