use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
#[path = "../../../tests/support/a32_memory_corrections.rs"]
mod a32_memory_corrections;

use super::*;
use crate::guest::SemanticOptions;

#[test]
fn a64_checked_memory_forms_have_native_graph_lowering() {
    for word in [0xf9400020u32, 0x3dc00020, 0x68400820, 0x38620820] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                );
                assert!(graph.is_ok(), "graph {word:08x}/{abi:?}/{tier:?}");
            }
        }
    }
}

#[test]
fn a64_memory_matches_recorded_state_and_callbacks() {
    compare_recorded("guest-memory-forms-source.tsv.zst", 6072);
}

#[test]
fn a64_structure_matches_recorded_state_and_callbacks() {
    compare_recorded("guest-a64-structure-source.tsv.zst", 10632);
}

#[test]
fn a32_memory_matches_recorded_and_corrected_semantics() {
    compare_recorded("guest-a32-memory-source.tsv.zst", 17648);
}

/// The A32 vector fixture holds 13,032 rows, each compiled eight ways; one test
/// took about 276 s in the debug profile. Shards let the runner spread it over
/// the CPUs, and the fixture size is checked once.
const A32_VECTOR_SHARDS: usize = 8;
const A32_VECTOR_RECORDING: &str = "guest-a32-vector-memory-source.tsv.zst";

#[test]
fn a32_vector_memory_recording_keeps_its_rows() {
    assert_eq!(
        crate::test_fixture(A32_VECTOR_RECORDING).lines().count() * 4,
        52128
    );
}

macro_rules! a32_vector_memory_shards {
    ($($name:ident: $shard:literal),* $(,)?) => {$(
        #[test]
        fn $name() {
            run_recorded(A32_VECTOR_RECORDING, Some(($shard, A32_VECTOR_SHARDS)));
        }
    )*};
}
a32_vector_memory_shards! {
    a32_vector_memory_matches_recorded_and_corrected_shard_0: 0,
    a32_vector_memory_matches_recorded_and_corrected_shard_1: 1,
    a32_vector_memory_matches_recorded_and_corrected_shard_2: 2,
    a32_vector_memory_matches_recorded_and_corrected_shard_3: 3,
    a32_vector_memory_matches_recorded_and_corrected_shard_4: 4,
    a32_vector_memory_matches_recorded_and_corrected_shard_5: 5,
    a32_vector_memory_matches_recorded_and_corrected_shard_6: 6,
    a32_vector_memory_matches_recorded_and_corrected_shard_7: 7,
}

#[test]
fn a32_vector_memory_full_page_paths_match_corrected_semantics() {
    compare_recorded("guest-a32-vector-memory-full-source.tsv.zst", 4016);
}

fn compare_recorded(fixture: &str, expected_executions: usize) {
    assert_eq!(run_recorded(fixture, None), expected_executions);
}

/// Runs every row of FIXTURE, or with `Some((shard, shards))` every row whose
/// index is `shard` modulo `shards`, and returns the executions compared.
fn run_recorded(fixture: &str, shard: Option<(usize, usize)>) -> usize {
    use super::tests_reference::{number, state};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory};
    let a32 = fixture.starts_with("guest-a32-");
    let size = if a32 { 0x10000 } else { 0x1000 };
    let mut memory = GuestAddressSpace::new(GuestBacking::new(size).unwrap(), 32).unwrap();
    memory
        .map((if a32 { 0 } else { 0x4000 }) as u64, 0, size as u64)
        .unwrap();
    let inline_backing = GuestBacking::new(size).unwrap();
    let mut inline_space = native_memory::space(inline_backing.clone(), 0x10000).unwrap();
    inline_space
        .map((if a32 { 0 } else { 0x4000 }) as u64, 0, size as u64)
        .unwrap();
    let tracker = jinnxd_memory::MemoryTracker::new(0, 0x10000).unwrap();
    tracker
        .notify_map(if a32 { 0 } else { 0x4000 }, size as u64)
        .unwrap();
    let inline = std::sync::Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe {
            NativeMemory::register(
                tracker,
                std::sync::Arc::new(std::sync::Mutex::new(inline_space)),
            )
        }
        .unwrap(),
    );
    let initial_bytes: Vec<_> = (0..0x1000).map(|i| (i * 37 + 0x81) as u8).collect();
    let mut executions = 0;
    let recording = crate::test_fixture(fixture);
    let rows = recording.lines().enumerate();
    for (_, row) in
        rows.filter(|(index, _)| shard.is_none_or(|(shard, shards)| index % shards == shard))
    {
        let f: Vec<_> = row.split('\t').collect();
        let word = number(f[1]) as u32;
        let mode = if a32 {
            if f[0] == "arm" {
                ExecutionMode::Arm
            } else {
                ExecutionMode::Thumb
            }
        } else {
            ExecutionMode::A64
        };
        let initial = state(&f, false, mode);
        let full = f.len() == 19;
        let mut image = vec![0; size];
        if a32 {
            image[0x4000..0x5000].copy_from_slice(&initial_bytes);
            image[initial.pc as usize..initial.pc as usize + 4]
                .copy_from_slice(&word.to_le_bytes());
        } else {
            image.copy_from_slice(&initial_bytes);
        }
        let mut expected = state(&f, true, mode);
        if a32 {
            expected.mode = if number(f[9]) & 32 != 0 {
                ExecutionMode::Thumb
            } else {
                ExecutionMode::Arm
            };
        }
        let event = DecodedInstruction::decode(mode, word)
            .unwrap()
            .trap_event(initial.pc);
        let mut expected_bytes = initial_bytes.clone();
        if f[16] != "-" {
            for change in f[16].split(',') {
                let (offset, value) = change.split_once(':').unwrap();
                expected_bytes[number(offset) as usize] = number(value) as u8;
            }
        }
        if full {
            let mut expected_image = image.clone();
            expected_image[0x4000..0x5000].copy_from_slice(&expected_bytes);
            if f[18] != "-" {
                for change in f[18].split(',') {
                    let (offset, value) = change.split_once(':').unwrap();
                    expected_image[number(offset) as usize] = number(value) as u8;
                }
            }
            expected_bytes = expected_image;
        }
        if a32
            && event.is_none()
            && a32_memory_corrections::corrected_policy(
                mode == ExecutionMode::Thumb,
                word,
                initial.a32.big_endian,
            )
        {
            memory.write(0, &image).unwrap();
            expected = initial.clone();
            DecodedInstruction::decode(mode, word)
                .unwrap()
                .execute(
                    &mut expected,
                    &memory,
                    crate::guest::SystemRegisters::default(),
                )
                .unwrap();
            memory
                .read(if full { 0 } else { 0x4000 }, &mut expected_bytes)
                .unwrap();
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            let mut actual_bytes = vec![0; expected_bytes.len()];
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    initial.mode,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                memory.write(if a32 { 0 } else { 0x4000 }, &image).unwrap();
                let mut actual = initial.clone();
                let run = graph
                    .execute_with_memory(&mut actual, &memory)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!((run), (event));
                assert_eq!(actual, expected, "graph {word:08x}/{abi:?}/{tier:?}");
                memory
                    .read(if full { 0 } else { 0x4000 }, &mut actual_bytes)
                    .unwrap();
                assert_eq!(
                    actual_bytes, expected_bytes,
                    "graph {word:08x}/{abi:?}/{tier:?}"
                );
                executions += 1;
                inline_backing.write(0, &image).unwrap();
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
                    inline.native_view(),
                )
                .unwrap();
                let mut actual = initial.clone();
                let run = graph
                    .execute_with_memory_and_system(
                        &mut actual,
                        &*inline,
                        crate::guest::SystemRegisters::default(),
                    )
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!(run, event);
                assert_eq!(
                    actual, expected,
                    "inline {fixture}/{word:08x}/{abi:?}/{tier:?}"
                );
                inline
                    .read(if full { 0 } else { 0x4000 }, &mut actual_bytes)
                    .unwrap();
                assert!(
                    actual_bytes == expected_bytes,
                    "inline page {fixture}/{word:08x}/{abi:?}/{tier:?}: {:?}",
                    actual_bytes
                        .iter()
                        .zip(&expected_bytes)
                        .enumerate()
                        .filter(|(_, (a, b))| a != b)
                        .take(16)
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    executions
}

#[test]
fn memory_graphs_continue_suffix_and_reuse_owner() {
    use crate::guest::GuestState;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let mut first = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    first.map(0x4000, 0, 0x1000).unwrap();
    first.write(0x4800, &7u64.to_le_bytes()).unwrap();
    let mut second = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    second.map(0x4000, 0, 0x1000).unwrap();
    second.write(0x4800, &11u64.to_le_bytes()).unwrap();
    let words = [0xf9400020u32, 0x91000400];
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            for (owner, expected) in [(&first, 7), (&second, 11), (&first, 7)] {
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.x[1] = 0x4800;
                let run = graph.execute_with_memory(&mut state, owner).unwrap();
                assert_eq!(
                    (run.event, state.pc, state.registers.x[0]),
                    (None, 0x1008, expected + 1)
                );
            }
        }
    }
}

#[test]
fn scalar_guest_loads_preserve_full_results_before_narrow_uses() {
    use crate::guest::GuestState;
    use jinnxd_memory::{GuestBacking, MemoryTracker};
    use std::sync::{Arc, Mutex};
    let backing = GuestBacking::new(0x1000).unwrap();
    backing
        .write(0x800, &0x88776655aabbccddu64.to_le_bytes())
        .unwrap();
    let mut space = native_memory::space(backing, 0x10000).unwrap();
    space.map(0x4000, 0, 0x1000).unwrap();
    let tracker = MemoryTracker::new(0, 0x10000).unwrap();
    tracker.notify_map(0x4000, 0x1000).unwrap();
    // SAFETY: the fixture owns the address space until its registration and
    // each compiled view retire; this test performs no mapping transitions.
    let memory = unsafe { NativeMemory::register(tracker, Arc::new(Mutex::new(space))) }.unwrap();
    for (load, expected) in [
        (0x39400020u32, 0xddu64),
        (0x79400020, 0xccdd),
        (0xb9400020, 0xaabbccdd),
        (0xf9400020, 0x88776655aabbccdd),
        (0x39800020, 0xffffffffffffffdd),
        (0x79800020, 0xffffffffffffccdd),
        (0xb9800020, 0xffffffffaabbccdd),
    ] {
        for abi in [Abi::SystemV, Abi::Windows] {
            let bytes = [load.to_le_bytes(), 0x0a030002u32.to_le_bytes()].concat();
            let graph = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                bytes.into(),
                SemanticOptions::SSE2_FAST_FP,
                Optimization::Optimized,
                2,
                abi,
                false,
                None,
                memory.native_view(),
            )
            .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[0] = u64::MAX;
            state.registers.x[1] = 0x4800;
            state.registers.x[2] = u64::MAX;
            state.registers.x[3] = 0x80008080;
            let run = graph
                .execute_with_memory_and_system(&mut state, &memory, Default::default())
                .unwrap();
            assert_eq!(run.event, None);
            assert_eq!(state.pc, 0x1008);
            assert_eq!(state.registers.x[0], expected, "{load:08x}/{abi:?}");
            assert_eq!(
                state.registers.x[2],
                expected & 0x80008080,
                "{load:08x}/{abi:?}"
            );
        }
    }
}

#[test]
fn a64_structure_lowering_preserves_lane_order() {
    use crate::guest::GuestState;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 0x1000).unwrap();
    memory
        .write(0x4800, &(0u8..64).collect::<Vec<_>>())
        .unwrap();
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &[0x4cdf7020u32.to_le_bytes(), 0x91000400u32.to_le_bytes()].concat(),
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[1] = 0x4800;
            state.registers.v[0] = [u64::MAX; 2];
            let mut expected = state.clone();
            expected.pc += 8;
            expected.registers.x[0] += 1;
            expected.registers.x[1] += 16;
            expected.registers.v[0] = [0x0706050403020100, 0x0f0e0d0c0b0a0908];
            let run = graph.execute_with_memory(&mut state, &memory).unwrap();
            assert_eq!((run.event), (None));
            assert_eq!(state, expected);
        }
    }
}

#[test]
fn a32_first_pc_load_stops_before_second_access() {
    use crate::guest::GuestState;
    use jinnxd_memory::{GuestMemory, GuestMemoryError};
    struct FirstOnly(std::cell::Cell<u8>, u32);
    impl GuestMemory for FirstOnly {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
            assert_eq!(self.0.replace(1), 0, "second access after PC return");
            assert_eq!(address, 0x4ffc);
            assert_eq!(bytes, &[0; 4]);
            bytes.copy_from_slice(&self.1.to_le_bytes());
            Ok(())
        }
        fn write(&self, _: u64, _: &[u8]) -> Result<(), GuestMemoryError> {
            unreachable!()
        }
        fn fetch_word(&self, _: u64) -> Result<u32, GuestMemoryError> {
            unreachable!()
        }
    }
    for (mode, word, endian) in [
        (ExecutionMode::Arm, 0xe1e1f0d4u32, true),
        (ExecutionMode::Arm, 0xe1e1f0d4, false),
        (ExecutionMode::Thumb, 0xf201e9f1, false),
        (ExecutionMode::Thumb, 0xf201e9f1, true),
    ] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                for target in [0x2000, 0x2001] {
                    let owner = FirstOnly(std::cell::Cell::new(0), target);
                    let mut actual = GuestState {
                        pc: 0x1000,
                        mode,
                        ..Default::default()
                    };
                    actual.registers.x = [0x88776655aabbccdd; 31];
                    actual.registers.x[1] = 0x8877665500004ff8;
                    actual.a32.big_endian = endian;
                    let mut expected = actual.clone();
                    expected.write_r(15, if endian { target.swap_bytes() } else { target });
                    expected.registers.x[1] = 0x8877665500004ffc;
                    let run = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap()
                    .execute_with_memory(&mut actual, &owner)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                    assert_eq!(run, None);
                    assert_eq!(actual, expected);
                    assert_eq!(owner.0.get(), 1);
                }
            }
        }
    }
}

#[test]
fn a32_early_pc_writeback_and_empty_lists_need_no_memory_owner() {
    use crate::guest::GuestState;
    for (mode, word, target) in [
        (ExecutionMode::Arm, 0xe8bf0003u32, 0x1010u64),
        (ExecutionMode::Arm, 0xe8810000, 0x1004),
        (ExecutionMode::Arm, 0xe8910000, 0x1004),
        (ExecutionMode::Arm, 0xecbf0a02, 0x1010),
        (ExecutionMode::Arm, 0xecaf0a02, 0x1010),
        (ExecutionMode::Thumb, 0x0a02ecbf, 0x100c),
        (ExecutionMode::Thumb, 0x0a02ecaf, 0x100c),
    ] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let mut actual = GuestState {
                    pc: 0x1000,
                    mode,
                    ..Default::default()
                };
                actual.registers.x = [0x88776655aabbccdd; 31];
                let mut expected = actual.clone();
                expected.pc = target;
                expected.mode = ExecutionMode::Arm;
                let run = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    actual.mode,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap()
                .execute(&mut actual)
                .map(|run| run.event)
                .map_err(|fault| fault.fault)
                .unwrap();
                assert_eq!(run, None);
                assert_eq!(actual, expected);
            }
        }
    }
}

#[path = "tests_memory_native.rs"]
pub(super) mod native_mapping;

#[test]
fn native_artifact_rebinds_base_and_retained_storage() {
    use jinnxd_memory::{GuestBacking, MemoryTracker};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    let make = || {
        let backing = GuestBacking::new(0x1000).unwrap();
        let mut space = native_memory::space(backing.clone(), 0x10000).unwrap();
        space.map(0x4000, 0, 0x1000).unwrap();
        let space = Arc::new(Mutex::new(space));
        let weak = Arc::downgrade(&space);
        let tracker = MemoryTracker::new(0, 0x10000).unwrap();
        tracker.notify_map(0x4000, 0x1000).unwrap();
        (
            Arc::new(
                // SAFETY: this fixture retains the owner without replacing its storage;
                // mapping transitions use the registration until all native views retire.
                unsafe { NativeMemory::register(tracker, space) }.unwrap(),
            ),
            backing,
            weak,
        )
    };
    for abi in [Abi::SystemV, Abi::Windows] {
        let (first, _, first_weak) = make();
        let (second, backing, second_weak) = make();
        let source: Arc<[u8]> = [0x1e221820u32, 0xf9400020]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
            .into();
        let graph = CompiledGraph::compile_linked_owned(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            source.clone(),
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Optimized,
            2,
            abi,
            false,
            None,
            first.native_view(),
        )
        .unwrap();
        drop(first);
        assert!(first_weak.upgrade().is_some());
        let mut bytes = Vec::new();
        graph.export_native(&mut bytes);
        let restored = CompiledGraph::import_native(
            &bytes,
            0,
            0x1000,
            ExecutionMode::A64,
            abi,
            super::graph::Source {
                base: 0x1000,
                bytes: source,
                options: SemanticOptions::SSE2_FAST_FP,
            },
            2,
            graph.host_entry.clone(),
            second.native_view(),
            None,
            crate::x86_64::compiler::memory::AccessStrategy::select(),
        )
        .unwrap();
        drop(graph);
        assert!(first_weak.upgrade().is_none());
        let calls = Arc::new(AtomicUsize::new(0));
        let handle = second
            .tracker
            .begin_tracking(0x4000, 0x1000, 0, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        handle
            .register_action(Some(Arc::new({
                let calls = calls.clone();
                let backing = backing.clone();
                move |_, _| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    backing.write(0, &91u64.to_le_bytes()).unwrap();
                }
            })))
            .unwrap();
        let mut state = crate::guest::GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x = std::array::from_fn(|index| 0xaabbccdd00000000 | index as u64);
        state.registers.x[1] = 0x4000;
        state.registers.v = std::array::from_fn(|index| {
            [
                0x1122334400000000 | index as u64,
                0x8877665500000000 | index as u64,
            ]
        });
        state.registers.v[1][0] =
            (state.registers.v[1][0] & !u64::from(u32::MAX)) | u64::from(1_f32.to_bits());
        state.registers.v[2][0] &= !u64::from(u32::MAX);
        state
            .registers
            .set_nzcv(crate::a64::Nzcv::from_bits(0xa0000000));
        state.registers.set_fpcr(1 << 22);
        state.registers.fpsr = 0x08000000;
        let initial = state.clone();
        let mut expected = initial.clone();
        expected.pc = 0x1008;
        expected.registers.x[0] = 91;
        expected.registers.v[0] = [u64::from(f32::INFINITY.to_bits()), 0];
        fn mxcsr() -> u32 {
            let mut value = 0u32;
            // SAFETY: STMXCSR writes one initialized local and changes no controls.
            unsafe {
                core::arch::asm!("stmxcsr [{p}]", p = in(reg) &mut value, options(nostack));
            }
            value
        }
        let host_mxcsr = mxcsr();
        restored
            .execute_with_memory_and_system(
                &mut state,
                &*second,
                crate::guest::SystemRegisters::default(),
            )
            .unwrap();
        assert_eq!(state, expected, "{abi:?}");
        assert_eq!(mxcsr(), host_mxcsr);
        assert_eq!(
            (state.registers.x[0], calls.load(Ordering::Relaxed)),
            (91, 1)
        );
        drop(handle);
        drop(second);
        assert!(second_weak.upgrade().is_some());
        drop(restored);
        assert!(second_weak.upgrade().is_none());
    }
}

#[test]
fn a32_false_predicates_need_no_memory_and_advance_thumb_it() {
    use crate::guest::GuestState;
    for (mode, word) in [
        (ExecutionMode::Arm, 0x05910000u32),
        (ExecutionMode::Thumb, 0x6808),
        (ExecutionMode::Arm, 0x0d910b00),
        (ExecutionMode::Thumb, 0x0b00ed91),
    ] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    mode,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = GuestState {
                    pc: 0x1000,
                    mode,
                    ..Default::default()
                };
                actual.registers.x[1] = 0x4800;
                actual.registers.update_nzcv(|flags| flags.zero = false);
                if mode == ExecutionMode::Thumb {
                    actual.a32.it = 0x08;
                }
                let mut expected = actual.clone();
                let run = graph
                    .execute(&mut actual)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault);
                {
                    run.unwrap();
                    expected.pc += u64::from(crate::guest::instruction_size(mode, word));
                    expected.a32.it = 0;
                }
                assert_eq!(actual, expected);
            }
        }
    }
}
