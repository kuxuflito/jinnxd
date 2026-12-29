use super::simd_corrections as corrections;

use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, vector_integer::Operation};

#[test]
fn widening_matches_recording_and_corrected_odd_d_architecture() {
    let options = SemanticOptions::SSE2_FAST_FP;
    let mut covered = std::collections::HashSet::new();
    let mut selected = std::collections::HashSet::new();
    let mut aliases = std::collections::HashSet::new();
    let mut cases = 0;
    let mut faults = 0;
    let mut compiled_instruction = None;
    let mut compiled = Vec::new();
    let fixtures = [
        crate::test_fixture("guest-vector-widening-source.tsv.zst"),
        crate::test_fixture("guest-vector-fixed-shift-source.tsv.zst"),
    ];
    for row in fixtures.iter().flat_map(|fixture| fixture.lines()) {
        let fields: Vec<_> = row.split('\t').collect();
        if fields[15] != "-" {
            continue;
        }
        let mode = match fields[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = number(fields[1]) as u32;
        let decoded = DecodedInstruction::decode_with_options(mode, word, options).unwrap();
        let Semantics::VectorInteger(value) = decoded.semantics() else {
            continue;
        };
        let Operation::Widen(kind) = value.operation else {
            continue;
        };
        covered.insert((
            mode,
            format!("{kind:?}"),
            value.element_bytes,
            value.n.offset,
        ));
        if value.destination.register == value.n.register {
            aliases.insert(mode);
        }
        if let Some(element) = value.m_element {
            selected.insert((mode, value.element_bytes, element));
        }
        let initial = state(&fields, false, mode);
        let source_fault = fields[17] != "-";
        let mut expected = if source_fault {
            initial.clone()
        } else {
            state(&fields, true, mode)
        };
        corrections::correct(word, &initial, &mut expected);
        if source_fault {
            faults += 1;
        }
        let check =
            |result: Result<Option<crate::guest::GuestEvent>, crate::guest::SemanticFault>| {
                {
                    result.unwrap();
                };
            };
        cases += 1;
        if compiled_instruction != Some((mode, word)) {
            compiled.clear();
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1002,
                        0x1002,
                        mode,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    compiled.push((abi, tier, code));
                }
            }
            compiled_instruction = Some((mode, word));
        }
        for (abi, tier, code) in &compiled {
            let mut actual = initial.clone();
            check(
                code.execute(&mut actual)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault),
            );
            assert_eq!(
                actual, expected,
                "graph {mode:?}/{word:08x}/{abi:?}/{tier:?}"
            );
        }
    }
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        assert!(aliases.contains(&mode));
    }
    assert_eq!(faults, 312);
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        for width in [2, 4, 8] {
            for family in [
                "Binary { kind: Add, wide_n: false }",
                "Binary { kind: Add, wide_n: true }",
                "Binary { kind: Subtract, wide_n: false }",
                "Binary { kind: Subtract, wide_n: true }",
                "Binary { kind: Multiply, wide_n: false }",
                "MultiplyAccumulate { subtract: false }",
                "MultiplyAccumulate { subtract: true }",
                "AbsoluteDifference { accumulate: false }",
                "PairAdd { accumulate: false }",
                "PairAdd { accumulate: true }",
            ] {
                assert!(
                    covered
                        .iter()
                        .any(|entry| entry.0 == mode && entry.1 == family && entry.2 == width),
                    "missing {mode:?}/{family}/{width}"
                );
            }
        }
    }
    for width in [2, 4, 8] {
        assert!(covered.iter().any(|entry| entry.0 == ExecutionMode::A64
            && entry.1 == "AcrossAdd"
            && entry.2 == width));
        for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
            assert!(
                covered
                    .iter()
                    .any(|entry| entry.0 == mode && entry.1 == "FixedShift" && entry.2 == width)
            );
        }
    }
    assert!(selected.contains(&(ExecutionMode::A64, 4, 7)));
    assert!(selected.contains(&(ExecutionMode::A64, 8, 3)));
    assert!(
        covered
            .iter()
            .any(|entry| entry.0 == ExecutionMode::A64 && entry.3 == 8)
    );
    eprintln!(
        "native widening: {cases} recorded states, {} ABI/tier executions",
        cases * 4
    );
}

#[test]
fn unsigned_widened_product_keeps_aliases_and_fp_fault_prefix() {
    use crate::guest::{FpException, SemanticFault};
    let words: [u32; 3] = [0x91000400, 0x6fa7aa67, 0x1e63c109]; // ADD; UMULL2 V7.2D,V19.4S,V7.S[3]; FCVT H9,D8.
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = 8;
    initial.registers.v[7] = [0x0001000200030004, 0xffffffff00000006];
    initial.registers.v[19] = [0x0123456789abcdef, 0x80000000ffffffff];
    initial.registers.v[8] = [1, 0x0123456789abcdef];
    initial.registers.v[9] = [0xabcdef0123456789, 0x0123456789abcdef];
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x08000080;
    let mut expected = initial.clone();
    expected.pc = 0x1008;
    expected.registers.x[0] = 9;
    expected.registers.v[7] = [0xfffffffe00000001, 0x7fffffff80000000];
    let check = |fault: crate::guest::SemanticFault| {
        assert!(matches!(
            fault,
            SemanticFault::UnsupportedFloatingPointTrap {
                address: 0x1008,
                exception: FpException::Underflow
            }
        ));
    };
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                initial.mode,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            check(
                code.execute(&mut actual)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap_err(),
            );
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn completed_odd_d_pair_sum_and_accumulate_preserve_prefix() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let words: [u32; 3] = if mode == ExecutionMode::Arm {
            [0xe3a00001, 0xf3f0f22f, 0xf3f0f62f]
        } else {
            [0x2001, 0xf22ffff0, 0xf62ffff0]
        }; // MOV; VPADDL.S8 D31,D31; VPADAL.S8 D31,D31.
        let prefix_bytes = if mode == ExecutionMode::Arm { 4 } else { 2 };
        let mut bytes = words[0].to_le_bytes()[..prefix_bytes].to_vec();
        bytes.extend(words[1..].iter().flat_map(|word| word.to_le_bytes()));
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            tpidr_el0: 0xabcdef,
            ..Default::default()
        };
        initial.exclusive.address = 0x4800;
        initial.registers.v[15] = [0x0011002200330044, 0x0102030405060708];
        initial.registers.fpsr = 0x08000080;
        let mut expected = initial.clone();
        expected.pc = 0x1000 + prefix_bytes as u64 + 4;
        expected.registers.x[0] = 1;
        expected.registers.v[15][1] = 0x00030007000b000f;
        let accumulated = expected.clone();
        corrections::correct(words[2], &accumulated, &mut expected);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    mode,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn thumb_it_predicates_odd_d_pair_accumulate_and_advances() {
    let word = 0xf62ffff0u32; // VPADAL.S8 D31,D31.
    for zero in [false, true] {
        let mut initial = GuestState {
            pc: 0x1000,
            mode: ExecutionMode::Thumb,
            ..Default::default()
        };
        initial.a32.it = 8;
        initial.registers.update_nzcv(|flags| flags.zero = zero);
        initial.registers.v[15] = [0x0011002200330044, u64::MAX];
        initial.registers.fpsr = 0x08000080;
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.a32.it = 0;
        if zero {
            expected.registers.v[15][1] = 0xfffdfffdfffdfffd;
        }
        let check =
            |result: Result<Option<crate::guest::GuestEvent>, crate::guest::SemanticFault>| {
                {
                    result.unwrap();
                };
            };
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    initial.mode,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                check(
                    code.execute(&mut actual)
                        .map(|run| run.event)
                        .map_err(|fault| fault.fault),
                );
                assert_eq!(actual, expected);
            }
        }
    }
}
