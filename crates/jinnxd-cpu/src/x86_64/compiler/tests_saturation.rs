use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, vector_integer::Operation};

#[test]
fn saturation_matches_recorded_widths_elements_and_aliases() {
    let options = SemanticOptions::SSE2_FAST_FP;
    let mut covered = std::collections::HashSet::new();
    let mut aliases = std::collections::HashSet::new();
    let mut elements = std::collections::HashSet::new();
    let mut cases = 0;
    for row in crate::test_fixture("guest-vector-saturation-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields[17], "-");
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
        let Operation::Saturating(kind) = value.operation else {
            continue;
        };
        covered.insert((mode, format!("{kind:?}"), value.element_bytes, value.signed));
        if let Some(index) = value.m_element {
            elements.insert((format!("{kind:?}"), value.element_bytes, index));
        }
        if value.destination.register == value.n.register {
            aliases.insert(mode);
        }
        let initial = state(&fields, false, mode);
        let expected = state(&fields, true, mode);
        cases += 1;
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
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(
                    actual, expected,
                    "graph {mode:?}/{word:08x}/{abi:?}/{tier:?}"
                );
            }
        }
    }
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        assert!(aliases.contains(&mode));
        for kind in ["Add", "Subtract"] {
            for width in [1, 2, 4, 8] {
                for signed in [false, true] {
                    assert!(covered.contains(&(mode, kind.to_string(), width, signed)));
                }
            }
        }
    }
    for round in [false, true] {
        let kind = format!("DoublingMultiplyHigh {{ round: {round} }}");
        for width in [2, 4] {
            for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
                assert!(covered.contains(&(mode, kind.clone(), width, true)));
            }
            for index in 0..16 / width {
                assert!(elements.contains(&(kind.clone(), width, index)));
            }
        }
    }
    for width in [1, 2, 4, 8] {
        for (kind, signed) in [
            ("Absolute", true),
            ("Negate", true),
            ("MixedAccumulate", true),
            ("MixedAccumulate", false),
        ] {
            assert!(covered.contains(&(ExecutionMode::A64, kind.to_string(), width, signed)));
        }
    }
    eprintln!(
        "native saturation: {cases} recorded states, {} ABI/tier executions",
        cases * 4
    );
}

fn check_single(word: u32, initial: &GuestState, expected: &GuestState) {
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
            code.execute(&mut actual).unwrap();
            assert_eq!(&actual, expected, "graph {word:08x}/{abi:?}/{tier:?}");
        }
    }
}

#[test]
fn saturation_checks_64_bit_overflow_carry_and_mixed_limits() {
    let minimum = 1u64 << 63;
    let maximum = minimum - 1;
    for (word, n, m, d, result, saturated) in [
        (0x5ef30da7, minimum, minimum, 0, minimum, true), // SQADD D7,D13,D19.
        (0x5ef30da7, maximum, 1, 0, maximum, true),
        (0x5ef30da7, u64::MAX, 1, 0, 0, false),
        (0x5ef32da7, minimum, 1, 0, minimum, true), // SQSUB.
        (0x5ef32da7, maximum, u64::MAX, 0, maximum, true),
        (0x5ef32da7, minimum, minimum, 0, 0, false),
        (0x7ef30da7, u64::MAX, 1, 0, u64::MAX, true), // UQADD.
        (0x7ef30da7, u64::MAX, 0, 0, u64::MAX, false),
        (0x7ef32da7, 0, 1, 0, 0, true), // UQSUB.
        (0x7ef32da7, 0, 0, 0, 0, false),
        (0x5ee079a7, minimum, 0, 0, maximum, true), // SQABS.
        (0x5ee079a7, maximum, 0, 0, maximum, false),
        (0x7ee079a7, minimum, 0, 0, maximum, true), // SQNEG.
        (0x7ee079a7, maximum, 0, 0, minimum + 1, false),
        (0x5ee039a7, u64::MAX, 0, minimum, maximum, false), // SUQADD D7,D13.
        (0x5ee039a7, u64::MAX, 0, u64::MAX, maximum, true),
        (0x5ee039a7, 0, 0, minimum, minimum, false),
        (0x5ee039a7, minimum, 0, u64::MAX, maximum, false),
        (0x5ee039a7, minimum, 0, 0, maximum, true),
        (0x7ee039a7, minimum, 0, u64::MAX, maximum, false), // USQADD.
        (0x7ee039a7, u64::MAX, 0, 0, 0, true),
        (0x7ee039a7, maximum, 0, u64::MAX, u64::MAX, true),
        (0x7ee039a7, minimum, 0, minimum, 0, false),
    ] {
        for qc in [0, 1 << 27] {
            let mut initial = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            initial.registers.v = std::array::from_fn(|i| {
                [0x8877665544332200 + i as u64, 0xabcdef0123456700 + i as u64]
            });
            initial.registers.v[7][0] = d;
            initial.registers.v[13][0] = n;
            initial.registers.v[19][0] = m;
            initial.registers.fpsr = 0x80 | qc;
            let mut expected = initial.clone();
            expected.pc += 4;
            expected.registers.v[7] = [result, 0];
            if saturated {
                expected.registers.fpsr |= 1 << 27;
            }
            check_single(word, &initial, &expected);
        }
    }
}

#[test]
fn thumb_it_skips_saturation_without_qc_or_alias_effects() {
    let word = 0x2054ef02; // VQADD.S8 Q1,Q1,Q2.
    let mut initial = GuestState {
        pc: 0x1000,
        mode: ExecutionMode::Thumb,
        ..Default::default()
    };
    initial.a32.it = 8;
    initial.registers.update_nzcv(|flags| flags.zero = false);
    initial.registers.v[1] = [0x7f7f7f7f7f7f7f7f; 2];
    initial.registers.v[2] = [0x0101010101010101; 2];
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc += 4;
    expected.a32.it = 0;
    check_single(word, &initial, &expected);
}

#[test]
fn aliased_saturating_multiply_keeps_prefix_and_qc_on_fault() {
    use crate::guest::{FpException, SemanticFault};
    let words: [u32; 3] = [0x91000400, 0x4f77da67, 0x1e63c109]; // ADD; SQRDMULH V7.8H,V19.8H,V7.H[7]; FCVT H9,D8.
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = 8;
    initial.registers.v[7] = [0x0001000200030004, 0x8000000600070008];
    initial.registers.v[19] = [0x8000800080008000; 2];
    initial.registers.v[8] = [1, 0x0123456789abcdef];
    initial.registers.v[9] = [0xabcdef0123456789, 0x0123456789abcdef];
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc = 0x1008;
    expected.registers.x[0] = 9;
    expected.registers.v[7] = [0x7fff7fff7fff7fff; 2];
    expected.registers.fpsr |= 1 << 27;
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
