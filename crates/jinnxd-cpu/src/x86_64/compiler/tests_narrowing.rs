use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, vector_integer::Operation};

#[test]
fn narrowing_matches_recording_with_qc_halves_and_aliases() {
    let options = SemanticOptions::SSE2_FAST_FP;
    let mut covered = std::collections::HashSet::new();
    let mut aliases = std::collections::HashSet::new();
    let mut cases = 0;
    for row in crate::test_fixture("guest-vector-narrowing-source.tsv.zst").lines() {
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
        let Operation::Narrow(kind) = value.operation else {
            continue;
        };
        covered.insert((
            mode,
            format!("{kind:?}"),
            value.element_bytes,
            value.destination.offset,
        ));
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
        for kind in ["Plain", "Signed", "Unsigned", "SignedToUnsigned"] {
            for width in [1, 2, 4] {
                for offset in [0, 8] {
                    assert!(covered.contains(&(mode, kind.to_string(), width, offset)));
                }
            }
        }
    }
    eprintln!(
        "native narrowing: {cases} recorded states, {} ABI/tier executions",
        cases * 4
    );
}

#[test]
fn aliased_narrowing_keeps_low_half_and_sets_qc_on_clamp() {
    let word = 0x4e2148e7u32; // SQXTN2 V7.16B,V7.8H.
    for (source, upper, saturated) in [
        (
            [0x0001000200030004, 0x0005000600070008],
            0x0506070801020304,
            false,
        ),
        (
            [0x007f0080ff80ff7f, 0x0000000100028000],
            0x000102807f7f8080,
            true,
        ),
    ] {
        for qc in [0, 1 << 27] {
            let mut initial = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            initial.registers.v[7] = source;
            initial.registers.fpsr = 0x80 | qc;
            let mut expected = initial.clone();
            expected.pc += 4;
            expected.registers.v[7] = [source[0], upper];
            if saturated {
                expected.registers.fpsr |= 1 << 27;
            }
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
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

#[test]
fn thumb_it_skips_saturating_narrowing_without_setting_qc() {
    let word = 0x4284ffb2u32; // VQMOVN.S16 D4,Q2: destination aliases the source.
    let mut initial = GuestState {
        pc: 0x1000,
        mode: ExecutionMode::Thumb,
        ..Default::default()
    };
    initial.a32.it = 8;
    initial.registers.update_nzcv(|flags| flags.zero = false);
    initial.registers.v = std::array::from_fn(|i| [u64::MAX - i as u64, 0x8000800080008000]);
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc += 4;
    expected.a32.it = 0;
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
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn completed_narrowing_and_qc_survive_later_helper_fault() {
    use crate::guest::{FpException, SemanticFault};
    let words: [u32; 3] = [0x91000400, 0x4e2148e7, 0x1e63c109]; // ADD; aliased SQXTN2; FCVT H9,D8.
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = 8;
    initial.registers.v[7] = [0x007f0080ff80ff7f, 0x0000000100028000];
    initial.registers.v[8] = [1, 0x0123456789abcdef];
    initial.registers.v[9] = [0xabcdef0123456789, 0x0123456789abcdef];
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc = 0x1008;
    expected.registers.x[0] = 9;
    expected.registers.v[7][1] = 0x000102807f7f8080;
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
