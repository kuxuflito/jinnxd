use super::tests_reference::{number, state};
use super::*;
use crate::guest::{
    GuestState, SemanticOptions, Semantics,
    floating::integer_convert::{Direction, View},
};

#[test]
fn integer_conversion_strategies_over_recorded_inputs_both_abis() {
    let mut profiles = vec![(
        crate::test_fixture("guest-floating-integer-register-no-sse41-source.tsv.zst"),
        false,
    )];
    if std::is_x86_feature_detected!("sse4.1") {
        profiles.push((
            crate::test_fixture("guest-floating-integer-register-source.tsv.zst"),
            true,
        ));
    }
    for (fixture, sse41) in profiles {
        let options = SemanticOptions {
            sse41,
            ..SemanticOptions::SSE2_FAST_FP
        };
        let mut modes = [0; 3];
        let mut views = [0; 5];
        let mut directions = [0; 2];
        let mut scaled = [0; 2];
        let mut widths = [0; 2];
        for line in fixture
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!((fields[15], fields[17]), ("-", "-"));
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let word = number(fields[1]) as u32;
            let decoded = DecodedInstruction::decode_with_options(mode, word, options).unwrap();
            let Semantics::IntegerConvert(value) = decoded.semantics() else {
                panic!("expected typed integer conversion {mode:?}/{word:08x}")
            };
            modes[match mode {
                ExecutionMode::A64 => 0,
                ExecutionMode::Arm => 1,
                ExecutionMode::Thumb => 2,
            }] += 1;
            views[match value.view {
                View::General => 0,
                View::Scalar => 1,
                View::Vector { .. } => 2,
                View::A32Scalar => 3,
                View::A32Vector { .. } => 4,
            }] += 1;
            directions[usize::from(matches!(value.direction, Direction::IntegerToFloat))] += 1;
            scaled[usize::from(value.fractional_bits != 0)] += 1;
            widths[usize::from(value.integer_bits == 64)] += 1;
            for abi in [Abi::SystemV, Abi::Windows] {
                let expected = super::tests_reference::fp_strategy_state(&fields, mode, options);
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
                    let mut actual = state(&fields, false, mode);
                    let run = code.execute(&mut actual).unwrap();
                    assert_eq!(run.event, None);
                    assert_eq!(
                        actual, expected,
                        "graph {mode:?}/{word:08x}/{sse41}/{abi:?}/{tier:?}"
                    );
                }
            }
        }
        assert!(modes.iter().all(|count| *count > 0));
        assert!(views.iter().all(|count| *count > 0));
        assert!(directions.iter().all(|count| *count > 0));
        assert!(scaled.iter().all(|count| *count > 0));
        assert!(widths.iter().all(|count| *count > 0));
    }
}

#[test]
fn thumb_it_skips_integer_math_conversion_without_effects() {
    use crate::guest::floating::round::Mode;
    let word = crate::test_fixture("guest-floating-integer-source.tsv.zst")
        .lines().find_map(|line| {
            let fields: Vec<_> = line.split('\t').collect();
            if fields.first().copied() != Some("thumb") { return None; }
            let word = number(fields[1]) as u32;
            let decoded = DecodedInstruction::decode(ExecutionMode::Thumb, word).unwrap();
            matches!(decoded.semantics(), Semantics::IntegerConvert(value)
                if matches!(value.direction, Direction::FloatToInteger(round) if matches!(round, Mode::Nearest)))
                .then_some(word)
        }).expect("recorded nearest conversion absent");
    for abi in [Abi::SystemV, Abi::Windows] {
        let options = SemanticOptions::SSE2_FAST_FP;
        let mut initial = GuestState {
            pc: 0x1000,
            mode: ExecutionMode::Thumb,
            ..Default::default()
        };
        initial.a32.it = 8;
        initial.registers.update_nzcv(|flags| flags.zero = false);
        initial.registers.set_fpcr(1 << 22);
        initial.registers.fpsr = 0x80;
        initial.registers.v = std::array::from_fn(|index| {
            [
                0x8877665544332200 + index as u64,
                0xabcdef0123456700 + index as u64,
            ]
        });
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.a32.it = 0;
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::Thumb,
                &word.to_le_bytes(),
                options,
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            graph.execute(&mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn gp64_double_rounding_and_simd_keep_graph_prefix() {
    let options = SemanticOptions::SSE2_FAST_FP;
    let words = [0x9e6301a7, 0x7e61d9a7];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[13] = u64::MAX;
    initial.registers.v[13] = [u64::MAX, 0x8877665544332211];
    initial.registers.v[7] = [0xabcdef0102030405, 0x8877665544332211];
    initial.registers.set_fpcr(1 << 22);
    initial.registers.fpsr = 0x80;
    for abi in [Abi::SystemV, Abi::Windows] {
        for (count, result) in [(1, 0x43f0000000000001), (2, 0x43f0000000000000)] {
            let mut expected = initial.clone();
            expected.pc += count as u64 * 4;
            expected.registers.v[7] = [result, 0];
            // GP64 UCVTF converts the shifted half then adds its low bit;
            // upward rounding produces the next double above 2^64. The SIMD
            // split32 path and the independent architecture result are 2^64.
            // Neither native path publishes MXCSR exception status.
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    // The prefix body leaves at its unpublished fall-through.
                    &bytes[..count * 4],
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                graph.execute(&mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn integer_conversion_homes_commit_before_later_width_fault() {
    use crate::guest::{FpException, SemanticFault};
    let words = [0x9e6301a7, 0x9e7900e0, 0x91000401, 0x1e63c1a8];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let options = SemanticOptions::SSE2_FAST_FP;
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[13] = 17;
    initial.registers.x[0] = 99;
    initial.registers.x[1] = 123;
    initial.registers.v[13] = [1, 0x8877665544332211];
    initial.registers.v[8] = [0xabcdef0123456789, 0x0123456789abcdef];
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc = 0x100c;
    expected.registers.v[7] = [0x4031000000000000, 0];
    expected.registers.x[0] = 17;
    expected.registers.x[1] = 18;
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &bytes,
                options,
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            let fault = graph.execute(&mut actual).unwrap_err();
            assert!(matches!(
                fault.fault,
                SemanticFault::UnsupportedFloatingPointTrap {
                    address: 0x100c,
                    exception: FpException::Underflow
                }
            ));
            assert_eq!(actual, expected);
        }
    }
}
