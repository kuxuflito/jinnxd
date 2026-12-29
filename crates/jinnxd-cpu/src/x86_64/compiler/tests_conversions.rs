use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, floating::format::Format};

#[test]
fn graph_width_conversion_strategies_over_recorded_aliases() {
    let mut profiles = vec![(
        crate::test_fixture("guest-floating-width-register-no-f16c-source.tsv.zst"),
        false,
    )];
    if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx") {
        profiles.push((
            crate::test_fixture("guest-floating-width-register-default-source.tsv.zst"),
            true,
        ));
    }
    for (fixture, f16c) in profiles {
        let options = SemanticOptions {
            f16c,
            ..SemanticOptions::SSE2_FAST_FP
        };
        for line in fixture
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let fields: Vec<_> = line.split('\t').collect();
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let word = number(fields[1]) as u32;
            let bytes = word.to_le_bytes();
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1002, 0x1002, mode, &bytes, options, tier, abi,
                    )
                    .unwrap();
                    let mut actual = state(&fields, false, mode);
                    let expected =
                        super::tests_reference::fp_strategy_state(&fields, mode, options);
                    let run = code.execute(&mut actual).unwrap();
                    assert_eq!((run.event), (None));
                    assert_eq!(
                        actual, expected,
                        "{mode:?}/{word:08x}/{f16c}/{abi:?}/{tier:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn conversion_fault_keeps_prefix_and_staged_destination() {
    use crate::guest::{FpException, SemanticFault};
    for abi in [Abi::SystemV, Abi::Windows] {
        for rd in [7, 13] {
            for fpsr in [0, 0x0800009f] {
                let word = 0x1e63c1a0 | rd;
                let words = [0x91000400, word];
                let mut initial = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                initial.registers.x[0] = 1;
                initial.registers.set_fpcr(0x00800000 | (1 << 11));
                initial.registers.fpsr = fpsr;
                initial.registers.v[13] = [1, 0x0010000000000000];
                if rd != 13 {
                    initial.registers.v[rd as usize] = [0x8877665544332211, 0x123456789abcdef0];
                }
                let mut expected = initial.clone();
                expected.registers.x[0] += 1;
                expected.pc = 0x1004;
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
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
                    let mut actual = initial.clone();
                    let fault = graph.execute(&mut actual).unwrap_err();

                    assert!(matches!(
                        fault.fault,
                        SemanticFault::UnsupportedFloatingPointTrap {
                            address: 0x1004,
                            exception: FpException::Underflow
                        }
                    ));
                    assert_eq!(actual, expected);
                }
            }
        }
        // Lane zero sets underflow/inexact; lane one takes the enabled invalid
        // trap before updating FPSR. The whole vector destination stays old.
        let words = [0x91000400, 0x0e2169a7];
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.set_fpcr(1 << 8);
        initial.registers.fpsr = 0x80;
        initial.registers.v[13] = [0x7f80000133000000, 0];
        initial.registers.v[7] = [0x8877665544332211, 0x123456789abcdef0];
        let mut expected = initial.clone();
        expected.registers.x[0] = 1;
        expected.registers.fpsr |= 0x18;
        expected.pc = 0x1004;
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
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
            let mut actual = initial.clone();
            let fault = graph.execute(&mut actual).unwrap_err();

            assert!(matches!(
                fault.fault,
                SemanticFault::UnsupportedFloatingPointTrap {
                    address: 0x1004,
                    exception: FpException::InvalidOperation
                }
            ));
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn thumb_it_skips_half_conversion_helper_and_preserves_aliases() {
    let word = 0x2a42eeb3;
    let decoded = DecodedInstruction::decode(ExecutionMode::Thumb, word).unwrap();
    let Semantics::FloatConvert(value) = decoded.semantics() else {
        panic!("expected width conversion")
    };
    assert_eq!(
        (value.source, value.destination),
        (Format::Single, Format::Half)
    );
    for abi in [Abi::SystemV, Abi::Windows] {
        let mut initial = GuestState {
            pc: 0x1000,
            mode: ExecutionMode::Thumb,
            ..Default::default()
        };
        initial.registers.set_fpcr(1 << 8);
        initial.registers.fpsr = 0x80;
        initial.write_s(value.rn, 0x7f800001);
        initial.a32.it = 8;
        initial.registers.update_nzcv(|flags| flags.zero = false);
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.a32.it = 0;
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::Thumb,
                &word.to_le_bytes(),
                SemanticOptions::SSE2_FAST_FP,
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
fn native_conversion_differences_keep_independent_unicorn() {
    for (word, input, fpcr, result, flags, general) in [
        (
            0x1e624020_u32,
            0x3ff0000010000000,
            0,
            0x3f800000,
            0x10,
            false,
        ),
        (
            0x1e624020,
            0x7ff0123456789abc,
            1 << 25,
            0x7fc00000,
            1,
            false,
        ),
        (0x1e380020, 0x3fc00000, 0, 1, 0x10, true),
        (
            0x9e630020,
            0x8000000000000401,
            0,
            0x43e0000000000001,
            0x10,
            false,
        ),
    ] {
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.v[1][0] = input;
        initial.registers.x[1] = input;
        initial.registers.fpsr = 0x08000000;
        initial.registers.set_fpcr(fpcr);
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.registers.fpsr |= flags;
        if general {
            expected.registers.x[0] = result;
        } else {
            expected.registers.v[0] = [result, 0];
        }
        // Keep the measured architecture literals checked independently. Native
        // conversions ignore DN/status and may round twice for UCVTF64.
        let memory = jinnxd_memory::GuestAddressSpace::new(
            jinnxd_memory::GuestBacking::new(4096).unwrap(),
            39,
        )
        .unwrap();
        let mut architectural = initial.clone();
        DecodedInstruction::decode_with_options(
            ExecutionMode::A64,
            word,
            SemanticOptions::SSE2_FAST_FP,
        )
        .unwrap()
        .execute(
            &mut architectural,
            &memory,
            crate::guest::SystemRegisters::default(),
        )
        .unwrap();
        assert_eq!(architectural, expected);
        expected.registers.fpsr = initial.registers.fpsr;
        if word == 0x1e624020 && fpcr & (1 << 25) != 0 {
            expected.registers.v[0] = [0x7fc091a2, 0];
        }
        if word == 0x9e630020 {
            expected.registers.v[0] = [0x43e0000000000000, 0];
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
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

#[test]
fn half_midpoints_distinguish_f16c_from_exact_software() {
    // These literals are checked independently by the live Unicorn gate.
    let inputs = crate::test_fixture("fp-conversion-midpoints.tsv");
    for row in inputs.lines() {
        let f: Vec<_> = row.split('\t').map(number).collect();
        let (word, input, nearest, flags) = (f[0] as u32, f[1], f[2], f[3] as u32);
        let double = word == 0x1e63c020;
        let (floor, ceil) = if double {
            (0x3c00, 0x3c01)
        } else {
            (0x03ff, 0x0400)
        };
        let mut profiles = vec![SemanticOptions::SSE2_FAST_FP];
        if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx") {
            profiles.push(SemanticOptions {
                f16c: true,
                ..SemanticOptions::SSE2_FAST_FP
            });
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            for options in profiles.iter().copied() {
                let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                    .into_iter()
                    .map(|tier| {
                        (
                            tier,
                            CompiledGraph::compile_for_abi(
                                0x1000,
                                0x1000,
                                ExecutionMode::A64,
                                &word.to_le_bytes(),
                                options,
                                tier,
                                abi,
                            )
                            .unwrap(),
                        )
                    })
                    .collect();
                for negative in [false, true] {
                    for rounding in 0..4 {
                        for controls in [0, 1 << 24, 1 << 26, (1 << 24) | (1 << 26)] {
                            let result = match rounding {
                                0 => nearest,
                                1 if !negative => ceil,
                                2 if negative => ceil,
                                _ => floor,
                            } | if negative { 0x8000 } else { 0 };
                            let source_sign = if negative {
                                1_u64 << if double { 63 } else { 31 }
                            } else {
                                0
                            };
                            let mut initial = GuestState {
                                pc: 0x1000,
                                ..Default::default()
                            };
                            initial.registers.v[0] = [0x123456789abcdef0, 0x8877665544332211];
                            initial.registers.v[1][0] = input | source_sign;
                            initial.registers.set_fpcr((rounding << 22) | controls);
                            initial.registers.fpsr = 0x08000080;
                            let mut expected = initial.clone();
                            expected.pc += 4;
                            expected.registers.v[0] = [result, 0];
                            expected.registers.fpsr |= flags;
                            if options.f16c {
                                // D to H converts D to S under guest RC, then
                                // uses fixed-nearest F16C; S to H is nearest too.
                                let native = if double {
                                    let away =
                                        rounding == 1 && !negative || rounding == 2 && negative;
                                    if away && input > 0x3ff0020000000000 {
                                        0x3c01
                                    } else {
                                        0x3c00
                                    }
                                } else {
                                    nearest
                                };
                                expected.registers.v[0] =
                                    [native | if negative { 0x8000 } else { 0 }, 0];
                                expected.registers.fpsr = initial.registers.fpsr;
                            }
                            for (tier, graph) in &graphs {
                                let mut actual = initial.clone();
                                graph.execute(&mut actual).unwrap();
                                assert_eq!(
                                    actual, expected,
                                    "graph {word:08x}/{input:016x}/{abi:?}/{options:?}/{tier:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
