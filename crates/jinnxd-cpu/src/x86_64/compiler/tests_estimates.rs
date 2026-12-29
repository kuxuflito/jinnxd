use super::tests_reference::{fp_strategy_state, number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, floating::Operation};

#[test]
fn estimate_strategies_agree_on_retained_inputs_and_both_abis() {
    let options = SemanticOptions {
        sse41: true,
        f16c: true,
        ..SemanticOptions::SSE2_FAST_FP
    };
    let mut profiles = vec![
        (
            crate::test_fixture("guest-floating-estimate-no-fma-source.tsv.zst"),
            options,
        ),
        (
            crate::test_fixture("guest-floating-estimate-slow-source.tsv.zst"),
            SemanticOptions {
                fast_fp: false,
                ..options
            },
        ),
        (
            crate::test_fixture("guest-floating-estimate-no-sse41-source.tsv.zst"),
            SemanticOptions {
                sse41: false,
                ..options
            },
        ),
    ];
    if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx") {
        profiles.push((
            crate::test_fixture("guest-floating-estimate-source.tsv.zst"),
            SemanticOptions {
                avx: true,
                fma: true,
                ..options
            },
        ));
    }
    for (fixture, options) in profiles {
        let mut coverage = std::collections::HashSet::new();
        let mut executed = 0;
        for row in fixture.lines() {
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
            let Semantics::Floating(value) = decoded.semantics() else {
                panic!("recorded estimate {mode:?}/{word:08x}")
            };
            let family = match value.operation {
                Operation::Estimate(v) => format!("{v:?}"),
                Operation::Refine(v) => format!("step-{v:?}"),
                other => panic!("unexpected {other:?}"),
            };
            coverage.insert((mode, family, value.double()));
            let initial = state(&fields, false, mode);
            let expected = fp_strategy_state(&fields, mode, options);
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
                    let run = code.execute(&mut actual).unwrap();
                    assert_eq!((run.event), (None));
                    assert_eq!(
                        actual, expected,
                        "graph {mode:?}/{word:08x}/{options:?}/{tier:?}/{abi:?}"
                    );
                }
            }
            executed += 1;
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for family in [
                "Reciprocal",
                "ReciprocalSqrt",
                "step-Reciprocal",
                "step-ReciprocalSqrt",
            ] {
                assert!(
                    coverage.contains(&(mode, family.into(), false)),
                    "missing {mode:?}/{family}/{options:?}"
                );
            }
        }
        for family in [
            "Reciprocal",
            "ReciprocalSqrt",
            "ReciprocalExponent",
            "step-Reciprocal",
            "step-ReciprocalSqrt",
        ] {
            assert!(
                coverage.contains(&(ExecutionMode::A64, family.into(), true)),
                "missing double {family}/{options:?}"
            );
        }
        eprintln!("estimate recorded profile {options:?}: {executed} inputs, both ABIs");
    }
}

#[test]
fn refinement_snapshots_aliases_and_selects_zero_infinity() {
    let mut profiles = vec![SemanticOptions {
        sse41: true,
        ..SemanticOptions::SSE2_FAST_FP
    }];
    if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx") {
        profiles.push(SemanticOptions {
            avx: true,
            fma: true,
            ..profiles[0]
        });
    }
    for options in profiles {
        for double in [false, true] {
            for destination in [13, 19] {
                let word: u32 = (if double { 0x4ef3fda0 } else { 0x4eb3fda0 }) | destination;
                let mut initial = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                initial.registers.v[13] = if double {
                    [0, 0x4000000000000000]
                } else {
                    [0x7f80000000000000, 0x4040000040000000]
                };
                initial.registers.v[19] = if double {
                    [0x7ff0000000000000, 0x3fe0000000000000]
                } else {
                    [0x000000007f800000, 0x408000003f000000]
                };
                let mut expected = initial.clone();
                expected.pc = 0x1004;
                expected.registers.v[destination as usize] = if double {
                    [0x3ff8000000000000, 0x3ff0000000000000]
                } else {
                    [0x3fc000003fc00000, 0xc09000003f800000]
                };
                for abi in [Abi::SystemV, Abi::Windows] {
                    for tier in [Optimization::Baseline, Optimization::Optimized] {
                        let code = CompiledGraph::compile_for_abi(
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
                        code.execute(&mut actual).unwrap();
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }
}

#[test]
fn estimate_lane_fault_keeps_prefix_fpsr_and_uncommitted_vector() {
    use crate::guest::{FpException, SemanticFault};
    for fast_fp in [false, true] {
        let options = SemanticOptions {
            fast_fp,
            ..SemanticOptions::SSE2_FAST_FP
        };
        let _host_restore = RestoreMxcsr(mxcsr());
        set_mxcsr(0xdf82);
        let words = [0x91000400u32, 0x4ea1d9a7];
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.set_fpcr(1 << 8);
        initial.registers.fpsr = 0x80;
        initial.registers.v[13] = [0x7f80000100000000, 0x3f8000003f800000];
        initial.registers.v[7] = [0x1122334455667788, 0x8877665544332211];
        let mut expected = initial.clone();
        expected.registers.x[0] = 1;
        expected.registers.fpsr = 0x82;
        expected.pc = 0x1004;
        let check = |fault: crate::guest::SemanticFault| {
            assert!(matches!(
                fault,
                SemanticFault::UnsupportedFloatingPointTrap {
                    address: 0x1004,
                    exception: FpException::InvalidOperation
                }
            ));
        };
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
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
                check(
                    code.execute(&mut actual)
                        .map(|run| run.event)
                        .map_err(|fault| fault.fault)
                        .unwrap_err(),
                );
                assert_eq!(mxcsr(), 0xdf82);
                assert_eq!(actual, expected);
            }
        }
    }
}

fn mxcsr() -> u32 {
    let mut value = 0;
    // SAFETY: SSE2 is required on x86-64 and the output word remains live.
    unsafe {
        core::arch::asm!("stmxcsr [{value}]",value=in(reg)&mut value,options(nostack));
    }
    value
}
fn set_mxcsr(value: u32) {
    // SAFETY: Callers supply either a saved MXCSR or valid masked test values.
    unsafe {
        core::arch::asm!("ldmxcsr [{value}]",value=in(reg)&value,options(nostack));
    }
}
struct RestoreMxcsr(u32);
impl Drop for RestoreMxcsr {
    fn drop(&mut self) {
        set_mxcsr(self.0);
    }
}

#[test]
fn estimate_entries_restore_host_fp_control_and_status() {
    let _restore = RestoreMxcsr(mxcsr());
    let x87 = x87_control();
    let mut profiles = vec![
        SemanticOptions {
            sse41: true,
            ..SemanticOptions::SSE2_FAST_FP
        },
        SemanticOptions {
            fast_fp: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    ];
    if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx") {
        profiles.push(SemanticOptions {
            avx: true,
            fma: true,
            sse41: true,
            ..SemanticOptions::SSE2_FAST_FP
        });
    }
    for options in profiles {
        let fixture = if !options.fast_fp {
            crate::test_fixture("guest-floating-estimate-slow-source.tsv.zst")
        } else if options.fma {
            crate::test_fixture("guest-floating-estimate-source.tsv.zst")
        } else {
            crate::test_fixture("guest-floating-estimate-no-fma-source.tsv.zst")
        };
        let mut covered = std::collections::HashSet::new();
        for row in fixture.lines() {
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
            let Semantics::Floating(value) =
                DecodedInstruction::decode_with_options(mode, word, options)
                    .unwrap()
                    .semantics()
            else {
                unreachable!()
            };
            if !covered.insert((
                mode,
                format!("{:?}/{:?}", value.operation, value.view),
                value.double(),
            )) {
                continue;
            }
            for abi in [Abi::SystemV, Abi::Windows] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1002,
                    0x1002,
                    mode,
                    &word.to_le_bytes(),
                    options,
                    Optimization::Optimized,
                    abi,
                )
                .unwrap();
                for host in [0x1f80, 0x7fbf, 0xbfc1, 0xdf82] {
                    let mut actual = state(&fields, false, mode);
                    set_mxcsr(host);
                    graph.execute(&mut actual).unwrap();
                    assert_eq!(mxcsr(), host);
                    assert_eq!(x87_control(), x87);
                    assert_eq!(actual, fp_strategy_state(&fields, mode, options));
                }
            }
        }
    }
}

#[test]
fn thumb_it_skips_estimates_without_fp_effects() {
    let word = 0xe56effbbu32;
    let mut initial = GuestState {
        mode: ExecutionMode::Thumb,
        pc: 0x1000,
        ..Default::default()
    };
    initial.a32.it = 0x08;
    initial.registers.set_fpcr(1 << 8);
    initial.registers.fpsr = 0x80;
    initial.registers.v[15] = [0x7f8000017f800001, 0x7f8000017f800001];
    initial.registers.v[7] = [0x1122334455667788, 0x8877665544332211];
    let mut expected = initial.clone();
    expected.pc = 0x1004;
    expected.a32.it = 0;
    for fast_fp in [false, true] {
        let options = SemanticOptions {
            fast_fp,
            ..SemanticOptions::SSE2_FAST_FP
        };
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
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
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

fn x87_control() -> u16 {
    let mut value = 0_u16;
    // SAFETY: FNSTCW writes the valid live two-byte control-word buffer.
    unsafe {
        core::arch::asm!("fnstcw [{value}]", value=in(reg)&mut value, options(nostack));
    }
    value
}
