use super::simd_corrections as corrections;

use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, vector_move::VectorMove};

fn compare_a32_selection(word: u32, initial: &GuestState, expected: &GuestState) {
    for fast_fp in [false, true] {
        let options = SemanticOptions {
            fast_fp,
            ..SemanticOptions::SSE2_FAST_FP
        };
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    initial.mode,
                    &word.to_le_bytes(),
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(
                    &actual, expected,
                    "graph {:?}/{word:08x}/{abi:?}/{tier:?}/{fast_fp}",
                    initial.mode
                );
            }
        }
    }
}

#[test]
fn native_a32_selection_matches_source_flags_lanes_and_aliases() {
    let mut cases = 0;
    let mut views = std::collections::HashSet::new();
    for row in crate::test_fixture("guest-scalar-select-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields[15], "-");
        assert_eq!(fields[17], "-");
        let mode = match fields[0] {
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = number(fields[1]) as u32;
        let Semantics::VectorMove(VectorMove::SelectA32 {
            destination,
            condition,
            ..
        }) = DecodedInstruction::decode(mode, word).unwrap().semantics()
        else {
            unreachable!()
        };
        views.insert((mode, condition, destination.bits));
        compare_a32_selection(
            word,
            &state(&fields, false, mode),
            &state(&fields, true, mode),
        );
        cases += 1;
    }
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        for condition in [0, 6, 10, 12] {
            for bits in [32, 64] {
                assert!(views.contains(&(mode, condition, bits)));
            }
        }
    }
    eprintln!(
        "native A32 selection: {cases} recorded states, {} ABI/tier/profile executions",
        cases * 8
    );
}

#[test]
fn a32_selection_keeps_nan_payloads_neighbors_and_host_fp_state() {
    fn mxcsr() -> u32 {
        let mut value = 0;
        // SAFETY: The initialized output word remains live for this store.
        unsafe {
            core::arch::asm!("stmxcsr [{value}]", value=in(reg)&mut value, options(nostack));
        }
        value
    }
    fn set_mxcsr(value: u32) {
        // SAFETY: Callers supply valid SSE2 controls or the saved host value.
        unsafe {
            core::arch::asm!("ldmxcsr [{value}]", value=in(reg)&value, options(nostack));
        }
    }
    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_mxcsr(self.0);
        }
    }
    let _restore = Restore(mxcsr());
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let word = if mode == ExecutionMode::Arm {
            0xfe601aa2
        } else {
            0x1aa2fe60
        };
        for pass in [false, true] {
            let mut initial = GuestState {
                pc: 0x1000,
                mode,
                ..Default::default()
            };
            initial.registers.v[0] = [0xff81234511223344, 0x8877665555667788];
            initial.registers.v[1] = [0x7fc5432199aabbcc, 0xabcdefabcdefabcd];
            initial
                .registers
                .set_nzcv(crate::a64::Nzcv::from_bits(if pass {
                    0
                } else {
                    0x80000000
                }));
            initial.a32.fp_nzcv = crate::a64::Nzcv::from_bits(if pass { 0x80000000 } else { 0 });
            initial.registers.set_fpcr(0x03c00000);
            initial.registers.fpsr = 0x0800009f;
            let mut expected = initial.clone();
            expected.pc += 4;
            expected.registers.v[0][1] = if pass {
                0xff81234555667788
            } else {
                0x7fc5432155667788
            };
            for host in [0x1f80, 0x7fbf, 0xbfc1, 0xdf82] {
                set_mxcsr(host);
                compare_a32_selection(word, &initial, &expected);
                assert_eq!(mxcsr(), host);
            }
        }
    }
}

#[test]
fn movement_matches_recording_across_abis_and_tiers() {
    let mut coverage = std::collections::HashSet::new();
    for line in crate::test_fixture("guest-movement-source.tsv.zst").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields[17], "-");
        if fields[15] != "-" {
            continue; // Factory-invalid UDF cases are covered by decoder tests.
        }
        let mode = match fields[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = number(fields[1]) as u32;
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        let view = match decoded.semantics() {
            Semantics::VectorMove(value) => match value {
                VectorMove::General {
                    to_gp,
                    signed,
                    lane,
                    ..
                } => format!("general/{to_gp}/{signed}/{}", lane.bits),
                VectorMove::PairGeneral { to_gp, single, .. } => format!("pair/{to_gp}/{single}"),
                VectorMove::Duplicate {
                    source, quad, size, ..
                } => format!(
                    "duplicate/{}/{quad}/{size}",
                    matches!(source, crate::guest::vector_move::Source::General(_))
                ),
                VectorMove::Immediate { operation, .. } => format!("immediate/{operation:?}"),
                VectorMove::Select { .. } => "select".into(),
                VectorMove::SelectA32 { .. } => "select_a32".into(),
            },
            Semantics::A64(_) => "copy".into(),
            Semantics::Floating(value)
                if matches!(value.operation, crate::guest::floating::Operation::Move) =>
            {
                "scalar_copy".into()
            }
            other => panic!("unexpected recorded movement {mode:?}/{word:08x}: {other:?}"),
        };
        coverage.insert((mode, view));
        let initial = state(&fields, false, mode);
        let mut expected = state(&fields, true, mode);
        if mode != ExecutionMode::A64 {
            expected.mode = if number(fields[9]) & 32 != 0 {
                ExecutionMode::Thumb
            } else {
                ExecutionMode::Arm
            };
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1002,
                    0x1002,
                    mode,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                let run = graph.execute(&mut actual).unwrap();
                assert_eq!((run.event), (None));
                assert_eq!(
                    actual, expected,
                    "graph {mode:?}/{word:08x}/{abi:?}/{tier:?}"
                );
            }
        }
    }
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        for operation in ["Copy", "Not", "Or", "Clear"] {
            assert!(coverage.contains(&(mode, format!("immediate/{operation}"))));
        }
    }
    assert!(coverage.contains(&(ExecutionMode::A64, "select".into())));
    assert!(coverage.contains(&(ExecutionMode::A64, "copy".into())));
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        for direction in [false, true] {
            for single in [false, true] {
                assert!(coverage.contains(&(mode, format!("pair/{direction}/{single}"))));
            }
            for bits in [8, 16, 32] {
                assert!(coverage.iter().any(|(m, view)| *m == mode
                    && view.starts_with(&format!("general/{direction}/"))
                    && view.ends_with(&format!("/{bits}"))));
            }
        }
        for general in [false, true] {
            for quad in [false, true] {
                for size in 0..3 {
                    assert!(
                        coverage.contains(&(mode, format!("duplicate/{general}/{quad}/{size}")))
                    );
                }
            }
        }
    }
}

#[test]
fn thumb_it_skips_native_movement_without_register_effects() {
    let word: u32 = 0x0b10ee80; // VDUP from R0 to D0.
    for abi in [Abi::SystemV, Abi::Windows] {
        let mut initial = GuestState {
            pc: 0x1000,
            mode: ExecutionMode::Thumb,
            ..Default::default()
        };
        initial.a32.it = 8;
        initial.registers.update_nzcv(|flags| flags.zero = false);
        initial.registers.x[0] = 0x88776655abcdef01;
        initial.registers.v[0] = [0x0123456789abcdef, 0xfedcba9876543210];
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.a32.it = 0;
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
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
            code.execute(&mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn movement_prefix_commits_before_conversion_fault() {
    use crate::guest::{FpException, SemanticFault};
    let words: [u32; 4] = [0x91000400, 0x0f00041f, 0x1e730da7, 0x1e63c0e8];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = 8;
    initial.registers.v[13] = [1, 0x8877665544332211];
    initial.registers.v[19] = [17, 0x0123456789abcdef];
    initial.registers.v[31] = [99, 100];
    initial.registers.v[7] = [123, 456];
    initial.registers.v[8] = [789, 1011];
    initial.registers.update_nzcv(|flags| flags.zero = true);
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc = 0x100c;
    expected.registers.x[0] = 9;
    expected.registers.v[31] = [0, 0];
    expected.registers.v[7] = [1, 0];
    let check = |fault: crate::guest::SemanticFault| {
        assert!(matches!(
            fault,
            SemanticFault::UnsupportedFloatingPointTrap {
                address: 0x100c,
                exception: FpException::Underflow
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
fn a32_selection_and_prefix_survive_corrected_pair_accumulate() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let words: [u32; 3] = if mode == ExecutionMode::Arm {
            [0xe3a00001, 0xfe601aa2, 0xf3f0f62f]
        } else {
            [0x2001, 0x1aa2fe60, 0xf62ffff0]
        }; // MOV; VSELGE.F32 S3,S1,S5; VPADAL.S8 D31,D31.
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
        initial.registers.x[0] = 8;
        initial.registers.v[0] = [0xff81234511223344, 0x8877665555667788];
        initial.registers.v[1] = [0x7fc5432199aabbcc, 0xabcdefabcdefabcd];
        initial.a32.fp_nzcv = crate::a64::Nzcv::from_bits(0x80000000);
        initial.registers.fpsr = 0x0800009f;
        let mut expected = initial.clone();
        expected.pc += prefix_bytes as u64 + 4;
        expected.registers.x[0] = 1;
        expected.registers.v[0][1] = 0xff81234555667788;
        let prefix = expected.clone();
        corrections::correct(words[2], &prefix, &mut expected);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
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
