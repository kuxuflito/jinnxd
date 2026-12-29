use super::tests_reference::{number, state};
use super::*;

#[test]
fn simd_chain_retains_vector_values_and_qc() {
    use crate::guest::{GuestState, SemanticOptions, SystemRegisters};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
    let words = [
        0x4eff0fffu32,
        0x4eff5fff,
        0x6ebfb7ff,
        0x4e1f73ff,
        0x4edf6bff,
        0x6ea04bff,
        0x4ebf9fff,
    ];
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        pc: 0x1000,
        mode: ExecutionMode::A64,
        ..Default::default()
    };
    initial.registers.v = std::array::from_fn(|r| {
        [
            0x7fff80007fff8000u64.wrapping_add(r as u64),
            0x8080808080808080,
        ]
    });
    initial.registers.fpsr = 0x91;
    initial.registers.set_fpcr(0x03c00000);
    let mut expected = initial.clone();
    for word in words {
        DecodedInstruction::decode(ExecutionMode::A64, word)
            .unwrap()
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
    }
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &bytes,
                SemanticOptions::host(),
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            code.execute(&mut actual).unwrap();
            assert_eq!(actual, expected, "{abi:?}/{tier:?}");
        }
    }
}

#[test]
fn simd_sse2_tables_preserve_active_bytes_and_aliases() {
    use crate::guest::{SemanticOptions, Semantics, vector_permutation::Operation};
    let fixture = crate::test_fixture("guest-permutation-source.tsv.zst");
    let mut cases = std::collections::BTreeMap::new();
    for row in fixture.lines() {
        let f: Vec<_> = row.split('\t').collect();
        if f[0] != "a64" || f[15] != "-" {
            continue;
        }
        let word = number(f[1]) as u32;
        let decoded = DecodedInstruction::decode(ExecutionMode::A64, word).unwrap();
        let Semantics::VectorPermutation(value) = decoded.semantics() else {
            continue;
        };
        let Operation::Table { length, extension } = value.operation else {
            continue;
        };
        if value.n.register != 31 || value.destination.register != 31 {
            continue;
        }
        cases.insert(
            (length, extension, value.destination.bytes),
            (
                word,
                state(&f, false, ExecutionMode::A64),
                state(&f, true, ExecutionMode::A64),
            ),
        );
    }
    assert_eq!(cases.len(), 16);
    super::simd_features::with_features(super::simd_features::Features::SSE2, || {
        for (word, initial, expected) in cases.values() {
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let compiled = CompiledGraph::compile_for_abi(
                        0x1002,
                        0x1002,
                        ExecutionMode::A64,
                        &word.to_le_bytes(),
                        SemanticOptions::host(),
                        tier,
                        abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    compiled.execute(&mut actual).unwrap();
                    assert_eq!(actual, *expected, "{word:08x}/{abi:?}/{tier:?}");
                }
            }
        }
    });
}

#[test]
fn floating_signs_keep_allocated_vectors_and_preserve_status() {
    // FABS/FNEG are bit operations even for signaling NaNs, and scalar writes
    // clear every inactive bit. The aliasing second operation reads the first.
    let sequences = [
        [0x1e20_c020, 0x1e21_4000], // fabs s0,s1; fneg s0,s0
        [0x1e60_c020, 0x1e61_4000], // fabs d0,d1; fneg d0,d0
        [0x0ea0_f820, 0x2ea0_f800], // fabs v0.2s,v1.2s; fneg v0.2s,v0.2s
        [0x4ea0_f820, 0x6ea0_f800], // fabs v0.4s,v1.4s; fneg v0.4s,v0.4s
        [0x4ee0_f820, 0x6ee0_f800], // fabs v0.2d,v1.2d; fneg v0.2d,v0.2d
    ];
    for words in sequences {
        for abi in [Abi::SystemV, Abi::Windows] {
            let mut initial = crate::guest::GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            initial.registers.v[0] = [u64::MAX; 2];
            initial.registers.v[1] = [0xfff00000ff800001, 0x800000007ff00001];
            initial.registers.set_fpcr(crate::a64::FPCR_MASK);
            initial.registers.fpsr = crate::a64::FPSR_MASK;
            let mut expected = initial.clone();
            let mut builder = lower::Builder::new_for_abi(abi);
            for word in words {
                let decoded = DecodedInstruction::decode(ExecutionMode::A64, word).unwrap();
                if let Some(instruction) = decoded.a64_fast() {
                    builder.instruction(instruction, 0x1000);
                } else {
                    assert!(builder.guest_instruction(decoded, 0x1000));
                }
                assert!(
                    !builder
                        .ir
                        .nodes
                        .iter()
                        .any(|node| matches!(node.operation, ir::Operation::Inline { .. }))
                );
            }
            assert_eq!(
                builder
                    .ir
                    .nodes
                    .iter()
                    .filter(|node| matches!(node.operation, ir::Operation::LoadVector(_)))
                    .count(),
                1
            );
            assert!(
                !builder
                    .ir
                    .nodes
                    .iter()
                    .any(|node| matches!(node.operation, ir::Operation::StoreVector(_)))
            );
            // Independent bitwise oracle: clear then toggle each lane sign.
            let double = words[0] & (1 << 22) != 0;
            let scalar = words[0] & 0x1000_0000 != 0;
            let quad = words[0] & (1 << 30) != 0;
            let mask = if double {
                1u64 << 63
            } else {
                0x8000000080000000
            };
            expected.registers.v[0] = initial.registers.v[1].map(|v| v | mask);
            if scalar && !double {
                expected.registers.v[0][0] &= u64::from(u32::MAX);
            }
            if scalar || !quad {
                expected.registers.v[0][1] = 0;
            }
            expected.pc += 8;
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    crate::guest::SemanticOptions::host(),
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected, "{words:x?} {abi:?} {tier:?}");
            }
        }
    }
}

#[test]
fn fast_fp_and_software_nan_priority_are_distinct() {
    // Fast FP emits ADDSS; software prefers the second signaling NaN.
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            for fast_fp in [false, true] {
                let options = crate::guest::SemanticOptions {
                    fast_fp,
                    ..crate::guest::SemanticOptions::host()
                };
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &0x1e22_2820u32.to_le_bytes(),
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut state = crate::guest::GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.v[1] = [0x7fc00011, 0];
                state.registers.v[2] = [0x7f800022, 0];
                code.execute(&mut state).unwrap();
                assert_eq!(
                    state.registers.v[0],
                    [if fast_fp { 0x7fc00011 } else { 0x7fc00022 }, 0],
                    "{abi:?}/{tier:?}/{fast_fp}"
                );
                assert_eq!(state.registers.fpsr & 1, u32::from(!fast_fp));
            }
        }
    }
}

#[test]
fn allocated_fp_values_match_the_recorded_families() {
    use super::tests_reference::{number, state};
    let options = crate::guest::SemanticOptions::host();
    let fixtures = [
        "guest-floating-source.tsv.zst",
        "guest-floating-width-source.tsv.zst",
        "guest-floating-integer-source.tsv.zst",
        "guest-floating-integer-register-source.tsv.zst",
        "guest-floating-minmax-source.tsv.zst",
        "guest-floating-pair-add-default-source.tsv.zst",
        "guest-floating-estimate-source.tsv.zst",
        "guest-floating-rounding-source.tsv.zst",
        "guest-floating-rounding-no-sse41-source.tsv.zst",
        "guest-floating-integer-no-sse41-source.tsv.zst",
        "guest-floating-integer-register-no-sse41-source.tsv.zst",
    ];
    let mut covered = 0;
    for name in fixtures {
        let options = crate::guest::SemanticOptions {
            sse41: !name.contains("no-sse41") && options.sse41,
            ..options
        };
        let fixture = crate::test_fixture(name);
        let mut seen = std::collections::HashSet::new();
        for row in fixture.lines().filter(|r| r.starts_with("a64\t")) {
            let fields: Vec<_> = row.split('\t').collect();
            let word = number(fields[1]) as u32;
            if !seen.insert(word) {
                continue;
            }
            let decoded =
                DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options).unwrap();
            let mut builder = lower::Builder::new_for_abi(Abi::SystemV);
            if !builder.guest_instruction(decoded, 0x1002) {
                continue;
            }
            let initial = state(&fields, false, ExecutionMode::A64);
            let expected = state(&fields, true, ExecutionMode::A64);
            for abi in [Abi::SystemV, Abi::Windows] {
                let code = CompiledGraph::compile_for_abi(
                    0x1002,
                    0x1002,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    options,
                    Optimization::Optimized,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                // FPSR publication by native paths is checked separately.
                assert_eq!(
                    actual.registers.v, expected.registers.v,
                    "{name}/{word:08x}/{abi:?}"
                );
                assert_eq!(
                    actual.registers.x, expected.registers.x,
                    "{name}/{word:08x}/{abi:?}"
                );
            }
            covered += 1;
        }
    }
    assert!(covered > 100, "native recorded coverage {covered}");
}

#[test]
fn allocated_fp_control_status_and_qc_views_preserve_state() {
    let words = [
        0xd51b4401u32,
        0x1e222820,
        0x4e250c83,
        0xd53b4426,
        0xd51b4427,
        0xd53b4408,
        0x1e27c029,
        0xd53b442a,
    ];
    let options = crate::guest::SemanticOptions::host();
    let mut builder = lower::Builder::new();
    for (index, word) in words.iter().copied().enumerate() {
        let decoded =
            DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options).unwrap();
        if let Some(fast) = decoded.a64_fast() {
            builder.instruction(fast, 0x1000 + index as u64 * 4);
        } else {
            assert!(builder.guest_instruction(decoded, 0x1000 + index as u64 * 4));
        }
    }
    assert!(!builder.ir.nodes.iter().any(|node| matches!(
        node.operation,
        ir::Operation::Inline { .. } | ir::Operation::StoreVector(_)
    )));
    assert_eq!(
        builder
            .ir
            .nodes
            .iter()
            .filter(|node| matches!(node.operation, ir::Operation::FpControl))
            .count(),
        1
    );
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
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
            let mut state = crate::guest::GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[1] = 1 << 22;
            state.registers.x[7] = 0x80;
            state.registers.v[1] = [0x3fc00000, 0];
            state.registers.v[2] = [0x33800000, 0];
            state.registers.v[4] = [0x7f7f7f7f7f7f7f7f; 2];
            state.registers.v[5] = [0x0101010101010101; 2];
            code.execute(&mut state).unwrap();
            assert_eq!(state.registers.v[0], [0x3fc00001, 0]);
            assert_eq!(state.registers.v[9], [0x40000000, 0]);
            assert_eq!(
                (
                    state.registers.x[6],
                    state.registers.x[8],
                    state.registers.x[10]
                ),
                (1 << 27, 1 << 22, 0x80)
            );
            assert_eq!(
                (state.registers.fpcr(), state.registers.fpsr),
                (1 << 22, 0x80)
            );
        }
    }
}

#[test]
fn enabled_fp_traps_belong_to_software_helper_paths() {
    use crate::guest::{FpException, GuestState, SemanticFault};
    let words = [0xd28000e4u32, 0x1e222820];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    for fast_fp in [false, true] {
        let options = crate::guest::SemanticOptions {
            fast_fp,
            ..crate::guest::SemanticOptions::host()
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
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.set_fpcr(1 << 8);
                state.registers.fpsr = 0x80;
                state.registers.v[0] = [0x1234, 0x5678];
                state.registers.v[1] = [0x7f800001, 0];
                state.registers.v[2] = [0x3f800000, 0];
                let run = code
                    .execute(&mut state)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault);
                assert_eq!(state.registers.x[4], 7);
                assert_eq!(state.registers.fpsr, 0x80);
                if fast_fp {
                    assert_eq!(state.registers.v[0], [0x7fc00001, 0]);
                    assert_eq!(state.pc, 0x1008);
                } else {
                    let fault = run.unwrap_err();
                    assert!(matches!(
                        fault,
                        SemanticFault::UnsupportedFloatingPointTrap {
                            address: 0x1004,
                            exception: FpException::InvalidOperation
                        }
                    ));
                    assert_eq!(state.registers.v[0], [0x1234, 0x5678]);
                    assert_eq!(state.pc, 0x1004);
                }
            }
        }
    }
}

#[test]
fn math_round_returns_stay_in_xmm_across_feature_profiles() {
    use crate::guest::floating::{Operation as Fp, View, round::Mode};
    let options = crate::guest::SemanticOptions::host();
    let fixture = crate::test_fixture("guest-floating-rounding-source.tsv.zst");
    let word=fixture.lines().filter(|row|row.starts_with("a64\t")).find_map(|row| {
        let fields:Vec<_>=row.split('\t').collect();
        let word=number(fields[1]) as u32;
        let decoded=DecodedInstruction::decode_with_options(ExecutionMode::A64,word,options).unwrap();
        matches!(decoded.semantics(),crate::guest::Semantics::Floating(value) if matches!(value.view,View::A64 {scalar:false,quad:true}) && !value.double() && matches!(value.operation,Fp::Round(round) if matches!(round.mode,Mode::Guest))).then_some(word)
    }).unwrap();
    let decoded =
        DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options).unwrap();
    let crate::guest::Semantics::Floating(value) = decoded.semantics() else {
        unreachable!()
    };
    for features in [
        simd_features::Features::SSE2,
        simd_features::Features {
            avx: false,
            ..simd_features::Features::host()
        },
        simd_features::Features::host(),
    ] {
        simd_features::with_features(features, || {
            let mut builder = lower::Builder::new_for_abi(Abi::SystemV);
            assert!(builder.guest_instruction(decoded, 0x1000));
            assert_eq!(
                builder
                    .ir
                    .nodes
                    .iter()
                    .filter(|node| matches!(node.operation, ir::Operation::FpMathCall { .. }))
                    .count(),
                4
            );
            assert!(!builder.ir.nodes.iter().any(|node| matches!(
                node.operation,
                ir::Operation::VectorGet { .. }
                    | ir::Operation::VectorPut { .. }
                    | ir::Operation::Inline { .. }
            )));
            for abi in [Abi::SystemV, Abi::Windows] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    options,
                    Optimization::Optimized,
                    abi,
                )
                .unwrap();
                let mut state = crate::guest::GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.v[usize::from(value.rn)] = [0xc02000003fc00000, 0xc086666640466666];
                state.registers.fpsr = 0x80;
                code.execute(&mut state).unwrap();
                assert_eq!(
                    state.registers.v[usize::from(value.rd)],
                    [0xc000000040000000, 0xc080000040400000],
                    "SSE4.1={}/AVX={}/{abi:?}",
                    features.sse41,
                    features.avx
                );
                assert_eq!(state.registers.fpsr, 0x80);
            }
        });
    }
}

#[test]
fn fixed_math_calls_preserve_results() {
    use crate::guest::{GuestState, SemanticOptions};
    let options = SemanticOptions {
        sse41: false,
        ..SemanticOptions::host()
    };
    for (word, integer) in [(0x1e244020_u32, false), (0x1e200020, true)] {
        for abi in [Abi::SystemV, Abi::Windows] {
            let decoded =
                DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options).unwrap();
            let mut builder = lower::Builder::new_for_abi(abi);
            assert!(builder.guest_instruction(decoded, 0x1000));
            let calls: Vec<_> = builder
                .ir
                .nodes
                .iter()
                .filter(|node| matches!(node.operation, ir::Operation::FpMathCall { .. }))
                .collect();
            assert_eq!(calls.len(), 1);
            assert!(matches!(
                calls[0].operation,
                ir::Operation::FpMathCall { mode: 0, .. }
            ));
            let code = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &word.to_le_bytes(),
                options,
                Optimization::Optimized,
                abi,
            )
            .unwrap();
            let mut actual = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            actual.registers.v[1][0] = 0x3fc00000;
            actual.registers.fpsr = 0x80;
            code.execute(&mut actual).unwrap();
            if integer {
                assert_eq!(actual.registers.x[0], 2);
            } else {
                assert_eq!(actual.registers.v[0], [0x40000000, 0]);
            }
            assert_eq!(actual.registers.fpsr, 0x80);
        }
    }
}
