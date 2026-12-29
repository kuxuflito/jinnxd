//! Focused A32 allocated FP view, predicate and ABI witnesses.
use super::tests_reference::{native_strategy, number, state};
use super::*;
use crate::guest::{
    SemanticOptions, Semantics,
    floating::{Operation, format::Format},
};

#[test]
fn a32_allocated_fp_source_views_and_abis() {
    let fast = SemanticOptions::SSE2_FAST_FP;
    let native = SemanticOptions {
        avx: true,
        fma: true,
        sse41: true,
        f16c: true,
        ..fast
    };
    let mut selected = std::collections::HashSet::new();
    for (fixture, options) in [
        ("guest-floating-source.tsv.zst", fast),
        (
            "guest-floating-comparison-source.tsv.zst",
            SemanticOptions { avx: true, ..fast },
        ),
        ("guest-floating-accumulate-source.tsv.zst", native),
        (
            "guest-floating-accumulate-no-fma-source.tsv.zst",
            SemanticOptions { avx: true, ..fast },
        ),
        ("guest-floating-minmax-source.tsv.zst", native),
        ("guest-floating-rounding-source.tsv.zst", native),
        (
            "guest-floating-rounding-no-sse41-source.tsv.zst",
            SemanticOptions {
                avx: true,
                fma: true,
                ..fast
            },
        ),
        (
            "guest-floating-width-register-default-source.tsv.zst",
            native,
        ),
        ("guest-floating-integer-register-source.tsv.zst", native),
        (
            "guest-floating-integer-register-no-sse41-source.tsv.zst",
            fast,
        ),
        ("guest-floating-estimate-source.tsv.zst", native),
    ] {
        for row in crate::test_fixture(fixture).lines() {
            let f: Vec<_> = row.split('\t').collect();
            let mode = match f[0] {
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => continue,
            };
            if f[15] != "-" || f[16] != "-" {
                continue;
            }
            let word = number(f[1]) as u32;
            let decoded = DecodedInstruction::decode_with_options(mode, word, options).unwrap();
            let allocated = match decoded.semantics() {
                Semantics::Floating(v) => {
                    !matches!(v.operation, Operation::Move)
                        && (matches!(v.operation, Operation::Round(_))
                            || native_strategy(v, options))
                }
                Semantics::FloatConvert(v) => {
                    options.f16c || (v.source != Format::Half && v.destination != Format::Half)
                }
                Semantics::IntegerConvert(_) => true,
                _ => false,
            };
            if !allocated || !selected.insert((fixture, mode, word)) {
                continue;
            }
            let initial = state(&f, false, mode);
            let expected = state(&f, true, mode);
            let mut builder = lower::Builder::new();
            assert!(
                builder.floating_a32(decoded, initial.pc),
                "{fixture}/{word:08x}"
            );
            assert!(!builder.ir.nodes.iter().any(|n| matches!(
                n.operation,
                ir::Operation::Inline { .. } | ir::Operation::PackedFlags(flags::Packed::Store)
            )));
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let compiled = CompiledGraph::compile_for_abi(
                        initial.pc,
                        initial.pc,
                        mode,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    compiled.execute(&mut actual).unwrap();
                    assert_eq!(
                        actual, expected,
                        "graph {fixture}/{word:08x}/{abi:?}/{tier:?}"
                    );
                }
            }
        }
    }
    assert!(selected.len() > 40);
}

#[test]
fn a32_allocated_fpscr_views_and_whole_instruction_predicates() {
    use crate::a64::Nzcv;
    use crate::guest::{GuestState, SystemRegisters};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 39).unwrap();
    let options = SemanticOptions {
        avx: true,
        ..SemanticOptions::SSE2_FAST_FP
    };
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        for base in [0xeee14a10u32, 0xeef10a10, 0xeef1fa10, 0xeeb41b42] {
            for taken in [false, true] {
                let word = if mode == ExecutionMode::Thumb {
                    base.rotate_left(16)
                } else {
                    base & 0x0fff_ffff
                };
                let decoded = DecodedInstruction::decode_with_options(mode, word, options).unwrap();
                let mut initial = GuestState {
                    pc: 0x1000,
                    mode,
                    ..Default::default()
                };
                initial.registers.set_nzcv(Nzcv {
                    zero: taken,
                    carry: true,
                    ..Default::default()
                });
                initial.registers.x[4] = 0xa3c0009f;
                initial.registers.v = std::array::from_fn(|i| {
                    [0x3ff0000000000000 + i as u64, 0x4000000000000000 + i as u64]
                });
                initial.registers.set_fpcr(0x00400000);
                initial.registers.fpsr = 0x08000010;
                initial.a32.ge = 13;
                initial.a32.q = true;
                initial.a32.big_endian = true;
                initial.a32.fp_nzcv = Nzcv::from_bits(0xb0000000);
                initial.a32.it = if mode == ExecutionMode::Thumb {
                    0x08
                } else {
                    0
                };
                let mut expected = initial.clone();
                decoded
                    .execute(&mut expected, &memory, SystemRegisters::default())
                    .unwrap();
                let mut builder = lower::Builder::new();
                let guarded = builder.guarded_floating_a32(decoded, initial.pc).unwrap();
                assert!(!guarded.homes.contains(&lower::Home::Nzcv));
                assert!(guarded.homes.len() <= 3);
                for abi in [Abi::SystemV, Abi::Windows] {
                    for tier in [Optimization::Baseline, Optimization::Optimized] {
                        let code = CompiledGraph::compile_for_abi(
                            initial.pc,
                            initial.pc,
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
                            "graph {mode:?}/{word:08x}/{taken}/{abi:?}/{tier:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a32_round_without_sse41_matches_retained_native_round() {
    use super::simd_features::{Features, with_features};
    use crate::guest::floating::{View, round::Mode};
    let options = SemanticOptions {
        avx: true,
        fma: true,
        ..SemanticOptions::SSE2_FAST_FP
    };
    let mut checked = 0;
    for row in crate::test_fixture("guest-floating-rounding-no-sse41-source.tsv.zst").lines() {
        let f: Vec<_> = row.split('\t').collect();
        let mode = match f[0] {
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => continue,
        };
        let word = number(f[1]) as u32;
        let decoded = DecodedInstruction::decode_with_options(mode, word, options).unwrap();
        let Semantics::Floating(value) = decoded.semantics() else {
            continue;
        };
        let Operation::Round(round) = value.operation else {
            continue;
        };
        if !matches!(round.mode, Mode::Zero)
            && (!matches!(value.view, View::A32Vector { .. })
                || matches!(round.mode, Mode::Away | Mode::Guest))
        {
            continue;
        }
        let initial = state(&f, false, mode);
        let expected = state(&f, true, mode);
        with_features(Features::SSE2, || {
            let mut builder = lower::Builder::new();
            assert!(builder.floating_a32(decoded, initial.pc));
            assert!(builder.ir.nodes.iter().any(|node| matches!(
                node.operation,
                ir::Operation::FpMathCall {
                    mode: 6..=9,
                    bits: 0,
                    ..
                }
            )));
            for abi in [Abi::SystemV, Abi::Windows] {
                let code = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    mode,
                    &word.to_le_bytes(),
                    options,
                    Optimization::Optimized,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected, "{word:08x}/{abi:?}");
            }
        });
        checked += 1;
    }
    assert!(checked > 100);
}

#[test]
fn a32_scalar_and_vector_fma_select_their_paths() {
    use crate::guest::floating::View;
    use packed::Packed as P;
    let options = SemanticOptions::SSE2_FAST_FP;
    // Without FMA, scalar VFMA uses two native operations and its vector counterpart calls the
    // software FP helper. The selection precedes extraction.
    let mut checked = [false; 2];
    for row in crate::test_fixture("guest-floating-accumulate-no-fma-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        if fields[0] != "arm" {
            continue;
        }
        let decoded = DecodedInstruction::decode_with_options(
            ExecutionMode::Arm,
            number(fields[1]) as u32,
            options,
        )
        .unwrap();
        let Semantics::Floating(value) = decoded.semantics() else {
            continue;
        };
        if !matches!(
            value.operation,
            Operation::MultiplyAdd {
                fused: true,
                subtract: false,
                negate: false,
            }
        ) || value.double()
        {
            continue;
        }
        let scalar = matches!(value.view, View::A32Scalar);
        let mut builder = lower::Builder::new();
        assert_eq!(builder.floating_a32(decoded, 0x1000), scalar);
        if scalar {
            for kind in [P::Mulss, P::Addss] {
                assert_eq!(builder.ir.nodes.iter().filter(|node| matches!(node.operation, ir::Operation::Packed { kind: k, .. } if k as u8 == kind as u8)).count(), 1);
            }
        } else {
            assert!(builder.ir.nodes.is_empty());
        }
        checked[usize::from(scalar)] = true;
    }
    assert_eq!(checked, [true, true]);
}

#[test]
fn a32_compare_canonical_flags_needs_no_lahf() {
    use crate::{a64::Nzcv, guest::GuestState};
    let options = SemanticOptions {
        avx: true,
        ..SemanticOptions::SSE2_FAST_FP
    };
    for double in [false, true] {
        let base = if double { 0xeeb41b42u32 } else { 0xeeb41a42 };
        for signaling in [false, true] {
            for abi in [Abi::SystemV, Abi::Windows] {
                let word = base | if signaling { 0x80 } else { 0 };
                let decoded =
                    DecodedInstruction::decode_with_options(ExecutionMode::Arm, word, options)
                        .unwrap();
                let Semantics::Floating(value) = decoded.semantics() else {
                    panic!()
                };
                assert!(matches!(value.operation, Operation::Flags(s) if s == signaling));
                let mut builder = lower::Builder::new_for_abi(abi);
                assert!(builder.floating_a32(decoded, 0x1000));
                assert_eq!(
                    builder
                        .ir
                        .nodes
                        .iter()
                        .filter(|node| matches!(
                            node.operation,
                            ir::Operation::PackedFlags(flags::Packed::FpCanonical { .. })
                        ))
                        .count(),
                    1
                );
                assert!(!builder.ir.nodes.iter().any(|node| matches!(
                    node.operation,
                    ir::Operation::PackedFlags(flags::Packed::Fp { .. })
                        | ir::Operation::Inline { .. }
                )));
                let one = if double {
                    0x3ff0000000000000
                } else {
                    0x3f800000
                };
                let two = if double {
                    0x4000000000000000
                } else {
                    0x40000000
                };
                let sign = if double { 1u64 << 63 } else { 1u64 << 31 };
                let infinity = if double {
                    0x7ff0000000000000
                } else {
                    0x7f800000
                };
                let quiet = if double { 1u64 << 51 } else { 1u64 << 22 };
                for (n, m, nzcv) in [
                    (one, two, 0x80000000),
                    (two, one, 0x20000000),
                    (one, one, 0x60000000),
                    (0, sign, 0x60000000),
                    (infinity, one, 0x20000000),
                    (infinity | quiet | 1, one, 0x30000000),
                    (one, infinity | 1, 0x30000000),
                ] {
                    let mut initial = GuestState {
                        pc: 0x1000,
                        mode: ExecutionMode::Arm,
                        ..Default::default()
                    };
                    initial.registers.v = [[0x1122334455667788, 0x8877665544332211]; 32];
                    if double {
                        initial.write_d(value.rn, n);
                        initial.write_d(value.rm, m);
                    } else {
                        initial.write_s(value.rn, n as u32);
                        initial.write_s(value.rm, m as u32);
                    }
                    initial.registers.fpsr = 0x08000000;
                    initial.a32.ge = 13;
                    initial.a32.q = true;
                    let mut expected = initial.clone();
                    expected.pc += 4;
                    expected.a32.fp_nzcv = Nzcv::from_bits(nzcv);
                    for tier in [Optimization::Baseline, Optimization::Optimized] {
                        let code = CompiledGraph::compile_for_abi(
                            0x1000,
                            0x1000,
                            ExecutionMode::Arm,
                            &word.to_le_bytes(),
                            options,
                            tier,
                            abi,
                        )
                        .unwrap();
                        let mut actual = initial.clone();
                        code.execute(&mut actual).unwrap();
                        assert_eq!(actual, expected, "{word:08x}/{n:x}/{m:x}/{abi:?}/{tier:?}");
                    }
                }
            }
        }
    }
}
