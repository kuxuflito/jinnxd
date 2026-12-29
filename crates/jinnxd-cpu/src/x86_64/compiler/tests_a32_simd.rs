use super::tests_reference::{number, state};
use super::*;
use crate::guest::{SemanticOptions, Semantics};

#[test]
fn a32_allocated_simd_views_and_predicates() {
    use super::simd_features::{Features, with_features};
    let options = SemanticOptions {
        ssse3: true,
        ..SemanticOptions::SSE2_FAST_FP
    };
    let mut selected = std::collections::HashSet::new();
    for fixture in [
        "guest-vector-integer-source.tsv.zst",
        "guest-vector-saturation-source.tsv.zst",
        "guest-vector-widening-source.tsv.zst",
        "guest-vector-shift-source.tsv.zst",
        "guest-permutation-source.tsv.zst",
        "guest-movement-source.tsv.zst",
        "guest-floating-source.tsv.zst",
    ] {
        for line in crate::test_fixture(fixture).lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let mode = match fields[0] {
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => continue,
            };
            if fields[15] != "-" {
                continue;
            }
            let word = number(fields[1]) as u32;
            let decoded = DecodedInstruction::decode_with_options(mode, word, options).unwrap();
            let key = match decoded.semantics() {
                Semantics::VectorInteger(v) => format!(
                    "{:?}/{}/{}/{}",
                    v.operation, v.element_bytes, v.destination.offset, v.destination.bytes
                ),
                Semantics::VectorPermutation(v) => format!(
                    "{:?}/{}/{}",
                    v.operation, v.destination.offset, v.destination.bytes
                ),
                Semantics::VectorMove(v) if !v.ends_block() => {
                    format!("move/{:?}", std::mem::discriminant(&v))
                }
                Semantics::Floating(v)
                    if matches!(v.operation, crate::guest::floating::Operation::Move) =>
                {
                    format!("move/{}/{}/{}", v.double(), v.rd % 4, v.rn % 4)
                }
                _ => continue,
            };
            if !selected.insert((mode, key)) {
                continue;
            }
            let initial = state(&fields, false, mode);
            let mut expected = state(&fields, true, mode);
            super::simd_corrections::correct(word, &initial, &mut expected);
            for features in [
                Features::SSE2,
                Features {
                    avx: false,
                    ..Features::host()
                },
                Features::host(),
            ] {
                with_features(features, || {
                    let mut builder = lower::Builder::new();
                    if mode == ExecutionMode::Thumb {
                        let guarded = builder.guarded_simd(decoded, initial.pc).unwrap();
                        assert!(guarded.homes.len() <= 2, "{word:08x}: {:?}", guarded.homes);
                        builder = guarded.body;
                    } else {
                        assert!(builder.guest_instruction(decoded, initial.pc));
                    }
                    assert!(
                        !builder
                            .ir
                            .nodes
                            .iter()
                            .any(|node| matches!(node.operation, ir::Operation::Inline { .. }))
                    );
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
                                "{fixture}/{mode:?}/{word:08x}/{abi:?}/{tier:?}/sse41={}",
                                features.sse41
                            );
                        }
                    }
                });
            }
        }
    }
    assert!(selected.len() > 100);
}

#[test]
fn a32_allocated_widening_preserves_captured_unicorn_state() {
    let mut checked = 0;
    for fixture in [
        "guest-vector-widening-lane-unicorn.tsv",
        "guest-vector-fixed-shift-unicorn.tsv",
    ] {
        for line in crate::test_fixture(fixture).lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let mode = match fields[0] {
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => continue,
            };
            if fields[15] != "-" {
                continue;
            }
            let word = number(fields[1]) as u32;
            let mut initial = state(&fields, false, mode);
            initial.pc = 0x1000;
            let expected = state(&fields, true, mode);
            for abi in [Abi::SystemV, Abi::Windows] {
                let code = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    mode,
                    &word.to_le_bytes(),
                    SemanticOptions::host(),
                    Optimization::Optimized,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected, "{fixture}/{mode:?}/{word:08x}/{abi:?}");
            }
            checked += 1;
        }
    }
    assert!(checked > 300);
}

#[test]
fn a32_high_d_add_keeps_its_packed_operand_cost() {
    use crate::guest::vector_integer::{Binary, Operation};
    let decoded = crate::test_fixture("guest-vector-integer-source.tsv.zst")
        .lines()
        .find_map(|line| {
            let fields: Vec<_> = line.split('\t').collect();
            if fields[0] != "arm" || fields[15] != "-" {
                return None;
            }
            let decoded =
                DecodedInstruction::decode(ExecutionMode::Arm, number(fields[1]) as u32).unwrap();
            let Semantics::VectorInteger(value) = decoded.semantics() else {
                return None;
            };
            (matches!(value.operation, Operation::Binary(Binary::Add))
                && value.destination.offset == 8
                && value.n.offset == 8
                && value.m.offset == 8)
                .then_some(decoded)
        })
        .unwrap();
    let mut builder = lower::Builder::new();
    assert!(builder.guest_instruction(decoded, 0x1000));
    // Ordinary D arithmetic needs one packed add and one half insert.
    assert_eq!(
        builder
            .ir
            .nodes
            .iter()
            .filter(|node| matches!(node.operation, ir::Operation::Packed { .. }))
            .count(),
        2
    );
    assert!(!builder.ir.nodes.iter().any(|node| matches!(
        node.operation,
        ir::Operation::VectorGet { .. }
            | ir::Operation::VectorPut { .. }
            | ir::Operation::Inline { .. }
    )));
}
