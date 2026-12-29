use super::simd_corrections as corrections;

use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, crypto::Operation};

fn compare(word: u32, initial: &GuestState, expected: &GuestState) {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
                initial.pc,
                initial.pc,
                initial.mode,
                &word.to_le_bytes(),
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            code.execute(&mut actual).unwrap();
            assert_eq!(
                &actual, expected,
                "graph {:?}/{word:08x}/{abi:?}/{tier:?}",
                initial.mode
            );
        }
    }
}

#[test]
fn polynomial_products_match_recorded_views_widths_and_aliases() {
    let mut covered = std::collections::HashSet::new();
    let mut aliases = std::collections::HashSet::new();
    let mut cases = 0;
    for row in crate::test_fixture("guest-crypto-source.tsv.zst").lines() {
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
        let Semantics::Crypto(value) = DecodedInstruction::decode(mode, word).unwrap().semantics()
        else {
            unreachable!()
        };
        let Operation::Polynomial { bits, widen } = value.operation else {
            continue;
        };
        covered.insert((mode, bits, widen, value.destination.bytes, value.n.offset));
        if value.destination.register == value.n.register
            || value.destination.register == value.m.register
        {
            aliases.insert(mode);
        }
        compare(
            word,
            &state(&fields, false, mode),
            &state(&fields, true, mode),
        );
        cases += 1;
    }
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        assert!(aliases.contains(&mode));
        for bits in [8, 64] {
            for offset in [0, 8] {
                assert!(covered.contains(&(mode, bits, true, 16, offset)));
            }
        }
        if mode != ExecutionMode::A64 {
            for bytes in [8, 16] {
                assert!(covered.contains(&(mode, 8, false, bytes, 0)));
            }
        }
    }
    eprintln!(
        "native polynomial: {cases} recorded states, {} ABI/tier executions",
        cases * 4
    );
}

#[test]
fn aliased_wide_products_keep_high_bit_without_integer_carry() {
    for (input, output) in [
        (1u64 << 63, [0, 1 << 62]),
        (u64::MAX, [0x5555555555555555; 2]),
        (0, [0; 2]),
    ] {
        let mut initial = GuestState {
            pc: 0x1002,
            ..Default::default()
        };
        initial.registers.v = std::array::from_fn(|i| [0xabcdef0123456789 + i as u64; 2]);
        initial.registers.v[7][1] = input;
        initial.registers.fpsr = 0x0800009f;
        let mut expected = initial.clone();
        expected.registers.v[7] = output;
        expected.pc += 4;
        compare(0x4ee7e0e7, &initial, &expected);
    }
}

#[test]
fn thumb_it_skips_polynomial_without_writes_or_extra_count() {
    let mut initial = GuestState {
        pc: 0x1002,
        mode: ExecutionMode::Thumb,
        tpidr_el0: 0xabcdef,
        ..Default::default()
    };
    initial.a32.it = 8;
    initial.registers.v = [[u64::MAX, 0x8000000000000080]; 32];
    initial.registers.fpsr = 0x0800009f;
    let mut expected = initial.clone();
    expected.pc += 4;
    expected.a32.it = 0;
    compare(0x0e00efa0, &initial, &expected);
}

#[test]
fn odd_d_byte_and_mixed_d_inputs_snapshot_shared_backing() {
    for arm in [0xf3001910u32, 0xf2a32e04, 0xf2a34e04] {
        let thumb = ((arm & 0x00ffffff)
            | if arm & (1 << 24) == 0 {
                0xef000000
            } else {
                0xff000000
            })
        .rotate_right(16);
        for (mode, word) in [(ExecutionMode::Arm, arm), (ExecutionMode::Thumb, thumb)] {
            for qc in [0, 1 << 27] {
                let mut initial = GuestState {
                    pc: 0x1002,
                    mode,
                    ..Default::default()
                };
                initial.registers.v = std::array::from_fn(|i| [0xabcdef0123456789 + i as u64; 2]);
                initial.registers.v[0][0] = u64::MAX;
                initial.registers.v[1][1] = 1 << 63;
                initial.registers.v[2][0] = 3;
                initial.registers.fpsr = 0x9f | qc;
                let mut expected = initial.clone();
                expected.pc += 4;
                if arm == 0xf3001910 {
                    expected.registers.v[0][1] = 0x5555555555555555;
                } else {
                    expected.registers.v[if arm == 0xf2a32e04 { 1 } else { 2 }] = [1 << 63, 1];
                }
                compare(word, &initial, &expected);
            }
        }
    }
}

#[test]
fn completed_polynomial_and_prefix_survive_pair_accumulate() {
    for (arm, input, output) in [
        (
            0xf3000910u32,
            u64::MAX,
            [0x5555555555555555, 0x123456789abcdef0],
        ),
        (0xf2a00e00, 1 << 63, [0, 1 << 62]),
    ] {
        for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
            let thumb = ((arm & 0x00ffffff)
                | if arm & (1 << 24) == 0 {
                    0xef000000
                } else {
                    0xff000000
                })
            .rotate_right(16);
            let words = if mode == ExecutionMode::Arm {
                [0xe3a00001, arm, 0xf3f0f62f]
            } else {
                [0x2001, thumb, 0xf62ffff0]
            };
            let mut bytes = Vec::new();
            for (index, word) in words.iter().enumerate() {
                bytes.extend_from_slice(
                    &word.to_le_bytes()[..if mode == ExecutionMode::Thumb && index == 0 {
                        2
                    } else {
                        4
                    }],
                );
            }
            let mut initial = GuestState {
                pc: 0x1000,
                mode,
                tpidr_el0: 0xabcdef,
                ..Default::default()
            };
            initial.registers.x[0] = 8;
            initial.registers.v = [[0x1122334455667788, 0x8877665544332211]; 32];
            initial.registers.v[0] = [input, 0x123456789abcdef0];
            initial.registers.fpsr = 0x0800009f;
            initial.exclusive.address = 0x4800;
            let mut expected = initial.clone();
            expected.pc = if mode == ExecutionMode::Arm {
                0x1008
            } else {
                0x1006
            };
            expected.registers.x[0] = 1;
            expected.registers.v[0] = output;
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
}
