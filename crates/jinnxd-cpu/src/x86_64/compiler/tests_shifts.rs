use super::simd_corrections as corrections;

use super::tests_reference::{number, state};
use super::*;
use crate::guest::{
    GuestState, SemanticOptions, Semantics,
    vector_integer::{Operation, Shift},
};

fn compare(word: u32, initial: &GuestState, expected: &GuestState) {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
                0x1002,
                0x1002,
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
fn shifts_match_recorded_widths_counts_halves_aliases_and_qc() {
    let fixture = if let Some(path) = std::env::var_os("JINNXD_NATIVE_SHIFT_SOURCE") {
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("cannot read shift reference {path:?}: {error}"))
    } else {
        crate::test_fixture("guest-vector-shift-source.tsv.zst")
    };
    let mut covered = std::collections::HashSet::new();
    let mut aliases = std::collections::HashSet::new();
    let mut cases = 0;
    let mut undefined = 0;
    for row in fixture.lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let mode = match fields[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = number(fields[1]) as u32;
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        assert_eq!(fields[17], "-");
        if fields[15] != "-" {
            let callback: Vec<_> = fields[15].split(':').collect();
            assert_eq!(callback[0], "und");
            assert_eq!(
                decoded.trap_event(0x1002),
                Some(crate::guest::GuestEvent::Undefined {
                    address: number(callback[1]),
                    word: number(callback[2]) as u32
                })
            );
            undefined += 1;
            continue;
        }
        let Semantics::VectorInteger(value) = decoded.semantics() else {
            unreachable!()
        };
        let Operation::Shift(kind) = value.operation else {
            unreachable!()
        };
        let family = match kind {
            Shift::Immediate { .. } => "immediate",
            Shift::Register { .. } => "register",
            Shift::Narrow { .. } => "narrow",
            Shift::Widen { .. } => "widen",
        };
        covered.insert((mode, family, value.element_bytes));
        if value.destination.register == value.n.register
            || value.destination.register == value.m.register
        {
            aliases.insert(mode);
        }
        let initial = state(&fields, false, mode);
        let mut expected = state(&fields, true, mode);
        corrections::correct(word, &initial, &mut expected);
        compare(word, &initial, &expected);
        cases += 1;
    }
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        assert!(aliases.contains(&mode));
        for width in [1, 2, 4, 8] {
            for family in ["immediate", "register"] {
                assert!(
                    covered.contains(&(mode, family, width)),
                    "missing {mode:?}/{family}/{width}"
                );
            }
        }
        for width in [1, 2, 4] {
            assert!(covered.contains(&(mode, "narrow", width)));
        }
        for width in [2, 4, 8] {
            assert!(covered.contains(&(mode, "widen", width)));
        }
    }
    assert!(undefined > 0);
    eprintln!(
        "native shifts: {cases} recorded states, {} ABI/tier executions, {undefined} decoded Undefined rows",
        cases * 4
    );
}

#[test]
fn register_rounding_and_saturation_check_signed_counts() {
    for (word, input, counts, output, saturates) in [
        (
            0x6ef355b3u32,
            [u64::MAX, 1 << 63],
            [0xff, 0xc0],
            [1 << 63, 1],
            false,
        ),
        (
            0x4ef34da7,
            [i64::MAX as u64, 1 << 63],
            [1, 0xff],
            [i64::MAX as u64, 0xc000000000000000],
            true,
        ),
        (0x6ef34da7, [1, 0], [64, 127], [u64::MAX, 0], true),
        (
            0x4ef345a7,
            [1 << 63, i64::MAX as u64],
            [0x80, 64],
            [u64::MAX, 0],
            false,
        ),
        (
            0x6ef355a7,
            [u64::MAX, u64::MAX],
            [0xbf, 0x80],
            [0, 0],
            false,
        ),
    ] {
        for qc in [0, 1 << 27] {
            let mut initial = GuestState {
                pc: 0x1002,
                ..Default::default()
            };
            initial.registers.v = std::array::from_fn(|i| [0xabcdef0000000000 + i as u64; 2]);
            initial.registers.v[13] = input;
            initial.registers.v[19] = counts;
            initial.registers.fpsr = 0x9f | qc;
            let mut expected = initial.clone();
            expected.pc += 4;
            expected.registers.v[(word & 31) as usize] = output;
            expected.registers.fpsr |= u32::from(saturates) << 27;
            compare(word, &initial, &expected);
        }
    }
}

#[test]
fn rounded_narrowing_widens_rounding_add_and_retains_adjacent_d() {
    for (arm, input, output, saturates) in [
        (0xf2984954u32, 0x7fffff7fu32, 0x7fffu16, true),
        (0xf2984954, 0x7fffff80, 0x7fff, true),
        (0xf3984954, 0xffffff7f, 0xffff, true),
        (0xf3984954, 0xffffff80, 0xffff, true),
        (0xf3984854, 0x7fffff80, 0xffff, true),
    ] {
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
                initial.registers.v = [[0x8877665544332211, 0xabcdef0123456789]; 32];
                initial.registers.v[2] = [u64::from(input) * 0x100000001; 2];
                initial.registers.fpsr = 0x9f | qc;
                let mut expected = initial.clone();
                expected.pc += 4;
                expected.registers.v[2][0] = u64::from(output) * 0x1000100010001;
                expected.registers.fpsr |= u32::from(saturates) << 27;
                compare(word, &initial, &expected);
            }
        }
    }
}

#[test]
fn thumb_it_skips_aliased_shift_without_count_or_writes() {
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
    compare(0x4404ef02, &initial, &expected);
}

#[test]
fn rounded_shift_qc_and_prefix_survive_odd_d_pair_accumulate() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let words: [u32; 3] = if mode == ExecutionMode::Arm {
            [0xe3a00001, 0xf2984954, 0xf3f0f62f]
        } else {
            [0x2001, 0x4954ef98, 0xf62ffff0]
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
        initial.registers.v[2] = [0x7fffff807fffff80; 2];
        initial.registers.fpsr = 0x9f;
        initial.exclusive.address = 0x4800;
        let mut expected = initial.clone();
        expected.pc = if mode == ExecutionMode::Arm {
            0x1008
        } else {
            0x1006
        };
        expected.registers.x[0] = 1;
        expected.registers.v[2][0] = 0x7fff7fff7fff7fff;
        expected.registers.fpsr |= 1 << 27;
        let prefix = expected.clone();
        corrections::correct(words[2], &prefix, &mut expected);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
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
