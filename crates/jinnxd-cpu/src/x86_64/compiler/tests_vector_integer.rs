use super::simd_corrections as corrections;

use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, vector_integer::Operation};

#[test]
fn dot_products_wrap_words_and_snapshot_indexed_sources() {
    use crate::guest::{GuestFeatures, SystemRegisters};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};

    let n = [0x7fff0180, 0x80017fff, 0x01020304, 0xffffff80];
    let m = [0x0180ff7f, 0x7fff0180, 0x04030201, 0xffffffff];
    let d = [0xfffffff0, 0x80000000, 0x7fffffff, 0xffffffff];
    let alias = [0xffffffff, 0x80808080, 0x7f7f7f7f, 0x01010101];
    let pack = |words: [u32; 4]| {
        [
            u64::from(words[0]) | (u64::from(words[1]) << 32),
            u64::from(words[2]) | (u64::from(words[3]) << 32),
        ]
    };
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (word, d, n, m, output) in [
        // Vector forms distinguish signed bytes from unsigned bytes and clear
        // the unused destination half for a 64-bit result.
        (
            0x4e829420u32,
            d,
            n,
            m,
            [0xffffc16e, 0x7fffc17e, 0x80000013, 0x82],
        ),
        (0x2e829420, d, n, m, [0xc06e, 0x8000c07e, 0, 0]),
        // Indexed sources remain intact when the destination aliases either
        // source, including an upper-half index with a 64-bit destination.
        (0x0fbfe83f, m, n, m, [0x0180ff80, 0x7fff0181, 0, 0]),
        (
            0x6fa2e3ff,
            n,
            n,
            m,
            [0x80007e83, 0x8002407d, 0x01020784, 0x1bd01],
        ),
        (
            0x4e9f97ff,
            alias,
            alias,
            alias,
            [3, 0x80818080, 0x7f807b83, 0x01010105],
        ),
        (
            0x6e9f97ff,
            alias,
            alias,
            alias,
            [0x3f803, 0x80818080, 0x7f807b83, 0x01010105],
        ),
    ] {
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.x = std::array::from_fn(|i| u64::MAX - i as u64);
        initial.registers.v = std::array::from_fn(|i| [i as u64, u64::MAX]);
        initial.registers.v[(word & 31) as usize] = pack(d);
        initial.registers.v[((word >> 5) & 31) as usize] = pack(n);
        initial.registers.v[((word >> 16) & 31) as usize] = pack(m);
        initial.registers.fpsr = 0x08000091;
        initial.registers.update_nzcv(|flags| {
            flags.negative = true;
            flags.carry = true;
        });
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.registers.v[(word & 31) as usize] = pack(output);
        let mut nx1 = initial.clone();
        let rejected = DecodedInstruction::decode(initial.mode, word)
            .unwrap()
            .execute(&mut nx1, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(
            rejected.event,
            Some(crate::guest::GuestEvent::Undefined {
                address: initial.pc,
                word
            })
        );
        for mut options in [SemanticOptions::SSE2_FAST_FP, SemanticOptions::host()] {
            options.guest_features = GuestFeatures::nx2();
            let mut actual = initial.clone();
            DecodedInstruction::decode_with_options(initial.mode, word, options)
                .unwrap()
                .execute(&mut actual, &memory, SystemRegisters::default())
                .unwrap();
            assert_eq!(actual, expected, "interpreter {word:08x}");
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        initial.mode,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    code.execute(&mut actual).unwrap();
                    assert_eq!(actual, expected, "native {word:08x} {abi:?} {tier:?}");
                }
            }
        }
    }
}

#[test]
fn native_integer_simd_matches_recording_across_abis_and_tiers() {
    let options = SemanticOptions::SSE2_FAST_FP;
    let fixture = crate::test_fixture("guest-vector-integer-source.tsv.zst");
    let mut families = std::collections::HashSet::new();
    let mut aliases = std::collections::HashSet::new();
    let mut selected = std::collections::HashSet::new();
    let mut cases = 0;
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
        let Semantics::VectorInteger(value) = decoded.semantics() else {
            continue;
        };
        if matches!(
            value.operation,
            Operation::Saturating(_) | Operation::Narrow(_) | Operation::Widen(_)
        ) {
            continue;
        }
        families.insert((mode, format!("{:?}", value.operation)));
        if value.destination.register == value.n.register
            || value.destination.register == value.m.register
        {
            aliases.insert(mode);
        }
        if let Some(index) = value.m_element {
            selected.insert((mode, value.element_bytes, index));
        }
        let initial = state(&fields, false, mode);
        let mut expected = state(&fields, true, mode);
        corrections::correct(word, &initial, &mut expected);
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
    eprintln!(
        "native nonwidening integer SIMD: {cases} recorded states, {} ABI/tier executions",
        cases * 4
    );
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        assert!(families.iter().any(|(m, _)| *m == mode));
        assert!(aliases.contains(&mode));
        for width in [2, 4] {
            for index in 0..16 / width {
                assert!(selected.contains(&(mode, width, index)));
            }
        }
    }
}

#[test]
fn thumb_it_skips_aliased_integer_simd_and_preserves_state() {
    let word = 0x2844ef02; // VADD.I8 Q1, Q1, Q2.
    assert!(matches!(
        DecodedInstruction::decode(ExecutionMode::Thumb, word)
            .unwrap()
            .semantics(),
        Semantics::VectorInteger(_)
    ));
    let mut initial = GuestState {
        pc: 0x1000,
        mode: ExecutionMode::Thumb,
        ..Default::default()
    };
    initial.a32.it = 8;
    initial.registers.update_nzcv(|flags| flags.zero = false);
    initial.registers.v =
        std::array::from_fn(|i| [u64::MAX - i as u64, 0x0123456789abcdef + i as u64]);
    initial.registers.set_fpcr(2 << 22);
    initial.registers.fpsr = 0x08000080;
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
fn a32_integer_width_boundaries_match_widened_architecture() {
    for (arm, thumb, n, m, result) in [
        (
            0xf2220004u32,
            0x0004ef22u32,
            0x8000000080000000,
            0x8000000080000000,
            0x8000000080000000,
        ),
        (0xf3220004, 0x0004ff22, u64::MAX, u64::MAX, u64::MAX),
        (0xf2220104, 0x0104ef22, u64::MAX, 0x0000000100000001, 0),
        (
            0xf2220704,
            0x0704ef22,
            0x7fffffff7fffffff,
            0x8000000080000000,
            u64::MAX,
        ),
        (0xf3220704, 0x0704ff22, 0, u64::MAX, u64::MAX),
    ] {
        for (mode, word) in [(ExecutionMode::Arm, arm), (ExecutionMode::Thumb, thumb)] {
            let mut initial = GuestState {
                pc: 0x1000,
                mode,
                ..Default::default()
            };
            initial.registers.v = std::array::from_fn(|i| {
                [0x8877665544332200 + i as u64, 0xabcdef0123456700 + i as u64]
            });
            initial.registers.v[1][0] = n;
            initial.registers.v[2][0] = m;
            initial.registers.set_fpcr(2 << 22);
            initial.registers.fpsr = 0x08000080;
            let mut expected = initial.clone();
            expected.pc += 4;
            expected.registers.v[0][0] = result;
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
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
    }
}

#[test]
fn aliased_integer_accumulate_and_ssa_prefix_survive_fault() {
    use crate::guest::{FpException, SemanticFault};
    let halfwords = |values: [u16; 8]| {
        let bytes: Vec<_> = values.into_iter().flat_map(u16::to_le_bytes).collect();
        [
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ]
    };
    let words: [u32; 3] = [0x91000400, 0x6f770a67, 0x1e63c109]; // ADD; MLA V7.8H,V19.8H,V7.H[7]; FCVT H9,D8.
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = 8;
    initial.registers.v[7] = halfwords([100, 200, 300, 400, 500, 600, 700, 9]);
    initial.registers.v[19] = halfwords([1, 2, 3, 4, 5, 6, 7, 8]);
    initial.registers.v[8] = [1, 0x0123456789abcdef];
    initial.registers.v[9] = [0xabcdef0123456789, 0x0123456789abcdef];
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc = 0x1008;
    expected.registers.x[0] = 9;
    expected.registers.v[7] = halfwords([109, 218, 327, 436, 545, 654, 763, 81]);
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
