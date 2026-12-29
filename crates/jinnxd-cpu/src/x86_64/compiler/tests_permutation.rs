use super::simd_corrections as corrections;

use super::tests_reference::{number, state};
use super::*;
use crate::guest::{
    GuestState, SemanticOptions, Semantics,
    vector_permutation::{Operation, Shuffle},
};

#[test]
fn permutations_check_recording_and_architectural_snapshots() {
    for (fixture, ssse3) in [
        (
            crate::test_fixture("guest-permutation-source.tsv.zst"),
            true,
        ),
        (
            crate::test_fixture("guest-permutation-no-ssse3-source.tsv.zst"),
            false,
        ),
    ] {
        let options = SemanticOptions {
            ssse3,
            ..SemanticOptions::SSE2_FAST_FP
        };
        let mut covered = std::collections::HashSet::new();
        let mut adjacent = false;
        let mut same = false;
        let mut table_overlap = false;
        let mut table_wrap = false;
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
            let Semantics::VectorPermutation(value) = decoded.semantics() else {
                panic!("expected recorded permutation {mode:?}/{word:08x}")
            };
            let view = match value.operation {
                Operation::Extract { .. } => "extract".into(),
                Operation::Reverse { .. } => "reverse".into(),
                Operation::Shuffle {
                    kind,
                    element_bytes,
                    part,
                } => {
                    adjacent |= value.a32
                        && value.destination.register == value.m.register
                        && value.destination.offset != value.m.offset;
                    same |= value.a32
                        && value.destination.register == value.m.register
                        && value.destination.offset == value.m.offset;
                    let kind = match kind {
                        Shuffle::Transpose => "transpose",
                        Shuffle::Zip => "zip",
                        Shuffle::Unzip => "unzip",
                    };
                    format!("{kind}/{element_bytes}/{part}")
                }
                Operation::Table { length, extension } => {
                    table_overlap |= value.a32 && value.destination.register == value.n.register;
                    table_wrap |= !value.a32 && value.n.register + length > 32;
                    format!("table/{length}/{extension}")
                }
                Operation::Swap => "swap".into(),
            };
            covered.insert((mode, value.destination.bytes, view));
            let initial = state(&fields, false, mode);
            let mut expected = state(&fields, true, mode);
            corrections::correct(word, &initial, &mut expected);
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
                    assert_eq!(run.event, None);
                    assert_eq!(
                        actual, expected,
                        "graph {mode:?}/{word:08x}/{ssse3}/{abi:?}/{tier:?}"
                    );
                }
            }
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for bytes in [8, 16] {
                for view in ["extract", "reverse"] {
                    assert!(covered.contains(&(mode, bytes, view.into())));
                }
                for element in [1, 2, 4] {
                    for kind in ["transpose", "zip", "unzip"] {
                        for part in 0..=u8::from(mode == ExecutionMode::A64) {
                            assert!(covered.contains(&(
                                mode,
                                bytes,
                                format!("{kind}/{element}/{part}")
                            )));
                        }
                    }
                }
            }
            for length in 1..=4 {
                for extension in [false, true] {
                    assert!(covered.contains(&(mode, 8, format!("table/{length}/{extension}"))));
                }
            }
        }
        assert!(adjacent && same && table_overlap && table_wrap);
    }
}

#[test]
fn thumb_it_skips_table_lookup_without_alias_effects() {
    let word = crate::test_fixture("guest-permutation-no-ssse3-source.tsv.zst")
        .lines()
        .find_map(|row| {
            let fields: Vec<_> = row.split('\t').collect();
            if fields[0] != "thumb" || fields[15] != "-" {
                return None;
            }
            let word = number(fields[1]) as u32;
            let decoded = DecodedInstruction::decode(ExecutionMode::Thumb, word).unwrap();
            matches!(decoded.semantics(), Semantics::VectorPermutation(value)
                if matches!(value.operation, Operation::Table { length: 4, .. })
                && value.destination.register == value.n.register)
            .then_some(word)
        })
        .expect("recorded overlapping four-register table absent");
    for ssse3 in [false, true] {
        let options = SemanticOptions {
            ssse3,
            ..SemanticOptions::SSE2_FAST_FP
        };
        let mut initial = GuestState {
            pc: 0x1000,
            mode: ExecutionMode::Thumb,
            ..Default::default()
        };
        initial.a32.it = 8;
        initial.registers.update_nzcv(|flags| flags.zero = false);
        initial.registers.v =
            std::array::from_fn(|i| [0x8877665544332200 + i as u64, 0xabcdef0123456700 + i as u64]);
        initial.registers.set_fpcr(2 << 22);
        initial.registers.fpsr = 0x80;
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.a32.it = 0;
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

#[test]
fn aliased_permutation_and_ssa_prefix_commit_before_fault() {
    use crate::guest::{FpException, SemanticFault};
    let words: [u32; 3] = [0x91000400, 0x0e2008e7, 0x1e63c0e8];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = 8;
    initial.registers.v[7] = [0x0100000000000000, 0x8877665544332211];
    initial.registers.v[8] = [0xabcdef0123456789, 0x0123456789abcdef];
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x80;
    let mut expected = initial.clone();
    expected.pc = 0x1008;
    expected.registers.x[0] = 9;
    expected.registers.v[7] = [1, 0];
    let check = |fault: crate::guest::SemanticFault| {
        assert!(matches!(
            fault,
            SemanticFault::UnsupportedFloatingPointTrap {
                address: 0x1008,
                exception: FpException::Underflow
            }
        ));
    };
    for ssse3 in [false, true] {
        let options = SemanticOptions {
            ssse3,
            ..SemanticOptions::SSE2_FAST_FP
        };
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let compile = |bytes: &[u8]| {
                    CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        bytes,
                        options,
                        tier,
                        abi,
                    )
                    .unwrap()
                };
                // The two-instruction prefix leaves at its unpublished
                // fall-through with the state the fault must also keep.
                let mut actual = initial.clone();
                compile(&bytes[..8]).execute(&mut actual).unwrap();
                assert_eq!(actual, expected);
                let code = compile(&bytes);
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
}

#[test]
fn permutation_keeps_host_fp_and_guest_fpsr() {
    let mut saved = 0_u32;
    // SAFETY: SSE2 is mandatory on x86-64 and this output word remains live.
    unsafe {
        core::arch::asm!("stmxcsr [{value}]", value=in(reg)&mut saved, options(nostack));
    }
    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: The saved value came from MXCSR on this same thread.
            unsafe {
                core::arch::asm!("ldmxcsr [{value}]", value=in(reg)&self.0, options(nostack));
            }
        }
    }
    let _restore = Restore(saved);
    let mut cases = Vec::new();
    let mut covered = std::collections::HashSet::new();
    for row in crate::test_fixture("guest-permutation-source.tsv.zst").lines() {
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
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        let Semantics::VectorPermutation(value) = decoded.semantics() else {
            unreachable!()
        };
        if matches!(value.operation, Operation::Table { length: 1..=3, .. }) {
            continue;
        }
        if covered.insert((mode, std::mem::discriminant(&value.operation))) {
            cases.push((mode, word, state(&fields, false, mode)));
        }
    }
    for (mode, word, initial) in cases {
        for ssse3 in [false, true] {
            let options = SemanticOptions {
                ssse3,
                ..SemanticOptions::SSE2_FAST_FP
            };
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
                for host in [0x1f80_u32, 0x7fbf, 0xbfc1, 0xdf82] {
                    let mut actual = initial.clone();
                    // SAFETY: Chosen host values have only valid MXCSR bits.
                    unsafe {
                        core::arch::asm!("ldmxcsr [{value}]", value=in(reg)&host, options(nostack));
                    }
                    graph.execute(&mut actual).unwrap();
                    let mut observed = 0_u32;
                    // SAFETY: The output word remains exclusively borrowed.
                    unsafe {
                        core::arch::asm!("stmxcsr [{value}]", value=in(reg)&mut observed, options(nostack));
                    }
                    assert_eq!(observed, host, "{mode:?}/{word:08x}/{ssse3}/{abi:?}");
                    assert_eq!(actual.registers.fpsr, initial.registers.fpsr);
                    assert_eq!(actual.registers.fpcr(), initial.registers.fpcr());
                }
            }
        }
    }
}
