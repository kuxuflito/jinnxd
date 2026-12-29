use super::tests_reference::{number, state};
use super::*;
use crate::guest::SemanticOptions;

#[test]
fn pair_add_a64_preserves_unicorn_semantics_and_native_paths() {
    check_pair_add(true);
}

#[test]
fn pair_add_a32_preserves_unicorn_semantics_and_native_paths() {
    check_pair_add(false);
}

fn check_pair_add(a64: bool) {
    let oracle = crate::test_fixture("guest-floating-pair-add-unicorn-deltas.tsv");
    let oracle: Vec<_> = oracle.lines().collect();
    for (name, fast_fp, sse41) in [
        ("guest-floating-pair-add-default-source.tsv.zst", true, true),
        (
            "guest-floating-pair-add-no-sse41-source.tsv.zst",
            true,
            false,
        ),
        ("guest-floating-pair-add-slow-source.tsv.zst", false, true),
    ] {
        let options = SemanticOptions {
            fast_fp,
            sse41,
            ..SemanticOptions::SSE2_FAST_FP
        };
        let mut ordinary = 0;
        let mut undefined = 0;
        for (index, row) in crate::test_fixture(name).lines().enumerate() {
            let fields: Vec<_> = row.split('\t').collect();
            assert_eq!(fields[17], "-");
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            if (mode == ExecutionMode::A64) != a64 {
                continue;
            }
            let word = number(fields[1]) as u32;
            let decoded = DecodedInstruction::decode_with_options(mode, word, options).unwrap();
            let event = decoded.trap_event(0x1002);
            if event.is_some() {
                undefined += 1;
            } else {
                ordinary += 1;
            }
            let initial = state(&fields, false, mode);
            let mut expected = initial.clone();
            if event.is_some() {
                // Unicorn rejects these undefined words. Keep the recorded
                // result and count them as explicit oracle gaps.
                expected = state(&fields, true, mode);
            } else {
                let out: Vec<_> = oracle[index].split('\t').collect();
                assert_eq!(out[6], "-");
                for patch in out[0].split(',').filter(|v| *v != "-") {
                    let (index, bits) = patch.split_once(':').unwrap();
                    let index: usize = index.parse().unwrap();
                    expected.registers.v[index / 2][index % 2] = number(bits);
                }
                // Relocate the oracle's 0x1000 instruction to this fixture's PC.
                expected.pc = initial.pc + number(out[1]) - 0x1000;
                expected
                    .registers
                    .set_nzcv(crate::a64::Nzcv::from_bits(number(out[2]) as u32));
                expected.registers.set_fpcr(number(out[3]) as u32);
                expected.registers.fpsr = number(out[4]) as u32;
                expected.a32.fp_nzcv = crate::a64::Nzcv::from_bits(number(out[5]) as u32);
                let mut actual = initial.clone();
                decoded
                    .execute(
                        &mut actual,
                        &jinnxd_memory::GuestAddressSpace::new(
                            jinnxd_memory::GuestBacking::new(4096).unwrap(),
                            39,
                        )
                        .unwrap(),
                        crate::guest::SystemRegisters::default(),
                    )
                    .unwrap();
                assert_eq!(actual, expected, "semantic {name}/{index}/{word:08x}");
            }
            // Vector FADDP uses SSE4.1 NaN processing plus ADDPS/ADDPD;
            // scalar FADDP uses SSE3 HADD; A32 vector VPADD uses SSE2 ADDPS.
            // None of these native paths stores MXCSR status.
            // Keep the independent Unicorn assertion above for every defined
            // input, and use the recorded result only for those paths.
            if matches!(decoded.semantics(), crate::guest::Semantics::Floating(value)
                    if super::tests_reference::native_strategy(value, options))
            {
                expected = state(&fields, true, mode);
                assert_eq!(expected.registers.fpsr, initial.registers.fpsr);
            }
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
                    assert_eq!((run.event), (event));
                    assert_eq!(
                        actual, expected,
                        "{name}/{index}/{word:08x}/{abi:?}/{tier:?}"
                    );
                }
            }
        }
        assert_eq!(
            (ordinary, undefined),
            if a64 { (1920, 384) } else { (768, 0) }
        );
    }
}

#[test]
fn native_pair_add_fault_preserves_prefix_status_and_pc() {
    use crate::guest::{FpException, GuestState, SemanticFault};
    let options = SemanticOptions {
        fast_fp: false,
        ..SemanticOptions::SSE2_FAST_FP
    };
    let words = [0xd28000e0u32, 0x2e22d420, 0xd28000e3];
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
    initial.registers.v[1] = [0x3f80000000000001, 0];
    initial.registers.v[2] = [0x3f8000007f812345, 0];
    initial.registers.set_fpcr((1 << 24) | (1 << 8));
    initial.registers.fpsr = 1 << 27;
    let mut expected = initial.clone();
    expected.registers.x[0] = 7;
    expected.pc += 4;
    expected.registers.fpsr |= 1 << 7;
    for abi in [Abi::SystemV, Abi::Windows] {
        let check = |fault: crate::guest::SemanticFault, actual: &GuestState| {
            assert!(matches!(
                fault,
                SemanticFault::UnsupportedFloatingPointTrap {
                    address: 0x1004,
                    exception: FpException::InvalidOperation
                }
            ));
            assert_eq!(actual, &expected);
        };
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                initial.mode,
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
                &actual,
            );
        }
    }
}

#[test]
fn pairwise_traps_follow_source_order() {
    use crate::guest::{FpException, GuestFeatures, GuestState, SemanticFault, SystemRegisters};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};

    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (word, features, n, m, fpcr, exception) in [
        (
            0x2e42_1420u32,
            GuestFeatures::nx2(),
            [0x7bff_7bff_0000_0000, 0],
            [0x0000_0000_fc00_7c00, 0],
            (1 << 8) | (1 << 10),
            FpException::Overflow,
        ),
        (
            0x6e22_d420,
            GuestFeatures::nx1(),
            [0, 0x7f7f_ffff_7f7f_ffff],
            [0xff80_0000_7f80_0000, 0],
            (1 << 8) | (1 << 10),
            FpException::Overflow,
        ),
        (
            0x6e22_f420,
            GuestFeatures::nx1(),
            [0, 0x7f80_0001],
            [1, 0],
            (1 << 8) | (1 << 24),
            FpException::InvalidOperation,
        ),
    ] {
        let options = SemanticOptions {
            fast_fp: false,
            guest_features: features,
            ..SemanticOptions::SSE2_FAST_FP
        };
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.v[0] = [0x1122_3344_5566_7788, 0x8877_6655_4433_2211];
        initial.registers.v[1] = n;
        initial.registers.v[2] = m;
        initial.registers.set_fpcr(fpcr);
        initial.registers.fpsr = 1 << 27;
        // N's second pair traps before M can raise another exception or set IDC.
        let check = |fault: SemanticFault, actual: &GuestState| {
            assert!(
                matches!(fault, SemanticFault::UnsupportedFloatingPointTrap {
                    address: 0x1000,
                    exception: actual_exception,
                } if actual_exception == exception),
                "{word:08x}: {fault:?}"
            );
            assert_eq!(actual, &initial);
        };
        let mut actual = initial.clone();
        let fault = DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap_err();
        check(fault, &actual);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                check(graph.execute(&mut actual).unwrap_err().fault, &actual);
            }
        }
    }
}

#[test]
fn pair_add_thumb_it_skip_keeps_fp_state_and_adjacent_half() {
    use crate::{a64::Nzcv, guest::GuestState};
    let word = 0x1d03ff01u32;
    for options in [
        SemanticOptions::SSE2_FAST_FP,
        SemanticOptions {
            fast_fp: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    ] {
        let mut initial = GuestState {
            mode: ExecutionMode::Thumb,
            pc: 0x1000,
            ..Default::default()
        };
        initial.a32.it = 0x08;
        initial.registers.set_nzcv(Nzcv::from_bits(0));
        initial.registers.v = [[0x7f81234500000001, 0x7f81234500000001]; 32];
        initial.registers.set_fpcr(0x03c00000);
        initial.registers.fpsr = 1 << 27;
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
