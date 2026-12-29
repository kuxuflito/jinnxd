use super::simd_corrections as corrections;

use super::*;
use crate::{
    a64::Nzcv,
    guest::{GuestState, SemanticOptions, SystemRegisters},
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn csdb_preserves_state_in_all_guest_modes_and_native_abis() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for (mode, word) in [
        (ExecutionMode::A64, 0xd503229f),
        (ExecutionMode::Arm, 0xe320f014),
        (ExecutionMode::Thumb, 0x8014f3af),
    ] {
        for flags in 0..16 {
            for it in if mode == ExecutionMode::Thumb {
                &[0, 8, 0x1c][..]
            } else {
                &[0][..]
            } {
                let mut initial = GuestState {
                    pc: 0x1000,
                    mode,
                    tpidr_el0: 0xabcdef,
                    ..Default::default()
                };
                initial.registers.x = std::array::from_fn(|i| 0x8877665500000000 + i as u64);
                initial.registers.v = std::array::from_fn(|i| [u64::MAX - i as u64, 1 << i]);
                initial.registers.set_nzcv(Nzcv::from_bits(flags << 28));
                initial.registers.set_fpcr(0x03c00000);
                initial.registers.fpsr = 0x0800009f;
                initial.a32.fp_nzcv = Nzcv::from_bits((flags ^ 15) << 28);
                initial.a32.it = *it;
                initial.exclusive.address = 0x4800;
                initial.exclusive.value = u128::MAX;
                let mut expected = initial.clone();
                expected.pc += 4;
                expected.a32.it = match *it {
                    0x1c => 0x18,
                    _ => 0,
                };
                let mut actual = initial.clone();
                let result = DecodedInstruction::decode(mode, word)
                    .unwrap()
                    .execute(&mut actual, &memory, SystemRegisters::default())
                    .unwrap();
                assert!(result.event.is_none());
                assert_eq!(actual, expected);
                for abi in [Abi::SystemV, Abi::Windows] {
                    for tier in [Optimization::Baseline, Optimization::Optimized] {
                        let code = CompiledGraph::compile_for_abi(
                            initial.pc,
                            initial.pc,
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
                            "{mode:?}/{abi:?}/{tier:?}/{flags:x}/{it:x}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn state_backed_system_matches_source_state_in_both_native_abis() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut cases = Vec::new();
    for id in [
        0xd801_u32, 0xd807, 0xdcf0, 0xda10, 0xda20, 0xda21, 0xde82, 0xde83, 0xde85,
    ] {
        for register in [0, 2, 30, 31] {
            cases.push((ExecutionMode::A64, 0xd5200000 | (id << 5) | register));
            if matches!(id, 0xda10 | 0xda20 | 0xda21 | 0xde82 | 0xde85) {
                cases.push((ExecutionMode::A64, 0xd5000000 | (id << 5) | register));
            }
        }
    }
    for register in [0, 2, 14, 15] {
        for base in [
            0xee1d0f50_u32,
            0xee1d0f70,
            0xee0d0f50,
            0xeef10a10,
            0xeee10a10,
        ] {
            let arm = base | (register << 12);
            cases.push((ExecutionMode::Arm, arm));
            if matches!(base, 0xeef10a10 | 0xeee10a10) {
                cases.push((ExecutionMode::Thumb, arm.rotate_left(16)));
            }
        }
        cases.push((ExecutionMode::Arm, 0xe10f0000 | (register << 12)));
        if register != 15 {
            cases.push((ExecutionMode::Arm, 0xe128f000 | register));
        }
    }
    for (mode, word) in cases {
        for flags in 0..16 {
            for it in if mode == ExecutionMode::Thumb {
                &[0, 8, 0x1c][..]
            } else {
                &[0][..]
            } {
                let mut initial = GuestState {
                    pc: 0x1000,
                    mode,
                    tpidr_el0: 0x89abcdefa8000001,
                    tpidr2_el0: 0x123456789abcdef0,
                    ..Default::default()
                };
                initial.registers.x =
                    std::array::from_fn(|i| 0x88776655f7c09f9f ^ (i as u64 * 0x1020304));
                initial.registers.v = std::array::from_fn(|i| [u64::MAX - i as u64, 1 << i]);
                initial.registers.tpidrro_el0 = 0xabcdef1250000003;
                initial.registers.set_nzcv(Nzcv::from_bits(flags << 28));
                initial.registers.set_fpcr(0x07c09f00);
                initial.registers.fpsr = 0x0800009f;
                initial.a32.fp_nzcv = Nzcv::from_bits((flags ^ 15) << 28);
                initial.a32.q = flags & 1 != 0;
                initial.a32.ge = 10;
                initial.a32.it = *it;
                let mut expected = initial.clone();
                let decoded = DecodedInstruction::decode(mode, word).unwrap();
                assert!(matches!(
                    decoded.semantics(),
                    crate::guest::Semantics::System(_)
                        | crate::guest::Semantics::A32(crate::guest::a32::A32Instruction::System(
                            _
                        ))
                ));
                decoded
                    .execute(&mut expected, &memory, SystemRegisters::default())
                    .unwrap();
                for abi in [Abi::SystemV, Abi::Windows] {
                    for tier in [Optimization::Baseline, Optimization::Optimized] {
                        let code = CompiledGraph::compile_for_abi(
                            initial.pc,
                            initial.pc,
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
                            "graph {mode:?}/{word:08x}/{abi:?}/{tier:?}/{flags}/{it}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a64_system_strategies_check_corrected_mrs() {
    check_system_source(true);
}

#[test]
fn a32_system_strategies_check_corrected_mrs() {
    check_system_source(false);
}

fn check_system_source(a64: bool) {
    use super::tests_reference::number;
    let mut ordinary = 0;
    let mut undefined = 0;
    let mut corrected_mrs = 0;
    for (fixture, options) in [
        (
            "guest-system-state-source.tsv.zst",
            SemanticOptions::SSE2_FAST_FP,
        ),
        (
            "guest-system-stream-source.tsv.zst",
            SemanticOptions::SSE2_FAST_FP,
        ),
        (
            "guest-system-stream-slow-source.tsv.zst",
            SemanticOptions {
                fast_fp: false,
                ..SemanticOptions::SSE2_FAST_FP
            },
        ),
    ] {
        for row in crate::test_fixture(fixture).lines() {
            let fields: Vec<_> = row.split('\t').collect();
            assert_eq!(fields.len(), 24);
            assert_eq!(fields[20], "-");
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            if (mode == ExecutionMode::A64) != a64 {
                continue;
            }
            let words: Vec<_> = fields[1]
                .split(',')
                .map(|word| number(word) as u32)
                .collect();
            let (initial, mut expected) = recorded_states(&fields, mode);
            // Keep corrected FPSR masks and exact software arithmetic. Native
            // streams keep their recorded results and stored flags; leaving the
            // guest FP mode does not publish MXCSR exceptions.
            if fields[18] == "-"
                && words.iter().any(|word| {
                    let decoded =
                        DecodedInstruction::decode_with_options(mode, *word, options).unwrap();
                    matches!(decoded.semantics(), crate::guest::Semantics::Floating(_))
                        && !options.fast_fp
                        || mode == ExecutionMode::A64
                            && words.len() == 1
                            && matches!(word & !31, 0xd51b4420 | 0xd53b4420)
                })
            {
                expected = initial.clone();
                for word in &words {
                    DecodedInstruction::decode_with_options(mode, *word, options)
                        .unwrap()
                        .execute(
                            &mut expected,
                            &GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 39).unwrap(),
                            SystemRegisters::default(),
                        )
                        .unwrap();
                }
            }
            if mode == ExecutionMode::Arm
                && words.len() == 1
                && words[0] & 0x0fff0fff == 0x010f0000
                && (words[0] >> 12) & 15 != 15
            {
                // The recorded row omits the GE bits; expect them, as the
                // architecture defines. Live tests check the defined fields.
                let rt = ((words[0] >> 12) & 15) as u8;
                expected.write_r(
                    rt,
                    expected.read_r(rt) | (u32::from(initial.a32.ge & 15) << 16),
                );
                corrected_mrs += 1;
            }
            if fields[18] != "-" {
                assert_eq!(fields[18], "und:1002:e128f00f");
                assert_eq!(
                    DecodedInstruction::decode(mode, words[0])
                        .unwrap()
                        .trap_event(0x1002),
                    Some(crate::guest::GuestEvent::Undefined {
                        address: 0x1002,
                        word: words[0]
                    })
                );
                undefined += 1;
            } else {
                ordinary += 1;
            }
            let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        initial.pc, initial.pc, mode, &bytes, options, tier, abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    code.execute(&mut actual).unwrap();
                    assert_eq!(
                        actual, expected,
                        "recorded graph {mode:?}/{}/{abi:?}/{tier:?}/{options:?}",
                        fields[1]
                    );
                }
            }
        }
    }
    assert_eq!(
        (ordinary, undefined, corrected_mrs),
        if a64 { (840, 0, 0) } else { (640, 16, 48) }
    );
}

#[test]
fn a64_fp_writes_feed_fp_and_status_reads_without_host_changes() {
    check_fp_control_stream(&[ExecutionMode::A64]);
}

#[test]
fn a32_fp_writes_feed_fp_and_status_reads_without_host_changes() {
    check_fp_control_stream(&[ExecutionMode::Arm, ExecutionMode::Thumb]);
}

fn check_fp_control_stream(modes: &[ExecutionMode]) {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut saved = 0u32;
    // SAFETY: saved is a live writable word for the MXCSR store.
    unsafe {
        core::arch::asm!("stmxcsr [{p}]", p=in(reg)&mut saved, options(nostack));
    }
    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: This value was read from the caller's MXCSR.
            unsafe {
                core::arch::asm!("ldmxcsr [{p}]", p=in(reg)&self.0, options(nostack));
            }
        }
    }
    let _restore = Restore(saved);
    for &mode in modes {
        let words = match mode {
            ExecutionMode::A64 => [0xd51b4404, 0x1e222820, 0x1e231825, 0xd53b4423],
            ExecutionMode::Arm => [0xeee14a10, 0xee310a02, 0xee813a03, 0xeef13a10],
            ExecutionMode::Thumb => [0x4a10eee1, 0x0a02ee31, 0x3a03ee81, 0x3a10eef1],
        };
        for options in [
            SemanticOptions::SSE2_FAST_FP,
            SemanticOptions {
                fast_fp: false,
                ..SemanticOptions::SSE2_FAST_FP
            },
        ] {
            for rounding in 0..4 {
                let mut initial = GuestState {
                    pc: 0x1000,
                    mode,
                    ..Default::default()
                };
                initial
                    .registers
                    .set_fpcr(((rounding ^ 1) << 22) | (1 << 24));
                initial.registers.x[4] = u64::from(rounding << 22);
                initial.registers.fpsr = 1;
                if mode == ExecutionMode::A64 {
                    initial.registers.v[1][0] = 0x3f800000;
                    initial.registers.v[2][0] = 0x33800000;
                } else {
                    initial.write_s(2, 0x3f800000);
                    initial.write_s(4, 0x33800000);
                }
                let mut expected = initial.clone();
                for word in words {
                    DecodedInstruction::decode_with_options(mode, word, options)
                        .unwrap()
                        .execute(&mut expected, &memory, SystemRegisters::default())
                        .unwrap();
                }
                assert_eq!(expected.registers.fpcr(), rounding << 22);
                let result = if mode == ExecutionMode::A64 {
                    expected.registers.v[0][0] as u32
                } else {
                    expected.read_s(0)
                };
                assert_eq!(
                    result,
                    if rounding == 1 {
                        0x3f800001
                    } else {
                        0x3f800000
                    },
                    "{mode:?}/{options:?}/{rounding}"
                );
                let status = if mode == ExecutionMode::A64 { 1 } else { 0 } | 2 | 16;
                assert_eq!(expected.registers.fpsr, status);
                let observed = if mode == ExecutionMode::A64 {
                    expected.registers.x[3] as u32
                } else {
                    expected.read_r(3)
                };
                assert_eq!(
                    observed,
                    status
                        | if mode == ExecutionMode::A64 {
                            0
                        } else {
                            rounding << 22
                        }
                );
                // The assertions above remain independent architectural
                // arithmetic checks. Native ADD/DIV leave stored FPSR
                // untouched, and MRS observes that stored value.
                if options.fast_fp {
                    if mode == ExecutionMode::A64 {
                        expected.registers.fpsr = initial.registers.fpsr;
                        expected.registers.x[3] = u64::from(initial.registers.fpsr);
                    } else {
                        // VMSR clears the initial status; native VADD/VDIV
                        // do not publish their MXCSR exception flags.
                        expected.registers.fpsr = 0;
                        expected.write_r(3, rounding << 22);
                    }
                }
                let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                for abi in [Abi::SystemV, Abi::Windows] {
                    for host in [0x1f80u32, 0x7fbf, 0xbfc1, 0xdf82] {
                        // SAFETY: these fixed MXCSR values set no reserved bits;
                        // host remains live for the load.
                        unsafe {
                            core::arch::asm!("ldmxcsr [{p}]", p=in(reg)&host, options(nostack));
                        }
                        let mut actual_host = 0u32;
                        for tier in [Optimization::Baseline, Optimization::Optimized] {
                            let graph = CompiledGraph::compile_for_abi(
                                initial.pc, initial.pc, mode, &bytes, options, tier, abi,
                            )
                            .unwrap();
                            let mut actual = initial.clone();
                            graph.execute(&mut actual).unwrap();
                            // SAFETY: actual_host is a live writable output word.
                            unsafe {
                                core::arch::asm!("stmxcsr [{p}]", p=in(reg)&mut actual_host, options(nostack));
                            }
                            assert_eq!(actual_host, host);
                            assert_eq!(
                                actual, expected,
                                "graph {mode:?}/{abi:?}/{tier:?}/{options:?}/{rounding}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn system_writes_remain_committed_after_pair_accumulate() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let words = if mode == ExecutionMode::Arm {
            [0xee0d2f50u32, 0xeee14a10, 0xf3f0f62f]
        } else {
            [0x4a10eee1, 0x3a10eef1, 0xf62ffff0]
        };
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            tpidr_el0: u64::MAX,
            ..Default::default()
        };
        initial.registers.x[2] = 0x8877665512345678;
        initial.registers.x[4] = 0xf7c0009f;
        let mut expected = initial.clone();
        expected.pc = 0x1008;
        expected.registers.set_fpcr(0x07c00000);
        expected.registers.fpsr = 0x9f;
        expected.a32.fp_nzcv = Nzcv::from_bits(0xf0000000);
        if mode == ExecutionMode::Arm {
            expected.tpidr_el0 = 0x12345678;
        } else {
            expected.write_r(3, 0xf7c0009f);
        }
        let prefix = expected.clone();
        corrections::correct(words[2], &prefix, &mut expected);
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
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
                graph.execute(&mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn status_read_into_pc_exits_before_static_following_bytes() {
    let bytes: Vec<_> = [0xe10ff000u32, 0xe3a00001]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let mut initial = GuestState {
        pc: 0x1000,
        mode: ExecutionMode::Arm,
        ..Default::default()
    };
    initial.registers.x[0] = 0xabcdef;
    initial.registers.set_nzcv(Nzcv::from_bits(0xa0000000));
    initial.a32.q = true;
    let mut expected = initial.clone();
    expected.pc = 0xa8000000;
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                initial.pc,
                initial.pc,
                initial.mode,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            graph.execute(&mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn dynamic_counter_reads_commit_the_completed_prefix() {
    let prefix = 0xd2800020u32;
    for word in [0xd53be021u32, 0xd53be03f] {
        let words = [prefix, word];
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for abi in [Abi::SystemV, Abi::Windows] {
            let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .map(|tier| {
                    CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        &bytes,
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap()
                })
                .collect();
            let mut initial = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            initial.registers.x[1] = 0xfedcba9876543210;
            initial.registers.sp = u64::MAX;
            let mut expected = initial.clone();
            expected.pc += 4;
            expected.registers.x[0] = 1;
            for graph in &graphs {
                let mut state = initial.clone();
                let system = SystemRegisters {
                    counter: 0x123456789abcdef0,
                    frequency: 1,
                };
                graph
                    .execute_with_system(&mut state, system)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                let mut success = expected.clone();
                success.pc += 4;
                if word & 31 != 31 {
                    success.registers.x[1] = system.counter;
                }
                assert_eq!(state, success);
            }
        }
    }
}

#[test]
fn dynamic_counters_use_supplied_values_across_native_paths() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut cases = Vec::new();
    for id in [0xdf00u32, 0xdf01, 0xdf02] {
        for rt in [0, 1, 30, 31] {
            cases.push((ExecutionMode::A64, 0xd5200000 | (id << 5) | rt));
        }
    }
    for low in [0, 1, 14, 15] {
        for high in [0, 1, 14, 15] {
            cases.push((ExecutionMode::Arm, 0xec500f0e | (low << 12) | (high << 16)));
        }
    }
    for (mode, word) in cases {
        let bytes = word.to_le_bytes();
        for abi in [Abi::SystemV, Abi::Windows] {
            let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .map(|tier| {
                    CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        mode,
                        &bytes,
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap()
                })
                .collect();
            for counter in [0, 1, 0x80000000ffffffff, 0xffffffff80001005, u64::MAX] {
                for frequency in [0, 19200000, u64::MAX] {
                    let system = SystemRegisters { counter, frequency };
                    let mut initial = GuestState {
                        pc: 0x1000,
                        mode,
                        ..Default::default()
                    };
                    initial.registers.x = std::array::from_fn(|i| 0xaabbccdd00000000 | i as u64);
                    initial.registers.v = std::array::from_fn(|i| [u64::MAX - i as u64, 1 << i]);
                    let mut expected = initial.clone();
                    DecodedInstruction::decode(mode, word)
                        .unwrap()
                        .execute(&mut expected, &memory, system)
                        .unwrap();
                    for graph in &graphs {
                        let mut actual = initial.clone();
                        graph.execute_with_system(&mut actual, system).unwrap();
                        assert_eq!(actual, expected, "graph {mode:?} {word:08x} {system:?}");
                    }
                }
            }
        }
    }
}

pub(super) fn recorded_states(fields: &[&str], mode: ExecutionMode) -> (GuestState, GuestState) {
    use super::tests_reference::{number, state};
    assert_eq!(fields.len(), 24);
    let old: Vec<_> = fields[..8]
        .iter()
        .chain(fields[11..21].iter())
        .copied()
        .collect();
    let mut initial = state(&old, false, mode);
    initial.tpidr_el0 = number(fields[8]);
    initial.registers.tpidrro_el0 = number(fields[9]);
    initial.tpidr2_el0 = number(fields[10]);
    let mut expected = state(&old, true, mode);
    expected.tpidr_el0 = number(fields[21]);
    expected.registers.tpidrro_el0 = number(fields[22]);
    expected.tpidr2_el0 = number(fields[23]);
    if mode != ExecutionMode::A64 {
        expected.mode = if number(fields[12]) & 32 != 0 {
            ExecutionMode::Thumb
        } else {
            ExecutionMode::Arm
        };
    }
    (initial, expected)
}

#[test]
fn el0_pmu_system_registers_trap_only_when_executed() {
    use crate::guest::{DecodeError, GuestEvent};

    // Guarded PMU sequence: CBZ X0, +8; MRS X8, PMCR_EL0; ADD X1, #7; RET.
    let words: [u32; 4] = [0xb400_0040, 0xd53b_9c08, 0x9100_1c21, 0xd65f_03c0];
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();

    for word in [
        0xd53b_9c08u32, // MRS X8, PMCR_EL0
        0xd53b_9cd5,    // MRS X21, PMCEID0_EL0
        0xd51b_9c28,    // MSR PMCNTENSET_EL0, X8
        0xd51b_ec08,    // MSR PMEVTYPER0_EL0, X8
        0xd51b_9e00,    // MSR PMUSERENR_EL0, X0
    ] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        let outcome = DecodedInstruction::decode_with_options(
            ExecutionMode::A64,
            word,
            SemanticOptions::SSE2_FAST_FP,
        )
        .unwrap()
        .execute(&mut state, &memory, SystemRegisters::default())
        .unwrap();
        assert_eq!(
            outcome.event,
            Some(GuestEvent::Undefined {
                address: 0x1000,
                word,
            })
        );
    }
    assert!(matches!(
        DecodedInstruction::decode_with_options(
            ExecutionMode::A64,
            0xd53b_2400,
            SemanticOptions::SSE2_FAST_FP,
        ),
        Err(DecodeError::NotImplemented { word: 0xd53b_2400 })
    ));

    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();

            let mut skipped = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            let run = graph.execute(&mut skipped).unwrap();
            assert_eq!(run.event, None);
            assert_eq!(skipped.registers.x[1], 7);

            let mut trapped = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            trapped.registers.x[0] = 1;
            let run = graph.execute(&mut trapped).unwrap();
            assert_eq!(
                run.event,
                Some(GuestEvent::Undefined {
                    address: 0x1004,
                    word: 0xd53b_9c08,
                })
            );
            assert_eq!(trapped.registers.x[1], 0);
        }
    }
}
