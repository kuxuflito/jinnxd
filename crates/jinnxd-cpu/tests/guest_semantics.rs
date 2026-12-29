use jinnxd_cpu::guest::{
    DecodedInstruction, ExecutionMode, GuestEvent, GuestState, SystemRegisters,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory};

fn execute(state: &mut GuestState, word: u32) -> Option<GuestEvent> {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    DecodedInstruction::decode(state.mode, word)
        .unwrap()
        .execute(
            state,
            &memory as &dyn GuestMemory,
            SystemRegisters {
                counter: 123,
                frequency: 19_200_000,
            },
        )
        .unwrap()
        .event
}

#[test]
fn a32_register_views_alias_a64_and_preserve_other_lanes() {
    let mut state = GuestState::default();
    state.registers.v[0] = [0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00];
    assert_eq!(state.read_s(0), 0x5566_7788);
    assert_eq!(state.read_s(3), 0x99aa_bbcc);
    state.write_s(1, 0x1234_5678);
    assert_eq!(state.read_d(0), 0x1234_5678_5566_7788);
    state.write_d(1, 0xdead_beef);
    assert_eq!(state.registers.v[0], [0x1234_5678_5566_7788, 0xdead_beef]);
    state.write_r(13, 0x8765_4321);
    assert_eq!(state.registers.x[13], 0x8765_4321);
}

#[test]
fn structural_thumb_fetch_and_complete_width_are_distinct() {
    use jinnxd_cpu::guest::{instruction_fetch_size, instruction_size};
    for mode in [ExecutionMode::A64, ExecutionMode::Arm] {
        assert_eq!(instruction_fetch_size(mode, 0), 4);
    }
    assert_eq!(instruction_fetch_size(ExecutionMode::Thumb, 0xe7ff), 2);
    for prefix in [0xe800, 0xf000, 0xf800] {
        assert_eq!(instruction_fetch_size(ExecutionMode::Thumb, prefix), 4);
    }
    assert_eq!(instruction_size(ExecutionMode::Thumb, 0xe800), 2);
    assert_eq!(instruction_size(ExecutionMode::Thumb, 0x8000_f000), 4);
}

#[test]
fn system_state_reads_counter_flags_and_writable_tls() {
    let mut state = GuestState::default();
    state.registers.x[1] = 0xf000_0000;
    execute(&mut state, 0xd51b_4201); // MSR NZCV, X1
    execute(&mut state, 0xd53b_4202); // MRS X2, NZCV
    assert_eq!(state.registers.x[2], 0xf000_0000);
    state.registers.x[1] = 0x1234_5678_9012_3456;
    execute(&mut state, 0xd51b_d041); // MSR TPIDR_EL0, X1
    execute(&mut state, 0xd53b_d042);
    assert_eq!(state.registers.x[2], 0x1234_5678_9012_3456);
    execute(&mut state, 0xd53b_e043); // MRS X3, CNTVCT_EL0
    assert_eq!(state.registers.x[3], 123);
    assert_eq!(state.pc, 20);
}

#[test]
fn a32_system_selectors_share_tls_and_separate_fp_flags() {
    let mut state = GuestState {
        mode: ExecutionMode::Arm,
        ..Default::default()
    };
    state.write_r(1, 0xa800_0000);
    execute(&mut state, 0xee0d_1f50); // MCR p15, 0, R1, c13, c0, 2
    execute(&mut state, 0xee1d_2f50); // MRC p15, 0, R2, c13, c0, 2
    assert_eq!(state.read_r(2), 0xa800_0000);
    assert_eq!(state.tpidr_el0, 0xa800_0000);
    execute(&mut state, 0xee1d_ff50); // MRC flags rather than PC
    assert_eq!(state.registers.nzcv().bits(), 0xa000_0000);
    state.write_r(1, 0xf7c0_9f9f);
    execute(&mut state, 0xeee1_1a10); // VMSR FPSCR, R1
    assert_eq!(state.registers.fpcr(), 0x07c0_9f00);
    assert_eq!(state.registers.fpsr, 0x0000_009f);
    assert_eq!(state.a32.fp_nzcv.bits(), 0xf000_0000);
    execute(&mut state, 0xeef1_2a10); // VMRS R2, FPSCR
    assert_eq!(state.read_r(2), 0xf7c0_9f9f);
    execute(&mut state, 0xeef1_fa10); // VMRS APSR_nzcv, FPSCR
    assert_eq!(state.registers.nzcv().bits(), 0xf000_0000);
    execute(&mut state, 0xec53_4f0e); // MRRC p15,0,R4,R3,c14
    assert_eq!((state.read_r(4), state.read_r(3)), (123, 0));
}

#[test]
fn a32_system_rejections_keep_undefined_and_unimplemented_apart() {
    let mut state = GuestState {
        mode: ExecutionMode::Arm,
        pc: 0x1000,
        ..Default::default()
    };
    assert_eq!(
        execute(&mut state, 0xee1d_0e50),
        Some(GuestEvent::Undefined {
            address: 0x1000,
            word: 0xee1d_0e50
        })
    );
    assert_eq!(state.pc, 0x1000);
    for word in [0xee10_0f10, 0xe14f_0000, 0xe12c_f001, 0xeef0_0a10] {
        assert!(
            matches!(
                DecodedInstruction::decode(ExecutionMode::Arm, word),
                Err(jinnxd_cpu::guest::DecodeError::NotImplemented { .. })
            ),
            "{word:08x}"
        );
    }
}

#[test]
fn traps_keep_the_resume_pc_and_callback_operands() {
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    assert_eq!(
        execute(&mut state, 0xd400_2461),
        Some(GuestEvent::SupervisorCall {
            address: 0x1000,
            immediate: 0x123
        })
    );
    assert_eq!(state.pc, 0x1004);
    assert_eq!(
        execute(&mut state, 0xd420_4680),
        Some(GuestEvent::Breakpoint {
            address: 0x1004,
            immediate: 0x234
        })
    );
    assert_eq!(state.pc, 0x1004);
    assert_eq!(
        execute(&mut state, 0),
        Some(GuestEvent::Undefined {
            address: 0x1004,
            word: 0
        })
    );
}

#[test]
fn arm_predication_pc_bias_shift_carry_and_interworking() {
    let mut state = GuestState {
        mode: ExecutionMode::Arm,
        pc: 0x1000,
        ..Default::default()
    };
    execute(&mut state, 0xe28f_0004); // ADD R0, PC, #4
    assert_eq!(state.read_r(0), 0x100c);
    execute(&mut state, 0x0280_0001); // ADDEQ skipped
    assert_eq!(state.read_r(0), 0x100c);
    state.write_r(1, 0x8000_0001);
    execute(&mut state, 0xe1b0_2061); // MOVS R2, R1, RRX
    assert_eq!(state.read_r(2), 0x4000_0000);
    assert!(state.registers.nzcv().carry);
    state.write_r(3, 0x2003);
    execute(&mut state, 0xe12f_ff13); // BX R3
    assert_eq!((state.pc, state.mode), (0x2002, ExecutionMode::Thumb));
}

#[test]
fn thumb_it_keeps_implicit_flags_and_consumes_skips() {
    let mut state = GuestState {
        mode: ExecutionMode::Thumb,
        pc: 0x1002,
        ..Default::default()
    };
    execute(&mut state, 0x2000); // MOVS R0, #0
    assert!(state.registers.nzcv().zero);
    execute(&mut state, 0xbf0c); // ITE EQ
    execute(&mut state, 0x3001); // ADDEQ R0, #1 (implicit flags suppressed)
    assert_eq!(state.read_r(0), 1);
    assert!(state.registers.nzcv().zero);
    execute(&mut state, 0x3002); // ADDNE skipped
    assert_eq!(state.read_r(0), 1);
    assert_eq!((state.pc, state.a32.it), (0x100a, 0));
    execute(&mut state, 0xa101); // ADR R1, aligned PC +4
    assert_eq!(state.read_r(1), 0x1010);
}

#[test]
fn arm_pc_writeback_returns_before_subsequent_transfer_accesses() {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (word, next_pc) in [
        (0xe49f_0004, 0x100c),
        (0xe8bf_0003, 0x1010),
        (0xecbf_0a04, 0x1018),
        (0xecaf_0a04, 0x1018),
    ] {
        let mut state = GuestState {
            mode: ExecutionMode::Arm,
            pc: 0x1002,
            ..Default::default()
        };
        state.registers.x[0] = 123;
        state.registers.v[0] = [123, 456];
        let outcome = DecodedInstruction::decode(state.mode, word)
            .unwrap()
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!((state.pc, outcome.next_pc), (next_pc, next_pc));
        assert_eq!(state.registers.x[0], 123);
        assert_eq!(state.registers.v[0], [123, 456]);
    }
}

#[test]
fn options_preserve_guest_rounding_and_inexact_status() {
    use jinnxd_cpu::guest::SemanticOptions;
    let slow = SemanticOptions {
        sse3: false,
        fast_fp: false,
        avx: false,
        fma: false,
        sse41: false,
        f16c: false,
        ssse3: false,
        ..SemanticOptions::SSE2_FAST_FP
    };
    for (options, expected) in [
        (SemanticOptions::SSE2_FAST_FP, 0x3f800001),
        (slow, 0x3f800001),
    ] {
        let mut state = GuestState::default();
        state.registers.set_fpcr(1 << 22);
        state.registers.v[1][0] = 0x3f800000;
        state.registers.v[2][0] = 0x33800000;
        DecodedInstruction::decode_with_options(state.mode, 0x1e22_2820, options)
            .unwrap()
            .execute(
                &mut state,
                &GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap(),
                SystemRegisters::default(),
            )
            .unwrap();
        assert_eq!(state.registers.v[0], [expected, 0]);
        assert_eq!(state.registers.fpsr, 1 << 4);
    }
    let mut state = GuestState::default();
    state.registers.v[1] = [0xbff0_0000_0000_0000, u64::MAX];
    let move_bits =
        DecodedInstruction::decode_with_options(ExecutionMode::A64, 0x1e60_c020, slow).unwrap();
    assert_eq!(move_bits.options(), slow);
    move_bits
        .execute(
            &mut state,
            &GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap(),
            SystemRegisters::default(),
        )
        .unwrap(); // FABS D0,D1
    assert_eq!(state.registers.v[0], [0x3ff0_0000_0000_0000, 0]);
}

#[test]
fn fp_trap_keeps_prior_exceptions_and_instruction_state() {
    use jinnxd_cpu::guest::{FpException, SemanticFault, SemanticOptions};
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (fpcr, a, b, exception, fpsr) in [
        (
            1 << 8,
            0x3f800000,
            0x7fc12345,
            FpException::InvalidOperation,
            0,
        ),
        (
            (1 << 8) | (1 << 24),
            1,
            0x7fc12345,
            FpException::InvalidOperation,
            1 << 7,
        ),
        (
            (1 << 15) | (1 << 24),
            1,
            0x7fc12345,
            FpException::InputDenormal,
            0,
        ),
    ] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.set_fpcr(fpcr);
        state
            .registers
            .set_nzcv(jinnxd_cpu::a64::Nzcv::from_bits(0xa0000000));
        state.registers.v[1] = [a, 123];
        state.registers.v[2] = [b, 456];
        let before = state.registers.clone();
        let error = DecodedInstruction::decode_with_options(
            state.mode,
            0x1e22_2030,
            SemanticOptions::SSE2_FAST_FP,
        )
        .unwrap()
        .execute(&mut state, &memory, SystemRegisters::default())
        .unwrap_err(); // FCMPE S1,S2: this SSE2 profile has no AVX fast path.
        assert!(
            matches!(error, SemanticFault::UnsupportedFloatingPointTrap { address:0x1000, exception: actual } if actual == exception)
        );
        assert_eq!(state.registers.fpsr, fpsr);
        assert_eq!(state.registers.nzcv(), before.nzcv());
        assert_eq!(state.registers.v, before.v);
        assert_eq!(state.pc, 0x1000);
    }
}

#[test]
fn a32_minmax_number_helpers_complete_after_prior_effects() {
    use jinnxd_cpu::guest::SemanticOptions;
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (mode, max_word, min_word) in [
        (ExecutionMode::Arm, 0xf3010f12, 0xf3210f12),
        (ExecutionMode::Thumb, 0x0f12ff01, 0x0f12ff21),
    ] {
        for (fast_fp, sse41) in [(false, false), (false, true), (true, false)] {
            for word in [max_word, min_word] {
                let mut state = GuestState {
                    mode,
                    pc: 0x1002,
                    ..Default::default()
                };
                state.registers.x[0] = 0x8877665500000000;
                execute(
                    &mut state,
                    if mode == ExecutionMode::Arm {
                        0xe3a00001
                    } else {
                        0x2001
                    },
                );
                state.registers.v[0] = [0x123456789abcdef0, 0x8877665544332211];
                state.registers.v[0][1] = 0x400000003f800000;
                state.registers.v[1][0] = 0x4080000040400000;
                state.registers.set_fpcr((3 << 24) | (1 << 15));
                state.registers.fpsr = 0x80;
                let before = state.clone();
                let instruction = DecodedInstruction::decode_with_options(
                    mode,
                    word,
                    SemanticOptions {
                        fast_fp,
                        sse3: false,
                        sse41,
                        f16c: false,
                        ssse3: false,
                        avx: false,
                        fma: false,
                        ..SemanticOptions::SSE2_FAST_FP
                    },
                )
                .unwrap();
                instruction
                    .execute(&mut state, &memory, SystemRegisters::default())
                    .unwrap();
                let mut expected = before;
                expected.pc += 4;
                expected.registers.v[0][0] = if word == max_word {
                    0x4080000040400000
                } else {
                    0x400000003f800000
                };
                assert_eq!(state, expected, "{mode:?}/{word:08x}/{fast_fp}/{sse41}");
            }
        }
    }
}

#[test]
fn half_conversion_underflow_trap_preserves_prior_effects() {
    use jinnxd_cpu::guest::{FpException, SemanticFault, SemanticOptions};
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for rd in [7, 13] {
        for fpsr in [0, 0x0800009f] {
            let mut state = GuestState {
                pc: 0x1002,
                ..Default::default()
            };
            state.registers.x[0] = 1;
            execute(&mut state, 0x91000400);
            state.registers.set_fpcr(0x00800000 | (1 << 11));
            state.registers.fpsr = fpsr;
            state.registers.v[13] = [1, 0x0010000000000000];
            if rd != 13 {
                state.registers.v[rd] = [0x8877665544332211, 0x123456789abcdef0];
            }
            let before = state.clone();
            let decoded = DecodedInstruction::decode_with_options(
                ExecutionMode::A64,
                0x1e63c1a0 | rd as u32,
                SemanticOptions::SSE2_FAST_FP,
            )
            .unwrap();
            assert!(
                matches!(decoded.execute(&mut state, &memory, SystemRegisters::default()),
                Err(SemanticFault::UnsupportedFloatingPointTrap { address, exception: FpException::Underflow }) if address == before.pc)
            );
            assert_eq!(state, before);
        }
    }
}

#[test]
fn half_conversion_trap_keeps_destination_and_prior_state() {
    use jinnxd_cpu::guest::{FpException, SemanticFault};
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (value, fpcr, exception) in [
        (0x7f800001, 1 << 8, FpException::InvalidOperation),
        (1, 1 << 11, FpException::Underflow),
        (0x47800000, 1 << 10, FpException::Overflow),
    ] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[0] = 1;
        execute(&mut state, 0x91000400);
        state.registers.v[13] = [value, 0x8877665544332211];
        state.registers.v[7] = [0x123456789abcdef0, 0x0fedcba987654321];
        state.registers.set_fpcr(fpcr);
        state.registers.fpsr = 0x80;
        let before = state.clone();
        let decoded = DecodedInstruction::decode(ExecutionMode::A64, 0x1e23c1a7).unwrap();
        assert!(
            matches!(decoded.execute(&mut state, &memory, SystemRegisters::default()),
            Err(SemanticFault::UnsupportedFloatingPointTrap { address, exception: found }) if address == before.pc && found == exception)
        );
        assert_eq!(state, before);
    }
}

#[test]
fn finite_double_extremes_reach_ordinary_half_overflow() {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    let decoded = DecodedInstruction::decode(ExecutionMode::A64, 0x1e63c1a7).unwrap();
    for value in [0x7fefffffffffffff, 0x7fdfffffffffffff] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[0] = 1;
        execute(&mut state, 0x91000400);
        state.registers.v[7] = [0x123456789abcdef0, 0x8877665544332211];
        state.registers.v[13] = [value, 0x0fedcba987654321];
        state.registers.set_fpcr(0x00400000);
        state.registers.fpsr = 0x80;
        decoded
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(state.registers.v[7], [0x7c00, 0]);
        assert_eq!(state.registers.fpsr, 0x94);
        assert_eq!(state.pc, 0x1008);
        assert_eq!(state.registers.x[0], 2);
        assert_eq!(state.registers.v[13], [value, 0x0fedcba987654321]);
    }
}

#[test]
fn integer_rounding_sets_inexact_and_clears_scalar_upper() {
    use jinnxd_cpu::guest::SemanticOptions;
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for fast_fp in [false, true] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.v[13] = [0x1000001, 0x8877665544332211];
        state.registers.v[7] = [u64::MAX, u64::MAX];
        state.registers.set_fpcr(0x00400000);
        state.registers.fpsr = 0x80;
        let mut expected = state.clone();
        // 2^24 + 1 rounds toward +infinity to 2^24 + 2 and raises IXC.
        expected.registers.v[7] = [0x4b800001, 0];
        expected.registers.fpsr = 0x90;
        expected.pc = 0x1004;
        DecodedInstruction::decode_with_options(
            state.mode,
            0x5e21d9a7, // SCVTF S7, S13
            SemanticOptions {
                fast_fp,
                ..SemanticOptions::SSE2_FAST_FP
            },
        )
        .unwrap()
        .execute(&mut state, &memory, SystemRegisters::default())
        .unwrap();
        assert_eq!(state, expected, "fast_fp={fast_fp}");
    }
}

#[test]
fn unsigned_gp64_and_simd_agree_after_one_rounding() {
    use jinnxd_cpu::guest::SemanticOptions;
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for fast_fp in [false, true] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[13] = u64::MAX;
        state.registers.v[13] = [u64::MAX, 0x8877665544332211];
        state.registers.v[7] = [u64::MAX, u64::MAX];
        state.registers.set_fpcr(0x00400000);
        state.registers.fpsr = 0x80;
        let mut expected = state.clone();
        // 2^64 - 1 rounds toward +infinity to 2^64 in either source register view.
        expected.registers.v[7] = [0x43f0000000000000, 0];
        expected.registers.fpsr = 0x90;
        for word in [0x9e6301a7, 0x7e61d9a7] {
            // UCVTF D7, X13 / D13
            expected.pc += 4;
            DecodedInstruction::decode_with_options(
                state.mode,
                word,
                SemanticOptions {
                    fast_fp,
                    ..SemanticOptions::SSE2_FAST_FP
                },
            )
            .unwrap()
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
            assert_eq!(state, expected, "word={word:08x}, fast_fp={fast_fp}");
        }
    }
}

#[test]
fn reciprocal_exponent_and_divide_by_zero_accumulate_status() {
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    state.registers.v[13] = [0x3f800000, 0x8877665544332211];
    state.registers.v[7] = [u64::MAX, u64::MAX];
    state.registers.fpsr = 0x80;
    execute(&mut state, 0x5ea1f9a7); // FRECPX S7, S13
    assert_eq!(state.registers.v[7], [0x40000000, 0]);
    state.registers.v[13][0] = 0x80000000;
    execute(&mut state, 0x5ea1d9a7); // FRECPE S7, S13 (SSE2 compatibility profile)
    assert_eq!(state.registers.v[7], [0xff800000, 0]);
    assert_eq!(state.registers.fpsr, 0x82);
    assert_eq!(state.pc, 0x1008);
}

#[test]
fn reciprocal_exception_order_keeps_prior_state_and_pc() {
    use jinnxd_cpu::guest::{FpException, SemanticFault};
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (word, input, fpcr, exception, expected_fpsr) in [
        (0x5ea1d8e7, 0, 1 << 9, FpException::DivideByZero, 0x80),
        (
            0x7ea1d8e7,
            0xbf800000,
            1 << 8,
            FpException::InvalidOperation,
            0x80,
        ),
        (0x5ea1d8e7, 1, 1 << 10, FpException::Overflow, 0x80),
        (0x5ea1d8e7, 1, 1 << 12, FpException::Inexact, 0x84),
        (
            0x5ea1d8e7,
            1,
            (1 << 24) | (1 << 15),
            FpException::InputDenormal,
            0x80,
        ),
    ] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[0] = 1;
        execute(&mut state, 0x91000400);
        state.registers.v[7] = [input, 0x8877665544332211];
        state.registers.set_fpcr(fpcr);
        state.registers.fpsr = 0x80;
        let mut expected = state.clone();
        expected.registers.fpsr = expected_fpsr;
        let instruction = DecodedInstruction::decode(ExecutionMode::A64, word).unwrap();
        assert!(
            matches!(instruction.execute(&mut state, &memory, SystemRegisters::default()),
            Err(SemanticFault::UnsupportedFloatingPointTrap { address: 0x1004, exception: actual }) if actual == exception)
        );
        assert_eq!(state, expected);
    }
}

#[test]
fn lane_dup_insert_and_a32_general_moves_preserve_other_state() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut state = GuestState::default();
    state.registers.v[13] = [0x7766554433221100, 0xffeeddccbbaa9988];
    state.registers.v[7] = [0x1122334455667788, 0x8877665544332211];
    let duplicate = DecodedInstruction::decode(ExecutionMode::A64, 0x4e1f05a7).unwrap();
    duplicate
        .execute(&mut state, &memory, SystemRegisters::default())
        .unwrap();
    assert_eq!(state.registers.v[7], [u64::MAX, u64::MAX]); // source byte 15 is ff
    DecodedInstruction::decode(ExecutionMode::A64, 0x6e0105a7)
        .unwrap()
        .execute(&mut state, &memory, SystemRegisters::default())
        .unwrap();
    assert_eq!(state.registers.v[7], [0xffffffffffffff00, u64::MAX]);
    assert_eq!(
        state.registers.v[13],
        [0x7766554433221100, 0xffeeddccbbaa9988]
    );
    state.mode = ExecutionMode::Arm;
    state.pc = 0x1002;
    state.registers.x[11] = 0x88776655aabbccdd;
    let old = state.registers.v[7];
    DecodedInstruction::decode(state.mode, 0xee0fba10)
        .unwrap()
        .execute(&mut state, &memory, SystemRegisters::default())
        .unwrap();
    assert_eq!(state.read_s(30), 0xaabbccdd);
    assert_eq!(state.registers.v[7][0], old[0]);
    assert_eq!(state.registers.v[7][1] >> 32, old[1] >> 32);
    assert_eq!(state.registers.x[11], 0x88776655aabbccdd);
}
