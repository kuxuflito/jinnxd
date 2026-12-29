use jinnxd_cpu::{
    a64::Nzcv,
    guest::{DecodedInstruction, ExecutionMode, GuestState, SemanticOptions, SystemRegisters},
    x86_64::compiler::{CompiledGraph, Optimization},
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn scalar_select_uses_flags_and_preserves_nan_and_neighbor() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        mode: ExecutionMode::Arm,
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[0] = [0xff81234511223344, 0x8877665555667788];
    initial.registers.v[1] = [0x7fc5432199aabbcc, 0xabcdefabcdefabcd];
    initial.registers.set_nzcv(Nzcv::from_bits(0));
    initial.a32.fp_nzcv = Nzcv::from_bits(0x80000000);
    initial.registers.set_fpcr(0x03c00000);
    initial.registers.fpsr = 0x0800009f;
    let mut actual = initial.clone();
    DecodedInstruction::decode(ExecutionMode::Arm, 0xfe601aa2) // VSELGE.F32 S3,S1,S5
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap();
    let mut expected = initial;
    expected.pc += 4;
    expected.registers.v[0][1] = 0xff81234555667788;
    assert_eq!(actual, expected);
}

#[test]
fn false_scalar_select_keeps_adjacent_double_and_status() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        mode: ExecutionMode::Thumb,
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[0][1] = 0x8877665544332211;
    initial.registers.v[1] = [0xabcdefabcdefabcd, 0xfff0123456789abc];
    initial.registers.v[2][1] = 0x7ff0123456789abc;
    initial.registers.set_nzcv(Nzcv::from_bits(0x80000000));
    initial.a32.fp_nzcv = Nzcv::from_bits(0);
    initial.registers.fpsr = 0x0800009f;
    let mut actual = initial.clone();
    DecodedInstruction::decode(ExecutionMode::Thumb, 0x3b05fe21) // VSELGE.F64 D3,D1,D5
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap();
    let mut expected = initial;
    expected.pc += 4;
    expected.registers.v[1][1] = 0x7ff0123456789abc;
    assert_eq!(actual, expected);
}

#[test]
fn native_scalar_selection_keeps_state_after_scalar_prefix() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for condition in 0..4 {
        for double in [false, true] {
            let arm = 0xfe401aa2 | (condition << 20) | (u32::from(double) << 8);
            for (mode, word, prefix, width) in [
                (ExecutionMode::Arm, arm, 0xe3a00001u32, 4),
                (ExecutionMode::Thumb, arm.rotate_right(16), 0x2001, 2),
            ] {
                let mut bytes = prefix.to_le_bytes()[..width].to_vec();
                bytes.extend_from_slice(&word.to_le_bytes());
                for flags in 0..16 {
                    let mut initial = GuestState {
                        pc: 0x1000,
                        mode,
                        tpidr_el0: 0xabcdef,
                        ..Default::default()
                    };
                    initial.registers.x[0] = 8;
                    initial.registers.v = std::array::from_fn(|i| {
                        [
                            0xff81234511223344u64.rotate_left(i as u32),
                            0x7ff0123456789abcu64.rotate_right(i as u32),
                        ]
                    });
                    initial.registers.set_nzcv(Nzcv::from_bits(flags << 28));
                    initial.a32.fp_nzcv = Nzcv::from_bits((flags ^ 15) << 28);
                    initial.registers.fpsr = 0x0800009f;
                    initial.exclusive.address = 0x4800;
                    let mut expected = initial.clone();
                    for instruction in [prefix, word] {
                        assert!(
                            DecodedInstruction::decode(mode, instruction)
                                .unwrap()
                                .execute(&mut expected, &memory, SystemRegisters::default())
                                .unwrap()
                                .event
                                .is_none()
                        );
                    }
                    for tier in [Optimization::Baseline, Optimization::Optimized] {
                        let code = CompiledGraph::compile(
                            initial.pc,
                            initial.pc,
                            mode,
                            &bytes,
                            SemanticOptions::SSE2_FAST_FP,
                            tier,
                        )
                        .unwrap();
                        let mut actual = initial.clone();
                        code.execute(&mut actual).unwrap();
                        assert_eq!(actual, expected, "{mode:?}/{word:08x}/{flags:x}/{tier:?}");
                    }
                }
            }
        }
    }
}
