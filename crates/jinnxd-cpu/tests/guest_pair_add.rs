use jinnxd_cpu::guest::{
    DecodedInstruction, ExecutionMode, FpException, GuestState, SemanticFault, SemanticOptions,
    SystemRegisters,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn pair_add_snapshots_aliases_and_retains_a32_neighbor() {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (mode, word, input, expected) in [
        (
            ExecutionMode::A64,
            0x7e30d821,
            [0x400000003f800000, u64::MAX],
            [0x40400000, 0],
        ),
        (
            ExecutionMode::Arm,
            0xf3011d03,
            [0x400000003f800000, 0x4080000040400000],
            [0x400000003f800000, 0x40e0000040e00000],
        ),
    ] {
        let mut initial = GuestState {
            mode,
            pc: 0x1000,
            ..Default::default()
        };
        if mode == ExecutionMode::A64 {
            initial.registers.v[1] = input;
        } else {
            initial.registers.v[0] = input;
            initial.registers.v[1][1] = input[1];
        }
        initial.registers.set_fpcr(0x03c00000);
        initial.registers.fpsr = 0x0800009f;
        let mut actual = initial.clone();
        DecodedInstruction::decode(mode, word)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        initial.pc += 4;
        initial.registers.v[if mode == ExecutionMode::A64 { 1 } else { 0 }] = expected;
        assert_eq!(actual, initial);
    }
}

#[test]
fn pair_add_fault_keeps_status_and_private_destination() {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
    initial.registers.v[1] = [0x3f80000000000001, 0];
    initial.registers.v[2] = [0x3f8000007f812345, 0];
    initial.registers.set_fpcr((1 << 24) | (1 << 8));
    initial.registers.fpsr = 1 << 27;
    let options = SemanticOptions {
        fast_fp: false,
        ..SemanticOptions::SSE2_FAST_FP
    };
    let mut actual = initial.clone();
    let fault = DecodedInstruction::decode_with_options(ExecutionMode::A64, 0x2e22d420, options)
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap_err();
    assert!(matches!(
        fault,
        SemanticFault::UnsupportedFloatingPointTrap {
            address: 0x1000,
            exception: FpException::InvalidOperation
        }
    ));
    initial.registers.fpsr |= 1 << 7;
    assert_eq!(actual, initial);
}
