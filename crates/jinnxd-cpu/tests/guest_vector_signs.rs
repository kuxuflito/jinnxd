use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn vector_absolute_keeps_signaling_nan_payload_and_neighbor() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        mode: ExecutionMode::Arm,
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[1] = [0x8877665544332211, 0xff81234580000000];
    initial.registers.set_fpcr(0x03c00000);
    initial.registers.fpsr = 0x0800009f;
    let mut actual = initial.clone();
    DecodedInstruction::decode(ExecutionMode::Arm, 0xf3b93703) // VABS.F32 D3,D3
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap();
    let mut expected = initial;
    expected.pc += 4;
    expected.registers.v[1][1] = 0x7f81234500000000;
    assert_eq!(actual, expected);
}

#[test]
fn thumb_vector_negation_flips_aliases_without_quieting_nan() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        mode: ExecutionMode::Thumb,
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[1] = [0x7f81234580000000, 0xff81234500000000];
    initial.registers.set_fpcr(0x03c00000);
    initial.registers.fpsr = 0x9f;
    let mut actual = initial.clone();
    DecodedInstruction::decode(ExecutionMode::Thumb, 0x27c2ffb9) // VNEG.F32 Q1,Q1
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap();
    let mut expected = initial;
    expected.pc += 4;
    expected.registers.v[1] = [0xff81234500000000, 0x7f81234580000000];
    assert_eq!(actual, expected);
}
