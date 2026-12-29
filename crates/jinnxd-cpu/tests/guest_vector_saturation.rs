use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn execute(state: &mut GuestState, word: u32) {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    DecodedInstruction::decode(state.mode, word)
        .unwrap()
        .execute(state, &memory, SystemRegisters::default())
        .unwrap();
}

#[test]
fn signed_byte_add_sets_qc_without_integer_q() {
    let mut state = GuestState::default();
    state.registers.v[1] = [0x807f0100807f0100; 2];
    state.registers.v[2] = [0xff01ff01ff01ff01; 2];
    state
        .registers
        .set_nzcv(jinnxd_cpu::a64::Nzcv::from_bits(0xa0000000));
    state.registers.fpsr = 0x9f;
    execute(&mut state, 0x4e220c20); // SQADD V0.16B,V1.16B,V2.16B
    assert_eq!(state.registers.v[0], [0x807f0001807f0001; 2]);
    assert_eq!(state.registers.fpsr, 0x0800009f);
    assert_eq!(state.pstate(), 0xa0000000);
    state.registers.v[1] = [0; 2];
    state.registers.v[2] = [0; 2];
    execute(&mut state, 0x4e220c20);
    assert_eq!(state.registers.fpsr, 0x0800009f);
}

#[test]
fn minimum_scalar_negation_saturates_and_clears_upper_backing() {
    let mut state = GuestState::default();
    state.registers.v[0] = [u64::MAX; 2];
    state.registers.v[1] = [i64::MIN as u64, 0xdeadbeef01234567];
    execute(&mut state, 0x7ee07820); // SQNEG D0,D1
    assert_eq!(state.registers.v[0], [i64::MAX as u64, 0]);
    assert_eq!(state.registers.fpsr, 1 << 27);
}

#[test]
fn mixed_signed_unsigned_accumulates_handle_full_width_limits() {
    let mut state = GuestState::default();
    state.registers.v[0] = [i64::MIN as u64, 99];
    state.registers.v[1] = [u64::MAX, 55];
    execute(&mut state, 0x5ee03820); // SUQADD D0,D1
    assert_eq!(state.registers.v[0], [i64::MAX as u64, 0]);
    assert_eq!(state.registers.fpsr, 0);
    state.registers.v[0] = [0; 2];
    execute(&mut state, 0x7ee03820); // USQADD D0,D1
    assert_eq!(state.registers.v[0], [0; 2]);
    assert_eq!(state.registers.fpsr, 1 << 27);
}

#[test]
fn a32_halfword_doubling_product_saturates_minimum_pair() {
    for (mode, word) in [
        (ExecutionMode::Arm, 0xf2120b04),
        (ExecutionMode::Thumb, 0x0b04ef12),
    ] {
        let mut state = GuestState {
            mode,
            ..Default::default()
        };
        state.registers.v[0] = [0, 0x1122334455667788];
        state.registers.v[1] = [0x8000800080008000, 0];
        state.registers.v[2] = [0x8000800080008000, 0];
        execute(&mut state, word);
        assert_eq!(
            state.registers.v[0],
            [0x7fff7fff7fff7fff, 0x1122334455667788]
        );
        assert_eq!(state.registers.fpsr, 1 << 27);
    }
}

#[test]
fn rounded_halfword_product_snapshots_aliased_high_lane() {
    let mut state = GuestState::default();
    state.registers.v[19] = [0x4000400040004000; 2];
    state.registers.v[13] = [0xffffffffffffffff, 0x0001ffffffffffff];
    execute(&mut state, 0x4f7dda6d); // SQRDMULH V13.8H,V19.8H,V13.H[7]
    assert_eq!(state.registers.v[13], [0x0001000100010001; 2]);
    assert_eq!(state.registers.fpsr, 0);
    state.registers.v[13] = [0xffffffffffffffff, 0x0001ffffffffffff];
    execute(&mut state, 0x4f7dca6d); // SQDMULH uses the same old selected lane.
    assert_eq!(state.registers.v[13], [0; 2]);
    assert_eq!(state.registers.fpsr, 0);
}
