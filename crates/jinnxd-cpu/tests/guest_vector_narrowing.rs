use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn execute(state: &mut GuestState, word: u32) {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    DecodedInstruction::decode(state.mode, word)
        .unwrap()
        .execute(state, &memory, SystemRegisters::default())
        .unwrap();
}
fn halfwords(values: [u16; 8]) -> [u64; 2] {
    let mut bytes = [0; 16];
    for (chunk, value) in bytes.chunks_exact_mut(2).zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    [
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..].try_into().unwrap()),
    ]
}

#[test]
fn narrowing_snapshots_aliases_and_retains_upper_forms_low_half() {
    let input = [0xdef09abc56781234, 0xcdef89ab45670123];
    for (word, expected) in [
        (0x0e2129ad, [0xefab6723f0bc7834, 0]),
        (0x4e2129ad, [input[0], 0xefab6723f0bc7834]),
    ] {
        let mut state = GuestState::default();
        state.registers.v[13] = input;
        state.registers.fpsr = 0x9f;
        execute(&mut state, word); // XTN/XTN2 V13.8B,V13.8H
        assert_eq!(state.registers.v[13], expected);
        assert_eq!(state.registers.fpsr, 0x9f);
    }
}

#[test]
fn signed_to_unsigned_narrowing_clamps_both_limits_and_sets_qc() {
    let mut state = GuestState::default();
    state.registers.v[0] = [0x99aabbccddeeff00, u64::MAX];
    state.registers.v[1] = halfwords([0xffff, 0, 255, 256, 0x8000, 127, 0x7fff, 0xfffe]);
    execute(&mut state, 0x6e212820); // SQXTUN2 V0.16B,V1.8H
    assert_eq!(
        state.registers.v[0],
        [0x99aabbccddeeff00, 0x00ff7f00ffff0000]
    );
    assert_eq!(state.registers.fpsr, 1 << 27);
}

#[test]
fn scalar_narrowing_clears_backing_and_clamps_signed_halfword() {
    let mut state = GuestState::default();
    state.registers.v[0] = [u64::MAX; 2];
    state.registers.v[1] = [65536, u64::MAX];
    execute(&mut state, 0x5e614820); // SQXTN H0,S1
    assert_eq!(state.registers.v[0], [32767, 0]);
    assert_eq!(state.registers.fpsr, 1 << 27);
}

#[test]
fn a32_narrowing_writes_odd_d_and_retains_neighbor() {
    for (mode, word) in [
        (ExecutionMode::Arm, 0xf3b21282),
        (ExecutionMode::Thumb, 0x1282ffb2),
    ] {
        let mut state = GuestState {
            mode,
            ..Default::default()
        };
        state.registers.v[0] = [0xdeadbeef01234567, 0];
        state.registers.v[1] = halfwords([0xff7f, 0xff80, 0xffff, 0, 127, 128, 255, 32767]);
        execute(&mut state, word); // VQMOVN.S16 D1,Q1
        assert_eq!(
            state.registers.v[0],
            [0xdeadbeef01234567, 0x7f7f7f7f00ff8080]
        );
        assert_eq!(state.registers.fpsr, 1 << 27);
    }
}

#[test]
fn scalar_narrowing_distinguishes_signed_and_unsigned_limits() {
    for (word, input, expected) in [
        (0x7ea14820, u64::MAX, u64::from(u32::MAX)),
        (0x5ea14820, i64::MIN as u64, u64::from(i32::MIN as u32)),
    ] {
        let mut state = GuestState::default();
        state.registers.v[1] = [input, 99];
        execute(&mut state, word); // UQXTN/SQXTN S0,D1
        assert_eq!(state.registers.v[0], [expected, 0]);
        assert_eq!(state.registers.fpsr, 1 << 27);
    }
}
