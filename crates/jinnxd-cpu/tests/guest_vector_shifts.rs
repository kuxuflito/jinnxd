use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn execute(state: &mut GuestState, word: u32) {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let initial = state.clone();
    let result = DecodedInstruction::decode(state.mode, word)
        .unwrap()
        .execute(state, &memory, SystemRegisters::default())
        .unwrap();
    assert!(result.event.is_none());
    for tier in [
        jinnxd_cpu::x86_64::compiler::Optimization::Baseline,
        jinnxd_cpu::x86_64::compiler::Optimization::Optimized,
    ] {
        let code = jinnxd_cpu::x86_64::compiler::CompiledGraph::compile(
            initial.pc,
            initial.pc,
            initial.mode,
            &word.to_le_bytes(),
            jinnxd_cpu::guest::SemanticOptions::SSE2_FAST_FP,
            tier,
        )
        .unwrap();
        let mut actual = initial.clone();
        code.execute(&mut actual).unwrap();
        assert_eq!(&actual, state);
    }
}

#[test]
fn signed_widening_snapshots_aliases_and_keeps_full_width() {
    let mut state = GuestState::default();
    state.registers.v[1] = [0xdeadbeef01234567, 0x7f8081ff00010203];
    state.registers.fpsr = 0x9f;
    execute(&mut state, 0x4f0ba421); // SSHLL2 V1.8H,V1.16B,#3.
    assert_eq!(
        state.registers.v[1],
        [0x0000000800100018, 0x03f8fc00fc08fff8]
    );
    assert_eq!(state.registers.fpsr, 0x9f);
}

#[test]
fn full_width_right_insert_keeps_destination_and_clears_upper() {
    let mut state = GuestState::default();
    state.registers.v[1] = [0x123456789abcdef0, u64::MAX];
    state.registers.v[2] = [0x8877665544332211, u64::MAX];
    let mut expected = state.clone();
    expected.registers.v[1][1] = 0;
    expected.pc += 4;
    execute(&mut state, 0x7f404441); // SRI D1,D2,#64.
    assert_eq!(state, expected);
}

#[test]
fn false_thumb_shift_skips_alias_and_preserves_state() {
    let mut state = GuestState {
        mode: ExecutionMode::Thumb,
        pc: 0x1002,
        tpidr_el0: 0x1234,
        ..Default::default()
    };
    state.a32.it = 0x08; // IT EQ, with Z clear.
    state.registers.v = [[u64::MAX, 0x807f00ff01020304]; 32];
    state.registers.fpsr = 0x9f;
    let mut expected = state.clone();
    expected.pc += 4;
    expected.a32.it = 0;
    execute(&mut state, 0x0402ef02); // VSHL.S8 D0,D2,D2.
    assert_eq!(state, expected);
}
