use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn initial(mode: ExecutionMode) -> GuestState {
    let mut state = GuestState {
        pc: 0x1000,
        mode,
        ..Default::default()
    };
    state.registers.x = [0x88776655aabbccdd; 31];
    state.registers.x[1] = 0x8877665500004ffc;
    state.registers.v =
        std::array::from_fn(|i| [0x0123456789abcdef + i as u64, 0xfedcba9876543210 - i as u64]);
    state.registers.fpsr = 0x0800009f;
    state.a32.q = true;
    state
}

#[test]
fn a32_vector_list_pc_writeback_exits_before_any_access() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        for arm in [0xecbf0a02u32, 0xecaf0a02] {
            let word = if mode == ExecutionMode::Thumb {
                arm.rotate_left(16)
            } else {
                arm
            };
            let mut actual = initial(mode);
            actual.pc = 0x1002;
            let mut expected = actual.clone();
            expected.pc = if mode == ExecutionMode::Thumb {
                0x100c
            } else {
                0x1010
            };
            expected.mode = ExecutionMode::Arm;
            DecodedInstruction::decode(mode, word)
                .unwrap()
                .execute(&mut actual, &memory, SystemRegisters::default())
                .unwrap();
            assert_eq!(actual, expected);
        }
    }
}
