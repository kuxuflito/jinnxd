use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn narrow_offsets_and_signed_non_temporal_loads_execute() {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 0x1000).unwrap();
    memory.write(0x4803, &[0x81, 0x82]).unwrap();
    memory.write(0x47fb, &[0x93]).unwrap();
    for (extension, index, expected) in [
        (0, 0x12340003, 0x81),
        (1, 0x12340003, 0x81),
        (4, 0x123400fb, 0x93),
        (5, 0x1234fffb, 0x93),
    ] {
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[1] = 0x4800;
        state.registers.x[2] = index;
        DecodedInstruction::decode(ExecutionMode::A64, 0x38620820 | (extension << 13))
            .unwrap()
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(state.registers.x[0], expected);
        assert_eq!(state.pc, 0x1004);
    }
    memory
        .write(0x4800, &[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0x80])
        .unwrap();
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    state.registers.x[1] = 0x4800;
    DecodedInstruction::decode(ExecutionMode::A64, 0x68400820)
        .unwrap()
        .execute(&mut state, &memory, SystemRegisters::default())
        .unwrap();
    assert_eq!(
        [state.registers.x[0], state.registers.x[2]],
        [u64::MAX, 0xffffffff80000000]
    );
    assert_eq!(state.registers.x[1], 0x4800);
}

#[test]
fn prefetch_forms_are_noops_even_when_addresses_are_unmapped() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for word in [0xf9800020, 0xf8800020, 0xf8a20820, 0xd8000040] {
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.x = [u64::MAX; 31];
        initial.registers.sp = u64::MAX;
        initial.registers.v = [[0x1122334455667788, 0x8877665544332211]; 32];
        initial.registers.set_fpcr(0x03c00000);
        initial.registers.fpsr = 0x0800009f;
        let mut actual = initial.clone();
        DecodedInstruction::decode(ExecutionMode::A64, word)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        initial.pc += 4;
        assert_eq!(actual, initial, "{word:08x}");
    }
}

#[test]
fn a32_pair_pc_load_exits_before_unmapped_second_access() {
    use jinnxd_memory::{GuestMemory, GuestMemoryError};
    struct FirstWordOnly(std::cell::Cell<usize>, u32);
    impl GuestMemory for FirstWordOnly {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
            self.0.set(self.0.get() + 1);
            if address != 0x4ffc {
                return Err(GuestMemoryError::Unmapped { address });
            }
            assert_eq!(bytes, &[0; 4]);
            bytes.copy_from_slice(&self.1.to_le_bytes());
            Ok(())
        }
        fn write(&self, _address: u64, _bytes: &[u8]) -> Result<(), GuestMemoryError> {
            unreachable!()
        }
        fn fetch_word(&self, _address: u64) -> Result<u32, GuestMemoryError> {
            unreachable!()
        }
    }
    for (mode, word, endian) in [
        (ExecutionMode::Arm, 0xe1e1f0d4, true),
        (ExecutionMode::Arm, 0xe1e1f0d4, false),
        (ExecutionMode::Thumb, 0xf201e9f1, false),
        (ExecutionMode::Thumb, 0xf201e9f1, true),
    ] {
        for value in [0x2000u32, 0x2001] {
            let owner = FirstWordOnly(std::cell::Cell::new(0), value);
            let mut state = GuestState {
                pc: 0x1002,
                mode,
                ..Default::default()
            };
            state.a32.big_endian = endian;
            state.registers.x = [0x8877665512345678; 31];
            state.registers.x[1] = 0x8877665500004ff8;
            state.registers.v = [[0x0123456789abcdef, 0xfedcba9876543210]; 32];
            let mut expected = state.clone();
            expected.registers.x[1] = 0x8877665500004ffc;
            expected.write_r(15, if endian { value.swap_bytes() } else { value });
            let result = DecodedInstruction::decode(mode, word).unwrap().execute(
                &mut state,
                &owner,
                SystemRegisters::default(),
            );
            assert!(result.is_ok(), "{mode:?}/{word:08x}/{endian}: {result:?}");
            assert_eq!(state, expected);
            assert_eq!(owner.0.get(), 1, "no second access after the PC exit");
        }
    }
}

#[test]
fn a32_pc_bases_keep_aligned_single_and_ldm_pc_mask_rules() {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    memory.map(0x1000, 0, 0x1000).unwrap();
    memory.write(0x1008, &0x11223344u32.to_le_bytes()).unwrap();
    for (mode, word) in [
        (ExecutionMode::Arm, 0xe59f0000),
        (ExecutionMode::Thumb, 0x4801),
    ] {
        let mut state = GuestState {
            pc: 0x1002,
            mode,
            ..Default::default()
        };
        state.registers.x = [0x88776655aabbccdd; 31];
        let mut expected = state.clone();
        expected.write_r(0, 0x11223344);
        expected.pc += u64::from(if mode == ExecutionMode::Arm { 4u8 } else { 2 });
        DecodedInstruction::decode(mode, word)
            .unwrap()
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(state, expected);
    }
    // LDM uses the unaligned visible ARM PC. A PC in the mask suppresses base writeback.
    memory.write(0x100a, &0x55667788u32.to_le_bytes()).unwrap();
    memory.write(0x100e, &0x2001u32.to_le_bytes()).unwrap();
    for (word, with_pc) in [(0xe8bf0003, false), (0xe8bf8001, true)] {
        let mut state = GuestState {
            pc: 0x1002,
            mode: ExecutionMode::Arm,
            ..Default::default()
        };
        state.registers.x = [0x88776655aabbccdd; 31];
        let mut expected = state.clone();
        if with_pc {
            expected.write_r(0, 0x55667788);
            expected.write_r(15, 0x2001);
        } else {
            expected.write_r(15, 0x1012);
        }
        DecodedInstruction::decode(ExecutionMode::Arm, word)
            .unwrap()
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(state, expected);
    }
}
