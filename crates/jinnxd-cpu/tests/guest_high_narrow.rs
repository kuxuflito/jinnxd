use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn rounded_add_high_retains_low_half_and_discards_carry() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[0] = [0x0123456789abcdef, 0x8877665544332211];
    initial.registers.v[1] = [0xff80ff7fff80ff7f; 2];
    initial.registers.fpsr = 0x0800009f;
    let mut actual = initial.clone();
    DecodedInstruction::decode(ExecutionMode::A64, 0x6e224020) // RADDHN2 V0.16B,V1.8H,V2.8H
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap();
    let mut expected = initial;
    expected.pc += 4;
    expected.registers.v[0][1] = 0x00ff00ff00ff00ff;
    assert_eq!(actual, expected);
}

#[test]
fn subtract_high_snapshots_aliased_input_and_clears_upper_half() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[1] = [0; 2];
    initial.registers.v[2] = [0x0001000100010001; 2];
    initial.registers.fpsr = 0x9f;
    let mut actual = initial.clone();
    DecodedInstruction::decode(ExecutionMode::A64, 0x0e226021) // SUBHN V1.8B,V1.8H,V2.8H
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap();
    let mut expected = initial;
    expected.pc += 4;
    expected.registers.v[1] = [u64::MAX, 0];
    assert_eq!(actual, expected);
}

#[test]
fn compiler_executes_high_narrowing_after_an_integer_prefix() {
    use jinnxd_cpu::{
        guest::SemanticOptions,
        x86_64::compiler::{CompiledGraph, Optimization},
    };
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for base in [0x0e204000u32, 0x0e206000, 0x2e204000, 0x2e206000] {
        for size in 0..3 {
            for upper in [false, true] {
                let word = base | (size << 22) | (u32::from(upper) << 30);
                let mut code = 0xd2800020u32.to_le_bytes().to_vec();
                code.extend_from_slice(&word.to_le_bytes());
                for optimization in [Optimization::Baseline, Optimization::Optimized] {
                    let result = CompiledGraph::compile(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        &code,
                        SemanticOptions::SSE2_FAST_FP,
                        optimization,
                    );
                    let code = result.unwrap();
                    let initial = GuestState {
                        pc: 0x1000,
                        registers: {
                            let mut registers = jinnxd_cpu::a64::A64State::default();
                            registers.v = std::array::from_fn(|i| {
                                [
                                    0x807f00ff55aa0102u64.rotate_left(i as u32),
                                    u64::MAX - i as u64,
                                ]
                            });
                            registers.fpsr = 0x0800009f;
                            registers
                        },
                        ..Default::default()
                    };
                    let mut expected = initial.clone();
                    for instruction in [0xd2800020, word] {
                        let outcome = DecodedInstruction::decode(ExecutionMode::A64, instruction)
                            .unwrap()
                            .execute(&mut expected, &memory, SystemRegisters::default())
                            .unwrap();
                        assert!(outcome.event.is_none());
                    }
                    let mut actual = initial;
                    code.execute(&mut actual).unwrap();
                    assert_eq!(actual, expected, "{word:08x}/{optimization:?}");
                }
            }
        }
    }
}
