use super::*;
use crate::guest::SystemRegisters;
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn linked_memory_families_reload_helper_results_before_suffix() {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 0x1000).unwrap();
    memory.write(0x4000, &[7; 32]).unwrap();
    for (mode, word, suffix) in [
        (ExecutionMode::A64, 0xc85f7c20u32, 0x91000400u32), // LDXR; ADD X0.
        (ExecutionMode::A64, 0x4cdf7020, 0x91000421),       // LD1 post; ADD X1.
        (ExecutionMode::Arm, 0xe5910000, 0xe2800001),       // LDR; ADD R0.
        (ExecutionMode::Arm, 0xe1910f9f, 0xe2800001),       // LDREX; ADD R0.
        (ExecutionMode::Arm, 0xecb10a02, 0xe2811001),       // VLDM post; ADD R1.
        (ExecutionMode::Thumb, 0x00006808, 0x00003001),     // LDR; ADDS R0.
    ] {
        let first = DecodedInstruction::decode(mode, word).unwrap();
        let second = DecodedInstruction::decode(mode, suffix).unwrap();
        let mut bytes = word.to_le_bytes()[..usize::from(first.size())].to_vec();
        bytes.extend(suffix.to_le_bytes());
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            ..Default::default()
        };
        initial.registers.x[1] = 0x4000;
        initial.registers.x[5] = 0x123456789abcdef0;
        let mut expected = initial.clone();
        first
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
        second
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_linked_for_abi(
                    0x1000,
                    0x1000,
                    mode,
                    bytes.clone().into(),
                    crate::guest::SemanticOptions::SSE2_FAST_FP,
                    tier,
                    2,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                let run = graph.execute_with_memory(&mut actual, &memory).unwrap();
                assert_eq!((run.event), (None));
                assert_eq!(actual, expected, "{mode:?}/{word:08x}/{abi:?}/{tier:?}");
            }
        }
    }
}

#[test]
fn linked_a32_pc_transfers_exit_before_the_sequential_suffix() {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 0x1000).unwrap();
    memory.write(0x4000, &0x2001u32.to_le_bytes()).unwrap();
    for (mode, word) in [
        (ExecutionMode::Arm, 0xe591f000u32), // LDR PC changes mode.
        (ExecutionMode::Arm, 0xe8bf0003),    // LDM writeback to PC.
        (ExecutionMode::Arm, 0xecbf0a02),    // VLDM writeback to PC.
        (ExecutionMode::Arm, 0xe181ff92),    // STREX status to PC.
        (ExecutionMode::Thumb, 0xf000e8d1),  // TBB.
    ] {
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        let suffix = if mode == ExecutionMode::Thumb {
            0x00003501u32
        } else {
            0xe2855001
        };
        let bytes = [word.to_le_bytes(), suffix.to_le_bytes()].concat();
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            ..Default::default()
        };
        initial.registers.x[1] = 0x4000;
        let mut expected = initial.clone();
        decoded
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
        for abi in [Abi::SystemV, Abi::Windows] {
            let graph = CompiledGraph::compile_linked_for_abi(
                0x1000,
                0x1000,
                mode,
                bytes.clone().into(),
                crate::guest::SemanticOptions::SSE2_FAST_FP,
                Optimization::Baseline,
                2,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            let run = graph.execute_with_memory(&mut actual, &memory).unwrap();
            assert_eq!((run.event), (None));
            assert_eq!(actual, expected, "{mode:?}/{word:08x}/{abi:?}");
        }
    }
}
