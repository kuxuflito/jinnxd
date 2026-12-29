use super::*;
#[expect(
    dead_code,
    reason = "the shared instruction encoder includes operations other boundary tests exercise"
)]
#[path = "../../../tests/common/turing.rs"]
mod turing;
use turing::{
    EXTENDED, GROUP, Group, IMMED, IMMEDPAIR, LOAD0, NOP, OUT_ALU0, OUT_IMMED1, STATE, ZERO, alu,
    emit, program, send,
};

/// Under both ABIs the frame survives every bridge: the two-argument
/// method write, the action table (a load barrier), the one-argument
/// `STATE` read with its 64-bit result, and the argument-free load that
/// takes a FIFOed word.
#[test]
fn both_abis_preserve_invocation_state_across_callbacks() {
    #[derive(Default)]
    struct Device(Vec<(u32, u32)>);
    impl MacroDevice for Device {
        type Error = MacroError;
        fn read(&mut self, offset: u32) -> Result<u32, MacroError> {
            Ok(offset ^ 0x5a00_0000)
        }
        fn write(&mut self, offset: u32, value: u32) -> Result<(), MacroError> {
            self.0.push((offset, value));
            Ok(())
        }
        fn dma_read(&mut self, address: u64, words: &mut [u32]) -> Result<(), MacroError> {
            assert_eq!(address, 0x1_0000_2000);
            words.fill(0x77);
            Ok(())
        }
    }
    let words = program(&[
        send(0x550, 1),
        send(0x554, 0x2000),
        send(0x560, 1),
        Group {
            alu: [alu(EXTENDED, ZERO, IMMED, IMMEDPAIR), NOP],
            imm: [0x1000, 1],
            ..GROUP
        },
        Group {
            alu: [alu(STATE, ZERO, ZERO, IMMED), NOP],
            imm: [0x50, 0x41],
            out: [(OUT_IMMED1, OUT_ALU0), (0, 0)],
            ..GROUP
        },
        emit(0x108, LOAD0),
        emit(0x10c, LOAD0),
    ]);
    for abi in [Abi::SystemV, Abi::Windows] {
        let compiled = Program::compile_for_abi(&words, &[0], abi).unwrap();
        let mut memory = MacroMemory::new();
        let mut arguments = VecDeque::new();
        let mut device = Device::default();
        for first in [15, 16] {
            compiled
                .run(0, first, &mut arguments, &mut memory, &mut device)
                .unwrap();
        }
        let writes = |first| {
            [
                (0x550, 1),
                (0x554, 0x2000),
                (0x560, 1),
                (0x104, 0x5a00_0140),
                (0x108, 0x77),
                (0x10c, first),
            ]
        };
        assert_eq!(device.0, [writes(15), writes(16)].concat());
    }
}
