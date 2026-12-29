pub(crate) mod alu;
pub(crate) mod dsp;
pub(crate) mod flow;
pub(crate) mod memory;
pub(crate) mod multiply;
pub(crate) mod system;

pub(super) use system::{is_data_memory_barrier, undefined as system_undefined};

use super::{
    DecodeError, ExecutionMode, GuestState, NativeBoundary, SemanticFault, SystemRegisters,
    decode::Entry,
};
use jinnxd_memory::GuestMemory;

#[derive(Clone, Copy, Debug)]
pub(crate) enum A32Instruction {
    Alu(alu::Alu),
    Flow(flow::Flow),
    Memory(memory::MemoryInstruction),
    System(system::System),
    Multiply(multiply::Multiply),
    Dsp(dsp::Dsp),
}
impl A32Instruction {
    pub(super) fn decode(raw: u32, entry: &Entry) -> Result<Self, DecodeError> {
        if let Some(value) = system::System::decode(raw, entry) {
            return value.map(Self::System);
        }
        if let Some(value) = multiply::Multiply::decode(raw, entry) {
            return Ok(Self::Multiply(value));
        }
        if let Some(value) = dsp::Dsp::decode(raw, entry) {
            return Ok(Self::Dsp(value));
        }
        if let Some(value) = flow::Flow::decode(raw, entry) {
            return Ok(Self::Flow(value));
        }
        if let Some(value) = alu::Alu::decode(raw, entry) {
            return Ok(Self::Alu(value));
        }
        if let Some(value) = memory::MemoryInstruction::decode(raw, entry) {
            return Ok(Self::Memory(value));
        }
        unreachable!("registered {} has no emitter", entry.name)
    }
    pub(super) fn ends_block(self) -> bool {
        match self {
            Self::Flow(_) => true,
            Self::Alu(value) => value.writes_pc(),
            Self::Memory(_) => true,
            Self::System(_) => true,
            Self::Multiply(value) => value.writes_pc(),
            Self::Dsp(value) => value.writes_pc(),
        }
    }
    pub(super) fn native_boundary(self) -> NativeBoundary {
        let flow = match self {
            Self::Flow(flow::Flow::It(_) | flow::Flow::Adr { .. }) => false,
            Self::Flow(_) => true,
            Self::Alu(value) => value.writes_pc(),
            Self::Memory(value) => value.writes_pc(),
            Self::System(system::System::ReadStatus(15))
            | Self::System(system::System::ReadCounter { low: 15, .. })
            | Self::System(system::System::ReadCounter { high: 15, .. }) => true,
            Self::System(_) => false,
            Self::Multiply(value) => value.writes_pc(),
            Self::Dsp(value) => value.writes_pc(),
        };
        if flow {
            NativeBoundary::Flow
        } else {
            NativeBoundary::Continue
        }
    }
    pub(super) fn execute(
        self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
        system: SystemRegisters,
    ) -> Result<Option<u64>, SemanticFault> {
        Ok(match self {
            Self::Alu(value) => value.execute(state),
            Self::Flow(value) => value.execute(state),
            Self::Memory(value) => return value.execute(state, memory),
            Self::System(value) => value.execute(state, system),
            Self::Multiply(value) => value.execute(state),
            Self::Dsp(value) => value.execute(state),
        })
    }
    pub(super) fn is_it(self) -> bool {
        matches!(self, Self::Flow(flow::Flow::It(_)))
    }
}

pub(super) fn condition(mode: ExecutionMode, word: u32, factory: &str) -> u8 {
    match (mode, factory) {
        (ExecutionMode::Arm, _) => (word >> 28) as u8,
        (_, "OpCodeT16BImm8") => ((word >> 8) & 15) as u8,
        (_, "OpCodeT32BImm20") => ((word >> 22) & 15) as u8,
        _ => 14,
    }
}

pub(super) fn advance_it(state: &mut GuestState) {
    let it = state.a32.it;
    state.a32.it = if it & 7 == 0 {
        0
    } else {
        (it & 0xe0) | ((it << 1) & 0x1f)
    };
}
