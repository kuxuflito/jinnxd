//! Maxwell instruction discovery over immutable code and CB1 captures.
use crate::*;
mod flow;
pub(crate) mod function_match;
mod lower;
mod table;
mod usage;
pub(crate) mod vertex;
pub(crate) use flow::discover_with_queries;
pub(crate) use flow::*;
pub(crate) use lower::*;
pub use lower::{AssemblyError, LoweringError};
pub use table::Encoding;
pub(crate) use table::InstructionName;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodedInstruction {
    pub address: u64,
    pub word: u64,
    pub name: InstructionName,
    pub encoding: Encoding,
    pub properties: u16,
}

impl DecodedInstruction {
    pub fn relative_target(self) -> u64 {
        let displacement = ((self.word >> 20) as i32) << 8 >> 8;
        self.address
            .wrapping_add(8)
            .wrapping_add_signed(i64::from(displacement))
    }

    pub fn unconditional_branch(self) -> bool {
        use InstructionName::{Bra, Exit};
        self.properties & table::BRA != 0
            && (!matches!(self.name, Bra | Exit) || self.word & 0x1f == 15)
            && (self.word >> 16) & 15 == 7
    }

    fn push(self) -> bool {
        matches!(
            self.name,
            InstructionName::Pbk | InstructionName::Pcnt | InstructionName::Ssy
        )
    }

    fn pop(self) -> bool {
        matches!(
            self.name,
            InstructionName::Brk | InstructionName::Cont | InstructionName::Sync
        )
    }
}

pub(crate) fn identify(address: u64, word: u64) -> DecodedInstruction {
    let entry = table::TABLE[(word >> 50) as usize];
    DecodedInstruction {
        address,
        word,
        name: entry.name,
        encoding: entry.encoding,
        properties: entry.properties,
    }
}
