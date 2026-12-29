use super::{A64State, UnsupportedInstruction, Width};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveOperation {
    Invert,
    Zero,
    Keep,
}

/// Validated MOVN/MOVZ/MOVK operands. Register 31 is always ZR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveWide {
    width: Width,
    operation: MoveOperation,
    destination: u8,
    shift: u8,
    immediate: u16,
}

impl MoveWide {
    pub fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        let width = if word >> 31 != 0 {
            Width::X64
        } else {
            Width::W32
        };
        let shift = ((word >> 21) & 3) as u8 * 16;
        if word & 0x1f80_0000 != 0x1280_0000 || (width == Width::W32 && shift >= 32) {
            return Err(UnsupportedInstruction(word));
        }
        let operation = match (word >> 29) & 3 {
            0 => MoveOperation::Invert,
            2 => MoveOperation::Zero,
            3 => MoveOperation::Keep,
            _ => return Err(UnsupportedInstruction(word)),
        };
        Ok(Self {
            width,
            operation,
            destination: (word & 31) as u8,
            shift,
            immediate: (word >> 5) as u16,
        })
    }

    pub fn width(&self) -> Width {
        self.width
    }
    pub fn operation(&self) -> MoveOperation {
        self.operation
    }
    pub fn destination(&self) -> u8 {
        self.destination
    }
    /// Halfword position, in bits: 0, 16, 32 or 48.
    pub fn shift(&self) -> u8 {
        self.shift
    }
    /// The unshifted 16-bit immediate.
    pub fn immediate(&self) -> u16 {
        self.immediate
    }

    pub fn execute(&self, state: &mut A64State) {
        if self.destination == 31 {
            return;
        }
        let destination = &mut state.x[usize::from(self.destination)];
        let immediate = u64::from(self.immediate) << self.shift;
        let result = match self.operation {
            MoveOperation::Invert => !immediate,
            MoveOperation::Zero => immediate,
            MoveOperation::Keep => (*destination & !(0xffff_u64 << self.shift)) | immediate,
        };
        *destination = match self.width {
            Width::W32 => u64::from(result as u32),
            Width::X64 => result,
        };
    }
}
