use super::{A64State, Nzcv, UnsupportedInstruction, Width};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AluOperation {
    Add,
    Subtract,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shift {
    Left,
    Right,
    SignedRight,
    RotateRight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Shifted {
        register: u8,
        shift: Shift,
        amount: u8,
        invert: bool,
    },
    Extended {
        register: u8,
        bits: u8,
        signed: bool,
        amount: u8,
    },
    Carry {
        register: u8,
    },
    Immediate(u64),
}

/// Validated register arithmetic and immediate/register logical instructions.
/// Supports ADD/ADDS/SUB/SUBS shifted and extended registers, ADC/ADCS/SBC/SBCS,
/// AND/ORR/EOR/ANDS immediates, and logical shifted registers including inverted
/// BIC/ORN/EON/BICS forms. W writes zero-extend to the backing X register or SP.
/// Rn=31 is SP only for extended arithmetic; Rm=31 always means ZR. Rd=31 is SP
/// for non-S extended arithmetic and non-S logical immediates, and ZR otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerAlu {
    width: Width,
    operation: AluOperation,
    sets_flags: bool,
    source: u8,
    destination: u8,
    operand: Operand,
}

impl IntegerAlu {
    /// Rejects unsupported families, reserved fields, illegal shifts and masks.
    pub fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        let width = if word >> 31 == 0 {
            Width::W32
        } else {
            Width::X64
        };
        let bits = if width == Width::W32 { 32 } else { 64 };
        let register = ((word >> 16) & 31) as u8;
        let amount = ((word >> 10) & 63) as u8;
        let shift = match (word >> 22) & 3 {
            0 => Shift::Left,
            1 => Shift::Right,
            2 => Shift::SignedRight,
            _ => Shift::RotateRight,
        };
        let logical = word & 0x1f80_0000 == 0x1200_0000 || word & 0x1f00_0000 == 0x0a00_0000;
        let operand = if word & 0x1f20_0000 == 0x0b00_0000 {
            if amount >= bits || shift == Shift::RotateRight {
                return Err(UnsupportedInstruction(word));
            }
            Operand::Shifted {
                register,
                shift,
                amount,
                invert: false,
            }
        } else if word & 0x1fe0_0000 == 0x0b20_0000 {
            let amount = amount & 7;
            if amount > 4 {
                return Err(UnsupportedInstruction(word));
            }
            Operand::Extended {
                register,
                bits: (8_u8 << ((word >> 13) & 3)).min(bits),
                signed: word & (1 << 15) != 0,
                amount,
            }
        } else if word & 0x1fe0_fc00 == 0x1a00_0000 {
            Operand::Carry { register }
        } else if word & 0x1f00_0000 == 0x0a00_0000 {
            if amount >= bits {
                return Err(UnsupportedInstruction(word));
            }
            Operand::Shifted {
                register,
                shift,
                amount,
                invert: word & (1 << 21) != 0,
            }
        } else if word & 0x1f80_0000 == 0x1200_0000 {
            Operand::Immediate(decode_mask(word, bits).ok_or(UnsupportedInstruction(word))?)
        } else {
            return Err(UnsupportedInstruction(word));
        };
        let operation = if logical {
            match (word >> 29) & 3 {
                0 | 3 => AluOperation::And,
                1 => AluOperation::Or,
                _ => AluOperation::Xor,
            }
        } else if word & (1 << 30) == 0 {
            AluOperation::Add
        } else {
            AluOperation::Subtract
        };
        Ok(Self {
            width,
            operation,
            sets_flags: if logical {
                (word >> 29) & 3 == 3
            } else {
                word & (1 << 29) != 0
            },
            source: ((word >> 5) & 31) as u8,
            destination: (word & 31) as u8,
            operand,
        })
    }

    pub fn width(self) -> Width {
        self.width
    }
    pub fn operation(self) -> AluOperation {
        self.operation
    }
    pub fn sets_flags(self) -> bool {
        self.sets_flags
    }
    pub fn source(self) -> u8 {
        self.source
    }
    pub fn destination(self) -> u8 {
        self.destination
    }
    pub fn operand(self) -> Operand {
        self.operand
    }
    pub fn source_is_sp(self) -> bool {
        matches!(self.operand, Operand::Extended { .. })
    }
    pub fn destination_is_sp(self) -> bool {
        !self.sets_flags
            && matches!(
                self.operand,
                Operand::Extended { .. } | Operand::Immediate(_)
            )
    }

    /// Applies integer effects, preserving flags for non-S instructions.
    pub fn execute(self, state: &mut A64State) {
        let bits = if self.width == Width::W32 { 32 } else { 64 };
        let mask = u64::MAX >> (64 - bits);
        let read = |register: u8| if register == 31 { 0 } else { state.x[usize::from(register)] } & mask;
        let left = if self.source == 31 && self.source_is_sp() {
            state.sp & mask
        } else {
            read(self.source)
        };
        let right = match self.operand {
            Operand::Immediate(value) => value,
            Operand::Carry { register } => read(register),
            Operand::Extended {
                register,
                bits,
                signed,
                amount,
            } => {
                let value = read(register) << (64 - bits);
                let value = if signed {
                    ((value as i64) >> (64 - bits)) as u64
                } else {
                    value >> (64 - bits)
                };
                (value << amount) & mask
            }
            Operand::Shifted {
                register,
                shift,
                amount,
                invert,
            } => {
                let value = read(register);
                let value = match shift {
                    Shift::Left => value << amount,
                    Shift::Right => value >> amount,
                    Shift::SignedRight => {
                        (((value << (64 - bits)) as i64 >> amount) >> (64 - bits)) as u64
                    }
                    Shift::RotateRight => {
                        if bits == 32 {
                            u64::from((value as u32).rotate_right(u32::from(amount)))
                        } else {
                            value.rotate_right(u32::from(amount))
                        }
                    }
                };
                (if invert { !value } else { value }) & mask
            }
        };
        let carry = if matches!(self.operand, Operand::Carry { .. }) {
            state.nzcv().carry
        } else {
            self.operation == AluOperation::Subtract
        };
        let (result, c, v) = match self.operation {
            AluOperation::Add | AluOperation::Subtract => {
                let addend = if self.operation == AluOperation::Subtract {
                    !right & mask
                } else {
                    right
                };
                let sum = u128::from(left) + u128::from(addend) + u128::from(carry);
                let result = sum as u64 & mask;
                (
                    result,
                    sum >> bits != 0,
                    (!(left ^ addend) & (left ^ result) & (1 << (bits - 1))) != 0,
                )
            }
            AluOperation::And => (left & right, false, false),
            AluOperation::Or => (left | right, false, false),
            AluOperation::Xor => (left ^ right, false, false),
        };
        if self.sets_flags {
            state.set_nzcv(Nzcv {
                negative: result & (1 << (bits - 1)) != 0,
                zero: result == 0,
                carry: c,
                overflow: v,
            });
        }
        if self.destination != 31 {
            state.x[usize::from(self.destination)] = result;
        } else if self.destination_is_sp() {
            state.sp = result;
        }
    }
}

fn decode_mask(word: u32, bits: u8) -> Option<u64> {
    let n = (word >> 22) & 1;
    let s = (word >> 10) & 63;
    let r = (word >> 16) & 63;
    if bits == 32 && n != 0 {
        return None;
    }
    let selector = (n << 6) | (!s & 63);
    let length = selector.checked_ilog2()?;
    if length == 0 {
        return None;
    }
    let size = 1 << length;
    let levels = size - 1;
    let ones = (s & levels) + 1;
    if ones == size {
        return None;
    }
    let element = (1_u64 << ones) - 1;
    // Replicate before rotating so u64::rotate_right also handles subword lanes.
    let mut value = element;
    let mut filled = size;
    while filled < 64 {
        value |= value << filled;
        filled *= 2;
    }
    Some(value.rotate_right(r & levels) & (u64::MAX >> (64 - bits)))
}
