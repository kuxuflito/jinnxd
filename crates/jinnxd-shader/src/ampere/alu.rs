//! Operand fields shared by the arithmetic families.
//!
//! Bits 9..12 select how the operand fields are filled. Operand A is the
//! register at bits 24..32. The wide field at bits 32..64 holds a register, a
//! uniform register, a 32-bit immediate or a constant-buffer word; the
//! register field at bits 64..72 holds the remaining register. Forms 1 and
//! 4..6 place the wide field in operand B, forms 2, 3 and 7 in operand C.
//! Uniform instructions read uniform registers in every register field and
//! admit only forms 1, 2 and 4.
use super::fields::Fields;
use crate::ir::Value;
use std::ops::RangeInclusive;

/// Uniform-datapath opcodes, without their operand form bits; they require
/// bit 91.
pub(super) const UNIFORM_OPCODES: RangeInclusive<u32> = 0x082..=0x0bf;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    A,
    Wide,
    WideImmediate,
    Register,
}

/// One logical operand and the field that encodes it, which owns the
/// position of its modifier bits.
#[derive(Clone, Copy)]
pub(super) struct Operand {
    pub(super) value: Value,
    slot: Slot,
}

impl Operand {
    /// The integer negation bit; immediates have none.
    pub(super) fn negated(self, fields: &mut Fields) -> bool {
        match self.slot {
            Slot::A => fields.bit(72),
            Slot::Wide => fields.bit(63),
            Slot::WideImmediate => false,
            Slot::Register => fields.bit(75),
        }
    }

    /// The bitwise inversion bit of the wide field, used by bit counts.
    pub(super) fn inverted(self, fields: &mut Fields) -> bool {
        self.slot == Slot::Wide && fields.bit(63)
    }

    /// The absolute-value and negation bits of a 32-bit or 64-bit float.
    pub(super) fn float_modifiers(self, fields: &mut Fields) -> Modifiers {
        let (absolute, negate) = match self.slot {
            Slot::A => (73, 72),
            Slot::Wide => (62, 63),
            Slot::WideImmediate => return Modifiers::default(),
            Slot::Register => (74, 75),
        };
        Modifiers {
            absolute: fields.bit(absolute),
            negate: fields.bit(negate),
        }
    }

    /// Packed-half modifiers and the lane swizzle of a 16-bit pair operand.
    pub(super) fn half_modifiers(self, fields: &mut Fields) -> (Modifiers, u8) {
        let (absolute, negate, swizzle) = match self.slot {
            Slot::A => (73, 72, 74),
            Slot::Wide => (62, 63, 60),
            Slot::WideImmediate => return (Modifiers::default(), 0),
            Slot::Register => (83, 84, 81),
        };
        (
            Modifiers {
                absolute: fields.bit(absolute),
                negate: fields.bit(negate),
            },
            fields.get(swizzle..swizzle + 2) as u8,
        )
    }

    /// The operand is in the register field at bits 64..72.
    pub(super) fn in_register_field(self) -> bool {
        self.slot == Slot::Register
    }

    pub(super) fn is_immediate(self) -> bool {
        self.slot == Slot::WideImmediate
    }

    /// The register index of a register operand in `file`, including the
    /// zero register.
    pub(super) fn register_index(self, file: File) -> Option<u8> {
        use crate::ir::Register;
        match (self.value, file) {
            (Value::Register(Register::Gpr(index)), File::Ordinary)
            | (Value::Register(Register::Uniform(index)), File::Uniform) => Some(index),
            (Value::Constant(0), File::Ordinary) if self.slot != Slot::WideImmediate => Some(255),
            (Value::Constant(0), File::Uniform) if self.slot != Slot::WideImmediate => Some(63),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Modifiers {
    pub(super) absolute: bool,
    pub(super) negate: bool,
}

/// Which register file the arithmetic instruction operates on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum File {
    Ordinary,
    Uniform,
}

fn register(fields: &mut Fields, start: u32, file: File) -> Option<Value> {
    match file {
        File::Ordinary => Some(fields.gpr_value(start)),
        File::Uniform => fields.uniform_value(start),
    }
}

fn wide(fields: &mut Fields, form: u32, file: File) -> Option<Operand> {
    if file == File::Uniform && !matches!(form, 1 | 2 | 4) {
        return None;
    }
    let (value, slot) = match (form, file) {
        (1, _) => (register(fields, 32, file)?, Slot::Wide),
        (2 | 4, _) => (Value::Constant(fields.get(32..64)), Slot::WideImmediate),
        (3 | 5, File::Ordinary) => (fields.constant_buffer()?, Slot::Wide),
        (6 | 7, File::Ordinary) => {
            fields.expect(91..92, 1)?;
            (fields.uniform_value(32)?, Slot::Wide)
        }
        _ => return None,
    };
    Some(Operand { value, slot })
}

/// Operands A, B and C.
pub(super) fn three(fields: &mut Fields, file: File) -> Option<[Operand; 3]> {
    let form = fields.get(9..12);
    let a = Operand {
        value: register(fields, 24, file)?,
        slot: Slot::A,
    };
    let wide = wide(fields, form, file)?;
    let other = Operand {
        value: register(fields, 64, file)?,
        slot: Slot::Register,
    };
    Some(if matches!(form, 2 | 3 | 7) {
        [a, other, wide]
    } else {
        [a, wide, other]
    })
}

/// Operand A and the wide-field operand, leaving the register field to the
/// caller.
pub(super) fn pair(fields: &mut Fields, file: File) -> Option<[Operand; 2]> {
    let form = fields.get(9..12);
    let a = Operand {
        value: register(fields, 24, file)?,
        slot: Slot::A,
    };
    Some([a, wide(fields, form, file)?])
}

/// Operand A and the wide-field operand of a two-source instruction. The
/// register field is unread; both observed encoders leave it as zero or as
/// the zero register.
pub(super) fn two(fields: &mut Fields, file: File) -> Option<[Operand; 2]> {
    let operands = pair(fields, file)?;
    ignored_register(fields, file)?;
    Some(operands)
}

/// Operands A and C of an instruction that leaves operand B unused, such as
/// `DADD`. The unused register field holds zero or the zero register.
pub(super) fn two_c(fields: &mut Fields, file: File) -> Option<[Operand; 2]> {
    let form = fields.get(9..12);
    let a = Operand {
        value: register(fields, 24, file)?,
        slot: Slot::A,
    };
    match form {
        1 => {
            let unused = fields.get(32..40);
            if unused != 0 && unused != 255 {
                return None;
            }
            let c = Operand {
                value: register(fields, 64, file)?,
                slot: Slot::Register,
            };
            Some([a, c])
        }
        2 | 3 | 7 => {
            let c = wide(fields, form, file)?;
            ignored_register(fields, file)?;
            Some([a, c])
        }
        _ => None,
    }
}

/// The wide-field operand of a single-source instruction; operand A is clear.
pub(super) fn one(fields: &mut Fields, file: File) -> Option<Operand> {
    let form = fields.get(9..12);
    if matches!(form, 2 | 3 | 7) {
        return None;
    }
    fields.expect(24..32, 0)?;
    let wide = wide(fields, form, file)?;
    fields.expect(64..72, 0)?;
    Some(wide)
}

fn ignored_register(fields: &mut Fields, file: File) -> Option<()> {
    let zero = match file {
        File::Ordinary => 255,
        File::Uniform => 63,
    };
    let value = fields.get(64..72);
    (value == 0 || value == zero).then_some(())
}
