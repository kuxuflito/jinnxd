//! Funnel shifts (`SHF`) of a 64-bit high:low pair.
use super::fields::Fields;
use crate::ir::{Builder, Opcode, Value};

/// `SHF`: a funnel shift of the high:low pair. Bits 73..75 select the signed
/// or unsigned 64-bit or 32-bit type, bit 75 wraps the count, bit 76 shifts
/// right and bit 80 keeps the high word.
#[derive(Clone, Copy)]
pub(super) struct Funnel {
    maximum: u32,
    wrap: bool,
    right: bool,
    signed: bool,
    high: bool,
}

pub(super) fn decode(fields: &mut Fields) -> Option<Funnel> {
    let data_type = fields.get(73..75);
    Some(Funnel {
        maximum: if data_type & 2 == 0 { 64 } else { 32 },
        signed: data_type & 1 == 0,
        wrap: fields.bit(75),
        right: fields.bit(76),
        high: fields.bit(80),
    })
}

impl Funnel {
    pub(super) fn lower(self, builder: &mut Builder, [low, count, high]: [Value; 3]) -> Value {
        let count = if self.wrap {
            builder.binary(Opcode::BitwiseAnd, count, Value::Constant(self.maximum - 1))
        } else {
            builder.binary(Opcode::MinimumU32, count, Value::Constant(self.maximum))
        };
        // Bound every host shift, including the unselected sides of selections.
        let within_word = builder.binary(Opcode::BitwiseAnd, count, Value::Constant(31));
        let right = if self.signed {
            Opcode::ShiftRightS32
        } else {
            Opcode::ShiftRightU32
        };
        let fill = if self.right && self.signed {
            builder.binary(right, high, Value::Constant(31))
        } else {
            Value::Constant(0)
        };
        let beyond_word =
            builder.binary(Opcode::CompareGreaterOrEqualU32, count, Value::Constant(32));
        let result = if self.right == self.high {
            let (opcode, source) = if self.right {
                (right, high)
            } else {
                (Opcode::ShiftLeft, low)
            };
            let shifted = builder.binary(opcode, source, within_word);
            builder.emit(Opcode::ConditionalSelect, [beyond_word, fill, shifted])
        } else {
            let (opcode, opposite, source, other) = if self.right {
                (Opcode::ShiftRightU32, Opcode::ShiftLeft, low, high)
            } else {
                (Opcode::ShiftLeft, Opcode::ShiftRightU32, high, low)
            };
            let complement = builder.binary(Opcode::Subtract, Value::Constant(32), within_word);
            let complement = builder.binary(Opcode::BitwiseAnd, complement, Value::Constant(31));
            let shifted = builder.binary(opcode, source, within_word);
            let cross = builder.binary(opposite, other, complement);
            let zero = builder.binary(Opcode::CompareEqual, within_word, Value::Constant(0));
            let cross = builder.emit(Opcode::ConditionalSelect, [zero, Value::Constant(0), cross]);
            let joined = builder.binary(Opcode::BitwiseOr, shifted, cross);
            let crossed =
                builder.binary(if self.right { right } else { opcode }, other, within_word);
            builder.emit(Opcode::ConditionalSelect, [beyond_word, crossed, joined])
        };
        let beyond_pair =
            builder.binary(Opcode::CompareGreaterOrEqualU32, count, Value::Constant(64));
        builder.emit(Opcode::ConditionalSelect, [beyond_pair, fill, result])
    }
}
