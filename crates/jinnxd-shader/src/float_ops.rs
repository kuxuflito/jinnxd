//! Single-precision and packed-half operand semantics that both instruction
//! sets encode the same way.
use crate::ir::{Builder, Opcode, Value};

pub(crate) fn modifier(
    builder: &mut Builder,
    mut value: Value,
    absolute: bool,
    negate: bool,
) -> Value {
    if absolute {
        value = builder.unary(Opcode::AbsoluteF32, value);
    }
    if negate {
        value = builder.unary(Opcode::NegateF32, value);
    }
    value
}

/// The two half lanes of a packed operand: 0 selects both lanes, 1 reads the
/// word as one single-precision value, 2 and 3 replicate the low or high lane.
pub(crate) fn lanes(builder: &mut Builder, word: Value, swizzle: u8) -> [Value; 2] {
    match swizzle {
        0 => [
            builder.unary(Opcode::UnpackF16Low, word),
            builder.unary(Opcode::UnpackF16High, word),
        ],
        1 => [word; 2],
        2 => [builder.unary(Opcode::UnpackF16Low, word); 2],
        3 => [builder.unary(Opcode::UnpackF16High, word); 2],
        _ => unreachable!(),
    }
}

/// The four-bit float comparison condition shared by both instruction sets:
/// ordered conditions 1..6, numeric 7, NaN 8 and unordered 9..14, with 0 and
/// 15 the constants.
pub(crate) fn compare(
    builder: &mut Builder,
    condition: u8,
    a: Value,
    b: Value,
    double: bool,
) -> Value {
    let nan = if double {
        Opcode::IsNanF64
    } else {
        Opcode::IsNanF32
    };
    match condition {
        0 => return Value::Constant(0),
        15 => return Value::Constant(u32::MAX),
        7 | 8 => {
            let a = builder.unary(nan, a);
            let b = builder.unary(nan, b);
            let result = builder.binary(Opcode::BitwiseOr, a, b);
            return if condition == 7 {
                builder.unary(Opcode::BitwiseNot, result)
            } else {
                result
            };
        }
        _ => {}
    }
    let opcode = if double {
        match condition & 7 {
            1 => Opcode::CompareLessF64,
            2 => Opcode::CompareEqualF64,
            3 => Opcode::CompareLessOrEqualF64,
            4 => Opcode::CompareGreaterF64,
            5 => Opcode::CompareNotEqualF64,
            6 => Opcode::CompareGreaterOrEqualF64,
            _ => unreachable!(),
        }
    } else {
        match condition & 7 {
            1 => Opcode::CompareLessF32,
            2 => Opcode::CompareEqualF32,
            3 => Opcode::CompareLessOrEqualF32,
            4 => Opcode::CompareGreaterF32,
            5 => Opcode::CompareNotEqualF32,
            6 => Opcode::CompareGreaterOrEqualF32,
            _ => unreachable!(),
        }
    };
    let mut result = builder.binary(opcode, a, b);
    if condition & 8 != 0 {
        let a = builder.unary(nan, a);
        result = builder.binary(Opcode::BitwiseOr, result, a);
        let b = builder.unary(nan, b);
        result = builder.binary(Opcode::BitwiseOr, result, b);
    }
    result
}

/// The whole revolutions nearest to `revolutions`, never negative zero:
/// taking them away from an angle of negative zero leaves negative zero, which
/// sine returns.
pub(crate) fn whole_revolutions(builder: &mut Builder, revolutions: Value) -> Value {
    let whole = builder.unary(Opcode::RoundF32, revolutions);
    builder.binary(Opcode::AddF32, whole, Value::Constant(0f32.to_bits()))
}
