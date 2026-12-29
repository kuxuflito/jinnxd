use super::{source_b, zn_flags};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    let a = Value::gpr((word >> 8) as u8);
    let result = match instruction.encoding {
        ShlR | ShlI | ShlC => {
            let mask = word & (1 << 39) != 0;
            let mut b = source_b(instruction);
            if mask {
                b = builder.binary(Opcode::BitwiseAnd, b, Value::Constant(31));
            }
            let shifted = builder.binary(Opcode::ShiftLeft, a, b);
            if mask {
                shifted
            } else {
                clamp(builder, b, 32, shifted, Value::Constant(0))
            }
        }
        ShrR | ShrI | ShrC => {
            let mask = word & (1 << 39) != 0;
            let signed = word & (1 << 48) != 0;
            let a = if word & (1 << 40) != 0 {
                builder.unary(Opcode::BitfieldReverse, a)
            } else {
                a
            };
            let mut b = source_b(instruction);
            if mask {
                b = builder.binary(Opcode::BitwiseAnd, b, Value::Constant(31));
            }
            let shifted = builder.binary(right_opcode(signed), a, b);
            if mask {
                shifted
            } else {
                let beyond = if signed {
                    builder.binary(Opcode::ShiftRightS32, a, Value::Constant(31))
                } else {
                    Value::Constant(0)
                };
                clamp(builder, b, 32, shifted, beyond)
            }
        }
        ShfLR | ShfRR | ShfLI | ShfRI => funnel(builder, instruction),
        _ => return false,
    };
    builder.copy(Value::gpr(word as u8), result);
    if matches!(instruction.encoding, ShfLR | ShfRR | ShfLI | ShfRI) && word & (1 << 47) != 0 {
        zn_flags(builder, result, false);
    }
    // SHL/SHR CC and the extended SHF modes are not emulated, as in the recorded reference.
    true
}

fn right_opcode(signed: bool) -> Opcode {
    if signed {
        Opcode::ShiftRightS32
    } else {
        Opcode::ShiftRightU32
    }
}

fn clamp(builder: &mut Builder, count: Value, maximum: u32, result: Value, beyond: Value) -> Value {
    let inside = builder.binary(Opcode::CompareLessU32, count, Value::Constant(maximum));
    builder.emit(Opcode::ConditionalSelect, [inside, result, beyond])
}

fn other_word(builder: &mut Builder, shifted: Value, count: Value) -> Value {
    let zero = builder.binary(Opcode::CompareEqual, count, Value::Constant(0));
    builder.emit(
        Opcode::ConditionalSelect,
        [zero, Value::Constant(0), shifted],
    )
}

fn funnel(builder: &mut Builder, instruction: DecodedInstruction) -> Value {
    let word = instruction.word;
    let a = Value::gpr((word >> 8) as u8);
    let mut b = source_b(instruction);
    let c = Value::gpr((word >> 39) as u8);
    let max_shift = (word >> 37) & 3;
    let long = max_shift >= 2;
    let signed = max_shift == 3;
    let maximum = if long { 64 } else { 32 };
    let mask = word & (1 << 50) != 0;
    if mask {
        b = builder.binary(Opcode::BitwiseAnd, b, Value::Constant(maximum - 1));
    }
    let left = matches!(instruction.encoding, Encoding::ShfLR | Encoding::ShfLI);
    let mut result = if left {
        let shifted = builder.binary(Opcode::ShiftLeft, c, b);
        let count = builder.binary(Opcode::Subtract, Value::Constant(32), b);
        let lower = builder.binary(Opcode::ShiftRightU32, a, count);
        let lower = other_word(builder, lower, b);
        let mut result = builder.binary(Opcode::BitwiseOr, shifted, lower);
        if long {
            let count = builder.binary(Opcode::Subtract, b, Value::Constant(32));
            let lower = builder.binary(Opcode::ShiftLeft, a, count);
            let beyond = builder.binary(Opcode::CompareGreaterOrEqualU32, b, Value::Constant(32));
            result = builder.emit(Opcode::ConditionalSelect, [beyond, lower, result]);
        }
        result
    } else if (word >> 48) & 3 == 1 && long {
        let count = builder.binary(Opcode::MinimumU32, b, Value::Constant(31));
        let upper = builder.binary(right_opcode(signed), c, count);
        let beyond = if signed {
            builder.binary(Opcode::ShiftRightS32, c, Value::Constant(31))
        } else {
            Value::Constant(0)
        };
        let over_word = builder.binary(Opcode::CompareGreaterOrEqualU32, b, Value::Constant(32));
        builder.emit(Opcode::ConditionalSelect, [over_word, beyond, upper])
    } else {
        let shifted = builder.binary(Opcode::ShiftRightU32, a, b);
        let count = builder.binary(Opcode::Subtract, Value::Constant(32), b);
        let upper = builder.binary(Opcode::ShiftLeft, c, count);
        let upper = other_word(builder, upper, b);
        let mut result = builder.binary(Opcode::BitwiseOr, shifted, upper);
        if long {
            let count = builder.binary(Opcode::Subtract, b, Value::Constant(32));
            let upper = builder.binary(right_opcode(signed), c, count);
            let beyond = builder.binary(Opcode::CompareGreaterOrEqualU32, b, Value::Constant(32));
            result = builder.emit(Opcode::ConditionalSelect, [beyond, upper, result]);
        }
        result
    };
    if !mask {
        result = clamp(builder, b, maximum, result, Value::Constant(0));
    }
    result
}
