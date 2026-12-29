use super::{flag, immediate20, source_b};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    match instruction.encoding {
        Pset | Psetp => {
            let a = predicate(builder, ((word >> 12) & 7) as u8, word & (1 << 15) != 0);
            let b = predicate(builder, ((word >> 29) & 7) as u8, word & (1 << 32) != 0);
            if instruction.encoding == Pset {
                let c = predicate(builder, ((word >> 39) & 7) as u8, word & (1 << 42) != 0);
                let ab = logic(builder, (word >> 24) & 3, a, b);
                let result = logic(builder, (word >> 45) & 3, ab, c);
                copy_word(builder, word, result);
            } else {
                let result = logic(builder, (word >> 24) & 3, a, b);
                copy_pair(builder, word, result);
            }
        }
        Cset | Csetp => {
            let result = condition(builder, ((word >> 8) & 31) as u8, u32::MAX);
            if instruction.encoding == Cset {
                let c = predicate(builder, ((word >> 39) & 7) as u8, word & (1 << 42) != 0);
                let result = logic(builder, (word >> 45) & 3, result, c);
                copy_word(builder, word, result);
            } else {
                copy_pair(builder, word, result);
            }
        }
        R2pR | R2pI | R2pC => {
            let value = Value::gpr((word >> 8) as u8);
            let mask = source_b(instruction);
            let flags = word & (1 << 40) != 0;
            let shift = ((word >> 41) & 3) as u32 * 8;
            for bit in 0..if flags { 4 } else { 7 } {
                let destination = if flags {
                    flag(bit)
                } else {
                    Value::predicate(bit)
                };
                let selected = test_bit(builder, mask, u32::from(bit));
                let value = test_bit(builder, value, u32::from(bit) + shift);
                let result =
                    builder.emit(Opcode::ConditionalSelect, [selected, value, destination]);
                builder.copy(destination, result);
            }
        }
        P2rR | P2rI | P2rC => {
            let a = Value::gpr((word >> 8) as u8);
            let mask = if instruction.encoding == P2rI {
                Value::Constant(immediate20(word))
            } else {
                source_b(instruction)
            };
            let flags = word & (1 << 40) != 0;
            let shift = ((word >> 41) & 3) as u32 * 8;
            let mask = builder.binary(Opcode::BitwiseAnd, mask, Value::Constant(255));
            let mut insert = Value::Constant(0);
            for bit in 0..if flags { 4 } else { 7 } {
                let condition = if flags {
                    flag(bit)
                } else {
                    Value::predicate(bit)
                };
                let bit = builder.emit(
                    Opcode::ConditionalSelect,
                    [
                        condition,
                        Value::Constant(1 << (u32::from(bit) + shift)),
                        Value::Constant(0),
                    ],
                );
                insert = builder.binary(Opcode::BitwiseOr, insert, bit);
            }
            let mask = builder.binary(Opcode::ShiftLeft, mask, Value::Constant(shift));
            let inverse_mask = builder.unary(Opcode::BitwiseNot, mask);
            let original = builder.binary(Opcode::BitwiseAnd, a, inverse_mask);
            let inserted = builder.binary(Opcode::BitwiseAnd, insert, mask);
            let result = builder.binary(Opcode::BitwiseOr, original, inserted);
            builder.copy(Value::gpr(word as u8), result);
        }
        _ => return false,
    }
    true
}

pub(super) fn predicate(builder: &mut Builder, index: u8, inverted: bool) -> Value {
    let value = Value::predicate(index);
    if inverted {
        builder.unary(Opcode::BitwiseNot, value)
    } else {
        value
    }
}

pub(super) fn logic(builder: &mut Builder, mode: u64, a: Value, b: Value) -> Value {
    match mode {
        0 => builder.binary(Opcode::BitwiseAnd, a, b),
        1 => builder.binary(Opcode::BitwiseOr, a, b),
        2 => builder.binary(Opcode::BitwiseExclusiveOr, a, b),
        _ => a,
    }
}

fn copy_word(builder: &mut Builder, word: u64, result: Value) {
    let result = if word & (1 << 44) != 0 {
        builder.emit(
            Opcode::ConditionalSelect,
            [result, Value::Constant(1f32.to_bits()), Value::Constant(0)],
        )
    } else {
        result
    };
    // PSET/CSET leave CC unchanged, as in the recorded reference.
    builder.copy(Value::gpr(word as u8), result);
}

pub(super) fn copy_pair(builder: &mut Builder, word: u64, result: Value) {
    let inverse = builder.unary(Opcode::BitwiseNot, result);
    let c = predicate(builder, ((word >> 39) & 7) as u8, word & (1 << 42) != 0);
    let p0 = logic(builder, (word >> 45) & 3, result, c);
    let p1 = logic(builder, (word >> 45) & 3, inverse, c);
    builder.copy(Value::predicate(((word >> 3) & 7) as u8), p0);
    builder.copy(Value::predicate((word & 7) as u8), p1);
}

fn test_bit(builder: &mut Builder, value: Value, bit: u32) -> Value {
    let masked = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(1 << bit));
    builder.binary(Opcode::CompareNotEqual, masked, Value::Constant(0))
}

pub(super) fn condition(builder: &mut Builder, condition: u8, default: u32) -> Value {
    let (z, n, c, v) = (flag(0), flag(1), flag(2), flag(3));
    use Opcode::{
        BitwiseAnd as And, BitwiseExclusiveOr as Xor, BitwiseNot as Not, BitwiseOr as Or,
    };
    match condition {
        0 => Value::Constant(0),
        1 => {
            let nz = builder.unary(Not, z);
            let t = builder.binary(And, n, nz);
            builder.binary(Xor, t, v)
        }
        2 => {
            let nn = builder.unary(Not, n);
            builder.binary(And, nn, z)
        }
        3 => {
            let t = builder.binary(Or, z, v);
            builder.binary(Xor, n, t)
        }
        4 => {
            let t = builder.binary(Xor, n, v);
            let t = builder.binary(Or, t, z);
            builder.unary(Not, t)
        }
        5 => builder.unary(Not, z),
        6 => {
            let t = builder.binary(Xor, n, v);
            builder.unary(Not, t)
        }
        7 => {
            let t = builder.binary(And, n, z);
            builder.unary(Not, t)
        }
        8 => builder.binary(And, n, z),
        9 => builder.binary(Xor, n, v),
        10 => z,
        11 => {
            let t = builder.binary(Xor, n, v);
            builder.binary(Or, t, z)
        }
        12 => {
            let nn = builder.unary(Not, n);
            let t = builder.binary(Or, v, z);
            builder.binary(Xor, nn, t)
        }
        13 => {
            let nz = builder.unary(Not, z);
            builder.binary(Or, n, nz)
        }
        14 => {
            let nn = builder.unary(Not, n);
            let t = builder.binary(Or, nn, z);
            builder.binary(Xor, t, v)
        }
        15 => Value::Constant(u32::MAX),
        16 => builder.unary(Not, v),
        17 => builder.unary(Not, c),
        18 => builder.unary(Not, n),
        19 => {
            let nc = builder.unary(Not, c);
            builder.binary(Or, z, nc)
        }
        20 => {
            let nz = builder.unary(Not, z);
            builder.binary(And, c, nz)
        }
        21 => n,
        22 => c,
        23 => v,
        30 => builder.binary(Or, n, z),
        31 => {
            let t = builder.binary(Or, n, z);
            builder.unary(Not, t)
        }
        _ => Value::Constant(default),
    }
}
