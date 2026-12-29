use super::predicate::{copy_pair, logic, predicate};
use super::{constant_buffer, flag, source_b, zn_flags};
use crate::integer_compare::{Signedness, compare as ordinary_compare};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    let a = Value::gpr((word >> 8) as u8);
    let signed = word & (1 << 48) != 0;
    let write_cc = word & (1 << 47) != 0;
    match instruction.encoding {
        IcmpR | IcmpI | IcmpC | IcmpRc => {
            let b = source_b(instruction);
            let c = if instruction.encoding == IcmpRc {
                constant_buffer(word)
            } else {
                Value::gpr((word >> 39) as u8)
            };
            let selected = compare(
                builder,
                ((word >> 49) & 7) as u8,
                c,
                Value::Constant(0),
                signed,
                false,
            );
            let result = builder.emit(Opcode::ConditionalSelect, [selected, a, b]);
            builder.copy(Value::gpr(word as u8), result);
        }
        IsetR | IsetI | IsetC | IsetpR | IsetpI | IsetpC => {
            let extended = word & (1 << 43) != 0;
            let b = source_b(instruction);
            let result = compare(builder, ((word >> 49) & 7) as u8, a, b, signed, extended);
            if matches!(instruction.encoding, IsetpR | IsetpI | IsetpC) {
                copy_pair(builder, word, result);
            } else {
                let pred = predicate(builder, ((word >> 39) & 7) as u8, word & (1 << 42) != 0);
                let mut result = logic(builder, (word >> 45) & 3, result, pred);
                let float = word & (1 << 44) != 0;
                if float {
                    result = builder.emit(
                        Opcode::ConditionalSelect,
                        [result, Value::Constant(1f32.to_bits()), Value::Constant(0)],
                    );
                }
                builder.copy(Value::gpr(word as u8), result);
                if write_cc {
                    if float {
                        super::floating::zn_flags(builder, result);
                    } else {
                        zn_flags(builder, result, extended);
                    }
                }
            }
        }
        ImnmxR | ImnmxI | ImnmxC => {
            let b = source_b(instruction);
            let pred = predicate(builder, ((word >> 39) & 7) as u8, word & (1 << 42) != 0);
            let min = builder.binary(
                if signed {
                    Opcode::MinimumS32
                } else {
                    Opcode::MinimumU32
                },
                a,
                b,
            );
            let max = builder.binary(
                if signed {
                    Opcode::MaximumS32
                } else {
                    Opcode::MaximumU32
                },
                a,
                b,
            );
            let result = builder.emit(Opcode::ConditionalSelect, [pred, min, max]);
            builder.copy(Value::gpr(word as u8), result);
            if write_cc {
                zn_flags(builder, result, false);
            }
            // Extended IMNMX flags are not emulated, as in the recorded reference.
        }
        _ => return false,
    }
    true
}

pub(super) fn compare(
    builder: &mut Builder,
    condition: u8,
    a: Value,
    b: Value,
    signed: bool,
    extended: bool,
) -> Value {
    let signedness = if signed {
        Signedness::Signed
    } else {
        Signedness::Unsigned
    };
    if !extended || matches!(condition, 0 | 7) {
        return ordinary_compare(builder, condition, [a, b], signedness);
    }
    match condition {
        2 => {
            let equal = builder.binary(Opcode::CompareEqual, a, b);
            builder.binary(Opcode::BitwiseAnd, equal, flag(0))
        }
        5 => {
            let unequal = builder.binary(Opcode::CompareNotEqual, a, b);
            let not_zero = builder.unary(Opcode::BitwiseNot, flag(0));
            builder.binary(Opcode::BitwiseOr, unequal, not_zero)
        }
        _ => {
            let previous = match condition {
                1 => builder.unary(Opcode::BitwiseNot, flag(2)),
                3 => {
                    let not_carry = builder.unary(Opcode::BitwiseNot, flag(2));
                    builder.binary(Opcode::BitwiseOr, flag(0), not_carry)
                }
                4 => {
                    let not_zero = builder.unary(Opcode::BitwiseNot, flag(0));
                    builder.binary(Opcode::BitwiseAnd, not_zero, flag(2))
                }
                6 => flag(2),
                _ => unreachable!(),
            };
            let equal = builder.binary(Opcode::CompareEqual, a, b);
            let previous = builder.binary(Opcode::BitwiseAnd, equal, previous);
            let different = ordinary_compare(
                builder,
                if condition <= 3 { 1 } else { 4 },
                [a, b],
                signedness,
            );
            builder.binary(Opcode::BitwiseOr, different, previous)
        }
    }
}
