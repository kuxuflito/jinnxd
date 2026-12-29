use super::{add_flags, constant_buffer, flag, source_b};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    let destination = Value::gpr(word as u8);
    let a = Value::gpr((word >> 8) as u8);
    let c = Value::gpr((word >> 39) as u8);
    match instruction.encoding {
        IaddR | IaddI | IaddC | Iadd32i => {
            let wide = instruction.encoding == Iadd32i;
            let mode = (word >> if wide { 55 } else { 48 }) & 3;
            let a = negate(builder, a, mode == 2);
            let b = negate(builder, source_b(instruction), mode == 1);
            let extended = word & (1 << if wide { 53 } else { 43 }) != 0;
            let write_cc = word & (1 << if wide { 52 } else { 47 }) != 0;
            let mut result = builder.binary(Opcode::Add, a, b);
            if extended {
                let carry = builder.binary(Opcode::BitwiseAnd, flag(2), Value::Constant(1));
                result = builder.binary(Opcode::Add, result, carry);
            }
            if write_cc {
                add_flags(builder, result, a, b, extended);
            }
            // IADD ignores saturation and the PlusOne mode, as in the recorded reference.
            builder.copy(destination, result);
        }
        Iadd3R | Iadd3I | Iadd3C => {
            let register_form = instruction.encoding == Iadd3R;
            let mut values = [a, source_b(instruction), c];
            for (index, value) in values.iter_mut().enumerate() {
                let part = if register_form {
                    (word >> [35, 33, 31][index]) & 3
                } else {
                    0
                };
                *value = match part {
                    0 => *value,
                    1 => builder.binary(Opcode::BitwiseAnd, *value, Value::Constant(0xffff)),
                    2 => builder.binary(Opcode::ShiftRightU32, *value, Value::Constant(16)),
                    _ => {
                        builder
                            .warnings
                            .push(format!("Iadd3 has invalid component selection {part}."));
                        *value
                    }
                };
                *value = negate(builder, *value, word & (1 << [51, 50, 49][index]) != 0);
            }
            let mut result = builder.binary(Opcode::Add, values[0], values[1]);
            if register_form {
                result = match (word >> 37) & 3 {
                    1 => builder.binary(Opcode::ShiftRightU32, result, Value::Constant(16)),
                    2 => builder.binary(Opcode::ShiftLeft, result, Value::Constant(16)),
                    _ => result,
                };
            }
            result = builder.binary(Opcode::Add, result, values[2]);
            // CC and X on IADD3 are not emulated, as in the recorded reference.
            builder.copy(destination, result);
        }
        ImadR | ImadI | ImadC | ImadRc | Imad32i | ImulR | ImulI | ImulC | Imul32i => {
            let multiply = matches!(instruction.encoding, ImulR | ImulI | ImulC | Imul32i);
            let wide = matches!(instruction.encoding, Imad32i | Imul32i);
            let mode = if multiply {
                0
            } else {
                (word >> if wide { 55 } else { 51 }) & 3
            };
            let b = negate(builder, source_b(instruction), mode == 2);
            let c = if multiply {
                Value::Constant(0)
            } else if instruction.encoding == Imad32i {
                destination
            } else if instruction.encoding == ImadRc {
                constant_buffer(word)
            } else {
                c
            };
            let c = negate(builder, c, mode == 1);
            let (signed_a, signed_b, high) = match (multiply, wide) {
                (false, false) => (48, 53, 54),
                (false, true) => (54, 57, 53),
                (true, false) => (40, 41, 39),
                (true, true) => (54, 55, 53),
            };
            let signed_a = word & (1 << signed_a) != 0;
            let signed_b = word & (1 << signed_b) != 0;
            let mut result = if word & (1 << high) == 0 {
                builder.binary(Opcode::Multiply, a, b)
            } else if signed_a && signed_b {
                builder.binary(Opcode::MultiplyHighS32, a, b)
            } else {
                let mut result = builder.binary(Opcode::MultiplyHighU32, a, b);
                if signed_a || signed_b {
                    let (signed, unsigned) = if signed_a { (a, b) } else { (b, a) };
                    let sign = builder.binary(Opcode::ShiftRightS32, signed, Value::Constant(31));
                    let adjustment = builder.binary(Opcode::Multiply, unsigned, sign);
                    result = builder.binary(Opcode::Add, result, adjustment);
                }
                result
            };
            if c != Value::Constant(0) {
                result = builder.binary(Opcode::Add, result, c);
            }
            // CC, X and saturation on these products are not emulated, as in the recorded
            // reference.
            builder.copy(destination, result);
        }
        IscaddR | IscaddI | IscaddC | Iscadd32i => {
            let wide = instruction.encoding == Iscadd32i;
            let shift = ((word >> if wide { 53 } else { 39 }) & 31) as u32;
            let mode = if wide { 0 } else { (word >> 48) & 3 };
            let a = builder.binary(Opcode::ShiftLeft, a, Value::Constant(shift));
            let a = negate(builder, a, mode == 2);
            let b = negate(builder, source_b(instruction), mode == 1);
            let result = builder.binary(Opcode::Add, a, b);
            if word & (1 << if wide { 52 } else { 47 }) != 0 {
                add_flags(builder, result, a, b, false);
            }
            builder.copy(destination, result);
        }
        LeaR | LeaI | LeaC => {
            let a = builder.binary(
                Opcode::ShiftLeft,
                a,
                Value::Constant(((word >> 39) & 31) as u32),
            );
            let a = negate(builder, a, word & (1 << 45) != 0);
            let result = builder.binary(Opcode::Add, a, source_b(instruction));
            builder.copy(destination, result);
        }
        LeaHiR | LeaHiC => {
            let (shift_bit, negate_bit) = if instruction.encoding == LeaHiR {
                (28, 37)
            } else {
                (51, 56)
            };
            let shift = ((word >> shift_bit) & 31) as u32;
            let mut low = builder.binary(Opcode::ShiftLeft, a, Value::Constant(shift));
            let mut high = if shift == 0 {
                Value::Constant(0)
            } else {
                builder.binary(Opcode::ShiftRightU32, a, Value::Constant(32 - shift))
            };
            let c = builder.binary(Opcode::ShiftLeft, c, Value::Constant(shift));
            high = builder.binary(Opcode::BitwiseOr, high, c);
            if word & (1 << negate_bit) != 0 {
                low = builder.unary(Opcode::BitwiseNot, low);
                high = builder.unary(Opcode::BitwiseNot, high);
                let incremented = builder.binary(Opcode::Add, low, Value::Constant(1));
                let carry = builder.binary(Opcode::CompareLessU32, incremented, low);
                let carry = builder.unary(Opcode::Negate, carry);
                high = builder.binary(Opcode::Add, high, carry);
            }
            let result = builder.binary(Opcode::Add, high, source_b(instruction));
            // CC, X and the predicate output of LEA are not emulated, as in the recorded
            // reference.
            builder.copy(destination, result);
        }
        _ => return false,
    }
    true
}

fn negate(builder: &mut Builder, value: Value, enabled: bool) -> Value {
    if enabled {
        builder.unary(Opcode::Negate, value)
    } else {
        value
    }
}
