use super::{source_b, zn_flags};
use crate::ir::{Builder, Opcode, Value};
use crate::logical::truth_table;
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    let a = Value::gpr((word >> 8) as u8);
    let (result, pred_mode, pred_index, extended, write_cc) = match instruction.encoding {
        LopR | LopI | LopC | Lop32i => {
            let wide = instruction.encoding == Lop32i;
            let b = source_b(instruction);
            let a = invert(builder, a, word & (1 << if wide { 55 } else { 39 }) != 0);
            let b = invert(builder, b, word & (1 << if wide { 56 } else { 40 }) != 0);
            let result = match (word >> if wide { 53 } else { 41 }) & 3 {
                0 => builder.binary(Opcode::BitwiseAnd, a, b),
                1 => builder.binary(Opcode::BitwiseOr, a, b),
                2 => builder.binary(Opcode::BitwiseExclusiveOr, a, b),
                _ => b,
            };
            (
                result,
                if wide { 0 } else { (word >> 44) & 3 },
                if wide { 7 } else { ((word >> 48) & 7) as u8 },
                word & (1 << if wide { 57 } else { 43 }) != 0,
                word & (1 << if wide { 52 } else { 47 }) != 0,
            )
        }
        Lop3R | Lop3I | Lop3C => {
            let register_form = instruction.encoding == Lop3R;
            let table = (word >> if register_form { 28 } else { 48 }) as u8;
            let b = source_b(instruction);
            let c = Value::gpr((word >> 39) as u8);
            let result = truth_table(builder, [a, b, c], table);
            (
                result,
                if register_form { (word >> 36) & 3 } else { 0 },
                if register_form {
                    ((word >> 48) & 7) as u8
                } else {
                    7
                },
                register_form && word & (1 << 38) != 0,
                word & (1 << 47) != 0,
            )
        }
        _ => return false,
    };
    if pred_index != 7 {
        let predicate = match pred_mode {
            0 => Value::Constant(0),
            1 => Value::Constant(u32::MAX),
            2 => builder.binary(Opcode::CompareEqual, result, Value::Constant(0)),
            _ => builder.binary(Opcode::CompareNotEqual, result, Value::Constant(0)),
        };
        builder.copy(Value::predicate(pred_index), predicate);
    }
    builder.copy(Value::gpr(word as u8), result);
    if write_cc {
        zn_flags(builder, result, extended);
    }
    true
}

fn invert(builder: &mut Builder, value: Value, enabled: bool) -> Value {
    if enabled {
        builder.unary(Opcode::BitwiseNot, value)
    } else {
        value
    }
}
