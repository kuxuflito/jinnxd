use super::{constant_buffer, source_b};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    let result = match instruction.encoding {
        BfeR | BfeI | BfeC => {
            let mut a = Value::gpr((word >> 8) as u8);
            if word & (1 << 40) != 0 {
                a = builder.unary(Opcode::BitfieldReverse, a);
            }
            let b = source_b(instruction);
            let position = builder.binary(Opcode::BitwiseAnd, b, Value::Constant(255));
            let size = builder.emit(
                Opcode::BitfieldExtractU32,
                [b, Value::Constant(8), Value::Constant(8)],
            );
            let opcode = if word & (1 << 48) != 0 {
                Opcode::BitfieldExtractS32
            } else {
                Opcode::BitfieldExtractU32
            };
            builder.emit(opcode, [a, position, size])
        }
        BfiR | BfiI | BfiC | BfiRc => {
            let a = Value::gpr((word >> 8) as u8);
            let b = source_b(instruction);
            let c = if instruction.encoding == BfiRc {
                constant_buffer(word)
            } else {
                Value::gpr((word >> 39) as u8)
            };
            let position = builder.binary(Opcode::BitwiseAnd, b, Value::Constant(255));
            let size = builder.emit(
                Opcode::BitfieldExtractU32,
                [b, Value::Constant(8), Value::Constant(8)],
            );
            builder.emit(Opcode::BitfieldInsert, [c, a, position, size])
        }
        FloR | FloI | FloC => {
            let mut source = source_b(instruction);
            if word & (1 << 40) != 0 {
                source = builder.unary(Opcode::BitwiseNot, source);
            }
            if word & (1 << 41) != 0 {
                let reversed = builder.unary(Opcode::BitfieldReverse, source);
                builder.unary(Opcode::FindLSB, reversed)
            } else {
                let opcode = if word & (1 << 48) != 0 {
                    Opcode::FindMSBS32
                } else {
                    Opcode::FindMSBU32
                };
                builder.unary(opcode, source)
            }
        }
        PopcR | PopcI | PopcC => {
            let mut source = source_b(instruction);
            if word & (1 << 40) != 0 {
                source = builder.unary(Opcode::BitwiseNot, source);
            }
            builder.unary(Opcode::BitCount, source)
        }
        _ => return false,
    };
    // These instructions leave condition codes unchanged, as in the recorded reference.
    builder.copy(Value::gpr(word as u8), result);
    true
}
