use super::{source_b, zn_flags};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    if !matches!(
        instruction.encoding,
        Encoding::I2iR | Encoding::I2iI | Encoding::I2iC
    ) {
        return false;
    }
    let word = instruction.word;
    let source = (((word >> 11) & 4) | ((word >> 10) & 3)) as u8;
    let destination = (((word >> 10) & 4) | ((word >> 8) & 3)) as u8;
    if source & 3 == 3 || destination & 3 == 3 {
        builder.warnings.push("Invalid I2I encoding.".to_owned());
        return true;
    }
    let signed = source & 4 != 0;
    let width = 8u32 << (source & 3);
    let destination_width = 8u32 << (destination & 3);
    let mask = u32::MAX >> (32 - destination_width);
    let max = if destination & 4 != 0 {
        mask >> 1
    } else {
        mask
    };
    let min = if destination & 4 != 0 {
        u32::MAX << (destination_width - 1)
    } else {
        0
    };
    let mut value = source_b(instruction);
    if width < 32 {
        value = builder.emit(
            if signed {
                Opcode::BitfieldExtractS32
            } else {
                Opcode::BitfieldExtractU32
            },
            [
                value,
                Value::Constant(((word >> 41) & 3) as u32 * 8),
                Value::Constant(width),
            ],
        );
    }
    if word & (1 << 49) != 0 {
        value = builder.unary(Opcode::AbsoluteS32, value);
    }
    if word & (1 << 45) != 0 {
        value = builder.unary(Opcode::Negate, value);
    }
    if word & (1 << 50) != 0 {
        // Saturation interprets the modified word using the source format.
        value = if !signed {
            builder.binary(Opcode::MinimumU32, value, Value::Constant(max))
        } else if destination == 2 {
            builder.binary(Opcode::MaximumS32, value, Value::Constant(0))
        } else {
            builder.emit(
                Opcode::ClampS32,
                [value, Value::Constant(min), Value::Constant(max)],
            )
        };
    } else if destination_width < 32 {
        value = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(mask));
    }
    builder.copy(Value::gpr(word as u8), value);
    if word & (1 << 47) != 0 {
        zn_flags(builder, value, false);
    }
    true
}
