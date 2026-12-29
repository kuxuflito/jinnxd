use super::{DecodedInstruction, InstructionContext, LoweringError, Opcode, Value};
use crate::ir::Builder;

pub(super) fn lower(
    builder: &mut Builder,
    instruction: DecodedInstruction,
    context: Option<&InstructionContext<'_>>,
) -> Result<(), LoweringError> {
    let word = instruction.word;
    let size = (word >> 48) & 7;
    if size > 5 {
        let size = if size == 6 {
            "B128".to_owned()
        } else {
            size.to_string()
        };
        builder.warnings.push(format!("Invalid LDC size: {size}."));
        return Ok(());
    }
    let mut address = Value::gpr((word >> 8) as u8);
    let slot = ((word >> 36) & 31) as u8;
    let indexed = (word >> 44) & 3 >= 2;
    let dynamic_slot = if indexed {
        let (offset, bank) = crate::constant_bank::segment(builder, address, slot);
        address = offset;
        Some(bank)
    } else {
        None
    };
    let immediate = (word >> 20) as u16 as i16 as u32;
    let address = builder.binary(Opcode::Add, address, Value::Constant(immediate));
    let word_offset = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
    let count = if size == 5 { 2 } else { 1 };
    for index in 0..count {
        let destination = word as u8 + index;
        if destination == 255 {
            break;
        }
        let offset = if index == 0 {
            word_offset
        } else {
            builder.binary(Opcode::Add, word_offset, Value::Constant(u32::from(index)))
        };
        let mut value = if let Some(selected) = dynamic_slot {
            let context = context.ok_or(LoweringError {
                address: instruction.address,
                encoding: instruction.encoding,
            })?;
            crate::constant_bank::select(builder, selected, context.constant_buffer_use(), offset)
        } else {
            builder.unary(Opcode::LoadConstantBuffer { slot }, offset)
        };
        if size < 4 {
            let byte = builder.binary(Opcode::BitwiseAnd, address, Value::Constant(3));
            let shift = builder.binary(Opcode::ShiftLeft, byte, Value::Constant(3));
            value = builder.binary(Opcode::ShiftRightU32, value, shift);
            let signed = size & 1 != 0;
            let bits = if size < 2 { 8 } else { 16 };
            value = builder.emit(
                if signed {
                    Opcode::BitfieldExtractS32
                } else {
                    Opcode::BitfieldExtractU32
                },
                [value, Value::Constant(0), Value::Constant(bits)],
            );
        }
        builder.copy(Value::gpr(destination), value);
    }
    Ok(())
}
