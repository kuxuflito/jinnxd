use super::{DecodedInstruction, Encoding, InstructionContext, LoweringError, Opcode, Value};
use crate::Stage;
use crate::ir::{Builder, MemorySpace, MemoryWidth};

pub(super) fn lower(
    builder: &mut Builder,
    instruction: DecodedInstruction,
    context: Option<&InstructionContext<'_>>,
) -> Result<(), LoweringError> {
    let shared = matches!(instruction.encoding, Encoding::Lds | Encoding::Sts);
    if shared {
        let context = context.ok_or(LoweringError {
            address: instruction.address,
            encoding: instruction.encoding,
        })?;
        if context.stage().stage() != Stage::Compute {
            builder.warnings.push(format!(
                "{:?} instruction is not valid on \"{:?}\" stage.",
                instruction.encoding,
                context.stage().stage()
            ));
            return Ok(());
        }
    }
    let store = matches!(instruction.encoding, Encoding::Stl | Encoding::Sts);
    let word = instruction.word;
    let size = (word >> 48) & 7;
    if size == 7 {
        builder.warnings.push(format!(
            "Invalid {} size: 7.",
            if store { "store" } else { "load" }
        ));
        return Ok(());
    }
    let space = if shared {
        MemorySpace::Shared
    } else {
        MemorySpace::Local(0)
    };
    let count = match size {
        5 => 2,
        6 => 4,
        _ => 1,
    };
    // Vector destinations may overwrite the address register.
    let base = builder.unary(Opcode::Copy, Value::gpr((word >> 8) as u8));
    let immediate = ((word >> 20) as i32) << 8 >> 8;
    let data = word as u8;
    for index in 0..count {
        if !store && u32::from(data) + index == 255 {
            break;
        }
        let address = builder.binary(
            Opcode::Add,
            base,
            Value::Constant(immediate.wrapping_add((index * 4) as i32) as u32),
        );
        let offset = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
        let bit = if size < 4 && (!store || !shared) {
            crate::functions::bit_offset(builder, address)
        } else {
            Value::Constant(0)
        };
        if store {
            // Elements whose data register would reach RZ store the starting data register, as
            // in the recorded reference.
            let register = if u32::from(data) + index >= 255 {
                data
            } else {
                data + index as u8
            };
            let mut value = Value::gpr(register);
            if size < 4 && !shared {
                let old = builder.unary(Opcode::LoadMemory { space }, offset);
                let bits = if size < 2 { 8 } else { 16 };
                value = builder.binary(Opcode::BitwiseAnd, value, Value::Constant((1 << bits) - 1));
                value = builder.emit(
                    Opcode::BitfieldInsert,
                    [old, value, bit, Value::Constant(bits)],
                );
            }
            let (offset, width) = if shared && size < 4 {
                (
                    address,
                    if size < 2 {
                        MemoryWidth::Byte
                    } else {
                        MemoryWidth::Half
                    },
                )
            } else {
                (offset, MemoryWidth::Word)
            };
            builder.effect(Opcode::StoreMemory { space, width }, [offset, value]);
        } else {
            let mut value = builder.unary(Opcode::LoadMemory { space }, offset);
            if size < 4 {
                value = builder.binary(Opcode::ShiftRightU32, value, bit);
                value = builder.emit(
                    if size & 1 != 0 {
                        Opcode::BitfieldExtractS32
                    } else {
                        Opcode::BitfieldExtractU32
                    },
                    [
                        value,
                        Value::Constant(0),
                        Value::Constant(if size < 2 { 8 } else { 16 }),
                    ],
                );
            }
            builder.copy(Value::gpr(data + index as u8), value);
        }
    }
    Ok(())
}
