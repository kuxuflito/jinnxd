use super::{DecodedInstruction, Encoding, LoweringError, Opcode, Value};
use crate::ir::{Builder, MemoryLoadType, MemoryWidth};

pub(super) fn lower(
    builder: &mut Builder,
    instruction: DecodedInstruction,
) -> Result<(), LoweringError> {
    let word = instruction.word;
    let generic = matches!(instruction.encoding, Encoding::Ld | Encoding::St);
    let store = matches!(instruction.encoding, Encoding::St | Encoding::Stg);
    let size = (word >> if generic { 53 } else { 48 }) & 7;
    if instruction.encoding == Encoding::Stg && size == 7 {
        builder.warnings.push("Invalid store size: 7.".to_owned());
        return Ok(());
    }
    let immediate = if generic {
        (word >> 20) as i32
    } else {
        ((word >> 20) as i32) << 8 >> 8
    };
    let extended = word & (1 << if generic { 52 } else { 45 }) != 0;
    let address_register = (word >> 8) as u8;
    // Lowering rejects a raw GPR255 address. The recorded reference turns it into a P0 key
    // collision or a constant-destination callee input, which has no well-defined equivalent
    // here, and the console result for RZ as the address is not established.
    if address_register == 255 {
        return Err(LoweringError {
            address: instruction.address,
            encoding: instruction.encoding,
        });
    }
    let base = Value::gpr(address_register);
    let mut high = if extended && address_register != 255 {
        Value::gpr(address_register + 1)
    } else {
        Value::Constant(0)
    };
    if extended {
        let low = builder.binary(Opcode::Add, base, Value::Constant(immediate as u32));
        let carry = builder.binary(
            Opcode::CompareLessU32,
            low,
            Value::Constant(immediate as u32),
        );
        let carry = builder.emit(
            Opcode::ConditionalSelect,
            [carry, Value::Constant(1), Value::Constant(0)],
        );
        high = builder.binary(Opcode::Add, high, carry);
        if immediate < 0 {
            high = builder.binary(Opcode::Add, high, Value::Constant(u32::MAX));
        }
    }
    // Both address words must survive destination aliases. Every vector element keeps the
    // initial high word and increments only the low word.
    let high = builder.unary(Opcode::Copy, high);
    let base = builder.unary(Opcode::Copy, base);
    let count = match size {
        5 => 2,
        6 | 7 => 4,
        _ => 1,
    };
    let data_type = match size {
        0 => MemoryLoadType::U8,
        1 => MemoryLoadType::S8,
        2 => MemoryLoadType::U16,
        3 => MemoryLoadType::S16,
        _ => MemoryLoadType::Word,
    };
    let width = match size {
        0 | 1 => MemoryWidth::Byte,
        2 | 3 => MemoryWidth::Half,
        _ => MemoryWidth::Word,
    };
    let data = word as u8;
    for index in 0..count {
        if !store && u32::from(data) + index == 255 {
            break;
        }
        let low = builder.binary(
            Opcode::Add,
            base,
            Value::Constant(immediate.wrapping_add((index * 4) as i32) as u32),
        );
        if store {
            let register = if u32::from(data) + index >= 255 {
                data
            } else {
                data + index as u8
            };
            builder.effect(
                Opcode::StoreGlobal {
                    width,
                    volatility: crate::ir::Volatility::Plain,
                    words: 1,
                },
                [low, high, Value::gpr(register)],
            );
        } else {
            let value = builder.emit(
                Opcode::LoadGlobal {
                    data_type,
                    volatility: crate::ir::Volatility::Plain,
                    words: 1,
                },
                [low, high],
            );
            builder.copy(Value::gpr(data + index as u8), value);
        }
    }
    Ok(())
}
