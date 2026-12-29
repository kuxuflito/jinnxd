use super::{DecodedInstruction, Encoding, LoweringError, Opcode, Value};
use crate::ir::{AtomicOperation, Builder};

pub(super) fn lower(
    builder: &mut Builder,
    instruction: DecodedInstruction,
) -> Result<(), LoweringError> {
    let word = instruction.word;
    let reduction = instruction.encoding == Encoding::Red;
    let register = (word >> 8) as u8;
    let immediate = ((word >> 28) as i32) << 12 >> 12;
    let low = builder.binary(
        Opcode::Add,
        Value::gpr(register),
        Value::Constant(immediate as u32),
    );
    let extended = word & (1 << 48) != 0;
    let mut high = if extended && register != 255 {
        Value::gpr(register + 1)
    } else {
        Value::Constant(0)
    };
    if extended {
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
    let kind = if reduction {
        (word >> 23) & 7
    } else {
        (word >> 52) & 15
    };
    let size = if reduction {
        (word >> 20) & 7
    } else {
        (word >> 49) & 7
    };
    use AtomicOperation::*;
    let operation = match kind {
        0 => Some(Add),
        1 => Some(if size == 1 { MinS32 } else { MinU32 }),
        2 => Some(if size == 1 { MaxS32 } else { MaxU32 }),
        5 => Some(And),
        6 => Some(Or),
        7 => Some(Xor),
        8 => Some(Exchange),
        _ => None,
    };
    let result = if let Some(operation) = operation {
        if size > 1 {
            let name = match size {
                2 => "U64".to_owned(),
                3 => "F32FtzRn".to_owned(),
                4 => "F16x2FtzRn".to_owned(),
                5 => "S64".to_owned(),
                _ => size.to_string(),
            };
            builder
                .warnings
                .push(format!("Invalid reduction type: {name}."));
            Value::Constant(0)
        } else {
            let data = if reduction {
                word as u8
            } else {
                (word >> 20) as u8
            };
            builder.emit(
                Opcode::AtomicGlobal { operation },
                [low, high, Value::gpr(data)],
            )
        }
    } else {
        let name = match kind {
            3 => "Inc".to_owned(),
            4 => "Dec".to_owned(),
            10 => "Safeadd".to_owned(),
            _ => kind.to_string(),
        };
        builder
            .warnings
            .push(format!("Invalid atomic operation: {name}."));
        Value::Constant(0)
    };
    if !reduction {
        builder.copy(Value::gpr(word as u8), result);
    }
    Ok(())
}
