use super::{DecodedInstruction, InstructionContext, LoweringError, Opcode, Value};
use crate::Stage;
use crate::ir::{AtomicOperation, Builder, MemorySpace};

pub(super) fn lower(
    builder: &mut Builder,
    instruction: DecodedInstruction,
    context: Option<&InstructionContext<'_>>,
) -> Result<(), LoweringError> {
    let context = context.ok_or(LoweringError {
        address: instruction.address,
        encoding: instruction.encoding,
    })?;
    if context.stage().stage() != Stage::Compute {
        builder.warnings.push(format!(
            "Atoms instruction is not valid on \"{:?}\" stage.",
            context.stage().stage()
        ));
        return Ok(());
    }
    let word = instruction.word;
    let offset = builder.binary(
        Opcode::ShiftRightU32,
        Value::gpr((word >> 8) as u8),
        Value::Constant(2),
    );
    let immediate = ((word >> 30) as i32) << 10 >> 10;
    let offset = builder.binary(Opcode::Add, offset, Value::Constant(immediate as u32));
    let kind = ((word >> 52) & 15) as u8;
    let size = (word >> 28) & 3;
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
    let value = if let Some(operation) = operation {
        if size > 1 {
            builder.warnings.push(format!(
                "Invalid reduction type: {}.",
                if size == 2 { "U64" } else { "S64" }
            ));
            Value::Constant(0)
        } else {
            builder.emit(
                Opcode::AtomicMemory {
                    space: MemorySpace::Shared,
                    operation,
                    scope: rspirv::spirv::Scope::Device,
                    semantics: rspirv::spirv::MemorySemantics::empty(),
                },
                [offset, Value::gpr((word >> 20) as u8)],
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
    builder.copy(Value::gpr(word as u8), value);
    Ok(())
}
