use super::{DecodedInstruction, Encoding, Opcode};
use crate::ir::Builder;
use rspirv::spirv::{MemorySemantics, Scope};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    let word = instruction.word;
    let opcode = match instruction.encoding {
        Encoding::Depbar => return true,
        Encoding::Bar => {
            let mode = (word >> 32) & 7;
            if mode != 0 {
                let mode = match mode {
                    1 => "Arv".to_owned(),
                    2 => "Red".to_owned(),
                    3 => "Scan".to_owned(),
                    4 => "SyncAll".to_owned(),
                    other => other.to_string(),
                };
                builder
                    .warnings
                    .push(format!("Invalid barrier mode: {mode}."));
                return true;
            }
            Opcode::Synchronize {
                execution_scope: Some(Scope::Workgroup),
                memory_scope: Scope::Workgroup,
                semantics: MemorySemantics::WORKGROUP_MEMORY | MemorySemantics::ACQUIRE_RELEASE,
            }
        }
        Encoding::Membar => Opcode::Synchronize {
            execution_scope: None,
            memory_scope: if (word >> 8) & 3 == 0 {
                Scope::Workgroup
            } else {
                Scope::Device
            },
            semantics: MemorySemantics::IMAGE_MEMORY
                | MemorySemantics::ATOMIC_COUNTER_MEMORY
                | MemorySemantics::WORKGROUP_MEMORY
                | MemorySemantics::UNIFORM_MEMORY
                | MemorySemantics::ACQUIRE_RELEASE,
        },
        _ => return false,
    };
    builder.effect(opcode, []);
    true
}
