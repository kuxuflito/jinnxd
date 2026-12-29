use super::lower_instruction_internal;
use crate::{
    ir::InstructionBody,
    maxwell::{DecodedInstruction, LoweringError},
};

fn lower_instruction(instruction: DecodedInstruction) -> Result<InstructionBody, LoweringError> {
    lower_instruction_internal(instruction, None)
}

#[path = "constant_load.rs"]
mod constant_load;
#[path = "global_memory.rs"]
mod global_memory;
#[path = "local_shared_memory.rs"]
mod local_shared_memory;
#[path = "lowering.rs"]
mod lowering;
#[path = "lowering_reference.rs"]
mod lowering_reference;
#[path = "production_textures.rs"]
mod production_textures;
#[path = "shared_atomic.rs"]
mod shared_atomic;
#[path = "shuffle.rs"]
mod shuffle;
#[path = "swizzle_add.rs"]
mod swizzle_add;
#[path = "synchronization.rs"]
mod synchronization;
#[path = "system_values.rs"]
mod system_values;
#[path = "vote.rs"]
mod vote;
