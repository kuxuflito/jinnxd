use super::{InstructionContext, Opcode, Value, floating};
use crate::ir::Builder;

pub(super) fn swizzle_add(builder: &mut Builder, word: u64) {
    let result = builder.emit(
        Opcode::SwizzleAdd,
        [
            Value::gpr((word >> 8) as u8),
            Value::gpr((word >> 20) as u8),
            Value::Constant(((word >> 28) & 255) as u32),
        ],
    );
    let destination = Value::gpr(word as u8);
    builder.copy(destination, result);
    if word & (1 << 47) != 0 {
        // FSWZADD reads the destination for flags, including the zero register.
        floating::zn_flags(builder, destination);
    }
}

fn ballot(builder: &mut Builder, predicate: Value, subgroup_size: u32) -> Value {
    crate::subgroup_mask::subgroup_word(builder, subgroup_size, |builder, component| {
        builder.unary(Opcode::Ballot { component }, predicate)
    })
}

pub(super) fn vote(builder: &mut Builder, word: u64, context: &InstructionContext<'_>) {
    let mut predicate = Value::predicate(((word >> 39) & 7) as u8);
    if word & (1 << 42) != 0 {
        predicate = builder.unary(Opcode::BitwiseNot, predicate);
    }
    let mode = (word >> 48) & 3;
    let subgroup_size = context.host().subgroup_size;
    let result = if subgroup_size <= 32 {
        match mode {
            0 => Some(builder.unary(Opcode::VoteAll, predicate)),
            1 => Some(builder.unary(Opcode::VoteAny, predicate)),
            2 => Some(builder.unary(Opcode::VoteAllEqual, predicate)),
            _ => None,
        }
    } else {
        let mask = ballot(builder, predicate, subgroup_size);
        match mode {
            0 | 2 => {
                let active = ballot(builder, Value::Constant(u32::MAX), subgroup_size);
                let all = builder.binary(Opcode::CompareEqual, mask, active);
                Some(if mode == 0 {
                    all
                } else {
                    let none = builder.binary(Opcode::CompareEqual, mask, Value::Constant(0));
                    builder.binary(Opcode::BitwiseOr, all, none)
                })
            }
            1 => Some(builder.binary(Opcode::CompareNotEqual, mask, Value::Constant(0))),
            _ => None,
        }
    };
    if let Some(result) = result {
        builder.copy(Value::predicate(((word >> 45) & 7) as u8), result);
    } else {
        builder
            .warnings
            .push(format!("Invalid vote operation: {mode}."));
    }
    if word as u8 != 255 {
        // The ballot word is computed after the predicate result is written.
        let mask = ballot(builder, predicate, subgroup_size);
        builder.copy(Value::gpr(word as u8), mask);
    }
}

pub(super) fn shuffle(builder: &mut Builder, word: u64, context: &InstructionContext<'_>) {
    let value = Value::gpr((word >> 8) as u8);
    let index = if word & (1 << 28) != 0 {
        Value::Constant(((word >> 20) & 31) as u32)
    } else {
        Value::gpr((word >> 20) as u8)
    };
    let mask = if word & (1 << 29) != 0 {
        Value::Constant(((word >> 34) & 0x1fff) as u32)
    } else {
        Value::gpr((word >> 39) as u8)
    };
    let mode = match (word >> 30) & 3 {
        0 => crate::ir::ShuffleMode::Index,
        1 => crate::ir::ShuffleMode::Up,
        2 => crate::ir::ShuffleMode::Down,
        _ => crate::ir::ShuffleMode::Xor,
    };
    let results = builder.emit_many(
        Opcode::WarpShuffle {
            mode,
            subgroup_size: context.host().subgroup_size,
        },
        2,
        [value, index, mask],
    );
    builder.copy(Value::gpr(word as u8), results[0]);
    builder.copy(Value::predicate(((word >> 48) & 7) as u8), results[1]);
}
