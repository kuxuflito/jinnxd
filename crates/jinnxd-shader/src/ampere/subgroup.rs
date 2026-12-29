//! Warp shuffles, votes, value matching and reductions over the guest's
//! 32-invocation warp. Masks narrow to the 32-bit word holding the current
//! invocation when the host subgroup is wider, as in the Maxwell lowering,
//! and lane indices address the invocation's own 32-lane group.
use super::Context;
use super::alu::File;
use super::fields::{Fields, Predicate, PredicateDestination};
use super::integer::{Destination, predicate_destination};
use crate::ir::{Builder, Opcode, ShuffleMode, Value, WarpReduction};
use crate::subgroup_mask::subgroup_word;
use rspirv::spirv::BuiltIn;

pub(super) use crate::WARP_SIZE;

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    Shuffle {
        destination: Destination,
        sources: [Value; 3],
        mode: ShuffleMode,
        valid: PredicateDestination,
    },
    Vote {
        ballot: Destination,
        mode: u32,
        result: PredicateDestination,
        source: Predicate,
    },
    /// `MATCH.ALL`: the active mask when every active invocation holds the
    /// same 32-bit or 64-bit value, otherwise zero; the predicate reports
    /// equality.
    MatchAll {
        destination: Destination,
        /// The first of `words` source registers.
        source: Destination,
        words: u8,
        equal: PredicateDestination,
    },
    /// `REDUX`: a reduction over the active invocations into a uniform
    /// register.
    Reduce {
        destination: Destination,
        source: Value,
        operation: WarpReduction,
    },
}

pub(super) fn decode(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    Some(match opcode {
        0x389 | 0x589 | 0x989 | 0xf89 => {
            let destination = Destination::decode(fields, File::Ordinary)?;
            let value = fields.gpr_value(24);
            let lane = if opcode & 0x800 != 0 {
                Value::Constant(fields.get(53..58))
            } else {
                fields.gpr_value(32)
            };
            let mask = if opcode & 0x400 != 0 {
                Value::Constant(fields.get(40..53))
            } else {
                fields.gpr_value(64)
            };
            let mode = match fields.get(58..60) {
                0 => ShuffleMode::Index,
                1 => ShuffleMode::Up,
                2 => ShuffleMode::Down,
                _ => ShuffleMode::Xor,
            };
            Instruction::Shuffle {
                destination,
                sources: [value, lane, mask],
                mode,
                valid: predicate_destination(fields, 81, File::Ordinary),
            }
        }
        0x806 | 0x886 => {
            let file = if opcode == 0x886 {
                File::Uniform
            } else {
                File::Ordinary
            };
            let ballot = Destination::decode(fields, file)?;
            let mode = fields.get(72..74);
            if mode == 3 {
                return None;
            }
            Instruction::Vote {
                ballot,
                mode,
                result: predicate_destination(fields, 81, file),
                source: fields.predicate(87, 90),
            }
        }
        0x3a1 => {
            // Bit 73 selects `.U64`, a register pair. The any-match form is
            // unsupported.
            fields.expect(79..80, 0)?;
            let source = Destination::ordinary(fields.gpr(24));
            let words = if fields.bit(73) { 2 } else { 1 };
            source.is_aligned(words).then_some(())?;
            Instruction::MatchAll {
                destination: Destination::decode(fields, File::Ordinary)?,
                source,
                words,
                equal: predicate_destination(fields, 81, File::Ordinary),
            }
        }
        0x3c4 => {
            let destination = Destination::decode(fields, File::Uniform)?;
            let signed = fields.bit(73);
            let operation = match (fields.get(78..81), signed) {
                (0, false) => WarpReduction::BitwiseAnd,
                (1, false) => WarpReduction::BitwiseOr,
                (2, false) => WarpReduction::BitwiseExclusiveOr,
                (3, false) => WarpReduction::Add,
                (4, false) => WarpReduction::MinimumU32,
                (4, true) => WarpReduction::MinimumS32,
                (5, false) => WarpReduction::MaximumU32,
                (5, true) => WarpReduction::MaximumS32,
                _ => return None,
            };
            Instruction::Reduce {
                destination,
                source: fields.gpr_value(24),
                operation,
            }
        }
        _ => return None,
    })
}

/// `REDUX` over the active lanes of the invocation's warp with one shuffle
/// per lane, for hosts without clustered subgroup operations. Each active
/// lane's value is read in lane order; inactive lanes leave the accumulator
/// unchanged.
fn shuffle_reduce(
    builder: &mut Builder,
    source: Value,
    operation: WarpReduction,
    subgroup_size: u32,
) -> Value {
    let (opcode, identity) = match operation {
        WarpReduction::Add => (Opcode::Add, 0),
        WarpReduction::BitwiseAnd => (Opcode::BitwiseAnd, u32::MAX),
        WarpReduction::BitwiseOr => (Opcode::BitwiseOr, 0),
        WarpReduction::BitwiseExclusiveOr => (Opcode::BitwiseExclusiveOr, 0),
        WarpReduction::MinimumU32 => (Opcode::MinimumU32, u32::MAX),
        WarpReduction::MinimumS32 => (Opcode::MinimumS32, i32::MAX as u32),
        WarpReduction::MaximumU32 => (Opcode::MaximumU32, 0),
        WarpReduction::MaximumS32 => (Opcode::MaximumS32, i32::MIN as u32),
    };
    let active = ballot(builder, Value::Constant(u32::MAX), subgroup_size);
    let base = group_base(builder);
    let mut result = Value::Constant(identity);
    for lane in 0..WARP_SIZE {
        let index = builder.binary(Opcode::Add, base, Value::Constant(lane));
        let value = builder.binary(Opcode::Shuffle, source, index);
        let combined = builder.binary(opcode, result, value);
        let bit = builder.binary(Opcode::BitwiseAnd, active, Value::Constant(1 << lane));
        result = builder.emit(Opcode::ConditionalSelect, [bit, combined, result]);
    }
    result
}

/// The first lane of the invocation's 32-lane group in the host subgroup.
pub(super) fn group_base(builder: &mut Builder) -> Value {
    let lane = builder.emit(
        Opcode::LoadInput {
            builtin: BuiltIn::SubgroupLocalInvocationId,
            component: 0,
        },
        [],
    );
    builder.binary(Opcode::BitwiseAnd, lane, Value::Constant(!(WARP_SIZE - 1)))
}

/// `value` as held by the lowest active lane of the invocation's warp.
pub(super) fn first_active(builder: &mut Builder, value: Value, subgroup_size: u32) -> Value {
    let active = ballot(builder, Value::Constant(u32::MAX), subgroup_size);
    let first = builder.unary(Opcode::FindLSB, active);
    let base = group_base(builder);
    let index = builder.binary(Opcode::Add, base, first);
    builder.binary(Opcode::Shuffle, value, index)
}

impl super::decode::Convergence {
    /// All ones when the branch is taken: when the active lanes are the
    /// mask for `.CONV`, and when they are not for `.DIV`.
    pub(super) fn lower(self, builder: &mut Builder, subgroup_size: u32) -> Value {
        let mut mask = Value::uniform(self.mask);
        if self.complement {
            mask = builder.unary(Opcode::BitwiseNot, mask);
        }
        let active = ballot(builder, Value::Constant(u32::MAX), subgroup_size);
        let comparison = if self.diverged {
            Opcode::CompareNotEqual
        } else {
            Opcode::CompareEqual
        };
        builder.binary(comparison, active, mask)
    }
}

fn ballot(builder: &mut Builder, predicate: Value, subgroup_size: u32) -> Value {
    subgroup_word(builder, subgroup_size, |builder, component| {
        builder.unary(Opcode::Ballot { component }, predicate)
    })
}

impl Instruction {
    /// The stage features the subgroup operation needs.
    pub(super) fn usage(&self) -> u32 {
        match self {
            Self::Shuffle { .. } => crate::Usage::SHUFFLE | crate::Usage::SUBGROUP,
            _ => crate::Usage::SUBGROUP,
        }
    }

    pub(super) fn lower(self, builder: &mut Builder, context: Context<'_>) {
        let subgroup_size = context.host.subgroup_size;
        match self {
            Self::Shuffle {
                destination,
                sources,
                mode,
                valid,
            } => {
                let results = builder.emit_many(
                    Opcode::WarpShuffle {
                        mode,
                        subgroup_size,
                    },
                    2,
                    sources,
                );
                destination.write(builder, &results[..1]);
                valid.write(builder, results[1]);
            }
            Self::Vote {
                ballot: destination,
                mode,
                result,
                source,
            } => {
                let predicate = source.read(builder);
                let mask = ballot(builder, predicate, subgroup_size);
                let value = match mode {
                    0 | 2 => {
                        let active = ballot(builder, Value::Constant(u32::MAX), subgroup_size);
                        let all = builder.binary(Opcode::CompareEqual, mask, active);
                        if mode == 0 {
                            all
                        } else {
                            let none =
                                builder.binary(Opcode::CompareEqual, mask, Value::Constant(0));
                            builder.binary(Opcode::BitwiseOr, all, none)
                        }
                    }
                    _ => builder.binary(Opcode::CompareNotEqual, mask, Value::Constant(0)),
                };
                destination.write(builder, &[mask]);
                result.write(builder, value);
            }
            Self::MatchAll {
                destination,
                source,
                words,
                equal,
            } => {
                // Each word is compared with the lowest active lane's, and
                // the warp's own ballot word decides, so a host subgroup
                // wider than the warp does not mix two warps' results.
                let mut equal_first = Value::Constant(u32::MAX);
                for word in 0..words {
                    let word = source.value(word);
                    let first = first_active(builder, word, subgroup_size);
                    let equal = builder.binary(Opcode::CompareEqual, word, first);
                    equal_first = builder.binary(Opcode::BitwiseAnd, equal_first, equal);
                }
                let matching = ballot(builder, equal_first, subgroup_size);
                let active = ballot(builder, Value::Constant(u32::MAX), subgroup_size);
                let same = builder.binary(Opcode::CompareEqual, matching, active);
                let mask = builder.emit(
                    Opcode::ConditionalSelect,
                    [same, active, Value::Constant(0)],
                );
                destination.write(builder, &[mask]);
                equal.write(builder, same);
            }
            Self::Reduce {
                destination,
                source,
                operation,
            } => {
                let result = if context.host.subgroup_clustered {
                    builder.unary(Opcode::WarpReduce(operation), source)
                } else {
                    shuffle_reduce(builder, source, operation, subgroup_size)
                };
                destination.write(builder, &[result]);
            }
        }
    }
}
