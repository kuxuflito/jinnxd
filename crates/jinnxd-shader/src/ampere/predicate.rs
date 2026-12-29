//! Predicate-producing comparisons, predicate logic and predicate register moves.
use super::alu::{self, File};
use super::fields::{Fields, Predicate, PredicateDestination};
use super::integer::{Destination, predicate, predicate_destination};
use crate::integer_compare::{Signedness, compare};
use crate::ir::{Builder, Opcode, Value};

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    Compare(Comparison),
    Logic {
        sources: [Predicate; 3],
        tables: [u8; 2],
        destinations: [PredicateDestination; 2],
    },
    ToRegister {
        destination: Destination,
        merge: Value,
        mask: u32,
        byte: u32,
        uniform: bool,
    },
    FromRegister {
        source: Value,
        mask: u32,
        byte: u32,
    },
}

/// `ISETP`: a signed or unsigned comparison combined with an accumulator by
/// AND, OR or XOR. For `.EX`, equal operands select the low-comparison
/// predicate instead of the comparison, except for the constant conditions.
#[derive(Clone, Copy)]
pub(super) struct Comparison {
    sources: [Value; 2],
    condition: u8,
    signedness: Signedness,
    combine: Opcode,
    destinations: [PredicateDestination; 2],
    accumulator: Predicate,
    low_comparison: Option<Predicate>,
}

pub(super) fn combine(operation: u32) -> Option<Opcode> {
    match operation {
        0 => Some(Opcode::BitwiseAnd),
        1 => Some(Opcode::BitwiseOr),
        2 => Some(Opcode::BitwiseExclusiveOr),
        _ => None,
    }
}

pub(super) fn decode(base: u32, fields: &mut Fields) -> Option<Instruction> {
    Some(match base {
        0x00c | 0x08c => {
            let file = if base == 0x08c {
                fields.expect(91..92, 1)?;
                File::Uniform
            } else {
                File::Ordinary
            };
            let sources = alu::pair(fields, file)?.map(|operand| operand.value);
            // The low-comparison predicate shares the register field.
            fields.expect(64..68, 0)?;
            let low = predicate(fields, 68, file);
            let extended = fields.bit(72);
            // Ordinary comparisons leave the low-comparison field as true.
            if !extended && !low.is_constant(true) {
                return None;
            }
            let signedness = if fields.bit(73) {
                Signedness::Signed
            } else {
                Signedness::Unsigned
            };
            let combine = combine(fields.get(74..76))?;
            let condition = fields.get(76..79) as u8;
            let destinations = [
                predicate_destination(fields, 81, file),
                predicate_destination(fields, 84, file),
            ];
            Instruction::Compare(Comparison {
                sources,
                condition,
                signedness,
                combine,
                destinations,
                accumulator: predicate(fields, 87, file),
                low_comparison: extended.then_some(low),
            })
        }
        0x01c | 0x09c => {
            let uniform = base == 0x09c;
            fields.expect(9..12, 4)?;
            // Bit 67 makes the ordinary form's third source uniform.
            let third = if uniform || fields.bit(67) {
                fields.uniform_predicate(68, 71)
            } else {
                fields.predicate(68, 71)
            };
            let file = if uniform {
                File::Uniform
            } else {
                File::Ordinary
            };
            let sources = [
                predicate(fields, 87, file),
                predicate(fields, 77, file),
                third,
            ];
            let first = fields.get(64..67) | (fields.get(72..77) << 3);
            Instruction::Logic {
                sources,
                tables: [first as u8, fields.get(16..24) as u8],
                destinations: [
                    predicate_destination(fields, 81, file),
                    predicate_destination(fields, 84, file),
                ],
            }
        }
        0x003 | 0x083 => {
            let uniform = base == 0x083;
            let file = if uniform {
                fields.expect(91..92, 1)?;
                File::Uniform
            } else {
                File::Ordinary
            };
            fields.expect(9..12, 4)?;
            let destination = Destination::decode(fields, file)?;
            let merge = match file {
                File::Ordinary => fields.gpr_value(24),
                File::Uniform => fields.uniform_value(24)?,
            };
            Instruction::ToRegister {
                destination,
                merge,
                mask: predicate_mask(fields)?,
                byte: fields.get(76..78),
                uniform,
            }
        }
        0x004 => {
            fields.expect(9..12, 4)?;
            Instruction::FromRegister {
                source: fields.gpr_value(24),
                mask: predicate_mask(fields)?,
                byte: fields.get(76..78),
            }
        }
        _ => return None,
    })
}

/// The immediate mask of predicate moves selects among the seven predicates.
fn predicate_mask(fields: &mut Fields) -> Option<u32> {
    let mask = fields.get(32..64);
    (mask <= 0x7f).then_some(mask)
}

impl Instruction {
    pub(super) fn lower(self, builder: &mut Builder) {
        match self {
            Self::Compare(comparison) => comparison.lower(builder),
            Self::Logic {
                sources,
                tables,
                destinations,
            } => {
                let values = sources.map(|source| source.read(builder));
                let results =
                    tables.map(|table| crate::logical::truth_table(builder, values, table));
                for (destination, result) in destinations.into_iter().zip(results) {
                    destination.write(builder, result);
                }
            }
            Self::ToRegister {
                destination,
                merge,
                mask,
                byte,
                uniform,
            } => {
                let shift = byte * 8;
                let mut packed = Value::Constant(0);
                for index in (0..7).filter(|index| mask & (1 << index) != 0) {
                    let predicate = if uniform {
                        Value::uniform_predicate(index)
                    } else {
                        Value::predicate(index)
                    };
                    let bit =
                        builder.binary(Opcode::BitwiseAnd, predicate, Value::Constant(1 << index));
                    packed = builder.binary(Opcode::BitwiseOr, packed, bit);
                }
                let packed = builder.binary(Opcode::ShiftLeft, packed, Value::Constant(shift));
                let kept =
                    builder.binary(Opcode::BitwiseAnd, merge, Value::Constant(!(mask << shift)));
                let result = builder.binary(Opcode::BitwiseOr, kept, packed);
                destination.write(builder, &[result]);
            }
            Self::FromRegister { source, mask, byte } => {
                let bits: Vec<_> = (0..7u8)
                    .filter(|index| mask & (1 << index) != 0)
                    .map(|index| {
                        let bit = Value::Constant(1 << (byte * 8 + u32::from(index)));
                        let set = builder.binary(Opcode::BitwiseAnd, source, bit);
                        (
                            index,
                            builder.binary(Opcode::CompareNotEqual, set, Value::Constant(0)),
                        )
                    })
                    .collect();
                for (index, value) in bits {
                    builder.copy(Value::predicate(index), value);
                }
            }
        }
    }
}

impl Comparison {
    fn lower(self, builder: &mut Builder) {
        let result = compare(builder, self.condition, self.sources, self.signedness);
        let result = match self.low_comparison {
            Some(low) if !matches!(self.condition, 0 | 7) => {
                let [a, b] = self.sources;
                let equal = builder.binary(Opcode::CompareEqual, a, b);
                let low = low.read(builder);
                builder.emit(Opcode::ConditionalSelect, [equal, low, result])
            }
            _ => result,
        };
        super::floating::write_pair(
            builder,
            result,
            self.combine,
            self.accumulator,
            self.destinations,
        );
    }
}
