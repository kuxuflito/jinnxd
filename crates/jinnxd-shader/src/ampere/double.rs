//! Double-precision arithmetic and comparisons. Operands occupy aligned
//! register pairs; an immediate supplies the high word of its value and a
//! constant-buffer operand an aligned pair of words.
use super::alu::{self, File, Modifiers, Operand};
use super::fields::{Fields, Predicate, PredicateDestination};
use super::integer::{Destination, predicate, predicate_destination};
use crate::ir::{Builder, Opcode, Value};

#[derive(Clone, Copy)]
pub(super) struct Instruction {
    destination: Destination,
    kind: Kind,
}

#[derive(Clone, Copy)]
pub(super) struct Source {
    words: [Value; 2],
    modifiers: Modifiers,
}

impl Source {
    pub(super) fn decode(fields: &mut Fields, operand: Operand) -> Option<Self> {
        let modifiers = operand.float_modifiers(fields);
        Some(Self {
            words: words(operand)?,
            modifiers,
        })
    }

    pub(super) fn read(self, builder: &mut Builder) -> Value {
        let [low, high] = self.words;
        let mut value = builder.binary(Opcode::PackF64, low, high);
        if self.modifiers.absolute {
            value = builder.unary(Opcode::AbsoluteF64, value);
        }
        if self.modifiers.negate {
            value = builder.unary(Opcode::NegateF64, value);
        }
        value
    }
}

/// The two words of a 64-bit operand.
pub(super) fn words(operand: Operand) -> Option<[Value; 2]> {
    if operand.is_immediate() {
        return Some([Value::Constant(0), operand.value]);
    }
    match operand.value {
        Value::ConstantBuffer { slot, word } if word.is_multiple_of(2) => Some([
            operand.value,
            Value::ConstantBuffer {
                slot,
                word: word + 1,
            },
        ]),
        Value::ConstantBuffer { .. } => None,
        _ => {
            let pair = Destination::ordinary(operand.register_index(File::Ordinary)?);
            pair.is_aligned(2).then(|| [pair.value(0), pair.value(1)])
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Binary {
        opcode: Opcode,
        sources: [Source; 2],
    },
    FusedMultiplyAdd([Source; 3]),
    SetPredicate {
        sources: [Source; 2],
        condition: u8,
        combine: Opcode,
        accumulator: Predicate,
        destinations: [PredicateDestination; 2],
    },
}

pub(super) fn decode(base: u32, fields: &mut Fields) -> Option<Instruction> {
    let file = File::Ordinary;
    let destination = if base == 0x02a {
        Destination::ordinary(255)
    } else {
        let destination = Destination::decode(fields, file)?;
        destination.is_aligned(2).then_some(destination)?
    };
    let kind = match base {
        0x028 | 0x029 => {
            let [a, b] = if base == 0x029 {
                alu::two_c(fields, file)?
            } else {
                alu::two(fields, file)?
            };
            let sources = [Source::decode(fields, a)?, Source::decode(fields, b)?];
            fields.expect(78..80, 0)?;
            Kind::Binary {
                opcode: if base == 0x028 {
                    Opcode::MultiplyF64
                } else {
                    Opcode::AddF64
                },
                sources,
            }
        }
        0x02b => {
            let [a, b, c] = alu::three(fields, file)?;
            let sources = [
                Source::decode(fields, a)?,
                Source::decode(fields, b)?,
                Source::decode(fields, c)?,
            ];
            fields.expect(78..80, 0)?;
            Kind::FusedMultiplyAdd(sources)
        }
        0x02a => {
            let [a, b] = alu::two(fields, file)?;
            let sources = [Source::decode(fields, a)?, Source::decode(fields, b)?];
            let combine = super::predicate::combine(fields.get(74..76))?;
            Kind::SetPredicate {
                sources,
                condition: fields.get(76..80) as u8,
                combine,
                accumulator: predicate(fields, 87, file),
                destinations: [
                    predicate_destination(fields, 81, file),
                    predicate_destination(fields, 84, file),
                ],
            }
        }
        _ => return None,
    };
    Some(Instruction { destination, kind })
}

/// Writes a double to an aligned register pair.
pub(super) fn write(builder: &mut Builder, destination: Destination, value: Value) {
    let low = builder.unary(Opcode::UnpackF64Low, value);
    let high = builder.unary(Opcode::UnpackF64High, value);
    destination.write(builder, &[low, high]);
}

impl Instruction {
    pub(super) fn lower(self, builder: &mut Builder) {
        let result = match self.kind {
            Kind::Binary {
                opcode,
                sources: [a, b],
            } => {
                let a = a.read(builder);
                let b = b.read(builder);
                builder.binary(opcode, a, b)
            }
            Kind::FusedMultiplyAdd(sources) => {
                let sources = sources.map(|source| source.read(builder));
                builder.emit(Opcode::FusedMultiplyAddF64, sources)
            }
            Kind::SetPredicate {
                sources: [a, b],
                condition,
                combine,
                accumulator,
                destinations,
            } => {
                let a = a.read(builder);
                let b = b.read(builder);
                let result = crate::float_ops::compare(builder, condition, a, b, true);
                super::floating::write_pair(builder, result, combine, accumulator, destinations);
                return;
            }
        };
        write(builder, self.destination, result);
    }
}
