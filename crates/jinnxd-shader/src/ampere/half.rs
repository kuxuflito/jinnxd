//! Packed half-precision arithmetic and comparisons. Each lane is computed
//! in single precision and packed back, like the Maxwell lowering; the lane
//! swizzles share their encoding with it (see `float_ops::lanes`).
use super::alu::{self, File, Modifiers, Operand};
use super::fields::{Fields, Predicate, PredicateDestination};
use super::floating::F32_SIGN;
use super::integer::{Destination, predicate, predicate_destination};
use crate::float_ops::{compare, lanes, modifier};
use crate::ir::{Builder, Opcode, Value};

#[derive(Clone, Copy)]
pub(super) struct Instruction {
    destination: Destination,
    kind: Kind,
}

#[derive(Clone, Copy)]
struct Source {
    value: Value,
    modifiers: Modifiers,
    swizzle: u8,
}

impl Source {
    fn decode(fields: &mut Fields, operand: Operand) -> Self {
        let (modifiers, swizzle) = operand.half_modifiers(fields);
        Self {
            value: operand.value,
            modifiers,
            swizzle,
        }
    }

    /// Whether each of the source's `lanes` is zero or denormal in the precision the swizzle
    /// reads it in.
    fn zero_or_denormal(self, builder: &mut Builder, lanes: [Value; 2]) -> [Value; 2] {
        lanes.map(|lane| {
            if self.swizzle == SINGLE_SWIZZLE {
                return super::floating::zero_or_denormal(builder, lane);
            }
            let magnitude = builder.binary(Opcode::BitwiseAnd, lane, Value::Constant(!F32_SIGN));
            builder.binary(
                Opcode::CompareLessU32,
                magnitude,
                Value::Constant(SMALLEST_NORMAL_HALF),
            )
        })
    }

    fn read(self, builder: &mut Builder) -> [Value; 2] {
        lanes(builder, self.value, self.swizzle).map(|lane| {
            modifier(
                builder,
                lane,
                self.modifiers.absolute,
                self.modifiers.negate,
            )
        })
    }
}

/// What each lane's result is clamped to before it is packed.
#[derive(Clone, Copy)]
enum Clamp {
    None,
    /// `.SAT`: [0, 1].
    Saturate,
    /// `.RELU`: negative results, negative zero included, become positive
    /// zero and a NaN becomes the canonical half-precision NaN, 0x7fff.
    Rectify,
}

impl Clamp {
    fn saturate(saturate: bool) -> Self {
        if saturate { Self::Saturate } else { Self::None }
    }

    fn apply(self, builder: &mut Builder, value: Value) -> Value {
        match self {
            Self::None => value,
            Self::Saturate => super::floating::saturate(builder, value, true),
            Self::Rectify => {
                let sign = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(F32_SIGN));
                let rectified =
                    builder.emit(Opcode::ConditionalSelect, [sign, Value::Constant(0), value]);
                let nan = builder.unary(Opcode::IsNanF32, value);
                builder.emit(
                    Opcode::ConditionalSelect,
                    [nan, Value::Constant(CANONICAL_NAN), rectified],
                )
            }
        }
    }
}

/// The single-precision NaN whose half-precision conversion is 0x7fff.
const CANONICAL_NAN: u32 = 0x7fff_e000;
/// The swizzle that reads the operand word as one single-precision value.
const SINGLE_SWIZZLE: u8 = 1;
/// 2^-14 as single-precision bits: every smaller magnitude is a half-precision zero or
/// denormal.
const SMALLEST_NORMAL_HALF: u32 = 0x3880_0000;

/// Packs a scalar result into the low half and clears the high half.
pub(super) fn pack_scalar(builder: &mut Builder, value: Value) -> Value {
    builder.binary(Opcode::PackF16, value, Value::Constant(0))
}

#[derive(Clone, Copy)]
enum Kind {
    /// `opcode` on each lane; `HADD2` and `HMUL2` read the first two
    /// sources.
    Arithmetic {
        opcode: Opcode,
        sources: [Source; 3],
        dnz: bool,
        clamp: Clamp,
        single: bool,
    },
    MinimumMaximum {
        sources: [Source; 2],
        minimum: Predicate,
    },
    Set {
        sources: [Source; 2],
        condition: u8,
        combine: Opcode,
        accumulator: Predicate,
    },
    SetPredicate {
        sources: [Source; 2],
        condition: u8,
        combine: Opcode,
        both: bool,
        accumulator: Predicate,
        destinations: [PredicateDestination; 2],
    },
}

pub(super) fn decode(base: u32, fields: &mut Fields) -> Option<Instruction> {
    let file = File::Ordinary;
    let destination = if base == 0x034 {
        Destination::ordinary(255)
    } else {
        Destination::decode(fields, file)?
    };
    let kind = match base {
        0x030 | 0x032 => {
            let [a, b] = alu::two(fields, file)?;
            let a = Source::decode(fields, a);
            let sources = [a, Source::decode(fields, b), a];
            let dnz = if base == 0x032 {
                let dnz = fields.bit(76);
                // The rectified form is unsupported.
                fields.expect(79..80, 0)?;
                dnz
            } else {
                false
            };
            let clamp = Clamp::saturate(fields.bit(77));
            let single = fields.bit(78);
            fields.bit(80);
            fields.expect(85..86, 0)?;
            Kind::Arithmetic {
                opcode: if base == 0x030 {
                    Opcode::AddF32
                } else {
                    Opcode::MultiplyF32
                },
                sources,
                dnz,
                clamp,
                single,
            }
        }
        0x031 => {
            let operands = alu::three(fields, file)?;
            let sources = operands.map(|operand| Source::decode(fields, operand));
            let dnz = fields.bit(76);
            let saturate = fields.bit(77);
            let single = fields.bit(78);
            // `.RELU` (bit 79) takes an enabling predicate at bits 87..91;
            // only `PT` is supported, and not with `.SAT` or the
            // single-precision result, whose rectified form is not
            // established.
            let clamp = if fields.bit(79) {
                fields.expect(87..91, 7)?;
                (!saturate && !single).then_some(Clamp::Rectify)?
            } else {
                Clamp::saturate(saturate)
            };
            fields.bit(80);
            fields.expect(85..86, 0)?;
            Kind::Arithmetic {
                opcode: Opcode::FusedMultiplyAddF32,
                sources,
                dnz,
                clamp,
                single,
            }
        }
        0x040 => {
            let [a, b] = alu::two(fields, file)?;
            let sources = [Source::decode(fields, a), Source::decode(fields, b)];
            fields.bit(80);
            // Single-precision, NaN-propagating, sign and bfloat16 forms are unsupported.
            fields.expect(78..79, 0)?;
            fields.expect(81..83, 0)?;
            fields.expect(85..86, 0)?;
            Kind::MinimumMaximum {
                sources,
                minimum: predicate(fields, 87, file),
            }
        }
        0x033 | 0x034 => {
            // B is a register, an immediate pair or a constant (forms 1..3).
            if !(1..=3).contains(&fields.get(9..12)) {
                return None;
            }
            // Bits 64..72 hold the comparison's own fields, not a register.
            let [a, b] = alu::pair(fields, file)?;
            let sources = [Source::decode(fields, a), Source::decode(fields, b)];
            fields.expect(65..66, 0)?;
            let combine = super::predicate::combine(fields.get(69..71))?;
            let option = fields.bit(71);
            let condition = fields.get(76..80) as u8;
            fields.bit(80);
            let accumulator = predicate(fields, 87, file);
            if base == 0x033 {
                // Comparison results are written as 1.0 per lane.
                if !option {
                    return None;
                }
                Kind::Set {
                    sources,
                    condition,
                    combine,
                    accumulator,
                }
            } else {
                Kind::SetPredicate {
                    sources,
                    condition,
                    combine,
                    both: option,
                    accumulator,
                    destinations: [
                        predicate_destination(fields, 81, file),
                        predicate_destination(fields, 84, file),
                    ],
                }
            }
        }
        _ => return None,
    };
    Some(Instruction { destination, kind })
}

impl Instruction {
    pub(super) fn lower(self, builder: &mut Builder) {
        let result = match self.kind {
            Kind::Arithmetic {
                opcode,
                sources,
                dnz,
                clamp,
                single,
            } => {
                let arity = if opcode == Opcode::FusedMultiplyAddF32 {
                    3
                } else {
                    2
                };
                let lanes: Vec<_> = sources[..arity]
                    .iter()
                    .map(|source| source.read(builder))
                    .collect();
                let small = dnz.then(|| {
                    [0, 1].map(|source| sources[source].zero_or_denormal(builder, lanes[source]))
                });
                let results: [Value; 2] = std::array::from_fn(|lane| {
                    let operands: Vec<_> = lanes.iter().map(|values| values[lane]).collect();
                    let addend = operands.get(2).copied();
                    let mut value = builder.emit(opcode, operands);
                    if let Some([a, b]) = small {
                        let if_zero = match addend {
                            Some(addend) => super::floating::zero_product_sum(builder, addend),
                            None => Value::Constant(0),
                        };
                        value = super::floating::zero_product(
                            builder,
                            [a[lane], b[lane]],
                            if_zero,
                            value,
                        );
                    }
                    clamp.apply(builder, value)
                });
                if single {
                    // The single-precision form keeps the low lane's result.
                    results[0]
                } else {
                    builder.binary(Opcode::PackF16, results[0], results[1])
                }
            }
            Kind::MinimumMaximum {
                sources: [a, b],
                minimum,
            } => {
                let condition = minimum.read(builder);
                let a = a.read(builder);
                let b = b.read(builder);
                let results: [Value; 2] = std::array::from_fn(|lane| {
                    let low = builder.binary(Opcode::MinimumF32, a[lane], b[lane]);
                    let high = builder.binary(Opcode::MaximumF32, a[lane], b[lane]);
                    builder.emit(Opcode::ConditionalSelect, [condition, low, high])
                });
                builder.binary(Opcode::PackF16, results[0], results[1])
            }
            Kind::Set {
                sources: [a, b],
                condition,
                combine,
                accumulator,
            } => {
                let a = a.read(builder);
                let b = b.read(builder);
                let accumulator = accumulator.read(builder);
                let results: [Value; 2] = std::array::from_fn(|lane| {
                    let result = compare(builder, condition, a[lane], b[lane], false);
                    let result = builder.binary(combine, result, accumulator);
                    builder.emit(
                        Opcode::ConditionalSelect,
                        [
                            result,
                            Value::Constant(super::floating::ONE),
                            Value::Constant(0),
                        ],
                    )
                });
                builder.binary(Opcode::PackF16, results[0], results[1])
            }
            Kind::SetPredicate {
                sources: [a, b],
                condition,
                combine,
                both,
                accumulator,
                destinations: [first, second],
            } => {
                let a = a.read(builder);
                let b = b.read(builder);
                let mut low = compare(builder, condition, a[0], b[0], false);
                let mut high = compare(builder, condition, a[1], b[1], false);
                if both {
                    low = builder.binary(Opcode::BitwiseAnd, low, high);
                    high = builder.unary(Opcode::BitwiseNot, low);
                }
                let accumulator = accumulator.read(builder);
                let low = builder.binary(combine, low, accumulator);
                let high = builder.binary(combine, high, accumulator);
                first.write(builder, low);
                second.write(builder, high);
                return;
            }
        };
        self.destination.write(builder, &[result]);
    }
}
