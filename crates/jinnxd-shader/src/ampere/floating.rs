//! Single-precision arithmetic, comparisons and selections. Multifunction
//! operations also accept scalar half-precision operands.
//!
//! Arithmetic rounds to nearest even whatever its rounding field selects; the
//! host has no per-instruction rounding for arithmetic, and the directed
//! forms differ from it by at most one unit in the last place. The compiler
//! emits them for range reduction ahead of `MUFU`, where that difference is
//! below the multifunction unit's own error. Denormal flushing (`.FTZ`) is
//! recorded per stage and applied through the entry point's float-control
//! execution mode when the stage's instructions agree on one. The zero-product
//! rule (`.DNZ`) makes the product positive zero when a multiplicand is zero or
//! denormal, whatever the other multiplicand is.
use super::alu::{self, File, Modifiers, Operand};
use super::fields::{Fields, Predicate, PredicateDestination};
use super::integer::{Destination, predicate, predicate_destination};
use crate::float_ops::{compare, modifier, whole_revolutions};
use crate::ir::{Builder, Opcode, Value};

/// 1.0 in single precision.
pub(super) const ONE: u32 = 0x3f80_0000;
const TWO_PI: u32 = 0x40c9_0fdb;
/// The sign bit of a single-precision value.
pub(super) const F32_SIGN: u32 = 1 << 31;
/// The exponent bits of a single-precision value.
const F32_EXPONENT: u32 = 0x7f80_0000;

#[derive(Clone, Copy)]
pub(super) struct Instruction {
    destination: Destination,
    ftz: Option<bool>,
    kind: Kind,
}

#[derive(Clone, Copy)]
struct Source {
    value: Value,
    modifiers: Modifiers,
}

impl Source {
    fn decode(fields: &mut Fields, operand: Operand) -> Self {
        Self {
            value: operand.value,
            modifiers: operand.float_modifiers(fields),
        }
    }

    fn read(self, builder: &mut Builder) -> Value {
        modifier(
            builder,
            self.value,
            self.modifiers.absolute,
            self.modifiers.negate,
        )
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Binary {
        opcode: Opcode,
        sources: [Source; 2],
        /// `FMUL`'s power-of-two product scale, as `f32` bits; none for 1.
        scale: Option<u32>,
        /// `.DNZ`, see [`zero_product`].
        dnz: bool,
        saturate: bool,
    },
    FusedMultiplyAdd {
        sources: [Source; 3],
        dnz: bool,
        saturate: bool,
    },
    MinimumMaximum {
        sources: [Source; 2],
        minimum: Predicate,
    },
    /// `FSEL`, which applies its operands' negation and absolute value
    /// before it selects, as the reference implementations do.
    Select {
        sources: [Source; 2],
        condition: Predicate,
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
        accumulator: Predicate,
        destinations: [PredicateDestination; 2],
    },
    Multifunction {
        operation: u32,
        source: Source,
        unpack: Option<Opcode>,
    },
    SwizzleAdd {
        sources: [Value; 2],
        lanes: u32,
    },
}

/// The rounding field of an arithmetic instruction. The host rounds every
/// result to nearest even, so the field is read and not applied.
fn rounding(fields: &mut Fields, start: u32) {
    fields.get(start..start + 2);
}

/// `FMUL`'s scale field (bits 84..87): the product is multiplied by
/// 2^(field - 4), from `.D8` (1) to `.M8` (7); 4 leaves it unscaled and 0
/// is invalid.
fn product_scale(field: u32) -> Option<Option<u32>> {
    match field {
        4 => Some(None),
        1..=7 => Some(Some((2f32).powi(field as i32 - 4).to_bits())),
        _ => None,
    }
}

pub(super) fn decode(base: u32, fields: &mut Fields) -> Option<Instruction> {
    let file = File::Ordinary;
    // Predicate comparisons leave the destination field clear.
    let destination = if base == 0x00b {
        Destination::ordinary(255)
    } else {
        Destination::decode(fields, file)?
    };
    let (ftz, kind) = match base {
        0x020 | 0x021 => {
            let [a, b] = alu::two(fields, file)?;
            let sources = [Source::decode(fields, a), Source::decode(fields, b)];
            let (dnz, scale) = if base == 0x020 {
                (fields.bit(76), product_scale(fields.get(84..87))?)
            } else {
                (false, None)
            };
            let saturate = fields.bit(77);
            rounding(fields, 78);
            let ftz = fields.bit(80);
            (
                Some(ftz),
                Kind::Binary {
                    opcode: if base == 0x020 {
                        Opcode::MultiplyF32
                    } else {
                        Opcode::AddF32
                    },
                    sources,
                    scale,
                    dnz,
                    saturate,
                },
            )
        }
        0x023 => {
            let operands = alu::three(fields, file)?;
            let sources = operands.map(|operand| Source::decode(fields, operand));
            let dnz = fields.bit(76);
            let saturate = fields.bit(77);
            rounding(fields, 78);
            let ftz = fields.bit(80);
            (
                Some(ftz),
                Kind::FusedMultiplyAdd {
                    sources,
                    dnz,
                    saturate,
                },
            )
        }
        0x009 => {
            let [a, b] = alu::two(fields, file)?;
            let sources = [Source::decode(fields, a), Source::decode(fields, b)];
            let ftz = fields.bit(80);
            (
                Some(ftz),
                Kind::MinimumMaximum {
                    sources,
                    minimum: predicate(fields, 87, file),
                },
            )
        }
        0x008 => {
            let [a, b] = alu::two(fields, file)?;
            (
                None,
                Kind::Select {
                    sources: [Source::decode(fields, a), Source::decode(fields, b)],
                    condition: predicate(fields, 87, file),
                },
            )
        }
        0x00a => {
            let [a, b] = alu::two(fields, file)?;
            let sources = [Source::decode(fields, a), Source::decode(fields, b)];
            let combine = super::predicate::combine(fields.get(74..76))?;
            let condition = fields.get(76..80) as u8;
            let ftz = fields.bit(80);
            (
                Some(ftz),
                Kind::Set {
                    sources,
                    condition,
                    combine,
                    accumulator: predicate(fields, 87, file),
                },
            )
        }
        0x00b => {
            let [a, b] = alu::two(fields, file)?;
            let sources = [Source::decode(fields, a), Source::decode(fields, b)];
            let combine = super::predicate::combine(fields.get(74..76))?;
            let condition = fields.get(76..80) as u8;
            let ftz = fields.bit(80);
            (
                Some(ftz),
                Kind::SetPredicate {
                    sources,
                    condition,
                    combine,
                    accumulator: predicate(fields, 87, file),
                    destinations: [
                        predicate_destination(fields, 81, file),
                        predicate_destination(fields, 84, file),
                    ],
                },
            )
        }
        0x108 => {
            let operand = alu::one(fields, file)?;
            let source = Source::decode(fields, operand);
            let half = fields.bit(73);
            let operation = fields.get(74..80);
            // A half-precision operand (bit 73) is known only for `EX2` and
            // `LG2` in the register form, whose bit 60 selects the half.
            let unpack = match (half, operation) {
                (false, 0..=5 | 8) => None,
                (true, 2 | 3) if fields.get(9..12) == 1 => Some(if fields.bit(60) {
                    Opcode::UnpackF16High
                } else {
                    Opcode::UnpackF16Low
                }),
                _ => return None,
            };
            (
                None,
                Kind::Multifunction {
                    operation,
                    source,
                    unpack,
                },
            )
        }
        0x022 => {
            fields.expect(9..12, 4)?;
            let sources = [fields.gpr_value(24), fields.gpr_value(64)];
            let packed = fields.get(32..40);
            // The derivative mode bit is a scheduling hint.
            fields.bit(77);
            rounding(fields, 78);
            let ftz = fields.bit(80);
            // Lane zero's operation is in the highest bits; the IR places it
            // lowest. Ampere numbers the two subtractions the other way round
            // from Maxwell, whose numbering the IR uses.
            let lanes = (0..4).fold(0, |lanes, lane| {
                let operation = match (packed >> (6 - 2 * lane)) & 3 {
                    1 => 2,
                    2 => 1,
                    other => other,
                };
                lanes | (operation << (2 * lane))
            });
            (Some(ftz), Kind::SwizzleAdd { sources, lanes })
        }
        _ => return None,
    };
    Some(Instruction {
        destination,
        ftz,
        kind,
    })
}

/// Whether a single-precision value is zero or denormal. The test reads the exponent bits, so
/// it does not depend on the host's float controls.
pub(super) fn zero_or_denormal(builder: &mut Builder, value: Value) -> Value {
    let exponent = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(F32_EXPONENT));
    builder.binary(Opcode::CompareEqual, exponent, Value::Constant(0))
}

/// `.DNZ`: `result` with the product taken as positive zero when a multiplicand is zero or
/// denormal, infinity and NaN in the other multiplicand included. `zero_multiplicands` holds
/// that test for each multiplicand and `if_zero` is the result for a positive zero product.
pub(super) fn zero_product(
    builder: &mut Builder,
    zero_multiplicands: [Value; 2],
    if_zero: Value,
    result: Value,
) -> Value {
    let zero = builder.binary(
        Opcode::BitwiseOr,
        zero_multiplicands[0],
        zero_multiplicands[1],
    );
    builder.emit(Opcode::ConditionalSelect, [zero, if_zero, result])
}

/// A fused multiply-add's result for a positive zero product.
pub(super) fn zero_product_sum(builder: &mut Builder, addend: Value) -> Value {
    builder.binary(Opcode::AddF32, Value::Constant(0), addend)
}

/// Clamps to [0, 1] when `.SAT` is set.
pub(super) fn saturate(builder: &mut Builder, value: Value, enabled: bool) -> Value {
    if enabled {
        builder.emit(
            Opcode::ClampF32,
            [value, Value::Constant(0), Value::Constant(ONE)],
        )
    } else {
        value
    }
}

impl Instruction {
    pub(super) fn usage(&self) -> u32 {
        crate::Usage::float32_ftz(self.ftz)
    }

    pub(super) fn lower(self, builder: &mut Builder) {
        let result = match self.kind {
            Kind::Binary {
                opcode,
                sources: [a, b],
                scale,
                dnz,
                saturate: enabled,
            } => {
                let a = a.read(builder);
                let scaled = match scale {
                    // Scaling a multiplicand by a power of two gives the
                    // scaled product, except where an intermediate value
                    // overflows or is denormal.
                    Some(factor) => builder.binary(Opcode::MultiplyF32, a, Value::Constant(factor)),
                    None => a,
                };
                let b = b.read(builder);
                let mut result = builder.binary(opcode, scaled, b);
                if dnz {
                    let zero = [a, b].map(|value| zero_or_denormal(builder, value));
                    result = zero_product(builder, zero, Value::Constant(0), result);
                }
                saturate(builder, result, enabled)
            }
            Kind::FusedMultiplyAdd {
                sources,
                dnz,
                saturate: enabled,
            } => {
                let sources = sources.map(|source| source.read(builder));
                let mut result = builder.emit(Opcode::FusedMultiplyAddF32, sources);
                if dnz {
                    let zero =
                        [sources[0], sources[1]].map(|value| zero_or_denormal(builder, value));
                    let sum = zero_product_sum(builder, sources[2]);
                    result = zero_product(builder, zero, sum, result);
                }
                saturate(builder, result, enabled)
            }
            Kind::MinimumMaximum {
                sources: [a, b],
                minimum,
            } => {
                let condition = minimum.read(builder);
                let a = a.read(builder);
                let b = b.read(builder);
                let low = builder.binary(Opcode::MinimumF32, a, b);
                let high = builder.binary(Opcode::MaximumF32, a, b);
                builder.emit(Opcode::ConditionalSelect, [condition, low, high])
            }
            Kind::Select {
                sources: [a, b],
                condition,
            } => {
                let condition = condition.read(builder);
                let a = a.read(builder);
                let b = b.read(builder);
                builder.emit(Opcode::ConditionalSelect, [condition, a, b])
            }
            Kind::Set {
                sources: [a, b],
                condition,
                combine,
                accumulator,
            } => {
                let a = a.read(builder);
                let b = b.read(builder);
                let result = compare(builder, condition, a, b, false);
                let accumulator = accumulator.read(builder);
                let result = builder.binary(combine, result, accumulator);
                // The Boolean result is written as 1.0 or 0.0.
                builder.emit(
                    Opcode::ConditionalSelect,
                    [result, Value::Constant(ONE), Value::Constant(0)],
                )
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
                let result = compare(builder, condition, a, b, false);
                write_pair(builder, result, combine, accumulator, destinations);
                return;
            }
            Kind::Multifunction {
                operation,
                source,
                unpack,
            } => {
                let value =
                    unpack.map_or(source.value, |opcode| builder.unary(opcode, source.value));
                let source = Source { value, ..source }.read(builder);
                let result = match operation {
                    // Sine and cosine take their argument in revolutions.
                    0 | 1 => {
                        let revolution = reduce_revolutions(builder, source);
                        let radians = builder.binary(
                            Opcode::MultiplyF32,
                            revolution,
                            Value::Constant(TWO_PI),
                        );
                        builder.unary(
                            if operation == 0 {
                                Opcode::CosineF32
                            } else {
                                Opcode::SineF32
                            },
                            radians,
                        )
                    }
                    2 => builder.unary(Opcode::ExponentB2F32, source),
                    3 => builder.unary(Opcode::LogarithmB2F32, source),
                    4 => builder.binary(Opcode::DivideF32, Value::Constant(ONE), source),
                    5 => builder.unary(Opcode::ReciprocalSquareRootF32, source),
                    _ => builder.unary(Opcode::SquareRootF32, source),
                };
                if unpack.is_some() {
                    super::half::pack_scalar(builder, result)
                } else {
                    result
                }
            }
            Kind::SwizzleAdd {
                sources: [a, b],
                lanes,
            } => builder.emit(Opcode::SwizzleAdd, [a, b, Value::Constant(lanes)]),
        };
        self.destination.write(builder, &[result]);
    }
}

/// The angle in -0.5..=0.5 revolutions that equals `revolutions`, exactly.
///
/// Vulkan specifies the precision of sine and cosine only from -pi to pi. An
/// Intel Arc B390 returns unrelated values past about 100,000 radians, and
/// games take pseudorandom directions from hashes larger than that.
fn reduce_revolutions(builder: &mut Builder, revolutions: Value) -> Value {
    let whole = whole_revolutions(builder, revolutions);
    let whole = builder.unary(Opcode::NegateF32, whole);
    builder.binary(Opcode::AddF32, revolutions, whole)
}

/// The first predicate receives the comparison combined with the
/// accumulator; the second receives its complement combined the same way.
pub(super) fn write_pair(
    builder: &mut Builder,
    result: Value,
    combine: Opcode,
    accumulator: Predicate,
    [first, second]: [PredicateDestination; 2],
) {
    let accumulator = accumulator.read(builder);
    let primary = builder.binary(combine, result, accumulator);
    let secondary = (second.index != 7).then(|| {
        let complement = builder.unary(Opcode::BitwiseNot, result);
        builder.binary(combine, complement, accumulator)
    });
    first.write(builder, primary);
    if let Some(secondary) = secondary {
        second.write(builder, secondary);
    }
}
