//! Conversions between integer and floating-point formats and rounding to
//! integral values.
//!
//! Bits 75..77 hold the base-two logarithm of the destination size in bytes
//! and bits 84..86 that of the source. Float-to-integer conversion saturates
//! to the destination range and converts NaN to zero, as the PTX `cvt`
//! contract defines; host conversion of out-of-range values is undefined, so
//! lowering clamps first. An 8- or 16-bit result fills the 32-bit register
//! sign- or zero-extended, as `ptxas` 12.9 shows by storing `F2I.S16` and
//! `F2I.U16` results as 32-bit values without extending them.
use super::alu::{self, File};
use super::double;
use super::fields::Fields;
use super::integer::Destination;
use crate::float_ops::modifier;
use crate::ir::{Builder, Opcode, Value};

const HALF: u32 = 1;
const SINGLE: u32 = 2;
const DOUBLE: u32 = 3;

#[derive(Clone, Copy)]
pub(super) struct Instruction {
    destination: Destination,
    ftz: Option<bool>,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    FloatToFloat {
        source: Float,
        destination: u32,
    },
    FloatToInteger {
        source: Float,
        rounding: u32,
        signed: bool,
        /// The result's bits: 8, 16, 32 or 64.
        bits: u32,
    },
    IntegerToFloat {
        source: Value,
        /// The first bit of a narrower integer in the source.
        offset: u32,
        bits: u32,
        signed: bool,
        rounding: u32,
        destination: u32,
    },
    Integer64ToFloat {
        source: [Value; 2],
        signed: bool,
        rounding: u32,
        destination: u32,
    },
    Round {
        source: Float,
        rounding: u32,
    },
    PackHalves([Value; 2]),
    /// `F2IP`: two single-precision values converted to 8-bit integers,
    /// operand B in bits 0..8 and operand A in bits 8..16, above which a
    /// halfword of operand C fills bits 16..32. The places of A and C are
    /// inferred from `I2IP`, whose operands `F2IP` shares; no compiler output
    /// has a nonzero A or C.
    PackBytes {
        /// Operands B and A, from the low byte up.
        sources: [Value; 2],
        rounding: u32,
        signed: bool,
        /// `.RELU` makes negative results zero.
        relu: bool,
        merge: Value,
        /// `.H1` merges the high halfword of C rather than the low one.
        merge_high: bool,
    },
}

/// A single- or double-precision operand with its modifiers.
#[derive(Clone, Copy)]
enum Float {
    Single(Value, alu::Modifiers),
    Double(double::Source),
}

impl Float {
    fn decode(fields: &mut Fields, operand: alu::Operand, size: u32) -> Option<Self> {
        match size {
            SINGLE => {
                let modifiers = operand.float_modifiers(fields);
                Some(Self::Single(operand.value, modifiers))
            }
            DOUBLE => double::Source::decode(fields, operand).map(Self::Double),
            _ => None,
        }
    }

    fn is_double(&self) -> bool {
        matches!(self, Self::Double(_))
    }

    fn read(self, builder: &mut Builder) -> Value {
        match self {
            Self::Single(value, modifiers) => {
                modifier(builder, value, modifiers.absolute, modifiers.negate)
            }
            Self::Double(source) => source.read(builder),
        }
    }
}

pub(super) fn decode(base: u32, fields: &mut Fields) -> Option<Instruction> {
    let destination = Destination::decode(fields, File::Ordinary)?;
    let wide = matches!(base, 0x110..=0x113);
    let mut ftz = None;
    let kind = match base {
        0x104 | 0x110 => {
            let operand = alu::one(fields, File::Ordinary)?;
            let (target, source) = (fields.get(75..77), fields.get(84..86));
            if wide != (target == DOUBLE || source == DOUBLE) || target == source {
                return None;
            }
            // `F2F.F16.F64` would round twice through single precision.
            if source == DOUBLE && target != SINGLE {
                return None;
            }
            // Narrowing rounds to nearest even.
            fields.expect(78..80, 0)?;
            let flush = fields.bit(80);
            if source == SINGLE {
                ftz = Some(flush);
            }
            Kind::FloatToFloat {
                source: Float::decode(fields, operand, source)?,
                destination: target,
            }
        }
        0x105 | 0x111 => {
            let operand = alu::one(fields, File::Ordinary)?;
            let signed = fields.bit(72);
            let (target, source) = (fields.get(75..77), fields.get(84..86));
            if wide != (source == DOUBLE || target == DOUBLE) {
                return None;
            }
            // `.NTZ` converts NaN to zero, which the clamping below always yields.
            fields.bit(77);
            let rounding = fields.get(78..80);
            let flush = fields.bit(80);
            if source == SINGLE {
                ftz = Some(flush);
            }
            Kind::FloatToInteger {
                source: Float::decode(fields, operand, source)?,
                rounding,
                signed,
                bits: 8 << target,
            }
        }
        0x106 | 0x112 | 0x045 => {
            let operand = alu::one(fields, File::Ordinary)?;
            let signed = fields.bit(74);
            let (target, source) = (fields.get(75..77), fields.get(84..86));
            if wide != (target == DOUBLE || source == DOUBLE) || !matches!(target, SINGLE | DOUBLE)
            {
                return None;
            }
            // `I2FP` converts 32-bit integers only. `I2F` targeting `f64` admits
            // only round-to-nearest-even; `f32` targets support all four IEEE-754
            // rounding modes (`0 = RN, 1 = RM, 2 = RP, 3 = RZ`).
            let rounding = if base == 0x045 {
                if source != SINGLE {
                    return None;
                }
                fields.get(78..80);
                0
            } else if target == DOUBLE {
                fields.expect(78..80, 0)?;
                0
            } else {
                fields.get(78..80)
            };
            if source == DOUBLE {
                if operand.is_immediate() {
                    return None;
                }
                Kind::Integer64ToFloat {
                    source: double::words(operand)?,
                    signed,
                    rounding,
                    destination: target,
                }
            } else {
                // A register source of 8 or 16 bits selects its byte or
                // halfword with bits 60..62, as the reference implementations
                // read `I2F.U16 R2, R1.H1`.
                let bits = 8 << source;
                let part = if bits < 32 && matches!(operand.value, Value::Register(_)) {
                    fields.get(60..62)
                } else {
                    0
                };
                (part < 32 / bits).then_some(())?;
                Kind::IntegerToFloat {
                    source: operand.value,
                    offset: part * bits,
                    bits,
                    signed,
                    rounding,
                    destination: target,
                }
            }
        }
        0x107 | 0x113 => {
            let operand = alu::one(fields, File::Ordinary)?;
            let size = if wide { DOUBLE } else { SINGLE };
            fields.expect(75..77, size)?;
            fields.expect(84..86, size)?;
            let rounding = fields.get(78..80);
            let flush = fields.bit(80);
            if !wide {
                ftz = Some(flush);
            }
            Kind::Round {
                source: Float::decode(fields, operand, size)?,
                rounding,
            }
        }
        0x043 => {
            let [a, b, c] = alu::three(fields, File::Ordinary)?;
            let merge_high = fields.bit(72);
            // `.NTZ` converts NaN to zero. Without it NaN follows the shader
            // control's F2I NaN behaviour, whose default also passes zero;
            // the translation assumes the default, as for `F2I`.
            fields.bit(74);
            let relu = fields.bit(75);
            let signed = fields.bit(76);
            // Only 8-bit results exist, rounded to nearest even or toward zero.
            fields.expect(77..78, 0)?;
            let rounding = fields.get(78..80);
            if !matches!(rounding, 0 | 3) {
                return None;
            }
            Kind::PackBytes {
                sources: [b.value, a.value],
                rounding,
                signed,
                relu,
                merge: c.value,
                merge_high,
            }
        }
        0x03e => {
            let [a, b] = alu::two(fields, File::Ordinary)?;
            fields.expect(79..81, 0)?;
            Kind::PackHalves([b.value, a.value])
        }
        _ => return None,
    };
    if matches!(
        kind,
        Kind::FloatToFloat {
            destination: DOUBLE,
            ..
        } | Kind::FloatToInteger { bits: 64, .. }
            | Kind::IntegerToFloat {
                destination: DOUBLE,
                ..
            }
            | Kind::Integer64ToFloat {
                destination: DOUBLE,
                ..
            }
            | Kind::Round {
                source: Float::Double(_),
                ..
            }
    ) && !destination.is_aligned(2)
    {
        return None;
    }
    Some(Instruction {
        destination,
        ftz,
        kind,
    })
}

fn round(builder: &mut Builder, value: Value, rounding: u32, double: bool) -> Value {
    let opcode = match (rounding, double) {
        (0, false) => Opcode::RoundF32,
        (1, false) => Opcode::FloorF32,
        (2, false) => Opcode::CeilF32,
        (_, false) => Opcode::TruncateF32,
        (0, true) => Opcode::RoundF64,
        (1, true) => Opcode::FloorF64,
        (2, true) => Opcode::CeilF64,
        (_, true) => Opcode::TruncateF64,
    };
    builder.unary(opcode, value)
}

/// A double constant from the bits of a single-precision constant.
fn constant(builder: &mut Builder, value: f32, double: bool) -> Value {
    if !double {
        return Value::Constant(value.to_bits());
    }
    let bits = f64::from(value).to_bits();
    builder.binary(
        Opcode::PackF64,
        Value::Constant(bits as u32),
        Value::Constant((bits >> 32) as u32),
    )
}

/// Converts `value`, an integral float, to a `bits`-bit integer, clamped
/// to its range and extended to 32 bits.
fn to_integer(builder: &mut Builder, value: Value, signed: bool, bits: u32, double: bool) -> Value {
    // The bounds are powers of two, exact in either precision.
    let (low, high) = if signed {
        (-(2f32.powi(bits as i32 - 1)), 2f32.powi(bits as i32 - 1))
    } else {
        (0.0, 2f32.powi(bits as i32))
    };
    let (minimum, maximum) = if signed {
        ((-1i32 << (bits - 1)) as u32, (u32::MAX >> (33 - bits)))
    } else {
        (0, u32::MAX >> (32 - bits))
    };
    let (less, greater_equal, is_nan) = if double {
        (
            Opcode::CompareLessF64,
            Opcode::CompareGreaterOrEqualF64,
            Opcode::IsNanF64,
        )
    } else {
        (
            Opcode::CompareLessF32,
            Opcode::CompareGreaterOrEqualF32,
            Opcode::IsNanF32,
        )
    };
    let low_value = constant(builder, low, double);
    let high_value = constant(builder, high, double);
    let below = builder.binary(less, value, low_value);
    let above = builder.binary(greater_equal, value, high_value);
    let nan = builder.unary(is_nan, value);
    // Out-of-range host conversions yield undefined values, which the
    // selections below replace.
    let opcode = match (double, signed) {
        (false, false) => Opcode::ConvertF32ToU32,
        (false, true) => Opcode::ConvertF32ToS32,
        (true, false) => Opcode::ConvertF64ToU32,
        (true, true) => Opcode::ConvertF64ToS32,
    };
    let converted = builder.unary(opcode, value);
    let result = builder.emit(
        Opcode::ConditionalSelect,
        [below, Value::Constant(minimum), converted],
    );
    let result = builder.emit(
        Opcode::ConditionalSelect,
        [above, Value::Constant(maximum), result],
    );
    builder.emit(Opcode::ConditionalSelect, [nan, Value::Constant(0), result])
}

/// Converts `value`, an integral float, to a clamped 64-bit integer register pair `[low, high]`.
fn to_integer64(builder: &mut Builder, value: Value, signed: bool, double: bool) -> [Value; 2] {
    // 2^63 and 2^64 are powers of two, exact in both f32 and f64.
    const TWO_32: f32 = 4_294_967_296.0;
    const INV_TWO_32: f32 = 1.0 / TWO_32;
    const TWO_63: f32 = 9_223_372_036_854_775_808.0;
    const TWO_64: f32 = 18_446_744_073_709_551_616.0;

    let (low_bound, high_bound, min_words, max_words) = if signed {
        (-TWO_63, TWO_63, [0, 0x8000_0000], [u32::MAX, 0x7fff_ffff])
    } else {
        (0.0, TWO_64, [0, 0], [u32::MAX, u32::MAX])
    };
    let (less, greater_equal, is_nan, abs_op, mul_op, floor_op, neg_f_op, add_f_op, to_u32) =
        if double {
            (
                Opcode::CompareLessF64,
                Opcode::CompareGreaterOrEqualF64,
                Opcode::IsNanF64,
                Opcode::AbsoluteF64,
                Opcode::MultiplyF64,
                Opcode::FloorF64,
                Opcode::NegateF64,
                Opcode::AddF64,
                Opcode::ConvertF64ToU32,
            )
        } else {
            (
                Opcode::CompareLessF32,
                Opcode::CompareGreaterOrEqualF32,
                Opcode::IsNanF32,
                Opcode::AbsoluteF32,
                Opcode::MultiplyF32,
                Opcode::FloorF32,
                Opcode::NegateF32,
                Opcode::AddF32,
                Opcode::ConvertF32ToU32,
            )
        };

    let low_value = constant(builder, low_bound, double);
    let high_value = constant(builder, high_bound, double);
    let below = builder.binary(less, value, low_value);
    let above = builder.binary(greater_equal, value, high_value);
    let nan = builder.unary(is_nan, value);

    // Split |value| into exact high and low 32-bit unsigned parts.
    let mag = if signed {
        builder.unary(abs_op, value)
    } else {
        value
    };
    let inv_two32 = constant(builder, INV_TWO_32, double);
    let two32 = constant(builder, TWO_32, double);
    let scaled = builder.binary(mul_op, mag, inv_two32);
    let hi_f = builder.unary(floor_op, scaled);
    let hi_scaled = builder.binary(mul_op, hi_f, two32);
    let neg_hi_scaled = builder.unary(neg_f_op, hi_scaled);
    let lo_f = builder.binary(add_f_op, mag, neg_hi_scaled);
    let mut lo = builder.unary(to_u32, lo_f);
    let mut hi = builder.unary(to_u32, hi_f);

    if signed {
        let zero_f = constant(builder, 0.0, double);
        let negative = builder.binary(less, value, zero_f);
        let neg_lo = builder.unary(Opcode::Negate, lo);
        let nonzero_lo = builder.binary(Opcode::CompareNotEqual, lo, Value::Constant(0));
        let borrow = builder.emit(
            Opcode::ConditionalSelect,
            [nonzero_lo, Value::Constant(1), Value::Constant(0)],
        );
        let neg_hi_base = builder.unary(Opcode::Negate, hi);
        let neg_borrow = builder.unary(Opcode::Negate, borrow);
        let neg_hi = builder.binary(Opcode::Add, neg_hi_base, neg_borrow);
        lo = builder.emit(Opcode::ConditionalSelect, [negative, neg_lo, lo]);
        hi = builder.emit(Opcode::ConditionalSelect, [negative, neg_hi, hi]);
    }

    let clamp = |builder: &mut Builder, word: Value, min: u32, max: u32| {
        let word = builder.emit(
            Opcode::ConditionalSelect,
            [below, Value::Constant(min), word],
        );
        let word = builder.emit(
            Opcode::ConditionalSelect,
            [above, Value::Constant(max), word],
        );
        builder.emit(Opcode::ConditionalSelect, [nan, Value::Constant(0), word])
    };
    [
        clamp(builder, lo, min_words[0], max_words[0]),
        clamp(builder, hi, min_words[1], max_words[1]),
    ]
}

/// Rounds a non-negative exact `f64` magnitude to `f32` under IEEE-754 rounding
/// mode `rounding` (`0 = RN, 1 = RM, 2 = RP, 3 = RZ`), optionally negating when
/// `negative` holds (so `.RM`/`.RP` flip direction on negative values).
fn round_magnitude_f64_to_f32(
    builder: &mut Builder,
    exact_mag: Value,
    negative: Option<Value>,
    rounding: u32,
) -> Value {
    let result = builder.unary(Opcode::ConvertF64ToF32, exact_mag);
    let adjusted = if rounding == 0 {
        result
    } else {
        let roundtrip = builder.unary(Opcode::ConvertF32ToF64, result);
        let too_high = builder.binary(Opcode::CompareGreaterF64, roundtrip, exact_mag);
        let too_low = builder.binary(Opcode::CompareLessF64, roundtrip, exact_mag);
        let up = builder.binary(Opcode::Add, result, Value::Constant(1));
        let down = builder.binary(Opcode::Add, result, Value::Constant(u32::MAX));
        let round_down = builder.emit(Opcode::ConditionalSelect, [too_high, down, result]);
        let round_up = builder.emit(Opcode::ConditionalSelect, [too_low, up, result]);
        match rounding {
            // `.RM` (toward -inf): non-negative rounds down; negative rounds magnitude up.
            1 => match negative {
                Some(neg) => builder.emit(Opcode::ConditionalSelect, [neg, round_up, round_down]),
                None => round_down,
            },
            // `.RP` (toward +inf): non-negative rounds up; negative rounds magnitude down.
            2 => match negative {
                Some(neg) => builder.emit(Opcode::ConditionalSelect, [neg, round_down, round_up]),
                None => round_up,
            },
            // `.RZ` (toward 0): magnitude always rounds down.
            _ => round_down,
        }
    };
    if let Some(negative) = negative {
        let negated = builder.unary(Opcode::NegateF32, adjusted);
        builder.emit(Opcode::ConditionalSelect, [negative, negated, adjusted])
    } else {
        adjusted
    }
}

/// Converts a 64-bit integer register pair `[low, high]` to `f32` or `f64`
/// with exact IEEE-754 rounding (avoiding double rounding on `f32`).
fn from_integer64(
    builder: &mut Builder,
    [low, high]: [Value; 2],
    signed: bool,
    rounding: u32,
    target_double: bool,
) -> Value {
    const TWO_32: f32 = 4_294_967_296.0;
    let two32 = constant(builder, TWO_32, true);
    if target_double {
        let hi_op = if signed {
            Opcode::ConvertS32ToF64
        } else {
            Opcode::ConvertU32ToF64
        };
        let hi_f = builder.unary(hi_op, high);
        let hi_scaled = builder.binary(Opcode::MultiplyF64, hi_f, two32);
        let lo_f = builder.unary(Opcode::ConvertU32ToF64, low);
        return builder.binary(Opcode::AddF64, hi_scaled, lo_f);
    }

    let (negative, u_lo, u_hi) = if signed {
        let negative = builder.binary(Opcode::CompareLess, high, Value::Constant(0));
        let neg_lo = builder.unary(Opcode::Negate, low);
        let nonzero_lo = builder.binary(Opcode::CompareNotEqual, low, Value::Constant(0));
        let borrow = builder.emit(
            Opcode::ConditionalSelect,
            [nonzero_lo, Value::Constant(1), Value::Constant(0)],
        );
        let neg_hi_base = builder.unary(Opcode::Negate, high);
        let neg_borrow = builder.unary(Opcode::Negate, borrow);
        let neg_hi = builder.binary(Opcode::Add, neg_hi_base, neg_borrow);
        let u_lo = builder.emit(Opcode::ConditionalSelect, [negative, neg_lo, low]);
        let u_hi = builder.emit(Opcode::ConditionalSelect, [negative, neg_hi, high]);
        (Some(negative), u_lo, u_hi)
    } else {
        (None, low, high)
    };

    // Values >= 2^53 (u_hi >= 2^21) have their f32 round bit at bit >= 29;
    // folding low bits 0..11 into bit 11 preserves the f32 sticky bit while
    // keeping the intermediate f64 sum exact (<= 53 significant bits).
    let large = builder.binary(
        Opcode::CompareGreaterOrEqualU32,
        u_hi,
        Value::Constant(0x0020_0000),
    );
    let low_sticky_bits = builder.binary(Opcode::BitwiseAnd, u_lo, Value::Constant(0x7ff));
    let has_sticky = builder.binary(Opcode::CompareNotEqual, low_sticky_bits, Value::Constant(0));
    let sticky = builder.emit(
        Opcode::ConditionalSelect,
        [has_sticky, Value::Constant(0x800), Value::Constant(0)],
    );
    let cleared = builder.binary(Opcode::BitwiseAnd, u_lo, Value::Constant(!0x7ff));
    let folded_lo = builder.binary(Opcode::BitwiseOr, cleared, sticky);
    let adj_lo = builder.emit(Opcode::ConditionalSelect, [large, folded_lo, u_lo]);

    let hi_f = builder.unary(Opcode::ConvertU32ToF64, u_hi);
    let hi_scaled = builder.binary(Opcode::MultiplyF64, hi_f, two32);
    let lo_f = builder.unary(Opcode::ConvertU32ToF64, adj_lo);
    let exact_f64 = builder.binary(Opcode::AddF64, hi_scaled, lo_f);
    round_magnitude_f64_to_f32(builder, exact_f64, negative, rounding)
}

impl Instruction {
    pub(super) fn usage(&self) -> u32 {
        crate::Usage::float32_ftz(self.ftz)
    }

    pub(super) fn lower(self, builder: &mut Builder) {
        match self.kind {
            Kind::FloatToFloat {
                source,
                destination,
            } => {
                let double = source.is_double();
                let value = source.read(builder);
                match (double, destination) {
                    (true, SINGLE) => {
                        let value = builder.unary(Opcode::ConvertF64ToF32, value);
                        self.destination.write(builder, &[value]);
                    }
                    (false, DOUBLE) => {
                        let value = builder.unary(Opcode::ConvertF32ToF64, value);
                        double::write(builder, self.destination, value);
                    }
                    (false, HALF) => {
                        let value = super::half::pack_scalar(builder, value);
                        self.destination.write(builder, &[value]);
                    }
                    _ => unreachable!("other conversions are rejected at decode"),
                }
            }
            Kind::FloatToInteger {
                source,
                rounding,
                signed,
                bits,
            } => {
                let double = source.is_double();
                let value = source.read(builder);
                let value = round(builder, value, rounding, double);
                if bits == 64 {
                    let words = to_integer64(builder, value, signed, double);
                    self.destination.write(builder, &words);
                } else {
                    let value = to_integer(builder, value, signed, bits, double);
                    self.destination.write(builder, &[value]);
                }
            }
            Kind::IntegerToFloat {
                source,
                offset,
                bits,
                signed,
                rounding,
                destination,
            } => {
                let value = if bits < 32 {
                    builder.emit(
                        if signed {
                            Opcode::BitfieldExtractS32
                        } else {
                            Opcode::BitfieldExtractU32
                        },
                        [source, Value::Constant(offset), Value::Constant(bits)],
                    )
                } else {
                    source
                };
                if destination == DOUBLE {
                    let opcode = if signed {
                        Opcode::ConvertS32ToF64
                    } else {
                        Opcode::ConvertU32ToF64
                    };
                    let value = builder.unary(opcode, value);
                    double::write(builder, self.destination, value);
                } else if rounding != 0 {
                    let (negative, mag) = if signed {
                        let neg = builder.binary(Opcode::CompareLess, value, Value::Constant(0));
                        let negated = builder.unary(Opcode::Negate, value);
                        let mag = builder.emit(Opcode::ConditionalSelect, [neg, negated, value]);
                        (Some(neg), mag)
                    } else {
                        (None, value)
                    };
                    let exact_f64 = builder.unary(Opcode::ConvertU32ToF64, mag);
                    let value = round_magnitude_f64_to_f32(builder, exact_f64, negative, rounding);
                    self.destination.write(builder, &[value]);
                } else {
                    let opcode = if signed {
                        Opcode::ConvertS32ToF32
                    } else {
                        Opcode::ConvertU32ToF32
                    };
                    let value = builder.unary(opcode, value);
                    self.destination.write(builder, &[value]);
                }
            }
            Kind::Integer64ToFloat {
                source,
                signed,
                rounding,
                destination,
            } => {
                let target_double = destination == DOUBLE;
                let value = from_integer64(builder, source, signed, rounding, target_double);
                if target_double {
                    double::write(builder, self.destination, value);
                } else {
                    self.destination.write(builder, &[value]);
                }
            }
            Kind::Round { source, rounding } => {
                let double = source.is_double();
                let value = source.read(builder);
                let value = round(builder, value, rounding, double);
                if double {
                    double::write(builder, self.destination, value);
                } else {
                    self.destination.write(builder, &[value]);
                }
            }
            Kind::PackHalves([low, high]) => {
                let value = builder.binary(Opcode::PackF16, low, high);
                self.destination.write(builder, &[value]);
            }
            Kind::PackBytes {
                sources,
                rounding,
                signed,
                relu,
                merge,
                merge_high,
            } => {
                let mut packed = if merge_high {
                    builder.binary(Opcode::BitwiseAnd, merge, Value::Constant(0xffff_0000))
                } else {
                    builder.binary(Opcode::ShiftLeft, merge, Value::Constant(16))
                };
                for (index, source) in (0u32..).zip(sources) {
                    let value = round(builder, source, rounding, false);
                    let mut value = to_integer(builder, value, signed, 8, false);
                    // An unsigned result is never negative.
                    if relu && signed {
                        value = builder.binary(Opcode::MaximumS32, value, Value::Constant(0));
                    }
                    packed = builder.emit(
                        Opcode::BitfieldInsert,
                        [
                            packed,
                            value,
                            Value::Constant(index * 8),
                            Value::Constant(8),
                        ],
                    );
                }
                self.destination.write(builder, &[packed]);
            }
        }
    }
}
