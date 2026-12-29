use super::{constant_buffer, flag, source_b};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    if !matches!(
        instruction.encoding,
        FaddR
            | FaddI
            | FaddC
            | Fadd32i
            | FmulR
            | FmulI
            | FmulC
            | Fmul32i
            | FfmaR
            | FfmaI
            | FfmaC
            | FfmaRc
            | Ffma32i
            | FmnmxR
            | FmnmxI
            | FmnmxC
    ) {
        return false;
    }
    let word = instruction.word;
    let bit = |index: u32| word & (1u64 << index) != 0u64;
    let wide = matches!(instruction.encoding, Fadd32i | Fmul32i | Ffma32i);
    let mut a = Value::gpr((word >> 8) as u8);
    let mut b = source_b(instruction);
    let result = match instruction.encoding {
        FaddR | FaddI | FaddC | Fadd32i => {
            a = modifier(
                builder,
                a,
                bit(if wide { 54 } else { 46 }),
                bit(if wide { 56 } else { 48 }),
            );
            b = modifier(
                builder,
                b,
                bit(if wide { 57 } else { 49 }),
                bit(if wide { 53 } else { 45 }),
            );
            let result = builder.binary(Opcode::AddF32, a, b);
            saturate(builder, result, !wide && bit(50))
        }
        FmulR | FmulI | FmulC | Fmul32i => {
            b = modifier(builder, b, false, !wide && bit(48));
            let scale = if wide { 0 } else { (word >> 41) & 7 };
            if scale != 0 {
                let factor: f32 = match scale {
                    1 => 0.5,
                    2 => 0.25,
                    3 => 0.125,
                    4 => 8.0,
                    5 => 4.0,
                    6 => 2.0,
                    _ => {
                        builder
                            .warnings
                            .push("Invalid FP multiply scale \"7\".".to_owned());
                        1.0
                    }
                };
                // The scale applies to the first operand before the multiplication.
                a = builder.binary(Opcode::MultiplyF32, a, Value::Constant(factor.to_bits()));
            }
            let result = builder.binary(Opcode::MultiplyF32, a, b);
            saturate(builder, result, bit(if wide { 55 } else { 50 }))
        }
        FfmaR | FfmaI | FfmaC | FfmaRc | Ffma32i => {
            let c = match instruction.encoding {
                FfmaRc => constant_buffer(word),
                Ffma32i => Value::gpr(word as u8),
                _ => Value::gpr((word >> 39) as u8),
            };
            // The NegA encoding field negates the second multiplicand, as in the recorded
            // reference.
            b = modifier(builder, b, false, bit(if wide { 56 } else { 48 }));
            let c = modifier(builder, c, false, bit(if wide { 57 } else { 49 }));
            let result = builder.emit(Opcode::FusedMultiplyAddF32, [a, b, c]);
            saturate(builder, result, bit(if wide { 55 } else { 50 }))
        }
        FmnmxR | FmnmxI | FmnmxC => {
            let mut predicate = Value::predicate(((word >> 39) & 7) as u8);
            if bit(42) {
                predicate = builder.unary(Opcode::BitwiseNot, predicate);
            }
            a = modifier(builder, a, bit(46), bit(48));
            b = modifier(builder, b, bit(49), bit(45));
            let minimum = builder.binary(Opcode::MinimumF32, a, b);
            let maximum = builder.binary(Opcode::MaximumF32, a, b);
            builder.emit(Opcode::ConditionalSelect, [predicate, minimum, maximum])
        }
        _ => unreachable!(),
    };
    builder.copy(Value::gpr(word as u8), result);
    if bit(if wide { 52 } else { 47 }) {
        zn_flags(builder, result);
    }
    // The rounding, FTZ and FMZ fields are not applied, as in the recorded reference.
    true
}

use crate::float_ops::modifier;

pub(super) fn zn_flags(builder: &mut Builder, value: Value) {
    let zero = builder.binary(Opcode::CompareEqualF32, value, Value::Constant(0));
    builder.copy(flag(0), zero);
    let negative = builder.binary(Opcode::CompareLessF32, value, Value::Constant(0));
    builder.copy(flag(1), negative);
}

fn saturate(builder: &mut Builder, value: Value, enabled: bool) -> Value {
    if enabled {
        builder.emit(
            Opcode::ClampF32,
            [value, Value::Constant(0), Value::Constant(1f32.to_bits())],
        )
    } else {
        value
    }
}
