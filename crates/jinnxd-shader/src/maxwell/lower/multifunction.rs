use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    let word = instruction.word;
    let bit = |index: u32| word & (1u64 << index) != 0;
    let result = match instruction.encoding {
        Encoding::RroR | Encoding::RroI | Encoding::RroC => {
            // Sine and cosine reduce the angle themselves, so this only applies the modifiers.
            crate::float_ops::modifier(builder, super::source_b(instruction), bit(49), bit(45))
        }
        Encoding::Mufu => {
            let mut value = crate::float_ops::modifier(
                builder,
                Value::gpr((word >> 8) as u8),
                bit(46),
                bit(48),
            );
            value = match (word >> 20) & 15 {
                0 => {
                    let angle = reduce_radians(builder, value);
                    builder.unary(Opcode::CosineF32, angle)
                }
                1 => {
                    let angle = reduce_radians(builder, value);
                    builder.unary(Opcode::SineF32, angle)
                }
                2 => builder.unary(Opcode::ExponentB2F32, value),
                3 => builder.unary(Opcode::LogarithmB2F32, value),
                4 => builder.binary(Opcode::DivideF32, Value::Constant(1f32.to_bits()), value),
                5 => builder.unary(Opcode::ReciprocalSquareRootF32, value),
                operation @ (6 | 7) => {
                    let value = builder.binary(Opcode::PackF64, Value::Constant(0), value);
                    let value = if operation == 6 {
                        let one = builder.binary(
                            Opcode::PackF64,
                            Value::Constant(0),
                            Value::Constant(0x3ff0_0000),
                        );
                        builder.binary(Opcode::DivideF64, one, value)
                    } else {
                        builder.unary(Opcode::ReciprocalSquareRootF64, value)
                    };
                    builder.unary(Opcode::UnpackF64High, value)
                }
                8 => builder.unary(Opcode::SquareRootF32, value),
                operation => {
                    builder
                        .warnings
                        .push(format!("Invalid MUFU operation \"{operation}\"."));
                    value
                }
            };
            if bit(50) {
                value = builder.emit(
                    Opcode::ClampF32,
                    [value, Value::Constant(0), Value::Constant(1f32.to_bits())],
                );
            }
            value
        }
        _ => return false,
    };
    builder.copy(Value::gpr(word as u8), result);
    true
}

/// The angle from -pi to pi that `radians` points in; an angle already within
/// that range stays as it is.
///
/// Vulkan specifies the precision of sine and cosine only in that range, and an
/// Intel Arc B390 returns unrelated values past about 100,000 radians.
///
/// Rounding takes the result past pi by an amount that grows with `radians`: up
/// to 0.25 at 4 million, where neighbouring inputs are already 0.25 apart, and
/// without a useful limit past some ten million.
fn reduce_radians(builder: &mut Builder, radians: Value) -> Value {
    let revolutions = builder.binary(
        Opcode::MultiplyF32,
        radians,
        Value::Constant(std::f32::consts::TAU.recip().to_bits()),
    );
    let whole = crate::float_ops::whole_revolutions(builder, revolutions);
    builder.emit(
        Opcode::FusedMultiplyAddF32,
        [
            whole,
            Value::Constant((-std::f32::consts::TAU).to_bits()),
            radians,
        ],
    )
}
