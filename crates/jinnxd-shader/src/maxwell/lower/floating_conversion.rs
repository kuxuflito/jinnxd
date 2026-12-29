use super::{constant_buffer, double, immediate20};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Half,
    Single,
    Double,
}

impl Format {
    fn decode(bits: u64) -> Option<Self> {
        match bits {
            1 => Some(Self::Half),
            2 => Some(Self::Single),
            3 => Some(Self::Double),
            _ => None,
        }
    }
}

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let word = instruction.word;
    let bit = |index: u32| word & (1u64 << index) != 0;
    match instruction.encoding {
        F2fR | F2fI | F2fC => {
            let (Some(source), Some(destination)) = (
                Format::decode((word >> 10) & 3),
                Format::decode((word >> 8) & 3),
            ) else {
                return false;
            };
            if matches!(
                (source, destination),
                (Format::Half, Format::Double) | (Format::Double, Format::Half)
            ) {
                return false;
            }
            let value = read_float(builder, instruction, source);
            let mut value = modify(builder, value, source, bit(49), bit(45));
            if source == destination {
                let mode = ((word >> 40) & 4) | ((word >> 39) & 3);
                if mode >= 4 {
                    value = round(builder, value, source, mode - 4);
                }
            } else if source == Format::Single && destination == Format::Double {
                value = builder.unary(Opcode::ConvertF32ToF64, value);
            } else if source == Format::Double && destination == Format::Single {
                value = builder.unary(Opcode::ConvertF64ToF32, value);
            }
            if bit(50) {
                let zero = float_constant(builder, destination, 0);
                let one = float_constant(builder, destination, 1.0f32.to_bits());
                value = builder.emit(
                    if destination == Format::Double {
                        Opcode::ClampF64
                    } else {
                        Opcode::ClampF32
                    },
                    [value, zero, one],
                );
            }
            write_float(builder, word as u8, destination, value);
        }
        F2iR | F2iI | F2iC => {
            let Some(source) = Format::decode((word >> 10) & 3) else {
                return false;
            };
            let destination = ((word >> 10) & 4) | ((word >> 8) & 3);
            if destination == 3 {
                builder
                    .warnings
                    .push("Unimplemented 64-bits F2I.".to_owned());
            }
            // U64/S64 destinations convert and write only one 32-bit word, as in the recorded
            // reference.
            let signed = matches!(destination, 5..=7);
            let value = read_float(builder, instruction, source);
            let value = modify(builder, value, source, bit(49), bit(45));
            let mut value = round(builder, value, source, (word >> 39) & 3);
            if !signed {
                let zero = float_constant(builder, source, 0);
                value = builder.binary(
                    if source == Format::Double {
                        Opcode::MaximumF64
                    } else {
                        Opcode::MaximumF32
                    },
                    value,
                    zero,
                );
            }
            value = builder.unary(
                match (source == Format::Double, signed) {
                    (false, false) => Opcode::ConvertF32ToU32,
                    (false, true) => Opcode::ConvertF32ToS32,
                    (true, false) => Opcode::ConvertF64ToU32,
                    (true, true) => Opcode::ConvertF64ToS32,
                },
                value,
            );
            if matches!(destination, 1 | 5) {
                value = builder.emit(
                    if signed {
                        Opcode::ClampS32
                    } else {
                        Opcode::ClampU32
                    },
                    [
                        value,
                        Value::Constant(if signed { (-32768i32) as u32 } else { 0 }),
                        Value::Constant(if signed { 32767 } else { 65535 }),
                    ],
                );
            }
            builder.copy(Value::gpr(word as u8), value);
        }
        I2fR | I2fI | I2fC => {
            let Some(destination) = Format::decode((word >> 8) & 3) else {
                return false;
            };
            let source = ((word >> 11) & 4) | ((word >> 10) & 3);
            let signed = source & 4 != 0;
            let mut value = super::source_b(instruction);
            if bit(49) {
                value = builder.unary(Opcode::AbsoluteS32, value);
            }
            if bit(45) {
                value = builder.unary(Opcode::Negate, value);
            }
            if source & 3 < 2 {
                value = builder.emit(
                    if signed {
                        Opcode::BitfieldExtractS32
                    } else {
                        Opcode::BitfieldExtractU32
                    },
                    [
                        value,
                        Value::Constant(((word >> 41) & 3) as u32 * 8),
                        Value::Constant(8 << (source & 3)),
                    ],
                );
            }
            // 64-bit integer formats consume a single source word, as in the recorded reference.
            value = builder.unary(
                match (destination == Format::Double, signed) {
                    (false, false) => Opcode::ConvertU32ToF32,
                    (false, true) => Opcode::ConvertS32ToF32,
                    (true, false) => Opcode::ConvertU32ToF64,
                    (true, true) => Opcode::ConvertS32ToF64,
                },
                value,
            );
            write_float(builder, word as u8, destination, value);
        }
        _ => return false,
    }
    true
}

fn read_float(builder: &mut Builder, instruction: DecodedInstruction, format: Format) -> Value {
    use Encoding::*;
    let word = instruction.word;
    let value = match instruction.encoding {
        F2fR | F2iR => {
            if format == Format::Double {
                return double::register(builder, (word >> 20) as u8);
            }
            Value::gpr((word >> 20) as u8)
        }
        F2fC | F2iC => {
            if format == Format::Double {
                return double::buffer(builder, word);
            }
            constant_buffer(word)
        }
        F2fI | F2iI => {
            let value = Value::Constant(immediate20(word) << 12);
            if format == Format::Double {
                return builder.binary(Opcode::PackF64, Value::Constant(0), value);
            }
            value
        }
        _ => unreachable!(),
    };
    if format == Format::Half {
        builder.unary(
            if word & (1 << 41) != 0 {
                Opcode::UnpackF16High
            } else {
                Opcode::UnpackF16Low
            },
            value,
        )
    } else {
        value
    }
}

fn modify(
    builder: &mut Builder,
    value: Value,
    format: Format,
    absolute: bool,
    negate: bool,
) -> Value {
    if format == Format::Double {
        double::modifier(builder, value, absolute, negate)
    } else {
        crate::float_ops::modifier(builder, value, absolute, negate)
    }
}

fn round(builder: &mut Builder, value: Value, format: Format, mode: u64) -> Value {
    let opcode = match (format == Format::Double, mode) {
        (false, 0) => Opcode::RoundF32,
        (false, 1) => Opcode::FloorF32,
        (false, 2) => Opcode::CeilF32,
        (false, 3) => Opcode::TruncateF32,
        (true, 0) => Opcode::RoundF64,
        (true, 1) => Opcode::FloorF64,
        (true, 2) => Opcode::CeilF64,
        (true, 3) => Opcode::TruncateF64,
        _ => unreachable!(),
    };
    builder.unary(opcode, value)
}

fn float_constant(builder: &mut Builder, format: Format, bits: u32) -> Value {
    if format == Format::Double {
        let bits = f64::from(f32::from_bits(bits)).to_bits();
        builder.binary(
            Opcode::PackF64,
            Value::Constant(bits as u32),
            Value::Constant((bits >> 32) as u32),
        )
    } else {
        Value::Constant(bits)
    }
}

fn write_float(builder: &mut Builder, index: u8, format: Format, value: Value) {
    match format {
        Format::Single => builder.copy(Value::gpr(index), value),
        Format::Half => {
            let value = builder.binary(Opcode::PackF16, value, Value::Constant(0));
            builder.copy(Value::gpr(index), value);
        }
        Format::Double => double::write_pair(builder, index, value),
    }
}
