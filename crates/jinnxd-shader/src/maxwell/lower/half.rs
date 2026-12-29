use super::constant_buffer;
use crate::float_ops::lanes;
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let encoding = instruction.encoding;
    if !matches!(
        encoding,
        Hadd2R
            | Hadd2I
            | Hadd2C
            | Hadd232i
            | Hmul2R
            | Hmul2I
            | Hmul2C
            | Hmul232i
            | Hfma2R
            | Hfma2I
            | Hfma2C
            | Hfma2Rc
            | Hfma232i
    ) {
        return false;
    }
    let word = instruction.word;
    let bit = |index: u32| word & (1u64 << index) != 0;
    let wide = matches!(encoding, Hadd232i | Hmul232i | Hfma232i);
    let fused = matches!(encoding, Hfma2R | Hfma2I | Hfma2C | Hfma2Rc | Hfma232i);
    let add = matches!(encoding, Hadd2R | Hadd2I | Hadd2C | Hadd232i);
    let register_b = matches!(encoding, Hadd2R | Hmul2R | Hfma2R);
    let immediate_b = matches!(encoding, Hadd2I | Hmul2I | Hfma2I);
    let a_swizzle = ((word
        >> if matches!(encoding, Hadd232i | Hmul232i) {
            53
        } else {
            47
        })
        & 3) as u8;
    let mut a = crate::float_ops::lanes(builder, Value::gpr((word >> 8) as u8), a_swizzle);
    let a_abs = !wide && !fused && bit(44);
    let a_neg = match encoding {
        Hadd232i => bit(56),
        Hadd2R | Hadd2I | Hadd2C | Hmul2I => bit(43),
        _ => false,
    };
    a = a.map(|value| crate::float_ops::modifier(builder, value, a_abs, a_neg));
    let mut b = if wide {
        crate::float_ops::lanes(builder, Value::Constant((word >> 20) as u32), 0)
    } else if immediate_b {
        immediate(builder, word)
    } else if register_b {
        lanes(
            builder,
            Value::gpr((word >> 20) as u8),
            ((word >> 28) & 3) as u8,
        )
    } else if encoding == Hfma2Rc {
        lanes(
            builder,
            Value::gpr((word >> 39) as u8),
            ((word >> 53) & 3) as u8,
        )
    } else {
        crate::float_ops::lanes(builder, constant_buffer(word), 1)
    };
    let b_abs = matches!(encoding, Hadd2R | Hmul2R) && bit(30)
        || matches!(encoding, Hadd2C | Hmul2C) && bit(54);
    let b_neg = match encoding {
        Hadd2R | Hmul2R | Hfma2R => bit(31),
        Hadd2C | Hfma2C | Hfma2Rc => bit(56),
        Hmul2C => bit(43),
        _ => false,
    };
    b = b.map(|value| crate::float_ops::modifier(builder, value, b_abs, b_neg));
    let c = if fused {
        let c = if encoding == Hfma232i {
            crate::float_ops::lanes(builder, Value::gpr(word as u8), 0)
        } else if encoding == Hfma2Rc {
            crate::float_ops::lanes(builder, constant_buffer(word), 1)
        } else {
            lanes(
                builder,
                Value::gpr((word >> 39) as u8),
                ((word >> if encoding == Hfma2R { 35 } else { 53 }) & 3) as u8,
            )
        };
        c.map(|value| {
            crate::float_ops::modifier(
                builder,
                value,
                false,
                bit(if encoding == Hfma2R { 30 } else { 51 }),
            )
        })
    } else {
        [Value::Undefined; 2]
    };
    let saturation = if encoding == Hfma232i {
        false
    } else {
        bit(if register_b { 32 } else { 52 })
    };
    let results = std::array::from_fn(|index| {
        let mut value = if fused {
            builder.emit(Opcode::FusedMultiplyAddF32, [a[index], b[index], c[index]])
        } else {
            builder.binary(
                if add {
                    Opcode::AddF32
                } else {
                    Opcode::MultiplyF32
                },
                a[index],
                b[index],
            )
        };
        if saturation {
            value = builder.emit(
                Opcode::ClampF32,
                [value, Value::Constant(0), Value::Constant(1f32.to_bits())],
            );
        }
        value
    });
    let format = if wide { 0 } else { ((word >> 49) & 3) as u8 };
    write_lanes(builder, word as u8, format, results);
    true
}

pub(super) fn immediate(builder: &mut Builder, word: u64) -> [Value; 2] {
    let low = (((word >> 20) & 0x3ff) as u32) << 6;
    let high = ((((word >> 47) & 0x200) | ((word >> 30) & 0x1ff)) as u32) << 22;
    crate::float_ops::lanes(builder, Value::Constant(low | high), 0)
}

fn write_lanes(builder: &mut Builder, index: u8, format: u8, [low, high]: [Value; 2]) {
    let result = match format {
        0 => builder.binary(Opcode::PackF16, low, high),
        1 => low,
        2 => {
            let high = builder.unary(Opcode::UnpackF16High, Value::gpr(index));
            builder.binary(Opcode::PackF16, low, high)
        }
        3 => {
            let low = builder.unary(Opcode::UnpackF16Low, Value::gpr(index));
            builder.binary(Opcode::PackF16, low, high)
        }
        _ => unreachable!(),
    };
    builder.copy(Value::gpr(index), result);
}
