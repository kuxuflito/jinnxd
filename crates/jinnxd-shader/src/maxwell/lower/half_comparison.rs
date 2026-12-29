use super::{constant_buffer, half, predicate};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    let encoding = instruction.encoding;
    if !matches!(
        encoding,
        Hset2R | Hset2I | Hset2C | Hsetp2R | Hsetp2I | Hsetp2C
    ) {
        return false;
    }
    let word = instruction.word;
    let bit = |index: u32| word & (1u64 << index) != 0;
    let paired = matches!(encoding, Hsetp2R | Hsetp2I | Hsetp2C);
    let register = matches!(encoding, Hset2R | Hsetp2R);
    let a = crate::float_ops::lanes(
        builder,
        Value::gpr((word >> 8) as u8),
        ((word >> 47) & 3) as u8,
    );
    let a = a.map(|value| crate::float_ops::modifier(builder, value, bit(44), bit(43)));
    let b = if register {
        crate::float_ops::lanes(
            builder,
            Value::gpr((word >> 20) as u8),
            ((word >> 28) & 3) as u8,
        )
    } else if matches!(encoding, Hset2I | Hsetp2I) {
        half::immediate(builder, word)
    } else {
        crate::float_ops::lanes(builder, constant_buffer(word), 1)
    };
    let b_abs = register && bit(30) || encoding == Hsetp2C && bit(54);
    let b_neg = if register {
        bit(31)
    } else {
        matches!(encoding, Hset2C | Hsetp2C) && bit(56)
    };
    let b = b.map(|value| crate::float_ops::modifier(builder, value, b_abs, b_neg));
    let condition = ((word >> if register { 35 } else { 49 }) & 15) as u8;
    let mut low = crate::float_ops::compare(builder, condition, a[0], b[0], false);
    let mut high = crate::float_ops::compare(builder, condition, a[1], b[1], false);
    let option = bit(if register { 49 } else { 53 });
    if paired && option {
        low = builder.binary(Opcode::BitwiseAnd, low, high);
        high = builder.unary(Opcode::BitwiseNot, low);
    }
    let predicate = predicate::predicate(builder, ((word >> 39) & 7) as u8, bit(42));
    low = predicate::logic(builder, (word >> 45) & 3, low, predicate);
    high = predicate::logic(builder, (word >> 45) & 3, high, predicate);
    if paired {
        builder.copy(Value::predicate(((word >> 3) & 7) as u8), low);
        builder.copy(Value::predicate((word & 7) as u8), high);
    } else {
        let result = if option {
            let low = builder.emit(
                Opcode::ConditionalSelect,
                [low, Value::Constant(1f32.to_bits()), Value::Constant(0)],
            );
            let high = builder.emit(
                Opcode::ConditionalSelect,
                [high, Value::Constant(1f32.to_bits()), Value::Constant(0)],
            );
            builder.binary(Opcode::PackF16, low, high)
        } else {
            let low = builder.binary(Opcode::BitwiseAnd, low, Value::Constant(0xffff));
            let high = builder.binary(Opcode::ShiftLeft, high, Value::Constant(16));
            builder.binary(Opcode::BitwiseOr, low, high)
        };
        builder.copy(Value::gpr(word as u8), result);
    }
    true
}
