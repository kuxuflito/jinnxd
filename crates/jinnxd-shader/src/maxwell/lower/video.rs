use super::{comparison, predicate};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    let word = instruction.word;
    if !matches!(
        instruction.encoding,
        Encoding::Vmad | Encoding::Vmnmx | Encoding::Vsetp
    ) {
        return false;
    }
    let a_select = (((word >> 45) & 8) | ((word >> 36) & 7)) as u8;
    let b_select = (((word >> 46) & 8) | ((word >> 28) & 7)) as u8;
    let a = extend(builder, Value::gpr((word >> 8) as u8), a_select);
    let b = if word & (1 << 50) != 0 {
        extend(builder, Value::gpr((word >> 20) as u8), b_select)
    } else {
        let immediate = ((word >> 20) & 0xffff) as u32;
        Value::Constant(if b_select & 8 != 0 {
            immediate as i16 as i32 as u32
        } else {
            immediate
        })
    };
    let signed_a = a_select & 8 != 0;
    let signed_b = b_select & 8 != 0;
    if instruction.encoding == Encoding::Vsetp {
        let result = if signed_a != signed_b && (a_select & 7 == 6 || b_select & 7 == 6) {
            // A mixed-sign comparison involving a 32-bit input is false, as in the recorded
            // reference.
            Value::Constant(0)
        } else {
            comparison::compare(
                builder,
                (((word >> 45) & 4) | ((word >> 43) & 3)) as u8,
                a,
                b,
                signed_a || signed_b,
                false,
            )
        };
        predicate::copy_pair(builder, word, result);
        return true;
    }
    let c = Value::gpr((word >> 39) as u8);
    let result = if instruction.encoding == Encoding::Vmad {
        multiply_add(builder, word, a, b, c, a_select, b_select)
    } else {
        minmax(builder, word, a, b, c, signed_a, signed_b)
    };
    builder.copy(Value::gpr(word as u8), result);
    // Video instructions leave condition codes unchanged, as in the recorded reference.
    true
}

fn extend(builder: &mut Builder, value: Value, selection: u8) -> Value {
    let (offset, count) = match selection & 7 {
        byte @ 0..=3 => (u32::from(byte) * 8, 8),
        half @ 4..=5 => (u32::from(half - 4) * 16, 16),
        _ => return value,
    };
    builder.emit(
        if selection & 8 != 0 {
            Opcode::BitfieldExtractS32
        } else {
            Opcode::BitfieldExtractU32
        },
        [value, Value::Constant(offset), Value::Constant(count)],
    )
}

fn add_carry(builder: &mut Builder, a: Value, b: Value) -> (Value, Value) {
    let result = builder.binary(Opcode::Add, a, b);
    let carry = builder.binary(Opcode::CompareLessU32, result, a);
    let carry = builder.unary(Opcode::Negate, carry);
    (result, carry)
}

fn multiply_add(
    builder: &mut Builder,
    word: u64,
    a: Value,
    b: Value,
    c: Value,
    a_select: u8,
    b_select: u8,
) -> Value {
    let mode = (word >> 53) & 3;
    let c = if mode == 1 {
        builder.unary(Opcode::Negate, c)
    } else {
        c
    };
    let mut low = builder.binary(Opcode::Multiply, a, b);
    let signed_a = a_select & 8 != 0;
    let signed_b = b_select & 8 != 0;
    let mut high = if signed_a == signed_b {
        builder.binary(
            if signed_a {
                Opcode::MultiplyHighS32
            } else {
                Opcode::MultiplyHighU32
            },
            a,
            b,
        )
    } else {
        let (signed, unsigned) = if signed_a { (a, b) } else { (b, a) };
        let sign = builder.binary(Opcode::ShiftRightS32, signed, Value::Constant(31));
        let adjustment = builder.binary(Opcode::Multiply, unsigned, sign);
        let high = builder.binary(Opcode::MultiplyHighU32, a, b);
        builder.binary(Opcode::Add, adjustment, high)
    };
    if mode == 2 {
        low = builder.unary(Opcode::BitwiseNot, low);
        high = builder.unary(Opcode::BitwiseNot, high);
        let carry;
        (low, carry) = add_carry(builder, low, Value::Constant(1));
        high = builder.binary(Opcode::Add, high, carry);
    }
    let carry;
    (low, carry) = add_carry(builder, low, c);
    high = builder.binary(Opcode::Add, high, carry);
    if mode == 3 {
        let carry;
        (low, carry) = add_carry(builder, low, Value::Constant(1));
        high = builder.binary(Opcode::Add, high, carry);
    }
    let signed = a_select == 14 || b_select == 14 || matches!(mode, 1 | 2);
    let shift = match (word >> 51) & 3 {
        1 => 7,
        2 => 15,
        _ => 0,
    };
    if shift != 0 {
        low = builder.binary(Opcode::ShiftRightU32, low, Value::Constant(shift));
        let shifted_high = builder.binary(Opcode::ShiftLeft, high, Value::Constant(32 - shift));
        low = builder.binary(Opcode::BitwiseOr, low, shifted_high);
        high = builder.binary(
            if signed {
                Opcode::ShiftRightS32
            } else {
                Opcode::ShiftRightU32
            },
            high,
            Value::Constant(shift),
        );
    }
    if word & (1 << 55) == 0 {
        return low;
    }
    let sign = builder.binary(Opcode::ShiftRightS32, high, Value::Constant(31));
    let (overflow, clamp) = if signed {
        let low_sign = builder.binary(Opcode::ShiftRightS32, low, Value::Constant(31));
        let overflow = builder.binary(Opcode::CompareNotEqual, high, low_sign);
        let clamp = builder.emit(
            Opcode::ConditionalSelect,
            [
                sign,
                Value::Constant(i32::MIN as u32),
                Value::Constant(i32::MAX as u32),
            ],
        );
        (overflow, clamp)
    } else {
        let overflow = builder.binary(Opcode::CompareNotEqual, high, Value::Constant(0));
        let clamp = builder.unary(Opcode::BitwiseNot, sign);
        (overflow, clamp)
    };
    builder.emit(Opcode::ConditionalSelect, [overflow, clamp, low])
}

fn minmax(
    builder: &mut Builder,
    word: u64,
    a: Value,
    b: Value,
    c: Value,
    signed_a: bool,
    signed_b: bool,
) -> Value {
    let maximum = word & (1 << 56) != 0;
    let mixed = signed_a != signed_b;
    let signed = if mixed { !maximum } else { signed_a };
    let opcode = match (maximum, signed) {
        (false, true) => Opcode::MinimumS32,
        (false, false) => Opcode::MinimumU32,
        (true, true) => Opcode::MaximumS32,
        (true, false) => Opcode::MaximumU32,
    };
    let mut result = builder.binary(opcode, a, b);
    if mixed {
        let unsigned = if signed_a { b } else { a };
        let above_int_max = builder.binary(Opcode::CompareLess, unsigned, Value::Constant(0));
        result = builder.emit(Opcode::ConditionalSelect, [above_int_max, unsigned, result]);
    }
    let signed_destination = word & (1 << 54) != 0;
    if word & (1 << 55) != 0 {
        if signed_destination && !signed {
            result = builder.binary(Opcode::MinimumU32, result, Value::Constant(i32::MAX as u32));
        } else if !signed_destination && signed {
            result = builder.binary(Opcode::MaximumS32, result, Value::Constant(0));
        }
    }
    match (word >> 51) & 7 {
        0..=3 => {
            let (offset, count) = match (word >> 51) & 7 {
                0 => (16, 16),
                1 => (0, 16),
                2 => (0, 8),
                _ => (16, 8),
            };
            builder.emit(
                Opcode::BitfieldInsert,
                [c, result, Value::Constant(offset), Value::Constant(count)],
            )
        }
        4 => builder.binary(Opcode::Add, result, c),
        operation @ 5..=6 => {
            let opcode = match (operation, signed_destination) {
                (5, true) => Opcode::MinimumS32,
                (5, false) => Opcode::MinimumU32,
                (6, true) => Opcode::MaximumS32,
                _ => Opcode::MaximumU32,
            };
            builder.binary(opcode, result, c)
        }
        _ => result,
    }
}
