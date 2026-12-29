use super::{add_flags, constant_buffer, flag, source_b};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    if !matches!(instruction.encoding, XmadR | XmadI | XmadC | XmadRc) {
        return false;
    }
    let word = instruction.word;
    let constant_form = matches!(instruction.encoding, XmadC | XmadRc);
    let mode = (word >> 50) & if constant_form { 3 } else { 7 };
    let mut a = Value::gpr((word >> 8) as u8);
    let mut b = source_b(instruction);
    let mut c = if instruction.encoding == XmadRc {
        constant_buffer(word)
    } else {
        Value::gpr((word >> 39) as u8)
    };
    let unmodified_b = b;
    a = extend(builder, a, word & (1 << 53) != 0, word & (1 << 48) != 0);
    let high_b = if instruction.encoding == XmadI {
        false
    } else {
        word & (1 << if constant_form { 52 } else { 35 }) != 0
    };
    b = extend(builder, b, high_b, word & (1 << 49) != 0);
    let mut result = builder.binary(Opcode::Multiply, a, b);
    let product_shift =
        instruction.encoding != XmadRc && word & (1 << if constant_form { 55 } else { 36 }) != 0;
    if product_shift {
        result = builder.binary(Opcode::ShiftLeft, result, Value::Constant(16));
    }
    c = match mode {
        0 => c,
        1 => extend(builder, c, false, false),
        2 => extend(builder, c, true, false),
        3 => {
            let sign_a = builder.binary(Opcode::ShiftRightU32, a, Value::Constant(31));
            let sign_a = builder.binary(Opcode::ShiftLeft, sign_a, Value::Constant(16));
            let sign_b = builder.binary(Opcode::ShiftRightU32, b, Value::Constant(31));
            let sign_b = builder.binary(Opcode::ShiftLeft, sign_b, Value::Constant(16));
            let adjustment = builder.binary(Opcode::Add, sign_a, sign_b);
            builder.binary(Opcode::Subtract, c, adjustment)
        }
        4 => {
            let high_b = builder.binary(Opcode::ShiftLeft, unmodified_b, Value::Constant(16));
            builder.binary(Opcode::Add, c, high_b)
        }
        _ => {
            builder
                .warnings
                .push(format!("Invalid XMAD mode \"{mode}\"."));
            return true;
        }
    };
    let product = result;
    let extended = word & (1 << if constant_form { 54 } else { 38 }) != 0;
    if extended {
        // The extended form adds the carry flag instead of C, as in the recorded reference.
        let carry = builder.binary(Opcode::BitwiseAnd, flag(2), Value::Constant(1));
        result = builder.binary(Opcode::Add, result, carry);
    } else {
        result = builder.binary(Opcode::Add, result, c);
    }
    if word & (1 << 47) != 0 {
        add_flags(builder, result, product, c, extended);
    }
    let merge =
        instruction.encoding != XmadRc && word & (1 << if constant_form { 56 } else { 37 }) != 0;
    if merge {
        result = builder.binary(Opcode::BitwiseAnd, result, Value::Constant(0xffff));
        let high_b = builder.binary(Opcode::ShiftLeft, unmodified_b, Value::Constant(16));
        result = builder.binary(Opcode::BitwiseOr, result, high_b);
    }
    builder.copy(Value::gpr(word as u8), result);
    true
}

fn extend(builder: &mut Builder, value: Value, high: bool, signed: bool) -> Value {
    match (signed, high) {
        (true, true) => builder.binary(Opcode::ShiftRightS32, value, Value::Constant(16)),
        (true, false) => builder.emit(
            Opcode::BitfieldExtractS32,
            [value, Value::Constant(0), Value::Constant(16)],
        ),
        (false, true) => builder.binary(Opcode::ShiftRightU32, value, Value::Constant(16)),
        (false, false) => builder.binary(Opcode::BitwiseAnd, value, Value::Constant(0xffff)),
    }
}
