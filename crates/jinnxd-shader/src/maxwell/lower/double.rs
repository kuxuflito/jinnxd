use super::{constant_buffer, flag, immediate20};
use crate::ir::{Builder, Opcode, Value};
use crate::maxwell::{DecodedInstruction, Encoding};

pub(super) fn lower(builder: &mut Builder, instruction: DecodedInstruction) -> bool {
    use Encoding::*;
    if !matches!(
        instruction.encoding,
        DaddR
            | DaddI
            | DaddC
            | DmulR
            | DmulI
            | DmulC
            | DfmaR
            | DfmaI
            | DfmaC
            | DfmaRc
            | DmnmxR
            | DmnmxI
            | DmnmxC
    ) {
        return false;
    }
    let word = instruction.word;
    let bit = |index: u32| word & (1u64 << index) != 0u64;
    let a = register(builder, (word >> 8) as u8);
    let b = source_b(builder, instruction);
    let result = match instruction.encoding {
        DaddR | DaddI | DaddC => {
            let a = modifier(builder, a, bit(46), bit(48));
            let b = modifier(builder, b, bit(49), bit(45));
            builder.binary(Opcode::AddF64, a, b)
        }
        DmulR | DmulI | DmulC => {
            let b = modifier(builder, b, false, bit(48));
            builder.binary(Opcode::MultiplyF64, a, b)
        }
        DfmaR | DfmaI | DfmaC | DfmaRc => {
            let c = if instruction.encoding == DfmaRc {
                buffer(builder, word)
            } else {
                register(builder, (word >> 39) as u8)
            };
            let b = modifier(builder, b, false, bit(48));
            let c = modifier(builder, c, false, bit(49));
            builder.emit(Opcode::FusedMultiplyAddF64, [a, b, c])
        }
        DmnmxR | DmnmxI | DmnmxC => {
            let index = ((word >> 39) & 7) as u8;
            let predicate = super::predicate::predicate(builder, index, bit(42));
            let a = modifier(builder, a, bit(46), bit(48));
            let b = modifier(builder, b, bit(49), bit(45));
            let min = builder.binary(Opcode::MinimumF64, a, b);
            let max = builder.binary(Opcode::MaximumF64, a, b);
            builder.emit(Opcode::ConditionalSelect, [predicate, min, max])
        }
        _ => unreachable!(),
    };
    write_pair(builder, word as u8, result);
    if bit(47) {
        zn_flags(builder, result);
    }
    true
}

pub(super) fn source_b(builder: &mut Builder, instruction: DecodedInstruction) -> Value {
    use Encoding::*;
    let word = instruction.word;
    match instruction.encoding {
        DaddR | DmulR | DfmaR | DmnmxR | DsetR | DsetpR => register(builder, (word >> 20) as u8),
        DaddI | DmulI | DfmaI | DmnmxI | DsetI | DsetpI => builder.binary(
            Opcode::PackF64,
            Value::Constant(0),
            Value::Constant(immediate20(word) << 12),
        ),
        DaddC | DmulC | DfmaC | DmnmxC | DsetC | DsetpC => buffer(builder, word),
        DfmaRc => register(builder, (word >> 39) as u8),
        _ => unreachable!(),
    }
}

pub(super) fn write_pair(builder: &mut Builder, index: u8, result: Value) {
    let low = builder.unary(Opcode::UnpackF64Low, result);
    builder.copy(Value::gpr(index), low);
    let high = builder.unary(Opcode::UnpackF64High, result);
    builder.copy(Value::gpr(index | 1), high);
}

fn zn_flags(builder: &mut Builder, result: Value) {
    let zero = builder.unary(Opcode::ConvertF32ToF64, Value::Constant(0));
    let zero_flag = builder.binary(Opcode::CompareEqualF64, result, zero);
    builder.copy(flag(0), zero_flag);
    let negative = builder.binary(Opcode::CompareLessF64, result, zero);
    builder.copy(flag(1), negative);
}

pub(super) fn register(builder: &mut Builder, index: u8) -> Value {
    // The encoded pair uses index|1, including aliasing for odd indices.
    builder.binary(Opcode::PackF64, Value::gpr(index), Value::gpr(index | 1))
}

pub(super) fn buffer(builder: &mut Builder, word: u64) -> Value {
    let low = constant_buffer(word);
    let Value::ConstantBuffer { slot, word } = low else {
        unreachable!()
    };
    builder.binary(
        Opcode::PackF64,
        low,
        Value::ConstantBuffer {
            slot,
            word: word + 1,
        },
    )
}

pub(super) fn modifier(
    builder: &mut Builder,
    mut value: Value,
    absolute: bool,
    negate: bool,
) -> Value {
    if absolute {
        value = builder.unary(Opcode::AbsoluteF64, value);
    }
    if negate {
        value = builder.unary(Opcode::NegateF64, value);
    }
    value
}
