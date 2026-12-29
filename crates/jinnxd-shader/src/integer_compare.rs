use crate::ir::{Builder, Opcode, Value};

#[derive(Clone, Copy)]
pub(crate) enum Signedness {
    Signed,
    Unsigned,
}

pub(crate) fn compare(
    builder: &mut Builder,
    condition: u8,
    [a, b]: [Value; 2],
    signedness: Signedness,
) -> Value {
    use Signedness::{Signed, Unsigned};
    let opcode = match (condition, signedness) {
        (0, _) => return Value::Constant(0),
        (7, _) => return Value::Constant(u32::MAX),
        (1, Signed) => Opcode::CompareLess,
        (1, Unsigned) => Opcode::CompareLessU32,
        (2, _) => Opcode::CompareEqual,
        (3, Signed) => Opcode::CompareLessOrEqual,
        (3, Unsigned) => Opcode::CompareLessOrEqualU32,
        (4, Signed) => Opcode::CompareGreater,
        (4, Unsigned) => Opcode::CompareGreaterU32,
        (5, _) => Opcode::CompareNotEqual,
        (6, Signed) => Opcode::CompareGreaterOrEqual,
        (6, Unsigned) => Opcode::CompareGreaterOrEqualU32,
        _ => unreachable!("integer comparison conditions are three-bit fields"),
    };
    builder.binary(opcode, a, b)
}
