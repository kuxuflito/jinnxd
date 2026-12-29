//! Subgroup masks narrowed to the 32-bit words that guest instructions read.
use crate::ir::{Builder, Opcode, Value};
use rspirv::spirv::BuiltIn;

/// One 32-bit word of a subgroup-wide mask: the word that holds the current
/// invocation's bit when the host subgroup is wider than 32 invocations.
pub(crate) fn subgroup_word(
    builder: &mut Builder,
    subgroup_size: u32,
    mut read: impl FnMut(&mut Builder, u8) -> Value,
) -> Value {
    if subgroup_size <= 32 {
        return read(builder, 0);
    }
    let lane = builder.emit(
        Opcode::LoadInput {
            builtin: BuiltIn::SubgroupLocalInvocationId,
            component: 0,
        },
        [],
    );
    let mut result = read(builder, 0);
    if subgroup_size == 64 {
        let high = read(builder, 1);
        let selected = builder.binary(Opcode::BitwiseAnd, lane, Value::Constant(32));
        return builder.emit(Opcode::ConditionalSelect, [selected, high, result]);
    }
    let element = builder.binary(Opcode::ShiftRightU32, lane, Value::Constant(5));
    for component in 1..=3 {
        let selected = builder.binary(
            Opcode::CompareEqual,
            element,
            Value::Constant(u32::from(component)),
        );
        let value = read(builder, component);
        result = builder.emit(Opcode::ConditionalSelect, [selected, value, result]);
    }
    result
}
