//! Constant loads whose bank is chosen at run time, as `LDC.IS` chooses it
//! in both instruction sets.
use crate::ir::{Builder, Opcode, Value};

/// Splits an `LDC.IS` index register: its low half is the byte offset and
/// its high half is added to `slot` to give the bank. Returns the offset and
/// the bank.
pub(crate) fn segment(builder: &mut Builder, index: Value, slot: u8) -> (Value, Value) {
    let high = builder.emit(
        Opcode::BitfieldExtractU32,
        [index, Value::Constant(16), Value::Constant(16)],
    );
    let bank = builder.binary(Opcode::Add, Value::Constant(u32::from(slot)), high);
    let offset = builder.binary(Opcode::BitwiseAnd, index, Value::Constant(0xffff));
    (offset, bank)
}

/// The constant word at `word` of the bank `bank` names, chosen among the
/// banks in the mask `banks`; zero for any other bank.
pub(crate) fn select(builder: &mut Builder, bank: Value, mut banks: u32, word: Value) -> Value {
    let mut value = Value::Constant(0);
    while banks != 0 {
        let slot = banks.trailing_zeros() as u8;
        let matches = builder.binary(Opcode::CompareEqual, bank, Value::Constant(u32::from(slot)));
        let loaded = builder.unary(Opcode::LoadConstantBuffer { slot }, word);
        value = builder.emit(Opcode::ConditionalSelect, [matches, loaded, value]);
        banks &= banks - 1;
    }
    value
}
