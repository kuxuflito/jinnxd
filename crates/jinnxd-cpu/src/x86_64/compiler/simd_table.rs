//! SSE2 table lookup stages a contiguous table in explicitly owned frame storage.
use super::{
    super::NativeAssembler,
    encoding::{self, Arithmetic, Extension, RSP, Size, sse},
    ir::Operation,
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};

pub(super) fn scratch(operations: impl Iterator<Item = Operation>) -> u32 {
    operations
        .map(|operation| match operation {
            Operation::VectorTable { .. } => 64,
            Operation::CryptoCall {
                kind,
                abi: super::super::Abi::Windows,
                ..
            } => kind.scratch(),
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit(asm: &mut NativeAssembler, length: u8, bytes: u8, registers: &[u8], frame: u32) {
    let base = usize::from(length) + 2;
    let old = registers[0];
    let indices = registers[1];
    let result = registers[base];
    let vector = registers[base + 1];
    let index = registers[base + 2];
    let output = registers[base + 3];
    let lookup = registers[base + 4];
    // The caller reserves the final 64 frame bytes beyond all allocated spills.
    let table = (frame - 64) as i32;
    for entry in 0..length {
        let source = registers[usize::from(entry) + 2];
        let offset = table + i32::from(entry) * 16;
        encoding::store_vector(asm, RSP, offset, source);
    }
    for half in 0..bytes / 8 {
        if half == 0 {
            dynasm!(asm; .arch x64; movq Rq(index), Rx(indices); movq Rq(output), Rx(old));
        } else {
            encoding::move_vector(asm, vector, indices);
            encoding::sse_shift(asm, sse::PSRLDQ, vector, 8);
            dynasm!(asm; .arch x64; movq Rq(index), Rx(vector));
            encoding::move_vector(asm, vector, old);
            encoding::sse_shift(asm, sse::PSRLDQ, vector, 8);
            dynasm!(asm; .arch x64; movq Rq(output), Rx(vector));
        }
        for _ in 0..8 {
            let invalid = asm.new_dynamic_label();
            encoding::zero_extend(asm, Extension::Byte, lookup, index);
            dynasm!(asm; .arch x64; shr Rq(index), 8);
            let entries = i32::from(length) * 16;
            encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, lookup, entries);
            dynasm!(asm; .arch x64; jae =>invalid);
            let entry = encoding::Address {
                base: RSP,
                index: Some((lookup, 1)),
                displacement: table,
            };
            encoding::load_from(asm, Size::Byte, lookup, entry);
            dynasm!(asm; .arch x64; and Rq(output), -256; or Rq(output), Rq(lookup)
                ; =>invalid; ror Rq(output), 8);
        }
        if half == 0 {
            dynasm!(asm; .arch x64; movq Rx(result), Rq(output));
        } else {
            dynasm!(asm; .arch x64; movq Rx(vector), Rq(output));
            encoding::sse(asm, sse::PUNPCKLQDQ, result, vector);
        }
    }
}
