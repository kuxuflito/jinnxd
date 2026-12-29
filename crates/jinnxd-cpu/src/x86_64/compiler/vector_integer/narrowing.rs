use super::{lane, mask, offset, sign_extend, snapshot};
use crate::x86_64::compiler::encoding::{self, Arithmetic, R11, Size};
use crate::{
    a64::A64State,
    guest::vector_integer::{Narrowing, VectorInteger},
    x86_64::NativeAssembler,
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

pub(super) fn clamp(asm: &mut NativeAssembler, bytes: u8, kind: Narrowing) {
    let signed_input = matches!(kind, Narrowing::Signed | Narrowing::SignedToUnsigned);
    let bits = bytes * 8;
    let minimum = if matches!(kind, Narrowing::Signed) {
        -(1i64 << (bits - 1))
    } else {
        0
    };
    let maximum = if matches!(kind, Narrowing::Signed) {
        (1i64 << (bits - 1)) - 1
    } else {
        (1i64 << bits) - 1
    };
    let saturated = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    if signed_input {
        sign_extend(asm, Rq::RAX, bytes * 2);
        let high = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; mov r8, QWORD minimum; cmp rax, r8; jge =>high
            ; mov rax, r8; jmp =>saturated; =>high);
    }
    dynasm!(asm; .arch x64; mov r8, QWORD maximum; cmp rax, r8);
    if signed_input {
        dynasm!(asm; .arch x64; jle =>done);
    } else {
        dynasm!(asm; .arch x64; jbe =>done);
    }
    let fpsr = crate::x86_64::compiler::layout::registers(offset_of!(A64State, fpsr));
    dynasm!(asm; .arch x64; mov rax, r8; =>saturated);
    encoding::arithmetic_memory(
        asm,
        Arithmetic::Or,
        Size::Dword,
        encoding::Address::based(R11, fpsr),
        1 << 27,
    );
    dynasm!(asm; .arch x64; =>done);
}

pub(super) fn emit(asm: &mut NativeAssembler, value: VectorInteger, kind: Narrowing) {
    // Upper-half and A32 D destinations retain their neighboring half. Capture
    // the whole source before an aliased destination changes its Q backing.
    snapshot(asm, value.n, 0);
    dynasm!(asm; .arch x64; pxor xmm3, xmm3);
    let bytes = value.element_bytes;
    for index in 0..value.destination.bytes / bytes {
        lane(asm, 0, index, bytes * 2, Rq::RAX);
        if !matches!(kind, Narrowing::Plain) {
            clamp(asm, bytes, kind);
        }
        mask(asm, Rq::RAX, bytes);
        dynasm!(asm; .arch x64; movq xmm4, rax);
        if index != 0 {
            dynasm!(asm; .arch x64; pslldq xmm4, (index * bytes) as i8);
        }
        dynasm!(asm; .arch x64; por xmm3, xmm4);
    }
    let address = offset(value.destination);
    if value.a64 && value.destination.offset == 0 {
        encoding::store_vector(asm, R11, address, 3);
    } else {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            3,
            encoding::Address::based(R11, address),
        );
    }
}
