#![deny(clippy::float_arithmetic)]
use super::{
    super::{Abi, NativeAssembler, fp::vector_offset},
    native,
};
use crate::guest::{
    crypto::{Crypto, Operation},
    vector_permutation::VectorOperand,
};
use crate::x86_64::compiler::encoding::{self, R11, RAX, Size};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, dynasm};
pub(super) mod helpers;

pub(super) fn supported(value: Crypto) -> bool {
    matches!(
        value.operation,
        Operation::AesRound { .. }
            | Operation::AesMixColumns { .. }
            | Operation::Sha1Hash(_)
            | Operation::Sha1Rotate
            | Operation::Sha1Schedule0
            | Operation::Sha1Schedule1
            | Operation::Sha256Hash { .. }
            | Operation::Sha256Schedule0
            | Operation::Sha256Schedule1
            | Operation::Polynomial { bits: 8, .. }
            | Operation::Polynomial {
                bits: 64,
                widen: true
            }
    )
}

pub(super) fn uses_helper(value: Crypto) -> bool {
    supported(value)
        && !matches!(
            value.operation,
            Operation::Polynomial { .. } | Operation::Sha1Rotate
        )
}

fn offset(value: VectorOperand) -> i32 {
    vector_offset(value.register) + i32::from(value.offset)
}

fn load(asm: &mut NativeAssembler, value: VectorOperand, register: u8) {
    let address = offset(value);
    if value.bytes == 8 {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ,
            register,
            encoding::Address::based(R11, address),
        );
    } else {
        encoding::load_vector(asm, register, R11, address);
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, value: Crypto, abi: Abi, failure: DynamicLabel) {
    if uses_helper(value) {
        let registers = u64::from(value.destination.register)
            | (u64::from(value.n.register) << 8)
            | (u64::from(value.m.register) << 16);
        dynasm!(asm; .arch x64; mov rax, QWORD registers as i64);
        native::helper_call(asm, helpers::address(value.operation, abi), abi, failure);
        return;
    }
    if matches!(value.operation, Operation::Sha1Rotate) {
        let source = offset(value.n);
        let destination = offset(value.destination);
        encoding::load(asm, Size::Dword, RAX, R11, source);
        dynasm!(asm; .arch x64; rol eax, 30; movq xmm3, rax);
        encoding::store_vector(asm, R11, destination, 3);
        return;
    }
    let Operation::Polynomial { bits, widen } = value.operation else {
        unreachable!("remaining native crypto operation must be polynomial")
    };
    // Capture both views before an aliased destination is written.
    load(asm, value.n, 0);
    load(asm, value.m, 1);
    dynasm!(asm; .arch x64; pxor xmm3, xmm3);
    if bits == 64 {
        // The shifted multiplicand spans both qwords. Mask/XOR multiplication
        // preserves carryless arithmetic without using the RDX trap register.
        let step = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; movq rax, xmm0; movdqa xmm2, xmm1; mov ecx, 64
            ; =>step; mov r8, rax; and r8d, 1; neg r8; movq xmm4, r8
            ; punpcklqdq xmm4, xmm4; pand xmm4, xmm2; pxor xmm3, xmm4
            ; movdqa xmm4, xmm2; psrlq xmm4, 63; pslldq xmm4, 8
            ; psllq xmm2, 1; por xmm2, xmm4; shr rax, 1; dec ecx; jnz =>step);
    } else {
        let output_bytes = if widen { 2 } else { 1 };
        for index in 0..value.n.bytes {
            dynasm!(asm; .arch x64; movdqa xmm4, xmm0; psrldq xmm4, index as i8
                ; movq rax, xmm4; and eax, 255
                ; movdqa xmm4, xmm1; psrldq xmm4, index as i8
                ; movq r9, xmm4; and r9d, 255; xor r10d, r10d);
            for _ in 0..8 {
                dynasm!(asm; .arch x64; mov r8, rax; and r8d, 1; neg r8
                    ; and r8, r9; xor r10, r8; shr eax, 1; shl r9, 1);
            }
            if !widen {
                dynasm!(asm; .arch x64; and r10d, 255);
            }
            dynasm!(asm; .arch x64; movq xmm4, r10; pslldq xmm4, (index * output_bytes) as i8
                ; por xmm3, xmm4);
        }
    }
    let address = offset(value.destination);
    if value.destination.bytes == 8 {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            3,
            encoding::Address::based(R11, address),
        );
    } else {
        encoding::store_vector(asm, R11, address, 3);
    }
}
