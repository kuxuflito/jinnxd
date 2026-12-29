use super::super::encoding::{self, Arithmetic, R11, Size};
use super::{absolute, sign_extend};
use crate::{
    a64::A64State,
    guest::vector_integer::{Saturating, VectorInteger},
    x86_64::NativeAssembler,
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

fn set_qc(asm: &mut NativeAssembler) {
    let fpsr = crate::x86_64::compiler::layout::registers(offset_of!(A64State, fpsr));
    encoding::arithmetic_memory(
        asm,
        Arithmetic::Or,
        Size::Dword,
        encoding::Address::based(R11, fpsr),
        1 << 27,
    );
}

fn clamp(asm: &mut NativeAssembler, bytes: u8, signed: bool) {
    let bits = bytes * 8;
    let minimum = if signed { -(1i64 << (bits - 1)) } else { 0 };
    let maximum = if signed {
        (1i64 << (bits - 1)) - 1
    } else {
        (1i64 << bits) - 1
    };
    let high = asm.new_dynamic_label();
    let saturated = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; mov rcx, QWORD minimum; cmp rax, rcx; jge =>high
        ; mov rax, rcx; jmp =>saturated; =>high
        ; mov rcx, QWORD maximum; cmp rax, rcx; jle =>done; mov rax, rcx; =>saturated);
    set_qc(asm);
    dynasm!(asm; .arch x64; =>done);
}

fn full_width(asm: &mut NativeAssembler, kind: Saturating, signed: bool) {
    let done = asm.new_dynamic_label();
    let saturated = asm.new_dynamic_label();
    match kind {
        Saturating::Add | Saturating::Subtract => {
            dynasm!(asm; .arch x64; mov rcx, rax);
            if matches!(kind, Saturating::Add) {
                dynasm!(asm; .arch x64; add rax, r8);
            } else {
                dynasm!(asm; .arch x64; sub rax, r8);
            }
            if signed {
                dynasm!(asm; .arch x64; jno =>done
                    ; mov rax, QWORD i64::MAX; mov r8, QWORD i64::MIN
                    ; test rcx, rcx; cmovs rax, r8);
            } else {
                dynasm!(asm; .arch x64; jnc =>done);
                let limit = if matches!(kind, Saturating::Add) {
                    -1i64
                } else {
                    0
                };
                dynasm!(asm; .arch x64; mov rax, QWORD limit);
            }
        }
        Saturating::Absolute | Saturating::Negate => {
            let ordinary = asm.new_dynamic_label();
            dynasm!(asm; .arch x64; mov r8, QWORD i64::MIN; cmp rax, r8; jne =>ordinary
                ; mov rax, QWORD i64::MAX; jmp =>saturated; =>ordinary);
            if matches!(kind, Saturating::Absolute) {
                absolute(asm);
            } else {
                dynasm!(asm; .arch x64; neg rax);
            }
            dynasm!(asm; .arch x64; jmp =>done);
        }
        Saturating::MixedAccumulate if signed => {
            // An unsigned addend cannot underflow the signed accumulator. Its
            // upper bound is i64::MAX - accumulator, whose range fits u64.
            let ordinary = asm.new_dynamic_label();
            dynasm!(asm; .arch x64; mov rcx, QWORD i64::MAX; sub rcx, r9
                ; cmp rax, rcx; jbe =>ordinary; mov rax, QWORD i64::MAX; jmp =>saturated
                ; =>ordinary; add rax, r9; jmp =>done);
        }
        Saturating::MixedAccumulate => {
            let positive = asm.new_dynamic_label();
            dynasm!(asm; .arch x64; test rax, rax; jns =>positive
                ; add rax, r9; jc =>done; xor eax, eax; jmp =>saturated
                ; =>positive; add rax, r9; jnc =>done; mov rax, QWORD -1);
        }
        Saturating::DoublingMultiplyHigh { .. } => {
            unreachable!("multiply-high lanes are 16 or 32 bits")
        }
    }
    dynasm!(asm; .arch x64; =>saturated);
    set_qc(asm);
    dynasm!(asm; .arch x64; =>done);
}

// RAX/R8 are raw lane inputs and R9 is the snapshotted destination. Two-operand
// IMUL keeps the leaf's RDX trap marker intact, as do the 64-bit carry paths.
pub(super) fn evaluate(asm: &mut NativeAssembler, value: VectorInteger, kind: Saturating) {
    let bytes = value.element_bytes;
    if bytes == 8 {
        full_width(asm, kind, value.signed);
        return;
    }
    if matches!(kind, Saturating::MixedAccumulate) {
        sign_extend(asm, if value.signed { Rq::R9 } else { Rq::RAX }, bytes);
        dynasm!(asm; .arch x64; add rax, r9);
    } else {
        if value.signed {
            sign_extend(asm, Rq::RAX, bytes);
            sign_extend(asm, Rq::R8, bytes);
        }
        match kind {
            Saturating::Add => dynasm!(asm; .arch x64; add rax, r8),
            Saturating::Subtract => dynasm!(asm; .arch x64; sub rax, r8),
            Saturating::Absolute => absolute(asm),
            Saturating::Negate => dynasm!(asm; .arch x64; neg rax),
            Saturating::DoublingMultiplyHigh { round } => {
                dynasm!(asm; .arch x64; imul rax, r8);
                if round {
                    encoding::arithmetic_immediate(
                        asm,
                        Arithmetic::Add,
                        true,
                        encoding::RAX,
                        1i32 << (bytes * 8 - 2),
                    );
                }
                dynasm!(asm; .arch x64; sar rax, (bytes * 8 - 1) as i8);
            }
            Saturating::MixedAccumulate => unreachable!(),
        }
    }
    clamp(asm, bytes, value.signed);
}
