use super::{super::NativeAssembler, a32};
use crate::guest::a32::multiply::Operation::*;
use crate::x86_64::compiler::encoding::{self, Arithmetic, Condition, R10, R11, Size};
use crate::{
    a64::{A64State, Nzcv},
    guest::{A32Status, ExecutionMode, GuestState, a32::multiply::Multiply},
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

pub(super) fn emit(asm: &mut NativeAssembler, value: Multiply, pc: u64, mode: ExecutionMode) {
    a32::read(asm, value.rn, Rq::RAX, pc, mode);
    a32::read(asm, value.rm, Rq::R8, pc, mode);
    a32::read(asm, value.ra, Rq::R9, pc, mode);
    let long = matches!(
        value.operation,
        Smull | Umull | Smlal | SmlalHalf | Umlal | Umaal
    );
    match value.operation {
        Mul => dynasm!(asm; .arch x64; imul eax, r8d),
        Mla => dynasm!(asm; .arch x64; imul eax, r8d; add eax, r9d),
        Mls => dynasm!(asm; .arch x64; imul eax, r8d; sub r9d, eax; mov eax, r9d),
        Sdiv | Udiv => divide(asm, value.operation == Sdiv),
        Smmla | Smmls => {
            dynasm!(asm; .arch x64; movsxd rax, eax; movsxd r8, r8d; imul rax, r8);
            if value.operation == Smmls {
                dynasm!(asm; .arch x64; shl r9, 32; sub r9, rax; mov rax, r9);
            } else if value.ra != 15 {
                dynasm!(asm; .arch x64; shl r9, 32; add rax, r9);
            }
            if value.round {
                dynasm!(asm; .arch x64; mov r10d, 0x80000000_u32 as i32; add rax, r10);
            }
            dynasm!(asm; .arch x64; shr rax, 32);
        }
        SmulHalf | SmlaHalf | SmlalHalf => {
            if value.n_high {
                dynasm!(asm; .arch x64; shr eax, 16);
            }
            if value.m_high {
                dynasm!(asm; .arch x64; shr r8d, 16);
            }
            dynasm!(asm; .arch x64; movsx rax, ax; movsx r8, r8w; imul rax, r8);
            if value.operation == SmlaHalf {
                dynasm!(asm; .arch x64; movsxd r9, r9d; add rax, r9);
                q_overflow(asm);
            }
            if value.operation == SmlalHalf {
                accumulate(asm, value, pc, mode);
            }
        }
        Smulw | Smlaw => {
            if value.m_high {
                dynasm!(asm; .arch x64; shr r8d, 16);
            }
            dynasm!(asm; .arch x64; movsxd rax, eax; movsx r8, r8w; imul rax, r8);
            if value.operation == Smlaw {
                dynasm!(asm; .arch x64; movsxd r9, r9d; shl r9, 16; add rax, r9);
            }
            dynasm!(asm; .arch x64; sar rax, 16);
            if value.operation == Smlaw {
                q_overflow(asm);
            }
        }
        Smull | Umull | Smlal | Umlal | Umaal => {
            if matches!(value.operation, Smull | Smlal) {
                dynasm!(asm; .arch x64; movsxd rax, eax; movsxd r8, r8d);
            }
            dynasm!(asm; .arch x64; imul rax, r8);
            if matches!(value.operation, Smlal | Umlal) {
                accumulate(asm, value, pc, mode);
            }
            if value.operation == Umaal {
                a32::read(asm, value.rd, Rq::R8, pc, mode);
                a32::read(asm, value.high, Rq::R9, pc, mode);
                dynasm!(asm; .arch x64; add rax, r8; add rax, r9);
            }
        }
    }
    if value.flags && matches!(value.operation, Mul | Mla | Smull | Umull | Smlal | Umlal) {
        let n = super::layout::registers(offset_of!(A64State, nzcv) + offset_of!(Nzcv, negative));
        let z = super::layout::registers(offset_of!(A64State, nzcv) + offset_of!(Nzcv, zero));
        if long {
            dynasm!(asm; .arch x64; test rax, rax);
        } else {
            dynasm!(asm; .arch x64; test eax, eax);
        }
        encoding::set_memory(asm, Condition::Sign, encoding::Address::based(R11, n));
        encoding::set_memory(asm, Condition::Equal, encoding::Address::based(R11, z));
    }
    if long {
        dynasm!(asm; .arch x64; mov r8, rax; shr r8, 32);
        a32::write(asm, value.high, Rq::R8);
        if value.high == 15 {
            return;
        }
    }
    dynasm!(asm; .arch x64; mov eax, eax);
    a32::write(asm, value.rd, Rq::RAX);
}
fn accumulate(asm: &mut NativeAssembler, value: Multiply, pc: u64, mode: ExecutionMode) {
    a32::read(asm, value.rd, Rq::R8, pc, mode);
    a32::read(asm, value.high, Rq::R9, pc, mode);
    dynasm!(asm; .arch x64; shl r9, 32; or r8, r9; add rax, r8);
}
fn q_overflow(asm: &mut NativeAssembler) {
    let q = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, q));
    dynasm!(asm; .arch x64; movsxd r10, eax; cmp rax, r10; setne r10b);
    encoding::arithmetic_store(
        asm,
        Arithmetic::Or,
        Size::Byte,
        encoding::Address::based(R11, q),
        R10,
    );
}
fn divide(asm: &mut NativeAssembler, signed: bool) {
    let zero = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    let normal = asm.new_dynamic_label();
    // RDX carries the leaf's callback tag and is restored on every exit.
    dynasm!(asm; .arch x64; mov r10, rdx; test r8d, r8d; jz =>zero);
    if signed {
        dynasm!(asm; .arch x64; cmp eax, 0x80000000_u32 as i32; jne =>normal; cmp r8d, -1; je =>done; =>normal; cdq; idiv r8d);
    } else {
        dynasm!(asm; .arch x64; xor edx, edx; div r8d);
    }
    dynasm!(asm; .arch x64; jmp =>done; =>zero; mov eax, 0; =>done; mov rdx, r10);
}
