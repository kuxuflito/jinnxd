use super::compiler::encoding::{self, Size};
use super::{NativeAssembler, control_flow::emit_condition, emit_flags, register_offset};
use crate::a64::{
    A64State, BitfieldOperation, Nzcv, ReverseOperation, ScalarInteger, ScalarOperation,
    SelectTransform, Shift, Width,
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

fn load(asm: &mut NativeAssembler, register: u8, target: Rq, wide: bool) {
    if register == 31 {
        super::compiler::encoding::zero(asm, u8::from(target));
    } else {
        let offset = register_offset(register);
        if wide {
            encoding::load(asm, Size::Qword, target as u8, encoding::R11, offset);
        } else {
            encoding::load(asm, Size::Dword, target as u8, encoding::R11, offset);
        }
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, instruction: ScalarInteger, pc: u64) {
    let wide = instruction.width() == Width::X64;
    let bits = if wide { 64 } else { 32 };
    // R11 is the state pointer; RDX remains the memory-preparation bridge.
    if !matches!(
        instruction.operation(),
        ScalarOperation::Select { .. }
            | ScalarOperation::Compare { .. }
            | ScalarOperation::Address { .. }
    ) {
        load(asm, instruction.source(), Rq::RAX, wide);
    }
    if matches!(
        instruction.operation(),
        ScalarOperation::Multiply { .. }
            | ScalarOperation::MultiplyHigh { .. }
            | ScalarOperation::Divide { .. }
            | ScalarOperation::Shift(_)
            | ScalarOperation::Extract(_)
            | ScalarOperation::Crc { .. }
    ) {
        load(asm, instruction.second(), Rq::R8, wide);
    }
    match instruction.operation() {
        ScalarOperation::Multiply {
            accumulator,
            subtract,
            signed,
        } => {
            load(asm, accumulator, Rq::R9, wide);
            if signed == Some(true) {
                dynasm!(asm; .arch x64; movsxd rax, eax; movsxd r8, r8d);
            } else if signed == Some(false) {
                dynasm!(asm; .arch x64; mov eax, eax; mov r8d, r8d);
            }
            dynasm!(asm; .arch x64; imul rax, r8);
            if subtract {
                dynasm!(asm; .arch x64; sub r9, rax; mov rax, r9);
            } else {
                dynasm!(asm; .arch x64; add rax, r9);
            }
        }
        ScalarOperation::MultiplyHigh { signed } => {
            dynasm!(asm; .arch x64; mov r10, rdx);
            if signed {
                dynasm!(asm; .arch x64; imul r8);
            } else {
                dynasm!(asm; .arch x64; mul r8);
            }
            dynasm!(asm; .arch x64; mov rax, rdx; mov rdx, r10);
        }
        ScalarOperation::Divide { signed } => divide(asm, wide, signed),
        ScalarOperation::Shift(kind) => {
            dynasm!(asm; .arch x64; mov rcx, r8);
            match (wide, kind) {
                (true, Shift::Left) => dynasm!(asm; .arch x64; shl rax, cl),
                (true, Shift::Right) => dynasm!(asm; .arch x64; shr rax, cl),
                (true, Shift::SignedRight) => dynasm!(asm; .arch x64; sar rax, cl),
                (true, Shift::RotateRight) => dynasm!(asm; .arch x64; ror rax, cl),
                (false, Shift::Left) => dynasm!(asm; .arch x64; shl eax, cl),
                (false, Shift::Right) => dynasm!(asm; .arch x64; shr eax, cl),
                (false, Shift::SignedRight) => dynasm!(asm; .arch x64; sar eax, cl),
                (false, Shift::RotateRight) => dynasm!(asm; .arch x64; ror eax, cl),
            }
        }
        ScalarOperation::Bitfield { kind, rotate, end } => {
            let width = if end < rotate {
                end + 1
            } else {
                end - rotate + 1
            };
            let shift = if end < rotate { bits - rotate } else { 0 };
            if end >= rotate {
                dynasm!(asm; .arch x64; shr rax, rotate as i8);
            }
            // Using 64-bit shifts makes full W and X fields share this path.
            if width < 64 {
                let amount = (64 - width) as i8;
                dynasm!(asm; .arch x64; shl rax, amount);
                if kind == BitfieldOperation::Signed {
                    dynasm!(asm; .arch x64; sar rax, amount);
                } else {
                    dynasm!(asm; .arch x64; shr rax, amount);
                }
            }
            if shift != 0 {
                dynasm!(asm; .arch x64; shl rax, shift as i8);
            }
            if kind == BitfieldOperation::Insert {
                let mask = !((u64::MAX >> (64 - width)) << shift);
                load(asm, instruction.destination(), Rq::R8, wide);
                dynasm!(asm; .arch x64; mov r9, QWORD mask as i64; and r8, r9; or rax, r8);
            }
        }
        ScalarOperation::Extract(amount) => {
            if amount == 0 {
                dynasm!(asm; .arch x64; mov rax, r8);
            } else {
                dynasm!(asm; .arch x64; shl rax, (bits - amount) as i8; shr r8, amount as i8; or rax, r8);
            }
        }
        ScalarOperation::Reverse(kind) => reverse(asm, wide, kind),
        ScalarOperation::Count { signed } => {
            if signed {
                dynasm!(asm; .arch x64; mov r8, rax);
                if wide {
                    dynasm!(asm; .arch x64; sar r8, 63; xor rax, r8);
                } else {
                    dynasm!(asm; .arch x64; sar r8d, 31; xor eax, r8d);
                }
            }
            let done = asm.new_dynamic_label();
            // BSR is baseline x86-64. Its undefined zero result is never consumed.
            dynasm!(asm; .arch x64; bsr r8, rax; mov eax, bits as i32; jz =>done
                ; mov eax, (bits - 1) as i32; sub rax, r8; =>done);
            if signed {
                dynasm!(asm; .arch x64; sub rax, 1);
            }
        }
        ScalarOperation::Select {
            condition,
            transform,
        } => {
            emit_condition(asm, condition);
            dynasm!(asm; .arch x64; movzx ecx, r8b);
            load(asm, instruction.source(), Rq::RAX, wide);
            load(asm, instruction.second(), Rq::R8, wide);
            match transform {
                SelectTransform::Increment => dynasm!(asm; .arch x64; add r8, 1),
                SelectTransform::Invert => dynasm!(asm; .arch x64; not r8),
                SelectTransform::Negate => dynasm!(asm; .arch x64; neg r8),
                SelectTransform::None => {}
            }
            dynasm!(asm; .arch x64; test cl, cl; cmovz rax, r8);
        }
        ScalarOperation::Compare {
            condition,
            flags,
            immediate,
            subtract,
        } => {
            let compare = asm.new_dynamic_label();
            let done = asm.new_dynamic_label();
            emit_condition(asm, condition);
            dynasm!(asm; .arch x64; test r8b, r8b; jnz =>compare);
            for (offset, bit) in [
                (offset_of!(Nzcv, negative), 3),
                (offset_of!(Nzcv, zero), 2),
                (offset_of!(Nzcv, carry), 1),
                (offset_of!(Nzcv, overflow), 0),
            ] {
                let offset =
                    super::compiler::layout::registers(offset_of!(A64State, nzcv) + offset);
                encoding::store_immediate(
                    asm,
                    Size::Byte,
                    encoding::R11,
                    offset,
                    (((flags >> bit) & 1) as i8) as i32,
                );
            }
            dynasm!(asm; .arch x64; jmp =>done; =>compare);
            load(asm, instruction.source(), Rq::RAX, wide);
            if immediate {
                dynasm!(asm; .arch x64; mov r8d, instruction.second() as i32);
            } else {
                load(asm, instruction.second(), Rq::R8, wide);
            }
            match (wide, subtract) {
                (true, true) => dynasm!(asm; .arch x64; sub rax, r8),
                (true, false) => dynasm!(asm; .arch x64; add rax, r8),
                (false, true) => dynasm!(asm; .arch x64; sub eax, r8d),
                (false, false) => dynasm!(asm; .arch x64; add eax, r8d),
            }
            emit_flags(asm, subtract);
            dynasm!(asm; .arch x64; =>done);
            return;
        }
        ScalarOperation::Address { displacement, page } => {
            let address = if page {
                (pc & !4095).wrapping_add_signed(displacement << 12)
            } else {
                pc.wrapping_add_signed(displacement)
            };
            dynasm!(asm; .arch x64; mov rax, QWORD address as i64);
        }
        ScalarOperation::Crc { bytes, castagnoli } => {
            let polynomial = if castagnoli {
                0x82f6_3b78_u32
            } else {
                0xedb8_8320
            };
            // Each input bit participates in polynomial reduction; no feature
            // instruction or Rust callback is required for either polynomial.
            for _ in 0..bytes * 8 {
                dynasm!(asm; .arch x64; mov r9d, eax; xor r9d, r8d; and r9d, 1; neg r9d
                    ; and r9d, polynomial as i32; shr eax, 1; xor eax, r9d; shr r8, 1);
            }
        }
        ScalarOperation::GenericCode => {
            // The modifier's register 31 is SP, whose state offset `register_offset` returns.
            let modifier = register_offset(instruction.second());
            encoding::load(asm, Size::Qword, Rq::R8 as u8, encoding::R11, modifier);
            dynasm!(asm; .arch x64; xor rax, r8; shr rax, 32; shl rax, 32);
        }
    }
    if instruction.destination() != 31 {
        if !wide && !instruction.needs_pc() {
            dynasm!(asm; .arch x64; mov eax, eax);
        }
        let destination = register_offset(instruction.destination());
        encoding::store(asm, Size::Qword, encoding::R11, destination, encoding::RAX);
    }
}

fn divide(asm: &mut NativeAssembler, wide: bool, signed: bool) {
    let zero = asm.new_dynamic_label();
    let divide = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    // Restore the bridge on normal, zero and signed-overflow exits.
    dynasm!(asm; .arch x64; mov r10, rdx; test r8, r8; jz =>zero);
    if signed {
        let minimum = if wide {
            i64::MIN
        } else {
            i64::from(i32::MIN as u32)
        };
        dynasm!(asm; .arch x64; mov r9, QWORD minimum; cmp rax, r9; jne =>divide);
        if wide {
            dynasm!(asm; .arch x64; cmp r8, -1; je =>done);
        } else {
            dynasm!(asm; .arch x64; cmp r8d, -1; je =>done);
        }
    }
    dynasm!(asm; .arch x64; =>divide);
    match (wide, signed) {
        (true, true) => dynasm!(asm; .arch x64; cqo; idiv r8),
        (false, true) => dynasm!(asm; .arch x64; cdq; idiv r8d),
        (true, false) => dynasm!(asm; .arch x64; xor edx, edx; div r8),
        (false, false) => dynasm!(asm; .arch x64; xor edx, edx; div r8d),
    }
    dynasm!(asm; .arch x64; jmp =>done; =>zero; xor eax, eax; =>done; mov rdx, r10);
}

fn swap(asm: &mut NativeAssembler, shift: i8, mask: u64) {
    dynasm!(asm; .arch x64; mov r8, rax; mov r9, QWORD mask as i64
        ; shr rax, shift; and rax, r9; and r8, r9; shl r8, shift; or rax, r8);
}

fn reverse(asm: &mut NativeAssembler, wide: bool, kind: ReverseOperation) {
    match kind {
        ReverseOperation::Bits => {
            swap(asm, 1, 0x5555_5555_5555_5555);
            swap(asm, 2, 0x3333_3333_3333_3333);
            swap(asm, 4, 0x0f0f_0f0f_0f0f_0f0f);
            dynasm!(asm; .arch x64; bswap rax);
            if !wide {
                dynasm!(asm; .arch x64; shr rax, 32);
            }
        }
        ReverseOperation::HalfwordBytes => swap(asm, 8, 0x00ff_00ff_00ff_00ff),
        ReverseOperation::WordBytes => {
            if wide {
                dynasm!(asm; .arch x64; bswap rax; ror rax, 32);
            } else {
                dynasm!(asm; .arch x64; bswap eax);
            }
        }
        ReverseOperation::DoublewordBytes => dynasm!(asm; .arch x64; bswap rax),
    }
}
