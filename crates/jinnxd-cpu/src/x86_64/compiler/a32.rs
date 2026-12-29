use super::super::{NativeAssembler, control_flow::emit_condition, emit_flags, register_offset};
use super::encoding::Arithmetic;
use crate::guest::a32::alu::{Operation, Operation::*};
use crate::x86_64::compiler::encoding::{self, Condition, R9, R10, R11, Size};
use crate::{
    a64::{A64State, Nzcv},
    guest::{
        A32Status, ExecutionMode, GuestState,
        a32::{
            alu::{Alu, Amount, Operand},
            flow::Flow,
        },
    },
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

/// A guest state field's displacement from the code pointer.
pub(super) fn relative(offset: usize) -> i32 {
    super::layout::state(offset)
}
pub(super) fn fp_flags_offset() -> i32 {
    relative(offset_of!(GuestState, a32) + offset_of!(A32Status, fp_nzcv))
}
pub(super) fn it_offset() -> i32 {
    relative(offset_of!(GuestState, a32) + offset_of!(A32Status, it))
}
pub(super) fn q_offset() -> i32 {
    relative(offset_of!(GuestState, a32) + offset_of!(A32Status, q))
}
pub(super) fn ge_offset() -> i32 {
    relative(offset_of!(GuestState, a32) + offset_of!(A32Status, ge))
}
pub(super) fn status_byte(offset: i32) -> bool {
    offset == it_offset()
        || offset == q_offset()
        || offset == ge_offset()
        || offset == mode_offset()
}
pub(super) fn pc_offset() -> i32 {
    relative(offset_of!(GuestState, pc))
}
pub(super) fn mode_offset() -> i32 {
    relative(offset_of!(GuestState, mode))
}
fn flag_offset(field: usize) -> i32 {
    super::layout::registers(offset_of!(A64State, nzcv) + field)
}
pub(super) fn read(
    asm: &mut NativeAssembler,
    register: u8,
    destination: Rq,
    pc: u64,
    mode: ExecutionMode,
) {
    if register == 15 {
        let value = (pc as u32).wrapping_add(if mode == ExecutionMode::Thumb { 4 } else { 8 });
        super::encoding::move_immediate32(asm, u8::from(destination), value);
    } else {
        let offset = register_offset(register);
        encoding::load(asm, Size::Dword, destination as u8, R11, offset);
    }
}
pub(super) fn write(asm: &mut NativeAssembler, register: u8, source: Rq) {
    if register == 15 {
        interwork(asm, R11, u8::from(source));
        encoding::store(asm, Size::Qword, R11, pc_offset(), source as u8);
    } else {
        let offset = register_offset(register);
        // A32 homes are written at 32 bits, keeping their upper backing bits.
        encoding::store(asm, Size::Dword, R11, offset, source as u8);
    }
}
/// Publishes the instruction set of an interworking PC write of `target` in
/// the context at `context` and clears the target's low bits: bit 0 selects
/// Thumb and is cleared, otherwise Arm clears bits 1:0.
pub(super) fn interwork(asm: &mut NativeAssembler, context: u8, target: u8) {
    let thumb = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    let mode = mode_offset();
    super::encoding::test_immediate(asm, target, 1);
    dynasm!(asm; .arch x64; jnz =>thumb);
    super::encoding::arithmetic_immediate(asm, Arithmetic::And, false, target, -4);
    encoding::store_immediate(asm, Size::Byte, context, mode, ExecutionMode::Arm as i32);
    dynasm!(asm; .arch x64; jmp =>done; =>thumb);
    super::encoding::arithmetic_immediate(asm, Arithmetic::And, false, target, -2);
    encoding::store_immediate(asm, Size::Byte, context, mode, ExecutionMode::Thumb as i32);
    dynasm!(asm; .arch x64; =>done);
}
pub(super) fn predicate(asm: &mut NativeAssembler, mode: ExecutionMode, condition: u8) {
    if mode != ExecutionMode::Thumb {
        emit_condition(asm, condition);
        return;
    }
    let it = it_offset();
    let explicit = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    let labels: Vec<_> = (0..16).map(|_| asm.new_dynamic_label()).collect();
    encoding::load(asm, Size::Byte, encoding::RAX, R11, it);
    dynasm!(asm; .arch x64; test eax, eax; jz =>explicit; shr eax, 4);
    for (index, label) in labels.iter().enumerate() {
        super::encoding::arithmetic_immediate(
            asm,
            Arithmetic::Compare,
            false,
            super::encoding::RAX,
            index as i32,
        );
        dynasm!(asm; .arch x64; je =>*label);
    }
    for (index, label) in labels.into_iter().enumerate() {
        dynasm!(asm; .arch x64; =>label);
        emit_condition(asm, index as u8);
        dynasm!(asm; .arch x64; jmp =>done);
    }
    dynasm!(asm; .arch x64; =>explicit);
    emit_condition(asm, condition);
    dynasm!(asm; .arch x64; =>done);
}
pub(super) fn advance_it(asm: &mut NativeAssembler) {
    let it = it_offset();
    let clear = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    encoding::load(asm, Size::Byte, encoding::RAX, R11, it);
    dynasm!(asm; .arch x64; test al, 7; jz =>clear; mov ecx, eax; and eax, 0xe0; shl ecx, 1; and ecx, 0x1f; or eax, ecx);
    encoding::store(asm, Size::Byte, R11, it, encoding::RAX);
    dynasm!(asm; .arch x64; jmp =>done; =>clear);
    encoding::store_immediate(asm, Size::Byte, R11, it, 0);
    dynasm!(asm; .arch x64; =>done);
}
pub(super) fn alu(asm: &mut NativeAssembler, value: Alu, pc: u64, mode: ExecutionMode) {
    operand(asm, value.operand, pc, mode);
    read(
        asm,
        if value.operation == Movt {
            value.destination
        } else {
            value.source
        },
        Rq::RAX,
        pc,
        mode,
    );
    if value.aligned_pc {
        dynasm!(asm; .arch x64; and eax, -4);
    }
    let compare = matches!(value.operation, Cmp | Cmn | Tst | Teq);
    let flags = !matches!(value.operation, Clz | Rbit | Rev | Rev16 | Revsh | Movt)
        && (compare || value.flags != Some(false));
    if flags && value.flags.is_none() && !compare {
        let without_flags = asm.new_dynamic_label();
        let done = asm.new_dynamic_label();
        let it = it_offset();
        encoding::arithmetic_memory(
            asm,
            Arithmetic::Compare,
            Size::Byte,
            encoding::Address::based(R11, it),
            0,
        );
        dynasm!(asm; .arch x64; jne =>without_flags);
        alu_operation(asm, value.operation);
        alu_flags(asm, value.operation);
        dynasm!(asm; .arch x64; jmp =>done; =>without_flags);
        alu_operation(asm, value.operation);
        dynasm!(asm; .arch x64; =>done);
    } else {
        alu_operation(asm, value.operation);
        if flags {
            alu_flags(asm, value.operation);
        }
    }
    if !compare {
        write(asm, value.destination, Rq::RAX);
    }
}
fn alu_operation(asm: &mut NativeAssembler, operation: Operation) {
    match operation {
        Add | Cmn => dynasm!(asm; .arch x64; add eax, r8d),
        Sub | Cmp => dynasm!(asm; .arch x64; sub eax, r8d),
        Rsb => dynasm!(asm; .arch x64; xchg eax, r8d; sub eax, r8d),
        Adc | Sbc | Rsc => {
            if operation == Rsc {
                dynasm!(asm; .arch x64; xchg eax, r8d);
            }
            let carry = flag_offset(offset_of!(Nzcv, carry));
            encoding::load(asm, Size::Byte, R10, R11, carry);
            dynasm!(asm; .arch x64; bt r10d, 0);
            if operation == Adc {
                dynasm!(asm; .arch x64; adc eax, r8d);
            } else {
                dynasm!(asm; .arch x64; cmc; sbb eax, r8d);
            }
        }
        And | Tst => dynasm!(asm; .arch x64; and eax, r8d),
        Bic => dynasm!(asm; .arch x64; not r8d; and eax, r8d),
        Orr => dynasm!(asm; .arch x64; or eax, r8d),
        Orn => dynasm!(asm; .arch x64; not r8d; or eax, r8d),
        Eor | Teq => dynasm!(asm; .arch x64; xor eax, r8d),
        Mov => dynasm!(asm; .arch x64; mov eax, r8d),
        Movt => dynasm!(asm; .arch x64; and eax, 65535; shl r8d, 16; or eax, r8d),
        Mvn => dynasm!(asm; .arch x64; mov eax, r8d; not eax),
        Mul => dynasm!(asm; .arch x64; imul eax, r8d),
        Clz => {
            let zero = asm.new_dynamic_label();
            let done = asm.new_dynamic_label();
            dynasm!(asm; .arch x64; test r8d, r8d; jz =>zero; bsr eax, r8d; xor eax, 31; jmp =>done; =>zero; mov eax, 32; =>done);
        }
        Rbit => {
            dynasm!(asm; .arch x64; mov eax, r8d);
            for (shift, mask) in [(1, 0x5555_5555_i32), (2, 0x3333_3333), (4, 0x0f0f_0f0f)] {
                dynasm!(asm; .arch x64; mov r10d, eax; shr eax, shift; and eax, mask; and r10d, mask; shl r10d, shift; or eax, r10d);
            }
            dynasm!(asm; .arch x64; bswap eax);
        }
        Rev => dynasm!(asm; .arch x64; mov eax, r8d; bswap eax),
        Rev16 => {
            dynasm!(asm; .arch x64; mov eax, r8d; and eax, 0x00ff00ff; shl eax, 8; shr r8d, 8; and r8d, 0x00ff00ff; or eax, r8d)
        }
        Revsh => dynasm!(asm; .arch x64; mov eax, r8d; ror ax, 8; movsx eax, ax),
    }
}
fn alu_flags(asm: &mut NativeAssembler, operation: Operation) {
    if matches!(operation, Add | Adc | Cmn | Sub | Sbc | Rsb | Rsc | Cmp) {
        emit_flags(asm, matches!(operation, Sub | Sbc | Rsb | Rsc | Cmp));
    } else {
        let n = flag_offset(offset_of!(Nzcv, negative));
        let z = flag_offset(offset_of!(Nzcv, zero));
        let c = flag_offset(offset_of!(Nzcv, carry));
        let preserve = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; test eax, eax);
        encoding::set_memory(asm, Condition::Sign, encoding::Address::based(R11, n));
        encoding::set_memory(asm, Condition::Equal, encoding::Address::based(R11, z));
        dynasm!(asm; .arch x64; cmp r9d, 2; je =>preserve);
        encoding::store(asm, Size::Byte, R11, c, R9);
        dynasm!(asm; .arch x64; =>preserve);
    }
}
pub(super) fn operand(asm: &mut NativeAssembler, operand: Operand, pc: u64, mode: ExecutionMode) {
    dynasm!(asm; .arch x64; mov r9d, 2);
    match operand {
        Operand::Immediate { value, rotated } => {
            dynasm!(asm; .arch x64; mov r8d, value as i32);
            if rotated {
                dynasm!(asm; .arch x64; mov r9d, (value >> 31) as i32);
            }
        }
        Operand::Register(register) => read(asm, register, Rq::R8, pc, mode),
        Operand::Shift {
            register,
            kind,
            amount,
        } => {
            read(asm, register, Rq::R8, pc, mode);
            if matches!(amount, Amount::Immediate(0)) && kind == 3 {
                let carry = flag_offset(offset_of!(Nzcv, carry));
                dynasm!(asm; .arch x64; mov r9d, r8d; and r9d, 1; shr r8d, 1);
                encoding::load(asm, Size::Byte, R10, R11, carry);
                dynasm!(asm; .arch x64; shl r10d, 31; or r8d, r10d);
                return;
            }
            match amount {
                Amount::Immediate(value) => {
                    dynasm!(asm; .arch x64; mov ecx, (if value == 0 && matches!(kind, 1 | 2) { 32 } else { value }) as i32)
                }
                Amount::Register(register) => {
                    read(asm, register, Rq::RCX, pc, mode);
                    dynasm!(asm; .arch x64; and ecx, 255);
                }
            }
            shift_register_body(asm, kind);
        }
    }
}
pub(super) fn shift_register_body(asm: &mut NativeAssembler, kind: u8) {
    let done = asm.new_dynamic_label();
    let large = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; test ecx, ecx; jz =>done);
    match kind {
        0 | 1 => {
            dynasm!(asm; .arch x64; cmp ecx, 32; jae =>large);
            if kind == 0 {
                dynasm!(asm; .arch x64; shl r8d, cl);
            } else {
                dynasm!(asm; .arch x64; shr r8d, cl);
            }
            dynasm!(asm; .arch x64; setc r9b; movzx r9d, r9b; jmp =>done; =>large);
            let beyond = asm.new_dynamic_label();
            dynasm!(asm; .arch x64; mov r9d, 0; cmp ecx, 32; jne =>beyond; mov r9d, r8d);
            if kind == 0 {
                dynasm!(asm; .arch x64; and r9d, 1);
            } else {
                dynasm!(asm; .arch x64; shr r9d, 31);
            }
            dynasm!(asm; .arch x64; =>beyond; mov r8d, 0);
        }
        2 => {
            dynasm!(asm; .arch x64; cmp ecx, 32; jae =>large; sar r8d, cl; setc r9b; movzx r9d, r9b; jmp =>done
                ; =>large; mov r9d, r8d; shr r9d, 31; sar r8d, 31);
        }
        _ => dynasm!(asm; .arch x64; ror r8d, cl; mov r9d, r8d; shr r9d, 31),
    }
    dynasm!(asm; .arch x64; =>done);
}
pub(super) fn flow(asm: &mut NativeAssembler, value: Flow, pc: u64, mode: ExecutionMode) {
    let visible = (pc as u32).wrapping_add(if mode == ExecutionMode::Thumb { 4 } else { 8 });
    match value {
        Flow::It(value) => {
            let offset = it_offset();
            encoding::store_immediate(asm, Size::Byte, R11, offset, i32::from(value));
        }
        Flow::Adr {
            destination,
            offset,
        } => {
            let target = (visible & !3).wrapping_add(offset);
            dynasm!(asm; .arch x64; mov eax, target as i32);
            write(asm, destination, Rq::RAX);
        }
        Flow::Direct {
            offset,
            link,
            exchange,
            aligned,
        } => {
            let target =
                i64::from(if aligned { visible & !3 } else { visible }) + i64::from(offset);
            if link {
                let link = if mode == ExecutionMode::Thumb {
                    visible | 1
                } else {
                    visible.wrapping_sub(4)
                };
                dynasm!(asm; .arch x64; mov eax, link as i32);
                write(asm, 14, Rq::RAX);
            }
            if exchange {
                let offset = mode_offset();
                let target_mode = if mode == ExecutionMode::Thumb {
                    ExecutionMode::Arm
                } else {
                    ExecutionMode::Thumb
                };
                encoding::store_immediate(asm, Size::Byte, R11, offset, target_mode as i32);
            }
            let offset = pc_offset();
            dynasm!(asm; .arch x64; mov rax, QWORD target);
            encoding::store(asm, Size::Qword, R11, offset, encoding::RAX);
        }
        Flow::Register { register, link } => {
            read(asm, register, Rq::R8, pc, mode);
            if link {
                let link = if mode == ExecutionMode::Thumb {
                    visible.wrapping_sub(2) | 1
                } else {
                    visible.wrapping_sub(4)
                };
                dynasm!(asm; .arch x64; mov eax, link as i32);
                write(asm, 14, Rq::RAX);
            }
            write(asm, 15, Rq::R8);
        }
        Flow::Compare {
            offset,
            register,
            nonzero,
        } => {
            read(asm, register, Rq::RAX, pc, mode);
            let skip = asm.new_dynamic_label();
            let destination = pc_offset();
            dynasm!(asm; .arch x64; test eax, eax);
            if nonzero {
                dynasm!(asm; .arch x64; jz =>skip);
            } else {
                dynasm!(asm; .arch x64; jnz =>skip);
            }
            let target = i64::from((visible as i32).wrapping_add(offset as i32));
            dynasm!(asm; .arch x64; mov rax, QWORD target);
            encoding::store(asm, Size::Qword, R11, destination, encoding::RAX);
            dynasm!(asm; .arch x64; =>skip);
        }
    }
}
