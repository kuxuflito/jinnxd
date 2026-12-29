use super::NativeAssembler;
use super::compiler::encoding::{self, Arithmetic, R8, R9, R10, R11, RAX, Size};
use super::register_offset;
use crate::a64::{A64State, Branch, MoveOperation, MoveWide, Nzcv, Width};
use dynasmrt::{DynasmApi, dynasm};
use std::mem::offset_of;

pub(super) fn emit_move(asm: &mut NativeAssembler, instruction: MoveWide) {
    if instruction.destination() == 31 {
        return;
    }
    let destination = register_offset(instruction.destination());
    let immediate = u64::from(instruction.immediate()) << instruction.shift();
    match instruction.operation() {
        MoveOperation::Zero => dynasm!(asm; .arch x64; mov rax, QWORD immediate as i64),
        MoveOperation::Invert => dynasm!(asm; .arch x64; mov rax, QWORD !immediate as i64),
        MoveOperation::Keep => {
            let mask = !(0xffff_u64 << instruction.shift());
            encoding::load(asm, Size::Qword, RAX, R11, destination);
            dynasm!(asm; .arch x64; mov r10, QWORD mask as i64; and rax, r10; mov r10, QWORD immediate as i64; or rax, r10);
        }
    }
    if instruction.width() == Width::W32 {
        dynasm!(asm; .arch x64; mov eax, eax);
    }
    encoding::store(asm, Size::Qword, R11, destination, RAX);
}

fn read_zero_register(asm: &mut NativeAssembler, register: u8, width: Width) {
    if register == 31 {
        dynasm!(asm; .arch x64; xor eax, eax);
    } else {
        let offset = register_offset(register);
        match width {
            Width::W32 => encoding::load(asm, Size::Dword, RAX, R11, offset),
            Width::X64 => encoding::load(asm, Size::Qword, RAX, R11, offset),
        }
    }
}

// Returns the Boolean condition in R8B. Architectural flags stay in memory;
// host flags from earlier arithmetic are not necessarily still live.
pub(super) fn emit_condition(asm: &mut NativeAssembler, condition: u8) {
    let flag = |field| super::compiler::layout::registers(offset_of!(A64State, nzcv) + field);
    let n = flag(offset_of!(Nzcv, negative));
    let z = flag(offset_of!(Nzcv, zero));
    let c = flag(offset_of!(Nzcv, carry));
    let v = flag(offset_of!(Nzcv, overflow));
    match condition >> 1 {
        0 => encoding::load_low_byte(asm, R8, encoding::Address::based(R11, z)),
        1 => encoding::load_low_byte(asm, R8, encoding::Address::based(R11, c)),
        2 => encoding::load_low_byte(asm, R8, encoding::Address::based(R11, n)),
        3 => encoding::load_low_byte(asm, R8, encoding::Address::based(R11, v)),
        4 => {
            encoding::load_low_byte(asm, R8, encoding::Address::based(R11, z));
            dynasm!(asm; .arch x64; xor r8b, 1);
            encoding::arithmetic_load(
                asm,
                Arithmetic::And,
                Size::Byte,
                R8,
                encoding::Address::based(R11, c),
            )
        }
        5 | 6 => {
            encoding::load_low_byte(asm, R8, encoding::Address::based(R11, n));
            encoding::arithmetic_load(
                asm,
                Arithmetic::Xor,
                Size::Byte,
                R8,
                encoding::Address::based(R11, v),
            );
            dynasm!(asm; .arch x64; xor r8b, 1);
            if condition >> 1 == 6 {
                encoding::load_low_byte(asm, R9, encoding::Address::based(R11, z));
                dynasm!(asm; .arch x64; xor r9b, 1; and r8b, r9b);
            }
        }
        _ => dynasm!(asm; .arch x64; mov r8b, 1),
    }
    if condition < 14 && condition & 1 != 0 {
        dynasm!(asm; .arch x64; xor r8b, 1);
    }
}

fn select_target(asm: &mut NativeAssembler, pc: u64, offset: i64) {
    let target = pc.wrapping_add_signed(offset) as i64;
    let fallthrough = pc.wrapping_add(4) as i64;
    dynasm!(asm; .arch x64
        ; mov rax, QWORD fallthrough; mov r10, QWORD target
        ; test r8b, r8b; cmovne rax, r10
    );
}

pub(super) fn emit_branch(asm: &mut NativeAssembler, branch: Branch, pc: u64) {
    let link = match branch {
        Branch::Direct { offset, link } => {
            let target = pc.wrapping_add_signed(offset) as i64;
            dynasm!(asm; .arch x64; mov rax, QWORD target);
            link
        }
        Branch::Register { register, link } => {
            // Capture the target before the link write, including BLR X30.
            read_zero_register(asm, register, Width::X64);
            link
        }
        Branch::Conditional { offset, condition } => {
            emit_condition(asm, condition);
            select_target(asm, pc, offset);
            false
        }
        Branch::Compare {
            offset,
            register,
            width,
            nonzero,
        } => {
            read_zero_register(asm, register, width);
            dynasm!(asm; .arch x64; test rax, rax);
            if nonzero {
                dynasm!(asm; .arch x64; setne r8b);
            } else {
                dynasm!(asm; .arch x64; sete r8b);
            }
            select_target(asm, pc, offset);
            false
        }
        Branch::Test {
            offset,
            register,
            bit,
            nonzero,
        } => {
            read_zero_register(asm, register, Width::X64);
            dynasm!(asm; .arch x64; bt rax, bit as i8);
            if nonzero {
                dynasm!(asm; .arch x64; setc r8b);
            } else {
                dynasm!(asm; .arch x64; setnc r8b);
            }
            select_target(asm, pc, offset);
            false
        }
    };
    if link {
        let destination = register_offset(30);
        let return_pc = pc.wrapping_add(4) as i64;
        dynasm!(asm; .arch x64; mov r10, QWORD return_pc);
        encoding::store(asm, Size::Qword, R11, destination, R10);
    }
}
