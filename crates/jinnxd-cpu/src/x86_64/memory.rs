//! Native leaf preparation/completion around checked, synchronous byte copies.

use super::compiler::encoding::{self, Arithmetic, R8, R11, RAX, RDX, Size};
use super::{NativeAssembler, register_offset};
use crate::a64::{Address, Index, LoadStore, RegisterBank, Transfer};
use dynasmrt::{DynasmApi, dynasm};
use std::mem::offset_of;

#[repr(C)]
#[derive(Default)]
pub(super) struct MemoryAccess {
    pub(super) addresses: [u64; 2],
    pub(super) values: [[u8; 16]; 2],
    pub(super) writeback: u64,
}

pub(super) fn prepare(asm: &mut NativeAssembler, instruction: LoadStore, pc: u64) {
    let address_offset = offset_of!(MemoryAccess, addresses) as i32;
    let writeback_offset = offset_of!(MemoryAccess, writeback) as i32;
    match instruction.address() {
        Address::Literal(offset) => {
            dynasm!(asm; .arch x64; mov rax, QWORD pc.wrapping_add_signed(offset) as i64)
        }
        Address::Immediate { base, offset, mode } => {
            let source = register_offset(base);
            encoding::load(asm, Size::Qword, RAX, R11, source);
            if mode == Index::Post {
                dynasm!(asm; .arch x64; mov r8, rax);
                encoding::arithmetic_immediate(asm, Arithmetic::Add, true, R8, offset as i32);
                encoding::store(asm, Size::Qword, RDX, writeback_offset, R8);
            } else {
                encoding::arithmetic_immediate(asm, Arithmetic::Add, true, RAX, offset as i32);
                if mode == Index::Pre {
                    encoding::store(asm, Size::Qword, RDX, writeback_offset, RAX);
                }
            }
        }
        Address::Register {
            base,
            index,
            extension,
            shift,
        } => {
            let source = register_offset(base);
            encoding::load(asm, Size::Qword, RAX, R11, source);
            if index == 31 {
                dynasm!(asm; .arch x64; xor r8d, r8d);
            } else {
                let index = register_offset(index);
                match extension {
                    0 => encoding::load(asm, Size::Byte, R8, R11, index),
                    1 => encoding::load(asm, Size::Word, R8, R11, index),
                    2 => encoding::load(asm, Size::Dword, R8, R11, index),
                    4 => encoding::sign_extend_load(
                        asm,
                        Size::Byte,
                        true,
                        R8,
                        encoding::Address::based(R11, index),
                    ),
                    5 => encoding::sign_extend_load(
                        asm,
                        Size::Word,
                        true,
                        R8,
                        encoding::Address::based(R11, index),
                    ),
                    6 => encoding::sign_extend_load(
                        asm,
                        Size::Dword,
                        true,
                        R8,
                        encoding::Address::based(R11, index),
                    ),
                    _ => encoding::load(asm, Size::Qword, R8, R11, index),
                }
            }
            if shift != 0 {
                dynasm!(asm; .arch x64; shl r8, shift as i8);
            }
            dynasm!(asm; .arch x64; add rax, r8);
        }
    }
    encoding::store(asm, Size::Qword, RDX, address_offset, RAX);
    if instruction.count() == 2 {
        encoding::arithmetic_immediate(asm, Arithmetic::Add, true, RAX, instruction.bytes() as i32);
        encoding::store(asm, Size::Qword, RDX, address_offset + 8, RAX);
    }
    if instruction.transfer() == Transfer::Store {
        for element in 0..usize::from(instruction.count()) {
            let register = instruction.registers()[element];
            let value = (offset_of!(MemoryAccess, values) + element * 16) as i32;
            if instruction.bank() == RegisterBank::Vector {
                let source = super::fp::vector_offset(register);
                encoding::load(asm, Size::Qword, RAX, R11, source);
                encoding::store(asm, Size::Qword, RDX, value, RAX);
                encoding::load(asm, Size::Qword, RAX, R11, source + 8);
                encoding::store(asm, Size::Qword, RDX, value + 8, RAX);
                continue;
            }
            if register == 31 {
                dynasm!(asm; .arch x64; xor eax, eax);
            } else {
                let source = register_offset(register);
                encoding::load(asm, Size::Qword, RAX, R11, source);
            }
            encoding::store(asm, Size::Qword, RDX, value, RAX);
            // A 16-byte integer element stores the zero register.
            if instruction.bytes() == 16 {
                debug_assert_eq!(register, 31, "a 16-byte integer store of a register");
                encoding::store(asm, Size::Qword, RDX, value + 8, RAX);
            }
        }
    }
}

pub(super) fn complete(
    asm: &mut NativeAssembler,
    instruction: LoadStore,
    element: usize,
    writeback: bool,
) {
    let register = instruction.registers()[element];
    if instruction.transfer() != Transfer::Store && instruction.bank() == RegisterBank::Vector {
        let value = (offset_of!(MemoryAccess, values) + element * 16) as i32;
        let destination = super::fp::vector_offset(register);
        encoding::load(asm, Size::Qword, RAX, RDX, value);
        encoding::store(asm, Size::Qword, R11, destination, RAX);
        encoding::load(asm, Size::Qword, RAX, RDX, value + 8);
        encoding::store(asm, Size::Qword, R11, destination + 8, RAX);
    } else if instruction.transfer() != Transfer::Store && register != 31 {
        let value = (offset_of!(MemoryAccess, values) + element * 16) as i32;
        match (instruction.transfer(), instruction.bytes()) {
            (Transfer::LoadSigned32, 1) => encoding::sign_extend_load(
                asm,
                Size::Byte,
                false,
                RAX,
                encoding::Address::based(RDX, value),
            ),
            (Transfer::LoadSigned32, 2) => encoding::sign_extend_load(
                asm,
                Size::Word,
                false,
                RAX,
                encoding::Address::based(RDX, value),
            ),
            (Transfer::LoadSigned64, 1) => encoding::sign_extend_load(
                asm,
                Size::Byte,
                true,
                RAX,
                encoding::Address::based(RDX, value),
            ),
            (Transfer::LoadSigned64, 2) => encoding::sign_extend_load(
                asm,
                Size::Word,
                true,
                RAX,
                encoding::Address::based(RDX, value),
            ),
            (Transfer::LoadSigned64, 4) => encoding::sign_extend_load(
                asm,
                Size::Dword,
                true,
                RAX,
                encoding::Address::based(RDX, value),
            ),
            _ => encoding::load(asm, Size::Qword, RAX, RDX, value),
        }
        let destination = register_offset(register);
        encoding::store(asm, Size::Qword, R11, destination, RAX);
    }
    if writeback {
        let Address::Immediate { base, .. } = instruction.address() else {
            unreachable!()
        };
        let source = offset_of!(MemoryAccess, writeback) as i32;
        let destination = register_offset(base);
        encoding::load(asm, Size::Qword, RAX, RDX, source);
        encoding::store(asm, Size::Qword, R11, destination, RAX);
    }
}
