//! A32 checked accesses and deferred ordinary writeback.
use super::super::{Abi, NativeAssembler};
use super::encoding::{self, Arithmetic, R10, R11, RSP, Size};
use super::{a32, memory, native::MEMORY_SLOT};
use crate::guest::{A32Status, ExecutionMode, GuestState, a32::memory::MemoryInstruction};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

// These snapshots and the transfer buffer fit below live graph accounting at 112.
const BASE: i32 = MEMORY_SLOT;
const ADDRESS: i32 = MEMORY_SLOT + 8;
const BUFFER: i32 = MEMORY_SLOT + 16;
const ADJUSTED: i32 = MEMORY_SLOT + 32;

pub(super) fn emit(
    asm: &mut NativeAssembler,
    instruction: MemoryInstruction,
    pc: u64,
    mode: ExecutionMode,
    next: u64,
    abi: Abi,
    failure: DynamicLabel,
) {
    const { assert!(ADJUSTED + 8 <= 112) };
    let finished = asm.new_dynamic_label();
    match instruction {
        MemoryInstruction::Single {
            base,
            registers,
            operand,
            add,
            index,
            writeback,
            bytes,
            pair,
            load,
            signed,
        } => {
            let deferred = base != 15
                && registers[0] != base
                && (!pair || (registers[1] != base && !registers.contains(&15)));
            a32::operand(asm, operand, pc, mode);
            a32::read(asm, base, Rq::RAX, pc, mode);
            if base == 15 {
                dynasm!(asm; .arch x64; and eax, -4);
            }
            encoding::store(asm, Size::Qword, RSP, BASE, encoding::RAX);
            if add {
                dynasm!(asm; .arch x64; add eax, r8d);
            } else {
                dynasm!(asm; .arch x64; sub eax, r8d);
            }
            if writeback && deferred {
                encoding::store(asm, Size::Qword, RSP, ADJUSTED, encoding::RAX);
            } else if writeback {
                // An unpredictable base/destination alias writes the base, and exits when the base
                // is PC, matching the recorded runs.
                a32::write(asm, base, Rq::RAX);
                if base == 15 {
                    dynasm!(asm; .arch x64; jmp =>finished);
                }
            }
            if !index {
                encoding::load(asm, Size::Dword, encoding::RAX, RSP, BASE);
            }
            encoding::store(asm, Size::Qword, RSP, ADDRESS, encoding::RAX);
            if pair {
                pair_transfers(
                    asm, registers, bytes, load, signed, pc, mode, abi, failure, finished,
                );
            } else {
                transfer(
                    asm,
                    registers[0],
                    bytes,
                    load,
                    signed,
                    0,
                    pc,
                    mode,
                    abi,
                    failure,
                );
            }
            if writeback && deferred {
                encoding::load(asm, Size::Dword, encoding::RAX, RSP, ADJUSTED);
                a32::write(asm, base, Rq::RAX);
            }
            if !pair && load && registers[0] == 15 {
                dynasm!(asm; .arch x64; jmp =>finished);
            }
        }
        MemoryInstruction::Multiple {
            base,
            mask,
            offset,
            post_offset,
            load,
            first_base_store_defined,
        } => {
            let deferred = base != 15
                && (mask & (1 << base) == 0
                    || (!load
                        && first_base_store_defined
                        && mask.trailing_zeros() == u32::from(base)));
            a32::read(asm, base, Rq::RAX, pc, mode);
            encoding::store(asm, Size::Qword, RSP, BASE, encoding::RAX);
            encoding::arithmetic_immediate(asm, Arithmetic::Add, false, encoding::RAX, offset);
            encoding::store(asm, Size::Qword, RSP, ADDRESS, encoding::RAX);
            if !deferred && load && post_offset != 0 && (base != 15 || mask & (1 << 15) == 0) {
                writeback(asm, base, post_offset);
                if base == 15 {
                    dynasm!(asm; .arch x64; jmp =>finished);
                }
            }
            let mut completed = 0;
            for register in 0..16 {
                if mask & (1 << register) == 0 {
                    continue;
                }
                transfer(
                    asm, register, 4, load, false, completed, pc, mode, abi, failure,
                );
                if load && register == 15 {
                    if deferred && post_offset != 0 {
                        writeback(asm, base, post_offset);
                    }
                    dynasm!(asm; .arch x64; jmp =>finished);
                }
                if !deferred && !load && completed == 0 && post_offset != 0 {
                    // Stores expose writeback only after their first successful word.
                    writeback(asm, base, post_offset);
                    if base == 15 {
                        dynasm!(asm; .arch x64; jmp =>finished);
                    }
                }
                completed += 1;
            }
            if deferred && post_offset != 0 {
                writeback(asm, base, post_offset);
            }
        }
        MemoryInstruction::Table {
            base,
            index,
            halfword,
        } => {
            a32::read(asm, base, Rq::RAX, pc, mode);
            a32::read(asm, index, Rq::R8, pc, mode);
            if halfword {
                dynasm!(asm; .arch x64; shl r8d, 1);
            }
            dynasm!(asm; .arch x64; add eax, r8d);
            encoding::load_address(asm, true, R10, encoding::Address::based(RSP, BUFFER));
            memory::checked_transfer(asm, if halfword { 2 } else { 1 }, false, 0, abi, failure);
            let visible =
                (pc as u32).wrapping_add(if mode == ExecutionMode::Thumb { 4 } else { 8 });
            let pc_offset = a32::pc_offset();
            encoding::load(asm, Size::Dword, encoding::RAX, RSP, BUFFER);
            data_endian(asm, if halfword { 2 } else { 1 });
            dynasm!(asm; .arch x64; shl eax, 1);
            encoding::arithmetic_immediate(
                asm,
                Arithmetic::Add,
                false,
                encoding::RAX,
                visible as i32,
            );
            encoding::store(asm, Size::Qword, R11, pc_offset, encoding::RAX);
            dynasm!(asm; .arch x64; jmp =>finished);
        }
    }
    let pc_offset = a32::pc_offset();
    super::encoding::store_address(asm, 11, pc_offset, next, 0);
    dynasm!(asm; .arch x64; =>finished; mov edx, 0);
}

fn writeback(asm: &mut NativeAssembler, base: u8, offset: i32) {
    encoding::load(asm, Size::Dword, encoding::RAX, RSP, BASE);
    encoding::arithmetic_immediate(asm, Arithmetic::Add, false, encoding::RAX, offset);
    a32::write(asm, base, Rq::RAX);
}

#[expect(
    clippy::too_many_arguments,
    reason = "paired transfers share instruction semantics and separate failure and completion labels"
)]
fn pair_transfers(
    asm: &mut NativeAssembler,
    registers: [u8; 2],
    bytes: u8,
    load: bool,
    signed: bool,
    pc: u64,
    mode: ExecutionMode,
    abi: Abi,
    failure: DynamicLabel,
    finished: DynamicLabel,
) {
    for (completed, register) in registers.into_iter().enumerate() {
        transfer(
            asm,
            register,
            bytes,
            load,
            signed,
            completed as u8,
            pc,
            mode,
            abi,
            failure,
        );
        if load && register == 15 {
            dynasm!(asm; .arch x64; jmp =>finished);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "each checked transfer carries instruction semantics, prefix progress and its failure label"
)]
fn transfer(
    asm: &mut NativeAssembler,
    register: u8,
    bytes: u8,
    load: bool,
    signed: bool,
    completed: u8,
    pc: u64,
    mode: ExecutionMode,
    abi: Abi,
    failure: DynamicLabel,
) {
    if !load {
        a32::read(asm, register, Rq::RAX, pc, mode);
        data_endian(asm, bytes);
        encoding::store(asm, Size::Dword, RSP, BUFFER, encoding::RAX);
    }
    encoding::load(asm, Size::Dword, encoding::RAX, RSP, ADDRESS);
    encoding::arithmetic_immediate(
        asm,
        Arithmetic::Add,
        false,
        encoding::RAX,
        i32::from(completed) * i32::from(bytes),
    );
    encoding::load_address(asm, true, R10, encoding::Address::based(RSP, BUFFER));
    memory::checked_transfer(asm, bytes, !load, completed, abi, failure);
    if load {
        encoding::load(asm, Size::Dword, encoding::RAX, RSP, BUFFER);
        data_endian(asm, bytes);
        if signed && register != 15 && bytes == 1 {
            dynasm!(asm; .arch x64; movsx eax, al);
        } else if signed && register != 15 && bytes == 2 {
            dynasm!(asm; .arch x64; movsx eax, ax);
        }
        a32::write(asm, register, Rq::RAX);
    }
}

/// Convert the element in RAX between host byte order and CPSR.E data order.
pub(super) fn data_endian(asm: &mut NativeAssembler, bytes: u8) {
    if bytes == 1 {
        return;
    }
    let endian = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, big_endian));
    let done = asm.new_dynamic_label();
    encoding::arithmetic_memory(
        asm,
        Arithmetic::Compare,
        Size::Byte,
        encoding::Address::based(R11, endian),
        0,
    );
    dynasm!(asm; .arch x64; je =>done);
    match bytes {
        2 => dynasm!(asm; .arch x64; rol ax, 8),
        4 => dynasm!(asm; .arch x64; bswap eax),
        8 => dynasm!(asm; .arch x64; bswap rax),
        _ => unreachable!("A32 memory element width"),
    }
    dynasm!(asm; .arch x64; =>done);
}
