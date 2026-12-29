//! A32 vector access boundaries, register commits, and ordinary writeback.
use super::{
    super::{Abi, NativeAssembler},
    a32,
    encoding::{self, Arithmetic},
    memory, memory32, movement,
    native::MEMORY_SLOT,
};
use crate::guest::{
    A32Status, ExecutionMode, GuestState, vector_memory::VectorMemory, vector_move::Lane,
};
use crate::x86_64::compiler::encoding::{R10, R11, RSP, Size};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

const BASE: i32 = MEMORY_SLOT;
const ADDRESS: i32 = MEMORY_SLOT + 8;
const BUFFER: i32 = MEMORY_SLOT + 16;
const STAGED_D: i32 = MEMORY_SLOT + 32;

pub(super) fn emit(
    asm: &mut NativeAssembler,
    value: VectorMemory,
    pc: u64,
    mode: ExecutionMode,
    next: u64,
    abi: Abi,
    failure: DynamicLabel,
) {
    const { assert!(STAGED_D + 8 <= 112) };
    let finished = asm.new_dynamic_label();
    match value {
        VectorMemory::A32Immediate {
            rn,
            vd,
            size,
            offset,
            load,
        } => {
            a32::read(asm, rn, Rq::RAX, pc, mode);
            if load && rn == 15 {
                dynasm!(asm; .arch x64; and eax, -4);
            }
            encoding::arithmetic_immediate(asm, Arithmetic::Add, false, encoding::RAX, offset);
            encoding::store(asm, Size::Qword, RSP, ADDRESS, encoding::RAX);
            if size == 3 {
                double(asm, vd, 0, load, 0, abi, failure);
            } else {
                transfer(
                    asm,
                    Lane {
                        vector: vd / 4,
                        offset: (vd & 3) * 32,
                        bits: 8 << size,
                    },
                    0,
                    load,
                    0,
                    abi,
                    failure,
                );
            }
        }
        VectorMemory::A32Multiple {
            rn,
            first,
            double: wide,
            count,
            offset,
            post,
            load,
        } => {
            a32::read(asm, rn, Rq::RAX, pc, mode);
            encoding::store(asm, Size::Qword, RSP, BASE, encoding::RAX);
            encoding::arithmetic_immediate(asm, Arithmetic::Add, false, encoding::RAX, offset);
            encoding::store(asm, Size::Qword, RSP, ADDRESS, encoding::RAX);
            if post != 0 && rn == 15 {
                // The unpredictable post-indexed PC-base form writes the base and exits, matching
                // the recorded runs.
                encoding::load(asm, Size::Dword, encoding::RAX, RSP, BASE);
                encoding::arithmetic_immediate(asm, Arithmetic::Add, false, encoding::RAX, post);
                a32::write(asm, rn, Rq::RAX);
                dynasm!(asm; .arch x64; jmp =>finished);
            }
            for item in (0..count).step_by(if wide { 2 } else { 1 }) {
                let register = first + item;
                if wide {
                    double(
                        asm,
                        register / 2,
                        i32::from(item) * 4,
                        load,
                        item,
                        abi,
                        failure,
                    );
                } else {
                    transfer(
                        asm,
                        Lane {
                            vector: register / 4,
                            offset: (register & 3) * 32,
                            bits: 32,
                        },
                        i32::from(item) * 4,
                        load,
                        item,
                        abi,
                        failure,
                    );
                }
            }
            if post != 0 && rn != 15 {
                encoding::load(asm, Size::Dword, encoding::RAX, RSP, BASE);
                encoding::arithmetic_immediate(asm, Arithmetic::Add, false, encoding::RAX, post);
                a32::write(asm, rn, Rq::RAX);
            }
        }
        VectorMemory::A32Structure {
            rn,
            rm,
            vd,
            size,
            increment,
            count,
            regs,
            elements,
            index,
            replicate,
            single,
            load,
        } => {
            a32::read(asm, rn, Rq::RAX, pc, mode);
            encoding::store(asm, Size::Qword, RSP, BASE, encoding::RAX);
            encoding::store(asm, Size::Qword, RSP, ADDRESS, encoding::RAX);
            let mut offset = 0i32;
            let mut completed = 0u8;
            for reg in 0..regs {
                let staged = if load && !single && count == 1 {
                    let labels = if matches!(size, 1 | 2) {
                        // Big-endian halfword/word loads expose completed lanes.
                        let partial = asm.new_dynamic_label();
                        let done = asm.new_dynamic_label();
                        let endian = a32::relative(
                            offset_of!(GuestState, a32) + offset_of!(A32Status, big_endian),
                        );
                        encoding::arithmetic_memory(
                            asm,
                            Arithmetic::Compare,
                            Size::Byte,
                            encoding::Address::based(R11, endian),
                            0,
                        );
                        dynasm!(asm; .arch x64; jne =>partial);
                        Some((partial, done))
                    } else {
                        None
                    };
                    load_d(asm, vd + reg, offset, size, completed, abi, failure);
                    if let Some((partial, done)) = labels {
                        dynasm!(asm; .arch x64; jmp =>done; =>partial);
                        Some(done)
                    } else {
                        offset += 8;
                        completed += if size == 3 { 2 } else { 8 >> size };
                        continue;
                    }
                } else {
                    None
                };
                for elem in 0..elements {
                    for part in 0..count {
                        let d = vd + reg + part * if count > 1 || single { increment } else { 1 };
                        if size == 3 {
                            double(asm, d, offset, load, completed, abi, failure);
                            completed += 2;
                        } else if replicate {
                            // Each replicated lane repeats the read.
                            let repeats = if count > 1 { 1 } else { increment };
                            for register in d..d + repeats {
                                for lane in 0..8 >> size {
                                    transfer(
                                        asm,
                                        Lane {
                                            vector: register / 2,
                                            offset: (register & 1) * 64 + (lane << size) * 8,
                                            bits: 8 << size,
                                        },
                                        offset,
                                        true,
                                        completed,
                                        abi,
                                        failure,
                                    );
                                    completed += 1;
                                }
                            }
                        } else {
                            let lane = if single { index } else { elem };
                            transfer(
                                asm,
                                Lane {
                                    vector: d / 2,
                                    offset: (d & 1) * 64 + (lane << size) * 8,
                                    bits: 8 << size,
                                },
                                offset,
                                load,
                                completed,
                                abi,
                                failure,
                            );
                            completed += 1;
                        }
                        offset += 1 << size;
                    }
                }
                if let Some(done) = staged {
                    dynasm!(asm; .arch x64; =>done);
                }
            }
            if rm != 15 {
                if rm == 13 {
                    let post = i32::from(count)
                        * if single {
                            1 << size
                        } else {
                            8 * i32::from(regs)
                        };
                    encoding::load(asm, Size::Dword, encoding::RAX, RSP, BASE);
                    encoding::arithmetic_immediate(
                        asm,
                        Arithmetic::Add,
                        false,
                        encoding::RAX,
                        post,
                    );
                } else {
                    a32::read(asm, rm, Rq::RAX, pc, mode);
                    encoding::arithmetic_load(
                        asm,
                        Arithmetic::Add,
                        Size::Dword,
                        encoding::RAX,
                        encoding::Address::based(RSP, BASE),
                    );
                }
                a32::write(asm, rn, Rq::RAX);
                if rn == 15 {
                    dynasm!(asm; .arch x64; jmp =>finished);
                }
            }
        }
        VectorMemory::A64Structure { .. } => unreachable!("A32 vector transfer emitter"),
    }
    let pc_offset = a32::pc_offset();
    super::encoding::store_address(asm, 11, pc_offset, next, 0);
    dynasm!(asm; .arch x64; =>finished; mov edx, 0);
}

fn transfer(
    asm: &mut NativeAssembler,
    lane: Lane,
    offset: i32,
    load: bool,
    completed: u8,
    abi: Abi,
    failure: DynamicLabel,
) {
    if !load {
        movement::read_lane(asm, lane, Rq::RAX, false);
        memory32::data_endian(asm, lane.bits / 8);
        encoding::store(asm, Size::Qword, RSP, BUFFER, encoding::RAX);
    }
    encoding::load(asm, Size::Dword, encoding::RAX, RSP, ADDRESS);
    encoding::arithmetic_immediate(asm, Arithmetic::Add, false, encoding::RAX, offset);
    encoding::load_address(asm, true, R10, encoding::Address::based(RSP, BUFFER));
    memory::checked_transfer(asm, lane.bits / 8, !load, completed, abi, failure);
    if load {
        encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER);
        memory32::data_endian(asm, lane.bits / 8);
        movement::write_lane(asm, lane, Rq::RAX);
    }
}

fn double(
    asm: &mut NativeAssembler,
    register: u8,
    offset: i32,
    load: bool,
    completed: u8,
    abi: Abi,
    failure: DynamicLabel,
) {
    if load {
        load_d(asm, register, offset, 3, completed, abi, failure);
        return;
    }
    let endian = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, big_endian));
    let big = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    encoding::arithmetic_memory(
        asm,
        Arithmetic::Compare,
        Size::Byte,
        encoding::Address::based(R11, endian),
        0,
    );
    dynasm!(asm; .arch x64; jne =>big);
    for (endian, label) in [(0, None), (1, Some(big))] {
        if let Some(label) = label {
            dynasm!(asm; .arch x64; =>label);
        }
        for part in 0..2 {
            transfer(
                asm,
                Lane {
                    vector: register / 2,
                    offset: (register & 1) * 64 + (part ^ endian) * 32,
                    bits: 32,
                },
                offset + i32::from(part) * 4,
                load,
                completed + part,
                abi,
                failure,
            );
        }
        if endian == 0 {
            dynasm!(asm; .arch x64; jmp =>done);
        }
    }
    dynasm!(asm; .arch x64; =>done);
}

/// Commit a D register only after all of its element accesses succeed.
fn load_d(
    asm: &mut NativeAssembler,
    register: u8,
    offset: i32,
    size: u8,
    completed: u8,
    abi: Abi,
    failure: DynamicLabel,
) {
    let element_size = size.min(2);
    let width = 1u8 << element_size;
    for element in 0..8 >> element_size {
        let position = i32::from(element) * i32::from(width);
        encoding::load(asm, Size::Dword, encoding::RAX, RSP, ADDRESS);
        encoding::arithmetic_immediate(
            asm,
            Arithmetic::Add,
            false,
            encoding::RAX,
            offset + position,
        );
        encoding::load_address(asm, true, R10, encoding::Address::based(RSP, BUFFER));
        memory::checked_transfer(asm, width, false, completed + element, abi, failure);
        encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER);
        memory32::data_endian(asm, width);
        match width {
            1 => encoding::store(asm, Size::Byte, RSP, STAGED_D + position, encoding::RAX),
            2 => encoding::store(asm, Size::Word, RSP, STAGED_D + position, encoding::RAX),
            4 => encoding::store(asm, Size::Dword, RSP, STAGED_D + position, encoding::RAX),
            _ => unreachable!("staged A32 D element width"),
        }
    }
    encoding::load(asm, Size::Qword, encoding::RAX, RSP, STAGED_D);
    if size == 3 {
        let endian = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, big_endian));
        let done = asm.new_dynamic_label();
        encoding::arithmetic_memory(
            asm,
            Arithmetic::Compare,
            Size::Byte,
            encoding::Address::based(R11, endian),
            0,
        );
        dynasm!(asm; .arch x64; je =>done; rol rax, 32; =>done);
    }
    movement::write_lane(
        asm,
        Lane {
            vector: register / 2,
            offset: (register & 1) * 64,
            bits: 64,
        },
        Rq::RAX,
    );
}
