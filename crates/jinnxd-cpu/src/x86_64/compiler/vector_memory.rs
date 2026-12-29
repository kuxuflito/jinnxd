//! Ordered structure lanes around the shared checked byte-access boundary.
use super::{
    super::{Abi, NativeAssembler, fp::vector_offset, register_offset},
    encoding::{self, Arithmetic},
    memory, movement,
    native::MEMORY_SLOT,
};
use crate::guest::{vector_memory::VectorMemory, vector_move::Lane};
use crate::x86_64::compiler::encoding::{R10, R11, RSP, Size};
use dynasmrt::{DynamicLabel, DynasmApi, dynasm, x64::Rq};

pub(super) fn supported(value: VectorMemory) -> bool {
    matches!(
        value,
        VectorMemory::A64Structure { .. }
            | VectorMemory::A32Immediate { .. }
            | VectorMemory::A32Multiple { .. }
            | VectorMemory::A32Structure { .. }
    )
}

pub(super) fn emit(
    asm: &mut NativeAssembler,
    value: VectorMemory,
    abi: Abi,
    failure: DynamicLabel,
) {
    let VectorMemory::A64Structure {
        rn,
        rm,
        rt,
        size,
        reps,
        count,
        elements,
        index,
        replicate,
        multiple,
        quad,
        writeback,
        load,
    } = value
    else {
        unreachable!("A64 structure transfer emitter")
    };
    let base = MEMORY_SLOT;
    let buffer = MEMORY_SLOT + 16;
    let n = register_offset(rn);
    encoding::load(asm, Size::Qword, encoding::RAX, R11, n);
    encoding::store(asm, Size::Qword, RSP, base, encoding::RAX);
    let bytes = 1 << size;
    let mut offset = 0i32;
    let mut completed = 0;
    for rep in 0..reps {
        for elem in 0..if multiple { elements } else { 1 } {
            for part in 0..count {
                let register = (rt + rep + part) & 31;
                let lanes = if replicate { elements } else { 1 };
                for lane in 0..lanes {
                    let index = if replicate {
                        lane
                    } else if multiple {
                        elem
                    } else {
                        index
                    };
                    let target = Lane {
                        vector: register,
                        offset: index * (8 << size),
                        bits: 8 << size,
                    };
                    if !load {
                        movement::read_lane(asm, target, Rq::RAX, false);
                        encoding::store(asm, Size::Qword, RSP, buffer, encoding::RAX);
                    }
                    encoding::load(asm, Size::Qword, encoding::RAX, RSP, base);
                    encoding::arithmetic_immediate(
                        asm,
                        Arithmetic::Add,
                        true,
                        encoding::RAX,
                        offset,
                    );
                    encoding::load_address(asm, true, R10, encoding::Address::based(RSP, buffer));
                    memory::checked_transfer(asm, bytes, !load, completed, abi, failure);
                    if load {
                        encoding::load(asm, Size::Qword, encoding::RAX, RSP, buffer);
                        movement::write_lane(asm, target, Rq::RAX);
                    }
                    completed += 1;
                }
                if load && !quad && (replicate || (multiple && elem + 1 == elements)) {
                    let upper = vector_offset(register) + 8;
                    encoding::store_immediate(asm, Size::Qword, R11, upper, 0);
                }
                offset += i32::from(bytes);
            }
        }
    }
    if writeback {
        encoding::load(asm, Size::Qword, encoding::RAX, RSP, base);
        if rm == 31 {
            encoding::arithmetic_immediate(asm, Arithmetic::Add, true, encoding::RAX, offset);
        } else {
            let m = register_offset(rm);
            encoding::arithmetic_load(
                asm,
                Arithmetic::Add,
                Size::Qword,
                encoding::RAX,
                encoding::Address::based(R11, m),
            );
        }
        encoding::store(asm, Size::Qword, R11, n, encoding::RAX);
    }
    dynasm!(asm; .arch x64; mov edx, 0);
}
