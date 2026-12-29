use super::{
    super::{NativeAssembler, control_flow::emit_condition, fp::vector_offset},
    a32,
};
use crate::guest::{
    ExecutionMode,
    vector_move::{ImmediateOperation, Lane, Source, VectorMove},
};
use crate::x86_64::compiler::encoding::{self, R11, Size};
use dynasmrt::{DynasmApi, dynasm, x64::Rq};

fn lane_offset(lane: Lane) -> i32 {
    vector_offset(lane.vector) + i32::from(lane.offset / 8)
}

pub(super) fn read_lane(asm: &mut NativeAssembler, lane: Lane, destination: Rq, signed: bool) {
    let offset = lane_offset(lane);
    match (lane.bits, signed) {
        (8, false) => encoding::load(asm, Size::Byte, destination as u8, R11, offset),
        (8, true) => encoding::sign_extend_load(
            asm,
            Size::Byte,
            false,
            destination as u8,
            encoding::Address::based(R11, offset),
        ),
        (16, false) => encoding::load(asm, Size::Word, destination as u8, R11, offset),
        (16, true) => encoding::sign_extend_load(
            asm,
            Size::Word,
            false,
            destination as u8,
            encoding::Address::based(R11, offset),
        ),
        (32, _) => encoding::load(asm, Size::Dword, destination as u8, R11, offset),
        (64, _) => encoding::load(asm, Size::Qword, destination as u8, R11, offset),
        _ => unreachable!("validated scalar lane width"),
    }
}
pub(super) fn write_lane(asm: &mut NativeAssembler, lane: Lane, source: Rq) {
    let offset = lane_offset(lane);
    match lane.bits {
        8 => encoding::store(asm, Size::Byte, R11, offset, source as u8),
        16 => encoding::store(asm, Size::Word, R11, offset, source as u8),
        32 => encoding::store(asm, Size::Dword, R11, offset, source as u8),
        64 => encoding::store(asm, Size::Qword, R11, offset, source as u8),
        _ => unreachable!("validated scalar lane width"),
    }
}
fn pair_lane(vector: u8, single: bool) -> Lane {
    let bits = if single { 32 } else { 64 };
    let lanes = 128 / bits;
    Lane {
        vector: vector / lanes,
        offset: (vector % lanes) * bits,
        bits,
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, value: VectorMove, pc: u64, mode: ExecutionMode) {
    match value {
        VectorMove::SelectA32 {
            destination,
            n,
            m,
            condition,
        } => {
            emit_condition(asm, condition);
            read_lane(asm, m, Rq::RAX, false);
            read_lane(asm, n, Rq::R10, false);
            dynasm!(asm; .arch x64; test r8b, r8b; cmovne rax, r10);
            write_lane(asm, destination, Rq::RAX);
        }
        VectorMove::General {
            to_gp,
            signed,
            register,
            lane,
        } => {
            if to_gp {
                read_lane(asm, lane, Rq::RAX, signed);
                a32::write(asm, register, Rq::RAX);
            } else {
                a32::read(asm, register, Rq::RAX, pc, mode);
                write_lane(asm, lane, Rq::RAX);
            }
        }
        VectorMove::PairGeneral {
            to_gp,
            single,
            register,
            second,
            vector,
        } => {
            let low = pair_lane(vector, single);
            if to_gp {
                read_lane(asm, low, Rq::RAX, false);
                dynasm!(asm; .arch x64; mov r10, rax);
                a32::write(asm, register, Rq::RAX);
                // The first PC store terminates the emitted block.
                if register == 15 {
                    return;
                }
                if single {
                    read_lane(asm, pair_lane(vector + 1, true), Rq::RAX, false);
                } else {
                    dynasm!(asm; .arch x64; shr r10, 32; mov eax, r10d);
                }
                a32::write(asm, second, Rq::RAX);
            } else {
                a32::read(asm, register, Rq::RAX, pc, mode);
                a32::read(asm, second, Rq::R10, pc, mode);
                if single {
                    write_lane(asm, low, Rq::RAX);
                    write_lane(asm, pair_lane(vector + 1, true), Rq::R10);
                } else {
                    dynasm!(asm; .arch x64; shl r10, 32; or rax, r10);
                    write_lane(asm, low, Rq::RAX);
                }
            }
        }
        VectorMove::Duplicate {
            source,
            destination,
            size,
            quad,
        } => {
            match source {
                Source::General(register) => a32::read(asm, register, Rq::RAX, pc, mode),
                Source::Lane(lane) => read_lane(asm, lane, Rq::RAX, false),
            }
            let bits = 8 << size;
            let mask = (1u64 << bits) - 1;
            let factor = u64::MAX / mask;
            dynasm!(asm; .arch x64; mov r10, QWORD mask as i64; and rax, r10
                ; mov r10, QWORD factor as i64; imul rax, r10);
            write_lane(asm, pair_lane(destination, false), Rq::RAX);
            if quad {
                write_lane(asm, pair_lane(destination | 1, false), Rq::RAX);
            }
        }
        VectorMove::Immediate {
            destination,
            pattern,
            operation,
            clear_upper,
        } => {
            let parts = if destination.bits == 128 {
                (128 - destination.offset) / 64
            } else {
                1
            };
            for part in 0..parts {
                let lane = Lane {
                    offset: destination.offset + part * 64,
                    bits: destination.bits.min(64),
                    ..destination
                };
                dynasm!(asm; .arch x64; mov rax, QWORD pattern as i64);
                match operation {
                    ImmediateOperation::Copy => {}
                    ImmediateOperation::Not => dynasm!(asm; .arch x64; not rax),
                    ImmediateOperation::Or | ImmediateOperation::Clear => {
                        read_lane(asm, lane, Rq::R10, false);
                        if matches!(operation, ImmediateOperation::Or) {
                            dynasm!(asm; .arch x64; or rax, r10);
                        } else {
                            dynasm!(asm; .arch x64; not rax; and rax, r10);
                        }
                    }
                }
                write_lane(asm, lane, Rq::RAX);
            }
            if clear_upper {
                let upper = vector_offset(destination.vector) + 8;
                encoding::store_immediate(asm, Size::Qword, R11, upper, 0);
            }
        }
        VectorMove::Select {
            destination,
            n,
            m,
            double,
            condition,
        } => {
            super::flags::context_condition(asm, condition);
            let bits = if double { 64 } else { 32 };
            read_lane(
                asm,
                Lane {
                    vector: m,
                    offset: 0,
                    bits,
                },
                Rq::RAX,
                false,
            );
            read_lane(
                asm,
                Lane {
                    vector: n,
                    offset: 0,
                    bits,
                },
                Rq::R10,
                false,
            );
            let offset = vector_offset(destination);
            dynasm!(asm; .arch x64; test r8b, r8b; cmovne rax, r10);
            encoding::store(asm, Size::Qword, R11, offset, encoding::RAX);
            encoding::store_immediate(asm, Size::Qword, R11, offset + 8, 0);
        }
    }
}
