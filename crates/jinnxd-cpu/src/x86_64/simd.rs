use super::compiler::encoding::{self, R11, RAX, Size};
use super::{NativeAssembler, fp::vector_offset, register_offset};
use crate::a64::simd::{LaneSource, Logical, SimdInstruction};
use dynasmrt::{DynasmApi, dynasm};

pub(super) fn emit(asm: &mut NativeAssembler, instruction: SimdInstruction) {
    let (destination, q) = match instruction {
        SimdInstruction::Duplicate {
            source,
            destination,
            size,
            q,
            scalar,
        } => {
            load_lane(asm, source, size, false);
            dynasm!(asm; .arch x64; movq xmm0, rax);
            if !scalar {
                match size {
                    0 => {
                        dynasm!(asm; .arch x64; punpcklbw xmm0, xmm0; punpcklwd xmm0, xmm0; pshufd xmm0, xmm0, 0)
                    }
                    1 => dynasm!(asm; .arch x64; punpcklwd xmm0, xmm0; pshufd xmm0, xmm0, 0),
                    2 => dynasm!(asm; .arch x64; pshufd xmm0, xmm0, 0),
                    3 => dynasm!(asm; .arch x64; punpcklqdq xmm0, xmm0),
                    _ => unreachable!("validated SIMD element size"),
                }
            }
            (destination, q && !scalar)
        }
        SimdInstruction::Insert {
            source,
            destination,
            size,
            lane,
        } => {
            // Load before storing: source and destination can be the same vector.
            load_lane(asm, source, size, false);
            let offset = vector_offset(destination) + (i32::from(lane) << size);
            match size {
                0 => encoding::store(asm, Size::Byte, R11, offset, RAX),
                1 => encoding::store(asm, Size::Word, R11, offset, RAX),
                2 => encoding::store(asm, Size::Dword, R11, offset, RAX),
                3 => encoding::store(asm, Size::Qword, R11, offset, RAX),
                _ => unreachable!("validated SIMD element size"),
            }
            return;
        }
        SimdInstruction::ToGeneral {
            source,
            destination,
            size,
            lane,
            signed,
            x,
        } => {
            if destination != 31 {
                load_lane(
                    asm,
                    LaneSource::Vector {
                        register: source,
                        lane,
                    },
                    size,
                    signed,
                );
                if !x {
                    dynasm!(asm; .arch x64; mov eax, eax);
                }
                let offset = register_offset(destination);
                encoding::store(asm, Size::Qword, R11, offset, RAX);
            }
            return;
        }
        SimdInstruction::Logical {
            operation,
            destination,
            n,
            m,
            q,
        } => {
            let n = vector_offset(n);
            let m = vector_offset(m);
            encoding::load_vector(asm, 0, R11, n);
            if !matches!(operation, Logical::Not) {
                encoding::load_vector(asm, 1, R11, m);
            }
            if matches!(operation, Logical::Bsl | Logical::Bit | Logical::Bif) {
                let d = vector_offset(destination);
                encoding::load_vector(asm, 2, R11, d);
            }
            match operation {
                Logical::And => dynasm!(asm; .arch x64; pand xmm0, xmm1),
                Logical::Bic => dynasm!(asm; .arch x64; pandn xmm1, xmm0; movdqa xmm0, xmm1),
                Logical::Orr => dynasm!(asm; .arch x64; por xmm0, xmm1),
                Logical::Orn => {
                    dynasm!(asm; .arch x64; pcmpeqd xmm3, xmm3; pxor xmm1, xmm3; por xmm0, xmm1)
                }
                Logical::Eor => dynasm!(asm; .arch x64; pxor xmm0, xmm1),
                Logical::Not => dynasm!(asm; .arch x64; pcmpeqd xmm3, xmm3; pxor xmm0, xmm3),
                Logical::Bsl => {
                    dynasm!(asm; .arch x64; pxor xmm0, xmm1; pand xmm0, xmm2; pxor xmm0, xmm1)
                }
                Logical::Bit => {
                    dynasm!(asm; .arch x64; pxor xmm0, xmm2; pand xmm0, xmm1; pxor xmm0, xmm2)
                }
                Logical::Bif => {
                    dynasm!(asm; .arch x64; pxor xmm0, xmm2; pandn xmm1, xmm0; movdqa xmm0, xmm1; pxor xmm0, xmm2)
                }
            }
            (destination, q)
        }
        SimdInstruction::Arithmetic {
            subtract,
            size,
            destination,
            n,
            m,
            q,
        } => {
            let n = vector_offset(n);
            let m = vector_offset(m);
            encoding::load_vector(asm, 0, R11, n);
            encoding::load_vector(asm, 1, R11, m);
            match (subtract, size) {
                (false, 0) => dynasm!(asm; .arch x64; paddb xmm0, xmm1),
                (false, 1) => dynasm!(asm; .arch x64; paddw xmm0, xmm1),
                (false, 2) => dynasm!(asm; .arch x64; paddd xmm0, xmm1),
                (false, 3) => dynasm!(asm; .arch x64; paddq xmm0, xmm1),
                (true, 0) => dynasm!(asm; .arch x64; psubb xmm0, xmm1),
                (true, 1) => dynasm!(asm; .arch x64; psubw xmm0, xmm1),
                (true, 2) => dynasm!(asm; .arch x64; psubd xmm0, xmm1),
                (true, 3) => dynasm!(asm; .arch x64; psubq xmm0, xmm1),
                _ => unreachable!("validated SIMD element size"),
            }
            (destination, q)
        }
    };
    let destination = vector_offset(destination);
    if q {
        encoding::store_vector(asm, R11, destination, 0);
    } else {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            0,
            encoding::Address::based(R11, destination),
        );
        encoding::store_immediate(asm, Size::Qword, R11, destination + 8, 0);
    }
}

// Narrow loads select exactly one lane and cannot change neighboring bits.
fn load_lane(asm: &mut NativeAssembler, source: LaneSource, size: u8, signed: bool) {
    let offset = match source {
        LaneSource::General(31) => {
            dynasm!(asm; .arch x64; xor eax, eax);
            return;
        }
        LaneSource::General(register) => register_offset(register),
        LaneSource::Vector { register, lane } => {
            vector_offset(register) + (i32::from(lane) << size)
        }
    };
    match (size, signed) {
        (0, false) => encoding::load(asm, Size::Byte, RAX, R11, offset),
        (1, false) => encoding::load(asm, Size::Word, RAX, R11, offset),
        (2, false) => encoding::load(asm, Size::Dword, RAX, R11, offset),
        (3, _) => encoding::load(asm, Size::Qword, RAX, R11, offset),
        (0, true) => encoding::sign_extend_load(
            asm,
            Size::Byte,
            true,
            RAX,
            encoding::Address::based(R11, offset),
        ),
        (1, true) => encoding::sign_extend_load(
            asm,
            Size::Word,
            true,
            RAX,
            encoding::Address::based(R11, offset),
        ),
        (2, true) => encoding::sign_extend_load(
            asm,
            Size::Dword,
            true,
            RAX,
            encoding::Address::based(R11, offset),
        ),
        _ => unreachable!("validated SIMD lane transfer"),
    }
}
