use super::{
    super::NativeAssembler,
    encoding::{self, Arithmetic, Unary, sse},
    ir::Operation,
};

pub(super) fn emit(asm: &mut NativeAssembler, operation: Operation, registers: &[u8]) {
    let n = registers[0];
    let d = registers[registers.len() - 1];
    match operation {
        Operation::VectorAny { vex } => {
            if vex {
                encoding::vex_unary(asm, sse::PMOVMSKB, d, n);
            } else {
                encoding::sse(asm, sse::PMOVMSKB, d, n);
            }
            encoding::unary(asm, Unary::Negate, false, d);
            encoding::arithmetic(asm, Arithmetic::SubtractWithBorrow, false, d, d);
            encoding::arithmetic_immediate(asm, Arithmetic::And, false, d, 1 << 27);
        }
        Operation::VectorGet {
            bytes: 8,
            lane: 0,
            vex,
        } => {
            let opcode = sse::MOVD_FROM_VECTOR.wide();
            if vex {
                encoding::vex_unary(asm, opcode, n, d);
            } else {
                encoding::sse(asm, opcode, n, d);
            }
        }
        Operation::VectorGet { bytes, lane, vex } => {
            // PEXTRW keeps the general register in ModRM.reg; the others keep the vector there.
            let (opcode, reg, rm) = match bytes {
                1 => (sse::PEXTRB, n, d),
                2 => (sse::PEXTRW, d, n),
                4 => (sse::PEXTRD, n, d),
                8 => (sse::PEXTRD.wide(), n, d),
                _ => unreachable!(),
            };
            if vex {
                encoding::vex_unary_immediate(asm, opcode, reg, rm, lane);
            } else {
                encoding::sse_immediate(asm, opcode, reg, rm, lane);
            }
        }
        Operation::VectorPut { bytes, lane, vex } => {
            let m = registers[1];
            let opcode = match bytes {
                1 => sse::PINSRB,
                2 => sse::PINSRW,
                4 => sse::PINSRD,
                8 => sse::PINSRD.wide(),
                _ => unreachable!(),
            };
            if vex {
                encoding::vex_immediate(asm, opcode, d, n, m, lane);
            } else {
                encoding::sse_immediate(asm, opcode, d, m, lane);
            }
        }
        _ => unreachable!(),
    }
}
