use super::{absolute, lane, mask, offset, sign_extend, snapshot};
use crate::guest::vector_integer::{Binary, VectorInteger, Widening};
use crate::x86_64::NativeAssembler;
use crate::x86_64::compiler::encoding::{self, R11};
use dynasmrt::{DynasmApi, dynasm, x64::Rq};

fn input(asm: &mut NativeAssembler, source: u8, index: u8, width: u8, register: Rq, signed: bool) {
    lane(asm, source, index, width, register);
    if signed {
        sign_extend(asm, register, width);
    }
}

pub(super) fn emit(asm: &mut NativeAssembler, value: VectorInteger, kind: Widening) {
    snapshot(asm, value.n, 0);
    snapshot(asm, value.m, 1);
    snapshot(asm, value.destination, 2);
    dynasm!(asm; .arch x64; pxor xmm3, xmm3);
    let width = value.element_bytes;
    let small = width / 2;
    for index in 0..value.destination.bytes / width {
        match kind {
            Widening::PairAdd { accumulate } => {
                input(asm, 0, index * 2, small, Rq::RAX, value.signed);
                input(asm, 0, index * 2 + 1, small, Rq::R8, value.signed);
                dynasm!(asm; .arch x64; add rax, r8);
                if accumulate {
                    lane(asm, 2, index, width, Rq::R9);
                    dynasm!(asm; .arch x64; add rax, r9);
                }
            }
            Widening::FixedShift => {
                input(asm, 0, index, small, Rq::RAX, value.signed);
                dynasm!(asm; .arch x64; shl rax, (small * 8) as i8);
            }
            Widening::AcrossAdd => {
                input(asm, 0, 0, small, Rq::RAX, value.signed);
                for lane_index in 1..value.n.bytes / small {
                    input(asm, 0, lane_index, small, Rq::R8, value.signed);
                    dynasm!(asm; .arch x64; add rax, r8);
                }
            }
            _ => {
                let n_width = if matches!(kind, Widening::Binary { wide_n: true, .. }) {
                    width
                } else {
                    small
                };
                input(asm, 0, index, n_width, Rq::RAX, value.signed);
                input(
                    asm,
                    1,
                    value.m_element.unwrap_or(index),
                    small,
                    Rq::R8,
                    value.signed,
                );
                match kind {
                    Widening::Binary {
                        kind: Binary::Add, ..
                    } => dynasm!(asm; .arch x64; add rax, r8),
                    Widening::Binary {
                        kind: Binary::Subtract,
                        ..
                    } => dynasm!(asm; .arch x64; sub rax, r8),
                    Widening::Binary {
                        kind: Binary::Multiply,
                        ..
                    } => dynasm!(asm; .arch x64; imul rax, r8),
                    Widening::MultiplyAccumulate { subtract } => {
                        lane(asm, 2, index, width, Rq::R9);
                        dynasm!(asm; .arch x64; imul rax, r8);
                        if subtract {
                            dynasm!(asm; .arch x64; sub r9, rax; mov rax, r9);
                        } else {
                            dynasm!(asm; .arch x64; add rax, r9);
                        }
                    }
                    Widening::AbsoluteDifference { accumulate } => {
                        dynasm!(asm; .arch x64; sub rax, r8);
                        absolute(asm);
                        if accumulate {
                            lane(asm, 2, index, width, Rq::R9);
                            dynasm!(asm; .arch x64; add rax, r9);
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        mask(asm, Rq::RAX, width);
        dynasm!(asm; .arch x64; movq xmm4, rax);
        if index != 0 {
            dynasm!(asm; .arch x64; pslldq xmm4, (index * width) as i8);
        }
        dynasm!(asm; .arch x64; por xmm3, xmm4);
    }
    let address = offset(value.destination);
    if !value.a64 && value.destination.bytes == 8 {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            3,
            encoding::Address::based(R11, address),
        );
    } else {
        encoding::store_vector(asm, R11, address, 3);
    }
}
