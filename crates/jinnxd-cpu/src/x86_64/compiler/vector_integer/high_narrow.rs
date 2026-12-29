use super::{lane, mask, offset, snapshot};
use crate::x86_64::compiler::encoding::{self, R11};
use crate::{guest::vector_integer::VectorInteger, x86_64::NativeAssembler};
use dynasmrt::{DynasmApi, dynasm, x64::Rq};

pub(super) fn emit(asm: &mut NativeAssembler, value: VectorInteger, subtract: bool, round: bool) {
    // Both inputs must survive destination aliases until every lane is packed.
    // Writing the upper destination half retains its original lower half.
    snapshot(asm, value.n, 0);
    snapshot(asm, value.m, 1);
    dynasm!(asm; .arch x64; pxor xmm3, xmm3);
    let width = value.element_bytes;
    for index in 0..8 / width {
        lane(asm, 0, index, width * 2, Rq::RAX);
        lane(asm, 1, index, width * 2, Rq::R8);
        if subtract {
            dynasm!(asm; .arch x64; sub rax, r8);
        } else {
            dynasm!(asm; .arch x64; add rax, r8);
        }
        if round {
            let constant = 1i64 << (width * 8 - 1);
            dynasm!(asm; .arch x64; mov r8, QWORD constant; add rax, r8);
        }
        // The final mask discards carry above the original lane width after
        // extraction; 64-bit input arithmetic wraps in the native register.
        dynasm!(asm; .arch x64; shr rax, (width * 8) as i8);
        mask(asm, Rq::RAX, width);
        dynasm!(asm; .arch x64; movq xmm4, rax);
        if index != 0 {
            dynasm!(asm; .arch x64; pslldq xmm4, (index * width) as i8);
        }
        dynasm!(asm; .arch x64; por xmm3, xmm4);
    }
    let address = offset(value.destination);
    if value.destination.offset == 0 {
        encoding::store_vector(asm, R11, address, 3);
    } else {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            3,
            encoding::Address::based(R11, address),
        );
    }
}
