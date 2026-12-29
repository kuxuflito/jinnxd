//! FMA231 encoding for the allocated three-input primitive.
use super::encoding::{self, Sse, sse};
use crate::x86_64::NativeAssembler;

/// The single-precision FMA231 opcode: `subtract` negates the product and
/// `negate` the addend. VEX.W selects the double forms, packed and scalar
/// alike.
pub(super) fn fused(scalar: bool, subtract: bool, negate: bool) -> Sse {
    match (subtract, negate, scalar) {
        (false, false, false) => sse::VFMADD231PS,
        (false, false, true) => sse::VFMADD231SS,
        (true, false, false) => sse::VFNMADD231PS,
        (true, false, true) => sse::VFNMADD231SS,
        (false, true, false) => sse::VFMSUB231PS,
        (false, true, true) => sse::VFMSUB231SS,
        (true, true, false) => sse::VFNMSUB231PS,
        (true, true, true) => sse::VFNMSUB231SS,
    }
}

pub(super) fn emit(
    asm: &mut NativeAssembler,
    double: bool,
    scalar: bool,
    subtract: bool,
    negate: bool,
    registers: &[u8],
) {
    let [n, m, _a, result]: [u8; 4] = registers.try_into().unwrap();
    let operation = fused(scalar, subtract, negate).wide_if(double);
    encoding::vex(asm, operation, result, n, m);
}

pub(super) fn from_integer(
    asm: &mut NativeAssembler,
    width: crate::a64::Width,
    double: bool,
    vex: bool,
    r: &[u8],
) {
    let (n, m, d) = (r[0], r[1], r[2]);
    let operation = if double { sse::CVTSI2SD } else { sse::CVTSI2SS };
    let operation = match width {
        crate::a64::Width::W32 => operation,
        crate::a64::Width::X64 => operation.wide(),
    };
    if vex {
        encoding::vex(asm, operation, d, n, m);
    } else {
        encoding::sse(asm, operation, d, m);
    }
}
pub(super) fn to_integer(
    asm: &mut NativeAssembler,
    width: crate::a64::Width,
    double: bool,
    r: &[u8],
) {
    let (n, d) = (r[0], r[1]);
    let wide = width == crate::a64::Width::X64;
    encoding::convert_to_integer(asm, double, wide, d, n);
}
