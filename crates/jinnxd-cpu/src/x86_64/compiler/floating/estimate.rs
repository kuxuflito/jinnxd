use super::super::encoding::{self, sse};
use super::{Floating, NativeAssembler, SemanticOptions, View, arithmetic, scalar};
use crate::guest::floating::estimate::{Estimate, Refine};
use crate::x86_64::fp_environment::Arithmetic;
use dynasmrt::{DynasmApi, dynasm, x64::Rx};

fn constant(asm: &mut NativeAssembler, register: Rx, bits: u64, double: bool) {
    if double {
        dynasm!(asm; .arch x64; mov rax, QWORD bits as i64; movq Rx(register), rax);
        let vector = u8::from(register);
        encoding::sse(asm, sse::PUNPCKLQDQ, vector, vector);
    } else {
        dynasm!(asm; .arch x64; mov eax, bits as i32);
        let vector = u8::from(register);
        encoding::sse(asm, sse::MOVD_INTO_VECTOR, vector, encoding::RAX);
        encoding::sse_immediate(asm, sse::PSHUFD, vector, vector, 0);
    }
}

/// Fast-FP single-precision estimates (scalar and vector FRECPE and FRSQRTE, VRECPE, VRSQRTE) from
/// the host's approximate reciprocal instructions. The source and result are in XMM0.
pub(super) fn estimate(asm: &mut NativeAssembler, value: Floating, operation: Estimate) {
    let scalar = scalar(value);
    if !matches!(value.view, View::A64 { .. }) {
        match operation {
            Estimate::Reciprocal => dynasm!(asm; .arch x64; rcpps xmm0, xmm0),
            Estimate::ReciprocalSqrt => dynasm!(asm; .arch x64; rsqrtps xmm0, xmm0),
            Estimate::ReciprocalExponent => unreachable!("A32 has no exponent estimate"),
        }
        return;
    }
    match (operation, scalar) {
        (Estimate::Reciprocal, true) => dynasm!(asm; .arch x64; rcpss xmm0, xmm0),
        (Estimate::Reciprocal, false) => dynasm!(asm; .arch x64; rcpps xmm0, xmm0),
        // RSQRT treats subnormals as zero, unlike Arm.
        (Estimate::ReciprocalSqrt, true) => {
            dynasm!(asm; .arch x64; sqrtss xmm0, xmm0; rcpss xmm0, xmm0)
        }
        (Estimate::ReciprocalSqrt, false) => {
            dynasm!(asm; .arch x64; sqrtps xmm0, xmm0; rcpps xmm0, xmm0)
        }
        (Estimate::ReciprocalExponent, _) => {
            unreachable!("FRECPX uses the software helper")
        }
    }
    round_32_exp8(asm);
}

/// Rounds single-precision lanes to an 8-bit mantissa, keeping NaN and
/// infinity lanes. Uses XMM1-XMM3 and EAX.
fn round_32_exp8(asm: &mut NativeAssembler) {
    const ROUND: u64 = 0x4000;
    const TRUNCATE: u64 = 0xffff8000;
    const EXPONENT: u64 = 0x7f800000;
    dynasm!(asm; .arch x64; movdqa xmm2, xmm0);
    constant(asm, Rx::XMM3, EXPONENT, false);
    dynasm!(asm; .arch x64; pand xmm0, xmm3; pcmpeqd xmm0, xmm3);
    constant(asm, Rx::XMM1, ROUND, false);
    dynasm!(asm; .arch x64; paddd xmm1, xmm2);
    constant(asm, Rx::XMM3, TRUNCATE, false);
    // BLENDVPS selects the original NaN and infinity lanes under the XMM0 mask.
    dynasm!(asm; .arch x64; pand xmm1, xmm3; blendvps xmm1, xmm2; movdqa xmm0, xmm1);
}

pub(super) fn refine(
    asm: &mut NativeAssembler,
    value: Floating,
    operation: Refine,
    _options: SemanticOptions,
) {
    let sqrt = matches!(operation, Refine::ReciprocalSqrt);
    let constant_bits = match (value.double(), sqrt) {
        (false, false) => 0x40000000,
        (false, true) => 0x40400000,
        (true, false) => 0x4000000000000000,
        (true, true) => 0x4008000000000000,
    };
    constant(asm, Rx::XMM3, constant_bits, value.double());
    // Guarded normal A64 sources use one negative-product FMA. In this domain
    // halving the sqrt step is exact and cannot encounter a subnormal boundary.
    let operation =
        super::super::fp_allocated::fused(scalar(value), true, false).wide_if(value.double());
    encoding::vex(asm, operation, 3, 0, 1);
    dynasm!(asm; .arch x64; movdqa xmm0, xmm3);
    if sqrt {
        constant(
            asm,
            Rx::XMM1,
            if value.double() {
                0x3fe0000000000000
            } else {
                0x3f000000
            },
            value.double(),
        );
        arithmetic(asm, value, Arithmetic::Multiply);
    }
}
