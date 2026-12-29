use super::super::encoding::sse;
use super::{offset, read, scalar, store};
use crate::x86_64::compiler::encoding::{self, R11, RSP, Size};
use crate::{
    guest::floating::{Floating, LaneOperation},
    x86_64::{Abi, NativeAssembler},
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rx};

pub(super) fn count(value: Floating) -> i32 {
    if scalar(value) {
        1
    } else {
        let bits = if matches!(
            value.view,
            crate::guest::floating::View::A64 { quad: true, .. }
                | crate::guest::floating::View::A32Vector { quad: true }
        ) {
            128
        } else {
            64
        };
        bits / value.format.bits() as i32
    }
}
pub(super) fn inputs(asm: &mut NativeAssembler, value: Floating) {
    if matches!(value.lanes, LaneOperation::Pair) && scalar(value) {
        // Scalar pairwise source operands include the next vector lane.
        let n = offset(value, value.rn);
        encoding::load_vector(asm, 4, R11, n);
    } else {
        read(asm, value, value.rn, Rx::XMM4);
    }
    read(asm, value, value.rm, Rx::XMM5);
}
pub(super) fn extract(
    asm: &mut NativeAssembler,
    double: bool,
    source: Rx,
    lane: i32,
    destination: Rx,
) {
    let shuffle = if double {
        if lane == 0 { 0x44 } else { 0xee }
    } else {
        lane * 0x55
    };
    let (destination, source) = (u8::from(destination), u8::from(source));
    super::super::encoding::sse_immediate(asm, sse::PSHUFD, destination, source, shuffle as u8);
}
pub(super) fn insert(asm: &mut NativeAssembler, double: bool, lane: i32) {
    // SSE2 shifts and OR assemble disjoint zero-extended result lanes.
    if double {
        dynasm!(asm; .arch x64; movq rax, xmm0; movq xmm3, rax);
    } else {
        dynasm!(asm; .arch x64; movd eax, xmm0; movq xmm3, rax);
    }
    let shift = lane * if double { 8 } else { 4 };
    dynasm!(asm; .arch x64; pslldq xmm3, shift as i8; por xmm2, xmm3);
}
pub(super) fn emit_software(
    asm: &mut NativeAssembler,
    value: Floating,
    abi: Abi,
    failure: dynasmrt::DynamicLabel,
) {
    use crate::x86_64::compiler::fp_helpers::{M_SLOT, N_SLOT, RESULT_SLOT};
    inputs(asm, value);
    encoding::store_vector(asm, RSP, N_SLOT, 4);
    encoding::store_vector(asm, RSP, M_SLOT, 5);
    dynasm!(asm; .arch x64; pxor xmm0, xmm0);
    encoding::store_vector(asm, RSP, RESULT_SLOT, 0);
    let helper = crate::x86_64::compiler::fp_helpers::select(value, abi)
        .expect("validated binary software FP helper");
    let bytes = (value.format.bits() / 8) as i32;
    let size = super::lane_size(value.format);
    let mut call = |n: i32, m: i32, result: i32| {
        encoding::load(asm, size, encoding::RAX, RSP, n);
        encoding::load(asm, size, encoding::R10, RSP, m);
        super::pack_half_operation(asm, value);
        dynasm!(asm; .arch x64; mov r9d, 0);
        super::super::native::helper_call(asm, helper, abi, failure);
        encoding::store(asm, size, RSP, result, encoding::RAX);
    };
    match value.lanes {
        LaneOperation::Parallel => {
            for lane in 0..count(value) {
                call(
                    N_SLOT + lane * bytes,
                    M_SLOT + lane * bytes,
                    RESULT_SLOT + lane * bytes,
                )
            }
        }
        LaneOperation::Pair if scalar(value) => call(N_SLOT, N_SLOT + bytes, RESULT_SLOT),
        LaneOperation::Pair => {
            let pairs = count(value) / 2;
            for (source, destination) in
                [(N_SLOT, RESULT_SLOT), (M_SLOT, RESULT_SLOT + pairs * bytes)]
            {
                for pair in 0..pairs {
                    call(
                        source + pair * 2 * bytes,
                        source + (pair * 2 + 1) * bytes,
                        destination + pair * bytes,
                    );
                }
            }
        }
        LaneOperation::Across => {
            call(N_SLOT, N_SLOT + bytes, RESULT_SLOT);
            call(N_SLOT + 2 * bytes, N_SLOT + 3 * bytes, RESULT_SLOT + bytes);
            call(RESULT_SLOT, RESULT_SLOT + bytes, RESULT_SLOT);
            // The second pair's temporary is outside the scalar reduction result.
            if value.double() {
                encoding::store_immediate(asm, Size::Qword, RSP, RESULT_SLOT + bytes, 0);
            } else {
                encoding::store_immediate(asm, Size::Dword, RSP, RESULT_SLOT + bytes, 0);
            }
        }
    }
    encoding::load_vector(asm, 0, RSP, RESULT_SLOT);
    store(asm, value);
}

// RAX/R10 hold zero-extended lane bits; R8/R9 return bit 0 for NaN and
// bit 1 for signaling NaN.
// With FPCR.FZ set, a signaling NaN classifies as quiet, matching the recorded pairwise-add runs.
pub(super) fn classify_nans(asm: &mut NativeAssembler, double: bool) {
    let sign = if double { 63 } else { 31 };
    let quiet = if double { 51 } else { 22 };
    let infinity = if double {
        0x7ff0000000000000_u64
    } else {
        0x7f800000
    };
    let fpcr = crate::x86_64::compiler::layout::registers(crate::a64::A64State::FPCR_OFFSET);
    let a_classified = asm.new_dynamic_label();
    let b_classified = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; mov rcx, QWORD infinity as i64; mov r8, rax; btr r8, BYTE sign; cmp r8, rcx; seta r8b; movzx r8d, r8b; test r8d, r8d; jz =>a_classified; bt rax, BYTE quiet; jc =>a_classified);
    encoding::test_memory(
        asm,
        Size::Dword,
        encoding::Address::based(R11, fpcr),
        1 << 24,
    );
    dynasm!(asm; .arch x64; jnz =>a_classified; or r8d, 2; =>a_classified; mov r9, r10; btr r9, BYTE sign; cmp r9, rcx; seta r9b; movzx r9d, r9b; test r9d, r9d; jz =>b_classified; bt r10, BYTE quiet; jc =>b_classified);
    encoding::test_memory(
        asm,
        Size::Dword,
        encoding::Address::based(R11, fpcr),
        1 << 24,
    );
    dynasm!(asm; .arch x64; jnz =>b_classified; or r9d, 2; =>b_classified);
}
