mod estimate;
mod lanes;
mod minmax;
mod pair_add;
pub(super) mod round;

use super::{
    super::{NativeAssembler, fp::vector_offset},
    a32, encoding, fp_allocated,
};
use crate::x86_64::compiler::encoding::{R8, R9, R10, R11, RAX, RCX, RSP, Size};
use crate::{
    a64::{A64State, Nzcv},
    guest::{
        A32Status, GuestState, SemanticOptions,
        floating::compare::Predicate,
        floating::{Floating, LaneOperation, Operation, View, format::Format},
    },
    x86_64::fp_environment::Arithmetic,
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rx};
use std::mem::offset_of;

pub(super) fn supported(value: Floating, options: SemanticOptions) -> bool {
    if value.format == Format::Half {
        return false;
    }
    if matches!(value.view, View::A64 { .. }) {
        return match value.operation {
            Operation::Absolute
            | Operation::Negate
            | Operation::Move
            | Operation::NegativeMultiply => true,
            Operation::Native(_) => {
                options.fast_fp
                    && match value.lanes {
                        LaneOperation::Parallel => true,
                        LaneOperation::Pair if scalar(value) => options.sse3,
                        LaneOperation::Pair => options.sse41,
                        LaneOperation::Across => false,
                    }
            }
            Operation::Difference | Operation::MultiplyAdd { .. } => options.fast_fp,
            Operation::Flags(signaling) => options.fast_fp && (!signaling || options.avx),
            Operation::Compare(predicate) => {
                options.fast_fp && (!predicate.requires_avx() || options.avx)
            }
            Operation::Round(round) => {
                options.sse41 && !matches!(round.mode, crate::guest::floating::round::Mode::Guest)
            }
            Operation::MinMax(_) | Operation::Refine(_) => options.fast_fp && options.sse41,
            Operation::Estimate(operation) => {
                options.fast_fp
                    && options.sse41
                    && !value.double()
                    && !matches!(
                        operation,
                        crate::guest::floating::estimate::Estimate::ReciprocalExponent
                    )
            }
            Operation::MultiplyExtended => false,
        };
    }
    match value.operation {
        Operation::Absolute | Operation::Negate | Operation::Move | Operation::NegativeMultiply => {
            true
        }
        Operation::Native(operation) => match value.lanes {
            LaneOperation::Parallel => options.fast_fp || value.native_without_fast_fp,
            LaneOperation::Pair => {
                matches!(operation, Arithmetic::Add)
                    && options.fast_fp
                    && (!matches!(value.view, View::A64 { scalar: false, .. }) || options.sse41)
            }
            LaneOperation::Across => false,
        },
        Operation::Difference => options.fast_fp,
        Operation::Flags(signaling) => options.fast_fp && (!signaling || options.avx),
        Operation::Compare(predicate) => {
            options.fast_fp && (!predicate.requires_avx() || options.avx)
        }
        Operation::MultiplyAdd { fused, .. } => {
            (options.fast_fp || value.native_without_fast_fp)
                && (!fused || options.fma || matches!(value.view, View::A32Scalar))
        }
        Operation::Round(round) => {
            options.sse41
                && !matches!(round.mode, crate::guest::floating::round::Mode::Guest)
                && (scalar(value)
                    || !matches!(round.mode, crate::guest::floating::round::Mode::Away))
        }
        Operation::MinMax(operation) => {
            options.fast_fp && (operation.raw && !operation.number || options.sse41)
        }
        Operation::Estimate(_) => options.fast_fp && !value.double(),
        Operation::Refine(_) => options.fast_fp,
        Operation::MultiplyExtended => options.fast_fp,
    }
}
fn offset(value: Floating, register: u8) -> i32 {
    match value.view {
        View::A64 { .. } => vector_offset(register),
        View::A32Scalar if value.double() => {
            vector_offset(register / 2) + i32::from(register % 2) * 8
        }
        View::A32Scalar => vector_offset(register / 4) + i32::from(register % 4) * 4,
        View::A32Vector { quad: false } => {
            vector_offset(register / 2) + i32::from(register % 2) * 8
        }
        View::A32Vector { quad: true } => vector_offset(register / 2),
    }
}
fn scalar(value: Floating) -> bool {
    matches!(value.view, View::A32Scalar | View::A64 { scalar: true, .. })
}
fn read(asm: &mut NativeAssembler, value: Floating, register: u8, destination: Rx) {
    let offset = offset(value, register);
    if scalar(value) && !value.double() {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVD_INTO_VECTOR,
            destination as u8,
            encoding::Address::based(R11, offset),
        );
    } else if scalar(value)
        || matches!(
            value.view,
            View::A32Vector { quad: false } | View::A64 { quad: false, .. }
        )
    {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ,
            destination as u8,
            encoding::Address::based(R11, offset),
        );
    } else {
        encoding::load_vector(asm, destination as u8, R11, offset);
    }
}
fn store(asm: &mut NativeAssembler, value: Floating) {
    let offset = offset(value, value.rd);
    match value.view {
        View::A32Scalar if !value.double() => encoding::sse_memory(
            asm,
            encoding::sse::MOVD_FROM_VECTOR,
            0,
            encoding::Address::based(R11, offset),
        ),
        View::A32Scalar | View::A32Vector { quad: false } => encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            0,
            encoding::Address::based(R11, offset),
        ),
        View::A64 { scalar: true, .. } if !value.double() => {
            dynasm!(asm; .arch x64; movd eax, xmm0);
            encoding::store(asm, Size::Qword, R11, offset, RAX);
            encoding::store_immediate(asm, Size::Qword, R11, offset + 8, 0)
        }
        View::A64 { scalar: true, .. } | View::A64 { quad: false, .. } => {
            encoding::sse_memory(
                asm,
                encoding::sse::MOVQ_STORE,
                0,
                encoding::Address::based(R11, offset),
            );
            encoding::store_immediate(asm, Size::Qword, R11, offset + 8, 0)
        }
        _ => encoding::store_vector(asm, R11, offset, 0),
    }
}
fn mask(asm: &mut NativeAssembler, double: bool, sign: bool) {
    let mask = if double {
        1_u64 << 63
    } else {
        0x80000000_80000000
    };
    let mask = if sign { mask } else { !mask };
    dynasm!(asm; .arch x64; mov rax, QWORD mask as i64; movq xmm3, rax; punpcklqdq xmm3, xmm3);
}
fn arithmetic(asm: &mut NativeAssembler, value: Floating, operation: Arithmetic) {
    macro_rules! native {
        ($single:ident, $double:ident, $packed_single:ident, $packed_double:ident) => {
            match (scalar(value), value.double()) {
                (true, false) => dynasm!(asm; .arch x64; $single xmm0, xmm1),
                (true, true) => dynasm!(asm; .arch x64; $double xmm0, xmm1),
                (false, false) => dynasm!(asm; .arch x64; $packed_single xmm0, xmm1),
                (false, true) => dynasm!(asm; .arch x64; $packed_double xmm0, xmm1),
            }
        };
    }
    match operation {
        Arithmetic::Add => native!(addss, addsd, addps, addpd),
        Arithmetic::Subtract => native!(subss, subsd, subps, subpd),
        Arithmetic::Multiply => native!(mulss, mulsd, mulps, mulpd),
        Arithmetic::Divide => native!(divss, divsd, divps, divpd),
        Arithmetic::Sqrt => match (scalar(value), value.double()) {
            (true, false) => dynasm!(asm; .arch x64; sqrtss xmm0, xmm0),
            (true, true) => dynasm!(asm; .arch x64; sqrtsd xmm0, xmm0),
            (false, false) => dynasm!(asm; .arch x64; sqrtps xmm0, xmm0),
            (false, true) => dynasm!(asm; .arch x64; sqrtpd xmm0, xmm0),
        },
    }
}
fn flags_base(value: Floating) -> i32 {
    if matches!(value.view, View::A32Scalar) {
        a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, fp_nzcv))
    } else {
        super::flags::context_offset()
    }
}
fn constant_flags(asm: &mut NativeAssembler, base: i32, rank: u8) {
    if base == super::flags::OFFSET {
        let packed = super::flags::pack(rank) as i32;
        encoding::store_immediate(asm, Size::Dword, R11, base, packed);
        return;
    }
    for (field, bit) in [
        (offset_of!(Nzcv, negative), 3),
        (offset_of!(Nzcv, zero), 2),
        (offset_of!(Nzcv, carry), 1),
        (offset_of!(Nzcv, overflow), 0),
    ] {
        let offset = base + field as i32;
        let flag = i32::from((rank >> bit) & 1);
        encoding::store_immediate(asm, Size::Byte, R11, offset, flag);
    }
}
pub(super) fn emit(
    asm: &mut NativeAssembler,
    value: Floating,
    options: SemanticOptions,
    abi: super::super::Abi,
    failure: dynasmrt::DynamicLabel,
    pc: u64,
    next: Option<u64>,
) {
    if !may_call_helper(value)
        || matches!(value.view, View::A64 { .. }) && matches!(value.operation, Operation::Flags(_))
    {
        emit_fast(asm, value, options);
        return;
    }
    let slow = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    let fpcr = crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET);
    if matches!(value.operation, Operation::Native(Arithmetic::Divide))
        && !scalar(value)
        && matches!(value.view, View::A64 { quad: false, .. })
    {
        // Inactive zero lanes would raise invalid operation.
        dynasm!(asm; .arch x64; jmp =>slow);
    } else {
        // Enabled traps need precise per-operation delivery. A32 vector
        // operations use the standard controls, which round to nearest and
        // never trap; the unit's MXCSR rounds as FPCR selects.
        let controls = if matches!(value.view, View::A32Vector { .. }) {
            3 << 22
        } else {
            0x9f00
        };
        encoding::test_memory(
            asm,
            Size::Dword,
            encoding::Address::based(R11, fpcr),
            controls,
        );
        dynasm!(asm; .arch x64; jnz =>slow);
        guard_inputs(asm, value, slow);
        emit_fast(asm, value, options);
        dynasm!(asm; .arch x64; jmp =>done);
    }
    dynasm!(asm; .arch x64; =>slow);
    super::encoding::store_address(asm, 11, a32::pc_offset(), pc, 0);
    emit_software(asm, value, abi, failure);
    if let Some(next) = next {
        super::encoding::store_address(asm, 11, a32::pc_offset(), next, 0);
    }
    dynasm!(asm; .arch x64; =>done);
}

/// Whether the native path of a supported operation checks its operands and
/// controls and may fall back to the software helper. Estimates run under the guest controls
/// without operand checks.
pub(super) fn may_call_helper(value: Floating) -> bool {
    architectural_arithmetic(value) && !matches!(value.operation, Operation::Estimate(_))
}

pub(super) fn architectural_arithmetic(value: Floating) -> bool {
    matches!(
        value.operation,
        Operation::Native(_)
            | Operation::NegativeMultiply
            | Operation::MultiplyExtended
            | Operation::Difference
            | Operation::MultiplyAdd { .. }
            | Operation::MinMax(_)
            | Operation::Flags(_)
            | Operation::Compare(_)
            | Operation::Round(_)
            | Operation::Estimate(_)
            | Operation::Refine(_)
    )
}

/// Operands for which a native SSE result and its MXCSR status equal ARM's
/// under every FPCR setting the fast path admits. Exponent fields are biased;
/// zero lanes are admitted separately where IEEE and ARM agree on them.
struct Domain {
    low: u32,
    high: u32,
    zero: bool,
    positive: bool,
}
fn domain(value: Floating) -> Domain {
    let (finite, sum, product, product_high) = if value.double() {
        (2046, 53, 523, 1523)
    } else {
        (254, 24, 67, 187)
    };
    let normal = |zero, positive| Domain {
        low: 1,
        high: finite,
        zero,
        positive,
    };
    match value.operation {
        // A nonzero sum of operands at or above this exponent is a multiple of
        // the smaller operand's unit in the last place, so it is never tiny:
        // FZ cannot flush it and ARM and SSE tininess cannot differ.
        Operation::Native(Arithmetic::Add | Arithmetic::Subtract) | Operation::Difference => {
            Domain {
                low: sum,
                high: finite,
                zero: true,
                positive: false,
            }
        }
        // Products and quotients in this range cannot reach the ARM tininess
        // boundary or overflow; accumulation cannot cancel to a tiny value.
        // Helpers check wider precision otherwise.
        Operation::Native(Arithmetic::Multiply)
        | Operation::NegativeMultiply
        | Operation::MultiplyExtended
        | Operation::MultiplyAdd { .. } => Domain {
            low: product,
            high: product_high,
            zero: true,
            positive: false,
        },
        Operation::Native(Arithmetic::Divide) | Operation::Refine(_) => Domain {
            low: product,
            high: product_high,
            zero: false,
            positive: false,
        },
        Operation::Native(Arithmetic::Sqrt) => normal(true, true),
        Operation::Round(_) | Operation::Compare(_) | Operation::Flags(_) => normal(true, false),
        // Signed zero ordering differs from SSE MIN/MAX.
        Operation::MinMax(_) => normal(false, false),
        Operation::Absolute | Operation::Negate | Operation::Move | Operation::Estimate(_) => {
            unreachable!("bitwise operations and estimates have no operand domain")
        }
    }
}

/// Branches to `slow` unless every active lane of every source lies in the
/// operation's domain. NaNs, infinities and subnormals are never admitted.
/// Uses XMM0-XMM5, EAX and flags.
fn guard_inputs(asm: &mut NativeAssembler, value: Floating, slow: dynasmrt::DynamicLabel) {
    let domain = domain(value);
    // Single lanes compare |x|; double lanes compare the high word of |x|.
    let shift = if value.double() { 20 } else { 23 };
    let low = domain.low << shift;
    let high = ((domain.high + 1) << shift) - 1;
    dynasm!(asm; .arch x64; mov eax, low as i32; movd xmm0, eax; pshufd xmm0, xmm0, 0
        ; mov eax, high as i32; movd xmm1, eax; pshufd xmm1, xmm1, 0);
    let bytes = if value.double() { 8 } else { 4 };
    let pair_scalar = matches!(value.lanes, LaneOperation::Pair) && scalar(value);
    // Scalar pairwise sources include the next lane.
    if pair_scalar {
        let n = offset(value, value.rn);
        if value.double() {
            encoding::load_vector(asm, 3, R11, n);
        } else {
            encoding::sse_memory(
                asm,
                encoding::sse::MOVQ,
                3,
                encoding::Address::based(R11, n),
            );
        }
        classify(asm, value.double(), &domain, 2, slow);
    } else {
        read(asm, value, value.rn, Rx::XMM3);
        classify(asm, value.double(), &domain, lanes::count(value), slow);
    }
    let unary = matches!(
        value.operation,
        Operation::Native(Arithmetic::Sqrt) | Operation::Round(_)
    );
    if !(value.zero || unary || pair_scalar || matches!(value.lanes, LaneOperation::Across)) {
        if let Some(element) = value.element {
            let offset = vector_offset(element.vector) + i32::from(element.lane) * bytes;
            if value.double() {
                encoding::sse_memory(
                    asm,
                    encoding::sse::MOVQ,
                    3,
                    encoding::Address::based(R11, offset),
                );
            } else {
                encoding::sse_memory(
                    asm,
                    encoding::sse::MOVD_INTO_VECTOR,
                    3,
                    encoding::Address::based(R11, offset),
                );
            }
            classify(asm, value.double(), &domain, 1, slow);
        } else {
            read(asm, value, value.rm, Rx::XMM3);
            classify(asm, value.double(), &domain, lanes::count(value), slow);
        }
    }
    if matches!(value.operation, Operation::MultiplyAdd { .. }) {
        read(asm, value, value.ra, Rx::XMM3);
        classify(asm, value.double(), &domain, lanes::count(value), slow);
    }
}

// XMM3 holds the source, XMM0/XMM1 the low and high limits for each 32-bit key.
fn classify(
    asm: &mut NativeAssembler,
    double: bool,
    domain: &Domain,
    lanes: i32,
    slow: dynasmrt::DynamicLabel,
) {
    if double {
        dynasm!(asm; .arch x64; pshufd xmm4, xmm3, 0xdd_u8 as i8);
    } else {
        dynasm!(asm; .arch x64; movdqa xmm4, xmm3);
    }
    // XMM5 accumulates rejected lanes: negative where required, then above range.
    if domain.positive {
        dynasm!(asm; .arch x64; movdqa xmm5, xmm4; psrad xmm5, 31);
    }
    dynasm!(asm; .arch x64; pslld xmm4, 1; psrld xmm4, 1; movdqa xmm2, xmm4; pcmpgtd xmm2, xmm1);
    if domain.positive {
        dynasm!(asm; .arch x64; por xmm5, xmm2);
    } else {
        dynasm!(asm; .arch x64; movdqa xmm5, xmm2);
    }
    // Below range, unless the lane is zero and zeros are admitted.
    dynasm!(asm; .arch x64; movdqa xmm2, xmm0; pcmpgtd xmm2, xmm4);
    if domain.zero {
        if double {
            dynasm!(asm; .arch x64; pshufd xmm3, xmm3, 0x88_u8 as i8; por xmm3, xmm4);
        } else {
            dynasm!(asm; .arch x64; movdqa xmm3, xmm4);
        }
        dynasm!(asm; .arch x64; pxor xmm4, xmm4; pcmpeqd xmm4, xmm3; pandn xmm4, xmm2; por xmm5, xmm4);
    } else {
        dynasm!(asm; .arch x64; por xmm5, xmm2);
    }
    let mask = (1 << (4 * lanes)) - 1;
    dynasm!(asm; .arch x64; pmovmskb eax, xmm5; test eax, mask; jnz =>slow);
}

fn emit_fast(asm: &mut NativeAssembler, value: Floating, options: SemanticOptions) {
    if let Operation::MinMax(operation) = value.operation {
        minmax::emit(asm, value, operation);
        return;
    }
    if matches!(value.lanes, LaneOperation::Pair) {
        pair_add::emit(asm, value);
        return;
    }
    let done = asm.new_dynamic_label();
    if let Some((condition, rank)) = value.conditional {
        let execute = asm.new_dynamic_label();
        super::flags::context_condition(asm, condition);
        dynasm!(asm; .arch x64; test r8b, r8b; jnz =>execute);
        constant_flags(asm, super::flags::context_offset(), rank);
        dynasm!(asm; .arch x64; jmp =>done; =>execute);
    }
    read(asm, value, value.rn, Rx::XMM0);
    if value.zero {
        dynasm!(asm; .arch x64; pxor xmm1, xmm1);
    } else if let Some(element) = value.element {
        let offset = vector_offset(element.vector)
            + i32::from(element.lane) * if value.double() { 8 } else { 4 };
        if value.double() {
            encoding::sse_memory(
                asm,
                encoding::sse::MOVQ,
                1,
                encoding::Address::based(R11, offset),
            );
            dynasm!(asm; .arch x64; punpcklqdq xmm1, xmm1);
        } else {
            encoding::sse_memory(
                asm,
                encoding::sse::MOVD_INTO_VECTOR,
                1,
                encoding::Address::based(R11, offset),
            );
            dynasm!(asm; .arch x64; pshufd xmm1, xmm1, 0);
        }
    } else {
        read(asm, value, value.rm, Rx::XMM1);
    }
    match value.operation {
        Operation::Native(operation) => arithmetic(asm, value, operation),
        Operation::Absolute | Operation::Negate => {
            let toggle = matches!(value.operation, Operation::Negate);
            mask(asm, value.double(), toggle);
            if toggle {
                dynasm!(asm; .arch x64; pxor xmm0, xmm3);
            } else {
                dynasm!(asm; .arch x64; pand xmm0, xmm3);
            }
        }
        Operation::Move => {}
        Operation::NegativeMultiply => {
            arithmetic(asm, value, Arithmetic::Multiply);
            mask(asm, value.double(), true);
            dynasm!(asm; .arch x64; pxor xmm0, xmm3);
        }
        Operation::Difference => {
            arithmetic(asm, value, Arithmetic::Subtract);
            mask(asm, value.double(), false);
            dynasm!(asm; .arch x64; pand xmm0, xmm3);
        }
        Operation::MultiplyAdd {
            fused,
            subtract,
            negate,
        } => {
            // Sources are captured before any destination write, including Ra.
            read(asm, value, value.ra, Rx::XMM2);
            if fused && options.fma {
                // Fixed operands are XMM2 (addend/result), XMM0 and XMM1.
                let operation =
                    fp_allocated::fused(scalar(value), subtract, negate).wide_if(value.double());
                encoding::vex(asm, operation, 2, 0, 1);
                dynasm!(asm; .arch x64; movdqa xmm0, xmm2);
            } else {
                arithmetic(asm, value, Arithmetic::Multiply);
                if subtract {
                    mask(asm, value.double(), true);
                    dynasm!(asm; .arch x64; pxor xmm0, xmm3);
                }
                if negate {
                    mask(asm, value.double(), true);
                    dynasm!(asm; .arch x64; pxor xmm2, xmm3);
                }
                dynasm!(asm; .arch x64; movdqa xmm1, xmm0; movdqa xmm0, xmm2);
                arithmetic(asm, value, Arithmetic::Add);
            }
        }
        Operation::Compare(predicate) => {
            if value.absolute {
                mask(asm, value.double(), false);
                dynasm!(asm; .arch x64; pand xmm0, xmm3; pand xmm1, xmm3);
            }
            let predicate = match predicate {
                Predicate::Equal => 0,
                Predicate::Less => 1,
                Predicate::LessEqual => 2,
                Predicate::Greater => {
                    dynasm!(asm; .arch x64; movdqa xmm2, xmm0; movdqa xmm0, xmm1; movdqa xmm1, xmm2);
                    1
                }
                Predicate::GreaterEqual => {
                    dynasm!(asm; .arch x64; movdqa xmm2, xmm0; movdqa xmm0, xmm1; movdqa xmm1, xmm2);
                    2
                }
            };
            match (scalar(value), value.double()) {
                (true, false) => dynasm!(asm; .arch x64; cmpss xmm0, xmm1, predicate),
                (true, true) => dynasm!(asm; .arch x64; cmpsd xmm0, xmm1, predicate),
                (false, false) => dynasm!(asm; .arch x64; cmpps xmm0, xmm1, predicate),
                (false, true) => dynasm!(asm; .arch x64; cmppd xmm0, xmm1, predicate),
            }
        }
        Operation::Flags(_) => {
            if value.double() {
                dynasm!(asm; .arch x64; ucomisd xmm0, xmm1);
            } else {
                dynasm!(asm; .arch x64; ucomiss xmm0, xmm1);
            }
            let base = flags_base(value);
            if base == super::flags::OFFSET {
                super::flags::pack_floating_flags(asm);
                encoding::store(asm, Size::Dword, R11, base, RAX);
            } else {
                let n = base + offset_of!(Nzcv, negative) as i32;
                let z = base + offset_of!(Nzcv, zero) as i32;
                let c = base + offset_of!(Nzcv, carry) as i32;
                let v = base + offset_of!(Nzcv, overflow) as i32;
                dynasm!(asm; .arch x64; setp r8b; setnp r9b; setb al; sete cl; setae r10b; and al, r9b; and cl, r9b; or r10b, r8b);
                encoding::store(asm, Size::Byte, R11, n, RAX);
                encoding::store(asm, Size::Byte, R11, z, RCX);
                encoding::store(asm, Size::Byte, R11, c, R10);
                encoding::store(asm, Size::Byte, R11, v, R8);
            }
        }
        Operation::Round(round) => round::emit(asm, value, round),
        Operation::Estimate(operation) => estimate::estimate(asm, value, operation),
        Operation::Refine(operation) => estimate::refine(asm, value, operation, options),
        Operation::MultiplyExtended => arithmetic(asm, value, Arithmetic::Multiply),
        Operation::MinMax(_) => {
            unreachable!("floating policy was not admitted to native emission")
        }
    }
    if !matches!(value.operation, Operation::Flags(_)) {
        store(asm, value);
    }
    dynasm!(asm; .arch x64; =>done);
}

pub(super) fn emit_software(
    asm: &mut NativeAssembler,
    value: Floating,
    abi: super::super::Abi,
    failure: dynasmrt::DynamicLabel,
) {
    if matches!(value.operation, Operation::MinMax(_)) || matches!(value.lanes, LaneOperation::Pair)
    {
        lanes::emit_software(asm, value, abi, failure);
        return;
    }
    use super::fp_helpers::{A_SLOT, M_SLOT, N_SLOT, RESULT_SLOT};
    let done = asm.new_dynamic_label();
    if let Some((condition, rank)) = value.conditional {
        let execute = asm.new_dynamic_label();
        super::flags::context_condition(asm, condition);
        dynasm!(asm; .arch x64; test r8b, r8b; jnz =>execute);
        constant_flags(asm, super::flags::context_offset(), rank);
        dynasm!(asm; .arch x64; jmp =>done; =>execute);
    }
    // Keep every source and accumulator live across calls and overlapping
    // destinations. The result remains private until all helper calls succeed.
    read(asm, value, value.rn, Rx::XMM0);
    if value.zero {
        dynasm!(asm; .arch x64; pxor xmm1, xmm1);
    } else if let Some(element) = value.element {
        encoding::load_vector(asm, 1, R11, vector_offset(element.vector));
    } else {
        read(asm, value, value.rm, Rx::XMM1);
    }
    read(asm, value, value.ra, Rx::XMM2);
    encoding::store_vector(asm, RSP, N_SLOT, 0);
    encoding::store_vector(asm, RSP, M_SLOT, 1);
    encoding::store_vector(asm, RSP, A_SLOT, 2);
    dynasm!(asm; .arch x64; pxor xmm0, xmm0);
    encoding::store_vector(asm, RSP, RESULT_SLOT, 0);
    let count = if matches!(value.operation, Operation::Flags(_)) {
        1
    } else {
        lanes::count(value)
    };
    let helper = super::fp_helpers::select(value, abi).expect("validated software FP helper");
    let size = lane_size(value.format);
    for lane in 0..count {
        let offset = lane * (value.format.bits() / 8) as i32;
        encoding::load(asm, size, RAX, RSP, N_SLOT + offset);
        let m_offset = value.element.map_or(offset, |element| {
            i32::from(element.lane) * (value.format.bits() / 8) as i32
        });
        encoding::load(asm, size, R10, RSP, M_SLOT + m_offset);
        encoding::load(asm, size, R9, RSP, A_SLOT + offset);
        let bit = (value.format.bits() - 1) as i8;
        if value.absolute {
            dynasm!(asm; .arch x64; btr rax, BYTE bit; btr r10, BYTE bit);
        }
        if let Operation::MultiplyAdd {
            fused,
            subtract,
            negate,
        } = value.operation
        {
            if negate {
                dynasm!(asm; .arch x64; btc r9, BYTE bit);
            }
            if subtract && fused {
                dynasm!(asm; .arch x64; btc rax, BYTE bit);
            }
        }
        pack_half_operation(asm, value);
        super::native::helper_call(asm, helper, abi, failure);
        let size = if matches!(value.operation, Operation::Flags(_)) {
            Size::Qword
        } else {
            size
        };
        encoding::store(asm, size, RSP, RESULT_SLOT + offset, RAX);
    }
    if matches!(value.operation, Operation::Flags(_)) {
        let base = flags_base(value);
        encoding::load(asm, Size::Dword, RAX, RSP, RESULT_SLOT);
        if base == super::flags::OFFSET {
            super::flags::pack_nibble_eax(asm);
            encoding::store(asm, Size::Dword, R11, base, RAX);
        } else {
            for (field, bit) in [
                (offset_of!(Nzcv, negative), 3),
                (offset_of!(Nzcv, zero), 2),
                (offset_of!(Nzcv, carry), 1),
                (offset_of!(Nzcv, overflow), 0),
            ] {
                let offset = base + field as i32;
                dynasm!(asm; .arch x64; mov ecx, eax; shr ecx, BYTE bit; and ecx, 1);
                encoding::store(asm, Size::Byte, R11, offset, RCX);
            }
        }
    } else {
        encoding::load_vector(asm, 0, RSP, RESULT_SLOT);
        store(asm, value);
    }
    dynasm!(asm; .arch x64; mov edx, 0; =>done);
}

fn lane_size(format: Format) -> Size {
    match format {
        Format::Half => Size::Word,
        Format::Single => Size::Dword,
        Format::Double => Size::Qword,
    }
}

fn pack_half_operation(asm: &mut NativeAssembler, value: Floating) {
    if let Some(operation) = super::fp_helpers::half_operation(value) {
        let tag = i32::from(operation) << 16;
        dynasm!(asm; .arch x64; or rax, tag);
    }
}
