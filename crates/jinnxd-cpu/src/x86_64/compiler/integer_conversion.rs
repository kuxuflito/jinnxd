//! Conversions between floating-point and fixed-point or integer values.
#![deny(clippy::float_arithmetic)]
use super::artifact::symbols::{Address, Symbol};
use super::encoding::{self, Arithmetic, R8, R11, RAX, RSP, Size};
use super::{
    super::{Abi, NativeAssembler, fp::vector_offset},
    fp_helpers::{N_SLOT, RESULT_SLOT},
    native::Context,
};
use crate::{
    a64::A64State,
    guest::{
        SemanticOptions,
        floating::{
            integer_convert::{Direction, IntegerConversion, View},
            round::Mode,
        },
    },
};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, dynasm, x64::Rx};
use std::mem::offset_of;

pub(super) fn uses_helper(_value: IntegerConversion, _options: SemanticOptions) -> bool {
    true
}
pub(super) fn needs_round(_value: IntegerConversion, _options: SemanticOptions) -> bool {
    false
}
fn power(double: bool, exponent: i32) -> u64 {
    if double {
        ((1023 + exponent) as u64) << 52
    } else {
        ((127 + exponent) as u64) << 23
    }
}
fn constant(asm: &mut NativeAssembler, bits: u64) {
    dynasm!(asm; .arch x64; mov rax, QWORD bits as i64; movq xmm1, rax);
}
fn multiply(asm: &mut NativeAssembler, double: bool) {
    if double {
        dynasm!(asm; .arch x64; mulsd xmm0, xmm1);
    } else {
        dynasm!(asm; .arch x64; mulss xmm0, xmm1);
    }
}
fn from_signed(asm: &mut NativeAssembler, double: bool, destination: Rx) {
    let vector = u8::from(destination);
    super::encoding::sse(asm, super::encoding::sse::PXOR, vector, vector);
    if double {
        dynasm!(asm; .arch x64; cvtsi2sd Rx(destination), rax);
    } else {
        dynasm!(asm; .arch x64; cvtsi2ss Rx(destination), rax);
    }
}
fn to_signed(asm: &mut NativeAssembler, double: bool, bits: u8) {
    match (double, bits) {
        (false, 32) => dynasm!(asm; .arch x64; cvttss2si eax, xmm0),
        (true, 32) => dynasm!(asm; .arch x64; cvttsd2si eax, xmm0),
        (false, 64) => dynasm!(asm; .arch x64; cvttss2si rax, xmm0),
        (true, 64) => dynasm!(asm; .arch x64; cvttsd2si rax, xmm0),
        _ => unreachable!("validated integer conversion width"),
    }
}
fn integer_to_float(asm: &mut NativeAssembler, value: IntegerConversion) {
    if value.signed && value.integer_bits == 32 {
        dynasm!(asm; .arch x64; movsxd rax, eax);
    }
    from_signed(asm, value.double, Rx::XMM0);
    if value.fractional_bits != 0 {
        constant(asm, power(value.double, -i32::from(value.fractional_bits)));
        multiply(asm, value.double);
    }
    if value.double {
        dynasm!(asm; .arch x64; movq rax, xmm0);
    } else {
        dynasm!(asm; .arch x64; movd eax, xmm0);
    }
}

// Numerical parameters are separate from instruction decoding and register
// access. The helper receives one lane and updates only architectural FP status.
fn parameters(value: IntegerConversion) -> u64 {
    let round = match value.direction {
        Direction::IntegerToFloat => 6,
        Direction::FloatToInteger(r) => match r {
            Mode::Nearest => 0,
            Mode::Plus => 1,
            Mode::Minus => 2,
            Mode::Zero => 3,
            Mode::Away => 4,
            Mode::Guest => 5,
        },
    };
    round
        | (u64::from(value.double) << 3)
        | (u64::from(value.signed) << 4)
        | (u64::from(value.integer_bits == 64) << 5)
        | (u64::from(matches!(value.view, View::A32Vector { .. })) << 6)
        | (u64::from(value.fractional_bits) << 8)
}
fn perform(context: *mut Context, input: u64, parameters: u64) -> u64 {
    // SAFETY: The running invocation owns the storage. This helper calls no
    // guest callback, so the borrow of the architecture is the only access
    // until it ends; the fault is recorded after it.
    let state = unsafe { &mut (*context).state };
    let mode = match parameters & 7 {
        0 => Mode::Nearest,
        1 => Mode::Plus,
        2 => Mode::Minus,
        3 => Mode::Zero,
        4 => Mode::Away,
        5 => Mode::Guest,
        6 => Mode::Zero,
        _ => unreachable!(),
    };
    let value = IntegerConversion {
        direction: if parameters & 7 == 6 {
            Direction::IntegerToFloat
        } else {
            Direction::FloatToInteger(mode)
        },
        view: if parameters & 64 != 0 {
            View::A32Vector { quad: false }
        } else {
            View::Scalar
        },
        double: parameters & 8 != 0,
        signed: parameters & 16 != 0,
        integer_bits: if parameters & 32 != 0 { 64 } else { 32 },
        fractional_bits: (parameters >> 8) as u8,
        rd: 0,
        rn: 0,
    };
    match value.evaluate(state, input, SemanticOptions::SSE2_FAST_FP) {
        Ok(result) => result,
        Err(fault) => {
            // SAFETY: the storage is live and the state borrow has ended.
            unsafe { Context::fail(context, fault) };
            0
        }
    }
}
extern "sysv64" fn system_v(
    context: crate::x86_64::compiler::link::CodeContext,
    input: u64,
    parameters: u64,
    _: u64,
) -> u64 {
    perform(context.helper(), input, parameters)
}
extern "win64" fn windows(
    context: crate::x86_64::compiler::link::CodeContext,
    input: u64,
    parameters: u64,
    _: u64,
) -> u64 {
    perform(context.helper(), input, parameters)
}

/// Float-to-integer conversion is native when no FPCR trap is enabled and the
/// scaled magnitude is in range; integer-to-float conversion when it is exact.
/// The helper converts every other input.
fn numeric(asm: &mut NativeAssembler, value: IntegerConversion, abi: Abi, failure: DynamicLabel) {
    let fallback = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; mov [rsp + 8], rax);
    match value.direction {
        Direction::IntegerToFloat => {
            // This interval is exactly representable, including signed
            // endpoints, so neither rounding nor status applies.
            let exact = 1_i64 << if value.double { 53 } else { 24 };
            if value.signed && value.integer_bits == 32 {
                dynasm!(asm; .arch x64; movsxd rax,eax);
            }
            dynasm!(asm; .arch x64; mov r8,QWORD exact; cmp rax,r8; jg =>fallback);
            if value.signed {
                dynasm!(asm; .arch x64; mov r8,QWORD -exact; cmp rax,r8; jl =>fallback);
            } else {
                dynasm!(asm; .arch x64; test rax,rax; js =>fallback);
            }
            dynasm!(asm; .arch x64; mov rax,[rsp + 8]);
            integer_to_float(asm, value);
        }
        Direction::FloatToInteger(mode) => {
            let native = asm.new_dynamic_label();
            let fpcr = crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET);
            let (fraction, bias) = if value.double { (52, 1023) } else { (23, 127) };
            let sign = if value.double { 63 } else { 31 };
            // Scaled magnitudes below 2^(bits-1) are in range for the signed
            // truncation, so it raises at most inexact, as ARM does.
            let largest =
                bias + i32::from(value.integer_bits) - 2 - i32::from(value.fractional_bits);
            encoding::test_memory(
                asm,
                Size::Dword,
                encoding::Address::based(R11, fpcr),
                0x9f00,
            );
            dynasm!(asm; .arch x64; jnz =>fallback; mov r8, rax; btr r8, BYTE sign; test r8, r8; jz =>native; shr r8, BYTE fraction; jz =>fallback);
            encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, R8, largest);
            dynasm!(asm; .arch x64; jg =>fallback);
            if !value.signed {
                dynasm!(asm; .arch x64; bt rax, BYTE sign; jc =>fallback);
            }
            dynasm!(asm; .arch x64; =>native; movq xmm0,[rsp + 8]);
            if value.fractional_bits != 0 {
                constant(asm, power(value.double, i32::from(value.fractional_bits)));
                multiply(asm, value.double);
            }
            to_signed(asm, value.double, value.integer_bits);
            if !matches!(mode, Mode::Zero) {
                // Truncation matches the other rounding modes only for integral
                // values. The conversion back is exact; a fractional input has
                // raised inexact, which the helper's result raises too.
                match (value.double, value.integer_bits) {
                    (false, 32) => dynasm!(asm; .arch x64; cvtsi2ss xmm1, eax; ucomiss xmm0, xmm1),
                    (false, _) => dynasm!(asm; .arch x64; cvtsi2ss xmm1, rax; ucomiss xmm0, xmm1),
                    (true, 32) => dynasm!(asm; .arch x64; cvtsi2sd xmm1, eax; ucomisd xmm0, xmm1),
                    (true, _) => dynasm!(asm; .arch x64; cvtsi2sd xmm1, rax; ucomisd xmm0, xmm1),
                }
                dynasm!(asm; .arch x64; jne =>fallback);
            }
        }
    }
    dynasm!(asm; .arch x64; jmp =>done
        ; =>fallback; mov rax,[rsp + 8]; mov r10,QWORD parameters(value) as i64; xor r9d,r9d);
    let address = Address::new(symbol_address(abi), Symbol::Integer);
    super::native::helper_call(asm, address, abi, failure);
    dynasm!(asm; .arch x64; =>done);
}
fn scalar_offset(register: u8, double: bool) -> i32 {
    if double {
        vector_offset(register / 2) + i32::from(register % 2) * 8
    } else {
        vector_offset(register / 4) + i32::from(register % 4) * 4
    }
}
pub(super) fn emit(
    asm: &mut NativeAssembler,
    value: IntegerConversion,
    _options: SemanticOptions,
    abi: Abi,
    failure: DynamicLabel,
) {
    let to_float = matches!(value.direction, Direction::IntegerToFloat);
    let (source, input_bytes, count) = match value.view {
        View::General if to_float => (
            crate::x86_64::compiler::layout::registers(offset_of!(A64State, x))
                + i32::from(value.rn) * 8,
            i32::from(value.integer_bits / 8),
            1,
        ),
        View::General | View::Scalar => {
            (vector_offset(value.rn), if value.double { 8 } else { 4 }, 1)
        }
        View::Vector { quad } => (
            vector_offset(value.rn),
            i32::from(value.integer_bits / 8),
            if quad { 16 } else { 8 } / i32::from(value.integer_bits / 8),
        ),
        View::A32Scalar => (
            scalar_offset(value.rn, !to_float && value.double),
            if !to_float && value.double { 8 } else { 4 },
            1,
        ),
        View::A32Vector { quad } => (scalar_offset(value.rn, true), 4, if quad { 4 } else { 2 }),
    };
    dynasm!(asm; .arch x64; pxor xmm5, xmm5);
    if matches!(value.view, View::General) && to_float && value.rn == 31 {
        dynasm!(asm; .arch x64; pxor xmm4, xmm4);
    } else {
        match input_bytes * count {
            4 => encoding::sse_memory(
                asm,
                encoding::sse::MOVD_INTO_VECTOR,
                4,
                encoding::Address::based(R11, source),
            ),
            8 => encoding::sse_memory(
                asm,
                encoding::sse::MOVQ,
                4,
                encoding::Address::based(R11, source),
            ),
            16 => encoding::load_vector(asm, 4, R11, source),
            _ => unreachable!("validated integer conversion source width"),
        }
    }
    encoding::store_vector(asm, RSP, N_SLOT, 4);
    encoding::store_vector(asm, RSP, RESULT_SLOT, 5);
    let output_bytes = if to_float {
        if value.double { 8 } else { 4 }
    } else {
        i32::from(value.integer_bits / 8)
    };
    for lane in 0..count {
        let offset = N_SLOT + lane * input_bytes;
        if input_bytes == 4 {
            encoding::load(asm, Size::Dword, RAX, RSP, offset);
        } else {
            encoding::load(asm, Size::Qword, RAX, RSP, offset);
        }
        numeric(asm, value, abi, failure);
        let offset = RESULT_SLOT + lane * output_bytes;
        if output_bytes == 4 {
            encoding::store(asm, Size::Dword, RSP, offset, RAX);
        } else {
            encoding::store(asm, Size::Qword, RSP, offset, RAX);
        }
    }
    encoding::load_vector(asm, 5, RSP, RESULT_SLOT);

    let destination = match value.view {
        View::General if !to_float => {
            crate::x86_64::compiler::layout::registers(offset_of!(A64State, x))
                + i32::from(value.rd) * 8
        }
        View::A32Scalar => scalar_offset(value.rd, to_float && value.double),
        View::A32Vector { .. } => scalar_offset(value.rd, true),
        _ => vector_offset(value.rd),
    };
    match value.view {
        View::General if !to_float => {
            if value.rd != 31 {
                encoding::sse_memory(
                    asm,
                    encoding::sse::MOVQ_STORE,
                    5,
                    encoding::Address::based(R11, destination),
                );
            }
        }
        View::A32Scalar if output_bytes == 4 => encoding::sse_memory(
            asm,
            encoding::sse::MOVD_FROM_VECTOR,
            5,
            encoding::Address::based(R11, destination),
        ),
        View::A32Scalar | View::A32Vector { quad: false } => encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            5,
            encoding::Address::based(R11, destination),
        ),
        _ => encoding::store_vector(asm, R11, destination, 5),
    }
    dynasm!(asm; .arch x64; mov edx, 0);
}

pub(super) fn symbol_address(abi: Abi) -> usize {
    match abi {
        Abi::SystemV => system_v as *const () as usize,
        Abi::Windows => windows as *const () as usize,
    }
}

#[cfg(test)]
pub(in crate::x86_64::compiler) mod fixture;
