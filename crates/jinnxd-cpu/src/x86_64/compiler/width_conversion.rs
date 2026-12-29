//! Conversions between half, single and double precision.
#![deny(clippy::float_arithmetic)]
use super::artifact::symbols::{Address, Symbol};
use super::{
    super::{Abi, NativeAssembler, fp::vector_offset},
    encoding::{self, Arithmetic, sse},
    fp_helpers::{N_SLOT, RESULT_SLOT},
    native::Context,
};
use crate::a64::A64State;
use crate::guest::{
    SemanticOptions,
    floating::{
        convert::{Conversion, View},
        format::Format,
    },
};
use crate::x86_64::compiler::encoding::{R8, R11, RAX, RSP, Size};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, dynasm};

pub(super) fn uses_helper(_value: Conversion, _options: SemanticOptions) -> bool {
    true
}
fn bytes(format: Format) -> i32 {
    match format {
        Format::Half => 2,
        Format::Single => 4,
        Format::Double => 8,
    }
}
fn a32_offset(register: u8, format: Format, top: bool) -> i32 {
    if format == Format::Double {
        vector_offset(register / 2) + i32::from(register % 2) * 8
    } else {
        vector_offset(register / 4)
            + i32::from(register % 4) * 4
            + if format == Format::Half && top { 2 } else { 0 }
    }
}
fn load(asm: &mut NativeAssembler, format: Format, offset: i32, stack: bool) {
    if stack {
        match format {
            Format::Half => encoding::load(asm, Size::Word, RAX, RSP, offset),
            Format::Single => encoding::load(asm, Size::Dword, RAX, RSP, offset),
            Format::Double => encoding::load(asm, Size::Qword, RAX, RSP, offset),
        }
    } else {
        match format {
            Format::Half => encoding::load(asm, Size::Word, RAX, R11, offset),
            Format::Single => encoding::load(asm, Size::Dword, RAX, R11, offset),
            Format::Double => encoding::load(asm, Size::Qword, RAX, R11, offset),
        }
    }
}
fn store(asm: &mut NativeAssembler, format: Format, offset: i32, stack: bool) {
    if stack {
        match format {
            Format::Half => encoding::store(asm, Size::Word, RSP, offset, RAX),
            Format::Single => encoding::store(asm, Size::Dword, RSP, offset, RAX),
            Format::Double => encoding::store(asm, Size::Qword, RSP, offset, RAX),
        }
    } else {
        match format {
            Format::Half => encoding::store(asm, Size::Word, R11, offset, RAX),
            Format::Single => encoding::store(asm, Size::Dword, R11, offset, RAX),
            Format::Double => encoding::store(asm, Size::Qword, R11, offset, RAX),
        }
    }
}
// Typed numerical conversion only; native code owns operands and destinations.
fn perform<const SOURCE: u8, const DESTINATION: u8, const A32: bool>(
    context: *mut Context,
    input: u64,
) -> u64 {
    // SAFETY: The running invocation owns the storage. This helper calls no
    // guest callback, so the borrow of the architecture is the only access
    // until it ends; the fault is recorded after it.
    let state = unsafe { &mut (*context).state };
    let format = |format| match format {
        0 => Format::Half,
        1 => Format::Single,
        2 => Format::Double,
        _ => unreachable!("invalid static conversion format"),
    };
    let conversion = Conversion {
        source: format(SOURCE),
        destination: format(DESTINATION),
        view: if A32 {
            View::A32 { top: false }
        } else {
            View::Scalar
        },
        rd: 0,
        rn: 0,
    };
    match conversion.evaluate(state, input, SemanticOptions::SSE2_FAST_FP) {
        Ok(result) => result,
        Err(fault) => {
            // SAFETY: the storage is live and the state borrow has ended.
            unsafe { Context::fail(context, fault) };
            0
        }
    }
}
extern "sysv64" fn system_v<const SOURCE: u8, const DESTINATION: u8, const A32: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    input: u64,
    _: u64,
    _: u64,
) -> u64 {
    perform::<SOURCE, DESTINATION, A32>(context.helper(), input)
}
extern "win64" fn windows<const SOURCE: u8, const DESTINATION: u8, const A32: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    input: u64,
    _: u64,
    _: u64,
) -> u64 {
    perform::<SOURCE, DESTINATION, A32>(context.helper(), input)
}
fn helper(value: Conversion, abi: Abi) -> Address {
    let source = format_tag(value.source);
    let destination = format_tag(value.destination);
    let a32 = matches!(value.view, View::A32 { .. });
    Address::new(
        symbol_address(source, destination, a32, abi),
        Symbol::Width {
            source,
            destination,
            a32,
        },
    )
}
fn format_tag(format: Format) -> u8 {
    match format {
        Format::Half => 0,
        Format::Single => 1,
        Format::Double => 2,
    }
}
macro_rules! conversion_address {
    ($address:ident, $source:expr, $destination:expr, $a32:expr, $abi:expr) => {
        match ($source, $destination) {
            (0, 1) => $address::<0, 1>($a32, $abi),
            (0, 2) => $address::<0, 2>($a32, $abi),
            (1, 0) => $address::<1, 0>($a32, $abi),
            (2, 0) => $address::<2, 0>($a32, $abi),
            (1, 2) => $address::<1, 2>($a32, $abi),
            (2, 1) => $address::<2, 1>($a32, $abi),
            _ => unreachable!("width conversion changes formats"),
        }
    };
}
pub(super) fn symbol_address(source: u8, destination: u8, a32: bool, abi: Abi) -> usize {
    fn address<const SOURCE: u8, const DESTINATION: u8>(a32: bool, abi: Abi) -> usize {
        match (abi, a32) {
            (Abi::SystemV, false) => system_v::<SOURCE, DESTINATION, false> as *const () as usize,
            (Abi::SystemV, true) => system_v::<SOURCE, DESTINATION, true> as *const () as usize,
            (Abi::Windows, false) => windows::<SOURCE, DESTINATION, false> as *const () as usize,
            (Abi::Windows, true) => windows::<SOURCE, DESTINATION, true> as *const () as usize,
        }
    }
    conversion_address!(address, source, destination, a32, abi)
}
// XMM1 contains the selected source lane. Only the low destination lane is
// retained, so the unused packed F16C results cannot change guest state.
fn convert(asm: &mut NativeAssembler, value: Conversion) {
    dynasm!(asm; .arch x64; pxor xmm0, xmm0);
    match (value.source, value.destination) {
        (Format::Single, Format::Double) => dynasm!(asm; .arch x64; cvtss2sd xmm0, xmm1),
        (Format::Double, Format::Single) => dynasm!(asm; .arch x64; cvtsd2ss xmm0, xmm1),
        // VCVTPS2PH keeps its source in ModRM.reg and its destination in ModRM.rm.
        (Format::Single, Format::Half) => {
            encoding::vex_unary_immediate(asm, sse::VCVTPS2PH, 1, 0, 4)
        }
        (Format::Double, Format::Half) => {
            dynasm!(asm; .arch x64; cvtsd2ss xmm0, xmm1);
            encoding::vex_unary_immediate(asm, sse::VCVTPS2PH, 0, 0, 4);
        }
        (Format::Half, Format::Single) => encoding::vex_unary(asm, sse::VCVTPH2PS, 0, 1),
        (Format::Half, Format::Double) => {
            encoding::vex_unary(asm, sse::VCVTPH2PS, 1, 1);
            dynasm!(asm; .arch x64; cvtss2sd xmm0, xmm1);
        }
        _ => unreachable!("validated width conversion changes formats"),
    }
    match value.destination {
        Format::Half => dynasm!(asm; .arch x64; movd eax, xmm0; and eax, 0xffff),
        Format::Single => dynasm!(asm; .arch x64; movd eax, xmm0),
        Format::Double => dynasm!(asm; .arch x64; movq rax, xmm0),
    }
}
// Exact conversions of zero and normal inputs stay native: their results and
// status do not depend on rounding or flush controls, so they need no guest FP
// mode. Exceptional or rounded results use the same format-specific numerical
// contract as semantic execution.
fn numeric(
    asm: &mut NativeAssembler,
    value: Conversion,
    options: SemanticOptions,
    abi: Abi,
    failure: DynamicLabel,
) {
    let fallback = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    let half = value.source == Format::Half || value.destination == Format::Half;
    if !half || options.f16c {
        let native = asm.new_dynamic_label();
        let (mask, shift) = layout(value.source);
        let sign = (bytes(value.source) * 8 - 1) as i8;
        let fpcr = crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET);
        let controls = 0x9f00 | if half { 1 << 26 } else { 0 };
        dynasm!(asm; .arch x64; mov [rsp + 8], rax);
        encoding::test_memory(
            asm,
            Size::Dword,
            encoding::Address::based(R11, fpcr),
            controls,
        );
        dynasm!(asm; .arch x64; jnz =>fallback; mov r8, rax; btr r8, BYTE sign; test r8, r8; jz =>native; mov r8, rax; shr r8, shift);
        encoding::arithmetic_immediate(asm, Arithmetic::And, false, R8, mask);
        dynasm!(asm; .arch x64; jz =>fallback);
        encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, R8, mask);
        dynasm!(asm; .arch x64; je =>fallback);
        if bytes(value.destination) < bytes(value.source) {
            // The result is exact and normal: the dropped fraction bits are zero
            // and the exponent lies within the destination's normal range.
            let (destination_mask, destination_shift) = layout(value.destination);
            let dropped = (1_u64 << (shift - destination_shift)) - 1;
            let rebias = (mask >> 1) - (destination_mask >> 1);
            dynasm!(asm; .arch x64; mov r9, QWORD dropped as i64; test rax, r9; jnz =>fallback);
            encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, R8, rebias + 1);
            dynasm!(asm; .arch x64; jb =>fallback);
            encoding::arithmetic_immediate(
                asm,
                Arithmetic::Compare,
                false,
                R8,
                rebias + destination_mask - 1,
            );
            dynasm!(asm; .arch x64; ja =>fallback);
        }
        dynasm!(asm; .arch x64; =>native; movq xmm1, [rsp + 8]);
        convert(asm, value);
        dynasm!(asm; .arch x64; jmp =>done; =>fallback; mov rax, [rsp + 8]);
    } else {
        dynasm!(asm; .arch x64; =>fallback);
    }
    dynasm!(asm; .arch x64; xor r10d, r10d; xor r9d, r9d);
    super::native::helper_call(asm, helper(value, abi), abi, failure);
    dynasm!(asm; .arch x64; =>done);
}
/// Exponent field mask and fraction width.
fn layout(format: Format) -> (i32, i8) {
    match format {
        Format::Half => (31, 10),
        Format::Single => (255, 23),
        Format::Double => (2047, 52),
    }
}
pub(super) fn emit(
    asm: &mut NativeAssembler,
    value: Conversion,
    options: SemanticOptions,
    abi: Abi,
    failure: DynamicLabel,
) {
    if let View::A32 { top } = value.view {
        load(
            asm,
            value.source,
            a32_offset(value.rn, value.source, top),
            false,
        );
        numeric(asm, value, options, abi, failure);
        store(
            asm,
            value.destination,
            a32_offset(value.rd, value.destination, top),
            false,
        );
    } else {
        let source = vector_offset(value.rn);
        let destination = vector_offset(value.rd);
        let count = match value.view {
            View::Scalar => 1,
            View::Widen { .. } => 16 / bytes(value.destination),
            View::Narrow { .. } => 16 / bytes(value.source),
            View::A32 { .. } => unreachable!(),
        };
        let source_start = if matches!(value.view, View::Widen { upper: true }) {
            8
        } else {
            0
        };
        let destination_start = if matches!(value.view, View::Narrow { upper: true }) {
            8
        } else {
            0
        };
        encoding::load_vector(asm, 2, R11, source);
        dynasm!(asm; .arch x64; pxor xmm3, xmm3);
        if destination_start != 0 {
            encoding::sse_memory(
                asm,
                encoding::sse::MOVQ,
                3,
                encoding::Address::based(R11, destination),
            );
        }
        encoding::store_vector(asm, RSP, N_SLOT, 2);
        encoding::store_vector(asm, RSP, RESULT_SLOT, 3);
        for lane in 0..count {
            let source_byte = source_start + lane * bytes(value.source);
            let destination_byte = destination_start + lane * bytes(value.destination);
            load(asm, value.source, N_SLOT + source_byte, true);
            numeric(asm, value, options, abi, failure);
            store(asm, value.destination, RESULT_SLOT + destination_byte, true);
        }
        encoding::load_vector(asm, 3, RSP, RESULT_SLOT);
        encoding::store_vector(asm, R11, destination, 3);
    }
    dynasm!(asm; .arch x64; mov edx, 0);
}

#[cfg(test)]
pub(in crate::x86_64::compiler) mod fixture;
