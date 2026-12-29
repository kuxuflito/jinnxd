use crate::{
    a64::{A64State, Nzcv},
    guest::{A32Status, ExecutionMode, GuestState},
};

pub(super) fn number(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}
fn words(value: &str) -> Vec<u64> {
    value.split(',').map(number).collect()
}
pub(super) fn state(fields: &[&str], output: bool, mode: ExecutionMode) -> GuestState {
    let base = if output { 9 } else { 2 };
    let pstate = number(fields[base]) as u32;
    let x = words(fields[base + 1]);
    let v = words(fields[base + 2]);
    GuestState {
        registers: {
            let mut registers = A64State::default();
            registers.x = x[..31].try_into().unwrap();
            registers.sp = x[31];
            registers.v = std::array::from_fn(|i| [v[i * 2], v[i * 2 + 1]]);
            registers.nzcv = Nzcv::from_bits(pstate);
            registers.set_fpcr(number(fields[base + 3]) as u32);
            registers.fpsr = number(fields[base + 4]) as u32;
            registers
        },
        a32: A32Status {
            q: pstate & (1 << 27) != 0,
            ge: ((pstate >> 16) & 15) as u8,
            big_endian: pstate & 512 != 0,
            fp_nzcv: Nzcv::from_bits(number(fields[base + 5]) as u32),
            it: 0,
        },
        pc: if output { number(fields[8]) } else { 0x1002 },
        mode,
        ..Default::default()
    }
}

/// The state a compiled FP instruction must reach. Where the compiler takes a native host path, the
/// recorded output row is expected: host SSE results differ from the architecture for NaNs,
/// tininess, exception status and width conversions. Software helper paths must reach the
/// interpreter's architectural result.
pub(super) fn fp_strategy_state(
    fields: &[&str],
    mode: ExecutionMode,
    options: crate::guest::SemanticOptions,
) -> GuestState {
    use crate::guest::{DecodedInstruction, Semantics, SystemRegisters, floating::Operation};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let decoded =
        DecodedInstruction::decode_with_options(mode, number(fields[1]) as u32, options).unwrap();
    {
        let native_selected = match decoded.semantics() {
            Semantics::FloatConvert(value) => {
                use crate::guest::floating::format::Format;
                options.f16c || (value.source != Format::Half && value.destination != Format::Half)
            }
            Semantics::IntegerConvert(_) => true,
            Semantics::Floating(value) => {
                matches!(value.operation, Operation::Round(_)) || native_strategy(value, options)
            }
            _ => false,
        };
        if native_selected {
            return state(fields, true, mode);
        }
        // Software helper calls reach the interpreter's exact result, including status bits the
        // recorded rows lack, such as IXC from a square root.
    }
    let corrected = matches!(
        decoded.semantics(),
        Semantics::FloatConvert(_) | Semantics::IntegerConvert(_)
    ) || matches!(decoded.semantics(), Semantics::Floating(value) if matches!(
        value.operation,
        Operation::Native(_) | Operation::NegativeMultiply | Operation::MultiplyExtended | Operation::Difference
            | Operation::MultiplyAdd { .. } | Operation::Refine(_) | Operation::MinMax(_) | Operation::Flags(_) | Operation::Compare(_) | Operation::Round(_) | Operation::Estimate(_)
    ));
    if !corrected {
        return state(fields, true, mode);
    }
    let mut expected = state(fields, false, mode);
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 39).unwrap();
    decoded
        .execute(&mut expected, &memory, SystemRegisters::default())
        .unwrap();
    let initial = state(fields, false, mode);
    if a32_native_status_is_private(decoded, &initial) {
        expected.registers.fpsr = initial.registers.fpsr;
    }
    expected
}

pub(super) fn native_strategy(
    value: crate::guest::floating::Floating,
    options: crate::guest::SemanticOptions,
) -> bool {
    use crate::guest::floating::Operation;
    if matches!(value.view, crate::guest::floating::View::A64 { .. }) {
        use crate::guest::floating::{LaneOperation, View};
        return match value.operation {
            Operation::Native(_) => {
                options.fast_fp
                    && match value.lanes {
                        LaneOperation::Parallel => true,
                        LaneOperation::Pair
                            if matches!(value.view, View::A64 { scalar: true, .. }) =>
                        {
                            options.sse3
                        }
                        LaneOperation::Pair => options.sse41,
                        LaneOperation::Across => false,
                    }
            }
            Operation::Absolute
            | Operation::Negate
            | Operation::Move
            | Operation::NegativeMultiply => true,
            Operation::Difference | Operation::MultiplyAdd { .. } => options.fast_fp,
            Operation::Flags(signaling) => options.fast_fp && (!signaling || options.avx),
            Operation::Compare(predicate) => {
                options.fast_fp && (!predicate.requires_avx() || options.avx)
            }
            Operation::Round(round) => {
                options.sse41 && !matches!(round.mode, crate::guest::floating::round::Mode::Guest)
            }
            Operation::MinMax(_) | Operation::Refine(_) => options.fast_fp && options.sse41,
            Operation::Estimate(op) => {
                options.fast_fp
                    && options.sse41
                    && !value.double()
                    && !matches!(
                        op,
                        crate::guest::floating::estimate::Estimate::ReciprocalExponent
                    )
            }
            Operation::MultiplyExtended => false,
        };
    }
    match value.operation {
        Operation::Native(_) => options.fast_fp || value.native_without_fast_fp,
        Operation::Absolute | Operation::Negate | Operation::Move | Operation::NegativeMultiply => {
            true
        }
        Operation::Difference => options.fast_fp,
        Operation::Flags(false) => options.fast_fp,
        Operation::Flags(true) => options.fast_fp && options.avx,
        Operation::Compare(
            crate::guest::floating::compare::Predicate::Greater
            | crate::guest::floating::compare::Predicate::GreaterEqual,
        ) => options.fast_fp && options.avx,
        Operation::Compare(_) => options.fast_fp,
        Operation::MultiplyAdd { fused: false, .. } => options.fast_fp,
        Operation::MultiplyAdd { fused: true, .. } => {
            let native_math = options.fast_fp || value.native_without_fast_fp;
            native_math
                && (options.fma || matches!(value.view, crate::guest::floating::View::A32Scalar))
        }
        Operation::Round(round) => {
            options.sse41
                && !matches!(round.mode, crate::guest::floating::round::Mode::Guest)
                && (matches!(value.view, crate::guest::floating::View::A32Scalar)
                    || !matches!(round.mode, crate::guest::floating::round::Mode::Away))
        }
        Operation::MinMax(operation) => {
            options.fast_fp && (operation.raw && !operation.number || options.sse41)
        }
        Operation::MultiplyExtended => options.fast_fp,
        Operation::Estimate(_) => options.fast_fp && !value.double(),
        Operation::Refine(_) => options.fast_fp,
    }
}

pub(super) fn a32_native_status_is_private(
    decoded: crate::guest::DecodedInstruction,
    initial: &GuestState,
) -> bool {
    use crate::guest::{Semantics, floating::Operation};
    let options = decoded.options();
    let Semantics::Floating(value) = decoded.semantics() else {
        return false;
    };
    // A32 ordinary scalar native ROUND and positive-normal SQRT never publish
    // their MXCSR inexact bit.
    // Exceptional inputs and enabled-trap cases keep the interpreter's exact result; nothing
    // observed at run time chooses the expected state.

    if matches!(value.view, crate::guest::floating::View::A32Scalar)
        && (matches!(value.operation,Operation::Round(round) if options.sse41 && !matches!(round.mode,crate::guest::floating::round::Mode::Away))
            || matches!(
                value.operation,
                Operation::Native(crate::x86_64::fp_environment::Arithmetic::Sqrt)
            ) && options.fast_fp)
        && initial.registers.fpcr() & 0x9f00 == 0
    {
        let bits = if value.double() {
            initial.registers.v[usize::from(value.rn / 2)][usize::from(value.rn % 2)]
        } else {
            (initial.registers.v[usize::from(value.rn / 4)][usize::from(value.rn % 4 / 2)]
                >> (u32::from(value.rn % 2) * 32))
                & 0xffffffff
        };
        let (exponent, limit, absolute) = if value.double() {
            ((bits >> 52) & 2047, 2047, bits & 0x7fffffffffffffff)
        } else {
            ((bits >> 23) & 255, 255, bits & 0x7fffffff)
        };
        let positive = bits & (1u64 << if value.double() { 63 } else { 31 }) == 0;
        let sign_admitted = !matches!(
            value.operation,
            Operation::Native(crate::x86_64::fp_environment::Arithmetic::Sqrt)
        ) || positive
            || absolute == 0;
        if sign_admitted && (absolute == 0 || exponent > 0 && exponent < limit) {
            return true;
        }
    }

    // A32 accumulation uses guarded native multiplication for ordinary finite operands, and leaving
    // the guest FP mode does not publish IXC. Exceptional operands keep the exact software result
    // above.

    if matches!(
        value.operation,
        Operation::MultiplyAdd { .. }
            | Operation::Native(crate::x86_64::fp_environment::Arithmetic::Multiply)
            | Operation::NegativeMultiply
    ) {
        let fused = matches!(value.operation, Operation::MultiplyAdd { fused: true, .. });
        if decoded.mode() != ExecutionMode::A64
            && (options.fast_fp || value.native_without_fast_fp)
            && (!fused || options.fma)
            && initial.registers.fpcr()
                & if matches!(value.view, crate::guest::floating::View::A32Vector { .. }) {
                    3 << 22
                } else {
                    0x9f00
                }
                == 0
        {
            let read = |register: u8, lane: usize| {
                let first = match value.view {
                    crate::guest::floating::View::A32Scalar => {
                        usize::from(register) * if value.double() { 8 } else { 4 }
                    }
                    _ => usize::from(register) * 8,
                } + lane * if value.double() { 8 } else { 4 };
                let bits = initial.registers.v[first / 16][first % 16 / 8] >> ((first % 8) * 8);
                if value.double() {
                    bits
                } else {
                    bits & 0xffffffff
                }
            };
            let ordinary = |bits: u64| {
                let (exponent, absolute, low, high) = if value.double() {
                    ((bits >> 52) & 2047, bits & 0x7fffffffffffffff, 523, 1523)
                } else {
                    ((bits >> 23) & 255, bits & 0x7fffffff, 67, 187)
                };
                absolute == 0 || (low..=high).contains(&exponent)
            };
            let count = match value.view {
                crate::guest::floating::View::A32Scalar => 1,
                crate::guest::floating::View::A32Vector { quad } => {
                    (if quad { 16 } else { 8 }) / (if value.double() { 8 } else { 4 })
                }
                _ => 0,
            };
            if (0..count).all(|lane| {
                ordinary(read(value.rn, lane))
                    && (!matches!(value.operation, Operation::MultiplyAdd { .. })
                        || ordinary(read(value.ra, lane)))
                    && ordinary(if let Some(element) = value.element {
                        let first = usize::from(element.vector) * 16
                            + usize::from(element.lane) * if value.double() { 8 } else { 4 };
                        let bits =
                            initial.registers.v[first / 16][first % 16 / 8] >> ((first % 8) * 8);
                        if value.double() {
                            bits
                        } else {
                            bits & 0xffffffff
                        }
                    } else {
                        read(value.rm, lane)
                    })
            }) {
                return true;
            }
        }
    }

    false
}
