//! Typed software FP helper calls. Selection occurs during native lowering.
#![deny(clippy::float_arithmetic)]
use super::artifact::symbols::{Address, Symbol};
use super::{super::Abi, native::Context};
use crate::{
    guest::{
        SemanticOptions,
        floating::{
            Floating, Operation, View,
            compare::{Predicate, software_rank},
            estimate::{Estimate, Refine},
            format::Format,
            half,
            minmax::MinMax,
            round::{Mode, Round},
            software,
        },
    },
    x86_64::fp_environment::Arithmetic,
};

pub(super) const N_SLOT: i32 = 48;
pub(super) const M_SLOT: i32 = 64;
pub(super) const A_SLOT: i32 = 80;
pub(super) const RESULT_SLOT: i32 = 96;

// Integer const parameters specialize each helper before code generation.
macro_rules! operation_kinds {
    ($emit:ident) => {
        $emit! {
            ADD = 0;
            SUBTRACT = 1;
            MULTIPLY = 2;
            DIVIDE = 3;
            SQRT = 4;
            DIFFERENCE = 5;
            EQUAL = 6;
            GREATER_EQUAL = 7;
            GREATER = 8;
            LESS_EQUAL = 9;
            LESS = 10;
            QUIET_FLAGS = 11;
            SIGNAL_FLAGS = 12;
            FUSED_ADD = 13;
            UNFUSED_ADD = 14;
            UNFUSED_SUBTRACT = 15;
            MULTIPLY_EXTENDED = 16;
            ROUND_NEAREST = 17;
            ROUND_PLUS = 18;
            ROUND_MINUS = 19;
            ROUND_ZERO = 20;
            ROUND_AWAY = 21;
            ROUND_GUEST = 22;
            MINIMUM = 23;
            MAXIMUM = 24;
            MINIMUM_NUMBER = 25;
            MAXIMUM_NUMBER = 26;
            RECIPROCAL_ESTIMATE = 27;
            RECIPROCAL_SQRT_ESTIMATE = 28;
            RECIPROCAL_EXPONENT = 29;
            RECIPROCAL_STEP = 30;
            RECIPROCAL_SQRT_STEP = 31;
            NEGATIVE_MULTIPLY = 32;
            ROUND_GUEST_EXACT = 33;
        }
    };
}
macro_rules! define_operations {
    ($($operation:ident = $tag:literal;)*) => {
        $(const $operation: u8 = $tag;)*
    };
}
operation_kinds!(define_operations);

pub(super) fn half_operation(value: Floating) -> Option<u8> {
    if value.format != Format::Half {
        return None;
    }
    Some(match value.operation {
        Operation::Native(Arithmetic::Add) => ADD,
        Operation::Native(Arithmetic::Subtract) => SUBTRACT,
        Operation::Native(Arithmetic::Multiply) => MULTIPLY,
        Operation::Native(Arithmetic::Divide) => DIVIDE,
        Operation::Native(Arithmetic::Sqrt) => SQRT,
        Operation::MultiplyAdd { fused: true, .. } => FUSED_ADD,
        _ => return None,
    })
}

fn perform_half(context: *mut Context, tagged_n: u64, m: u64, a: u64) -> u64 {
    // SAFETY: The invocation owns the state throughout this helper, which
    // invokes no guest callback. The borrow ends before recording a fault.
    let state = unsafe { &mut (*context).state };
    let n = tagged_n & u64::from(u16::MAX);
    let tag = (tagged_n >> 16) as u8;
    let result = if tag == FUSED_ADD {
        half::multiply_add(state, a, n, m)
    } else {
        let operation = match tag {
            ADD => Arithmetic::Add,
            SUBTRACT => Arithmetic::Subtract,
            MULTIPLY => Arithmetic::Multiply,
            DIVIDE => Arithmetic::Divide,
            SQRT => Arithmetic::Sqrt,
            _ => unreachable!("validated half FP operation"),
        };
        half::arithmetic(state, operation, n, m)
    };
    match result {
        Ok(value) => value,
        Err(fault) => {
            // SAFETY: The context is live and the state borrow has ended.
            unsafe { Context::fail(context, fault) };
            0
        }
    }
}

// SAFETY: Generated callers supply a live invocation context.
unsafe extern "sysv64" fn half_system_v(
    context: super::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    perform_half(context.helper(), n, m, a)
}

// SAFETY: Generated callers supply a live invocation context.
unsafe extern "win64" fn half_windows(
    context: super::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    perform_half(context.helper(), n, m, a)
}

pub(super) fn half_address(abi: Abi) -> Address {
    Address::new(
        match abi {
            Abi::SystemV => half_system_v as *const () as usize,
            Abi::Windows => half_windows as *const () as usize,
        },
        Symbol::FloatingHalf,
    )
}

fn perform<const OP: u8, const DOUBLE: bool, const STANDARD: bool>(
    context: *mut Context,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    // SAFETY: The running invocation owns the storage. This helper calls no
    // guest callback, so the borrow of the architecture is the only access
    // until it ends; the fault is recorded after it.
    let state = unsafe { &mut (*context).state };
    let result = match OP {
        ADD => software::arithmetic(state, DOUBLE, Arithmetic::Add, n, m, STANDARD),
        SUBTRACT => software::arithmetic(state, DOUBLE, Arithmetic::Subtract, n, m, STANDARD),
        MULTIPLY => software::arithmetic(state, DOUBLE, Arithmetic::Multiply, n, m, STANDARD),
        DIVIDE => software::arithmetic(state, DOUBLE, Arithmetic::Divide, n, m, STANDARD),
        SQRT => software::arithmetic(state, DOUBLE, Arithmetic::Sqrt, n, m, STANDARD),
        NEGATIVE_MULTIPLY => {
            software::arithmetic(state, DOUBLE, Arithmetic::Multiply, n, m, STANDARD)
                .map(|value| value ^ (1 << if DOUBLE { 63 } else { 31 }))
        }
        DIFFERENCE => software::arithmetic(state, DOUBLE, Arithmetic::Subtract, n, m, false)
            .map(|v| v & if DOUBLE { !(1 << 63) } else { !(1 << 31) }),
        EQUAL | GREATER_EQUAL | GREATER | LESS_EQUAL | LESS => {
            let predicate = match OP {
                EQUAL => Predicate::Equal,
                GREATER_EQUAL => Predicate::GreaterEqual,
                GREATER => Predicate::Greater,
                LESS_EQUAL => Predicate::LessEqual,
                LESS => Predicate::Less,
                _ => unreachable!(),
            };
            predicate
                .software(state, DOUBLE, n, m, STANDARD)
                .map(|value| {
                    if value {
                        if DOUBLE {
                            u64::MAX
                        } else {
                            u64::from(u32::MAX)
                        }
                    } else {
                        0
                    }
                })
        }
        QUIET_FLAGS | SIGNAL_FLAGS => {
            software_rank(state, DOUBLE, n, m, OP == SIGNAL_FLAGS, false).map(u64::from)
        }
        FUSED_ADD => software::multiply_add(state, DOUBLE, a, n, m, STANDARD),
        UNFUSED_ADD | UNFUSED_SUBTRACT => {
            software::multiply_accumulate(state, DOUBLE, a, n, m, OP == UNFUSED_SUBTRACT, STANDARD)
        }
        MULTIPLY_EXTENDED => software::multiply_extended(state, DOUBLE, n, m),
        ROUND_NEAREST | ROUND_PLUS | ROUND_MINUS | ROUND_ZERO | ROUND_AWAY | ROUND_GUEST
        | ROUND_GUEST_EXACT => {
            let mode = match OP {
                ROUND_NEAREST => Mode::Nearest,
                ROUND_PLUS => Mode::Plus,
                ROUND_MINUS => Mode::Minus,
                ROUND_ZERO => Mode::Zero,
                ROUND_AWAY => Mode::Away,
                ROUND_GUEST | ROUND_GUEST_EXACT => Mode::Guest,
                _ => unreachable!(),
            };
            Round {
                mode,
                exact: OP == ROUND_GUEST_EXACT,
            }
            .evaluate(state, DOUBLE, n, STANDARD)
        }
        MINIMUM | MAXIMUM | MINIMUM_NUMBER | MAXIMUM_NUMBER => MinMax {
            maximum: matches!(OP, MAXIMUM | MAXIMUM_NUMBER),
            number: matches!(OP, MINIMUM_NUMBER | MAXIMUM_NUMBER),
            raw: STANDARD,
        }
        .evaluate(state, DOUBLE, n, m, STANDARD),
        RECIPROCAL_ESTIMATE | RECIPROCAL_SQRT_ESTIMATE | RECIPROCAL_EXPONENT => {
            let operation = match OP {
                RECIPROCAL_ESTIMATE => Estimate::Reciprocal,
                RECIPROCAL_SQRT_ESTIMATE => Estimate::ReciprocalSqrt,
                RECIPROCAL_EXPONENT => Estimate::ReciprocalExponent,
                _ => unreachable!(),
            };
            operation.evaluate(
                state,
                DOUBLE,
                n,
                SemanticOptions {
                    fast_fp: false,
                    ..SemanticOptions::SSE2_FAST_FP
                },
                STANDARD,
            )
        }
        RECIPROCAL_STEP | RECIPROCAL_SQRT_STEP => {
            let operation = if OP == RECIPROCAL_STEP {
                Refine::Reciprocal
            } else {
                Refine::ReciprocalSqrt
            };
            operation.evaluate(
                state,
                DOUBLE,
                n,
                m,
                SemanticOptions {
                    fast_fp: false,
                    ..SemanticOptions::SSE2_FAST_FP
                },
                STANDARD,
            )
        }
        _ => unreachable!("invalid static FP helper selection"),
    };
    match result {
        Ok(value) => value,
        Err(fault) => {
            // SAFETY: the storage is live and the state borrow has ended.
            unsafe { Context::fail(context, fault) };
            0
        }
    }
}
extern "sysv64" fn system_v<const OP: u8, const DOUBLE: bool, const STANDARD: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    perform::<OP, DOUBLE, STANDARD>(context.helper(), n, m, a)
}
extern "win64" fn windows<const OP: u8, const DOUBLE: bool, const STANDARD: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    n: u64,
    m: u64,
    a: u64,
) -> u64 {
    perform::<OP, DOUBLE, STANDARD>(context.helper(), n, m, a)
}
fn address<const OP: u8>(double: bool, standard: bool, abi: Abi) -> Address {
    macro_rules! selected {
        ($double:literal, $standard:literal) => {
            match abi {
                Abi::SystemV => system_v::<OP, $double, $standard> as *const () as usize,
                Abi::Windows => windows::<OP, $double, $standard> as *const () as usize,
            }
        };
    }
    let value = match (double, standard) {
        (false, false) => selected!(false, false),
        (false, true) => selected!(false, true),
        (true, false) => selected!(true, false),
        (true, true) => selected!(true, true),
    };
    Address::new(
        value,
        Symbol::Floating {
            operation: OP,
            double,
            standard,
        },
    )
}
pub(super) fn round_address(round: Round, double: bool, standard: bool, abi: Abi) -> Address {
    match round.mode {
        Mode::Nearest => address::<ROUND_NEAREST>(double, standard, abi),
        Mode::Plus => address::<ROUND_PLUS>(double, standard, abi),
        Mode::Minus => address::<ROUND_MINUS>(double, standard, abi),
        Mode::Zero => address::<ROUND_ZERO>(double, standard, abi),
        Mode::Away => address::<ROUND_AWAY>(double, standard, abi),
        Mode::Guest if round.exact => address::<ROUND_GUEST_EXACT>(double, standard, abi),
        Mode::Guest => address::<ROUND_GUEST>(double, standard, abi),
    }
}

pub(super) fn select(value: Floating, abi: Abi) -> Option<Address> {
    if value.format == Format::Half {
        return half_operation(value).map(|_| half_address(abi));
    }
    if let Operation::Native(operation) = value.operation {
        use crate::guest::floating::LaneOperation;
        if !matches!(
            (value.lanes, operation),
            (LaneOperation::Parallel, _) | (LaneOperation::Pair, Arithmetic::Add)
        ) {
            return None;
        }
    }
    let double = value.double();
    let standard = matches!(value.view, View::A32Vector { .. });
    macro_rules! selected {
        ($op:ident) => {
            Some(address::<$op>(double, standard, abi))
        };
    }
    match value.operation {
        Operation::Native(Arithmetic::Add) => selected!(ADD),
        Operation::Native(Arithmetic::Subtract) => selected!(SUBTRACT),
        Operation::Native(Arithmetic::Multiply) => selected!(MULTIPLY),
        Operation::Native(Arithmetic::Divide) => selected!(DIVIDE),
        Operation::Native(Arithmetic::Sqrt) => selected!(SQRT),
        Operation::Difference => selected!(DIFFERENCE),
        Operation::NegativeMultiply => selected!(NEGATIVE_MULTIPLY),
        Operation::Compare(Predicate::Equal) => selected!(EQUAL),
        Operation::Compare(Predicate::GreaterEqual) => selected!(GREATER_EQUAL),
        Operation::Compare(Predicate::Greater) => selected!(GREATER),
        Operation::Compare(Predicate::LessEqual) => selected!(LESS_EQUAL),
        Operation::Compare(Predicate::Less) => selected!(LESS),
        Operation::Flags(false) => selected!(QUIET_FLAGS),
        Operation::Flags(true) => selected!(SIGNAL_FLAGS),
        Operation::MultiplyAdd { fused: true, .. } => selected!(FUSED_ADD),
        Operation::MultiplyAdd {
            subtract: false, ..
        } => selected!(UNFUSED_ADD),
        Operation::MultiplyAdd { subtract: true, .. } => selected!(UNFUSED_SUBTRACT),
        Operation::MultiplyExtended => selected!(MULTIPLY_EXTENDED),
        Operation::Estimate(Estimate::Reciprocal) => selected!(RECIPROCAL_ESTIMATE),
        Operation::Estimate(Estimate::ReciprocalSqrt) => selected!(RECIPROCAL_SQRT_ESTIMATE),
        Operation::Estimate(Estimate::ReciprocalExponent) => selected!(RECIPROCAL_EXPONENT),
        Operation::Refine(Refine::Reciprocal) => selected!(RECIPROCAL_STEP),
        Operation::Refine(Refine::ReciprocalSqrt) => selected!(RECIPROCAL_SQRT_STEP),
        Operation::Round(round) => Some(round_address(round, double, standard, abi)),
        Operation::MinMax(MinMax {
            maximum: false,
            number: false,
            ..
        }) => selected!(MINIMUM),
        Operation::MinMax(MinMax {
            maximum: true,
            number: false,
            ..
        }) => selected!(MAXIMUM),
        Operation::MinMax(MinMax {
            maximum: false,
            number: true,
            ..
        }) => selected!(MINIMUM_NUMBER),
        Operation::MinMax(MinMax {
            maximum: true,
            number: true,
            ..
        }) => selected!(MAXIMUM_NUMBER),
        _ => None,
    }
}

macro_rules! define_symbol_address {
    ($($operation:ident = $tag:literal;)*) => {
        pub(in crate::x86_64::compiler) fn symbol_address(
            operation: u8,
            double: bool,
            standard: bool,
            abi: Abi,
        ) -> usize {
            match operation {
                $($tag => self::address::<$operation>(double, standard, abi),)*
                _ => unreachable!("validated FP symbol"),
            }.value
        }
    };
}
operation_kinds!(define_symbol_address);

#[cfg(test)]
pub(in crate::x86_64::compiler) mod fixture;
