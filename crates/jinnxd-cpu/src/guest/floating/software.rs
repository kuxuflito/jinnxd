//! ARM operand classification, exception accumulation and arithmetic.
use super::super::{FpException, GuestState, SemanticFault};
use crate::x86_64::fp_environment::{Arithmetic, arithmetic_with_status};
use rustc_apfloat::{
    Float, FloatConvert, Round,
    ieee::{Double, Quad, Single},
};

pub(super) fn control(state: &GuestState, standard: bool) -> u32 {
    if standard {
        state.registers.fpcr() & (1 << 26) | (3 << 24)
    } else {
        state.registers.fpcr()
    }
}
pub(super) fn exception(
    state: &mut GuestState,
    fpcr: u32,
    exception: FpException,
) -> Result<(), SemanticFault> {
    if fpcr & (1 << (exception as u8 + 8)) != 0 {
        return Err(SemanticFault::UnsupportedFloatingPointTrap {
            address: state.pc,
            exception,
        });
    }
    state.registers.fpsr |= 1 << exception as u8;
    Ok(())
}
pub(super) fn accumulate(
    state: &mut GuestState,
    fpcr: u32,
    flags: u32,
) -> Result<(), SemanticFault> {
    for (bit, kind) in [
        (0, FpException::InvalidOperation),
        (1, FpException::DivideByZero),
        (2, FpException::Overflow),
        (3, FpException::Underflow),
        (4, FpException::Inexact),
        (7, FpException::InputDenormal),
    ] {
        if flags & (1 << bit) != 0 {
            exception(state, fpcr, kind)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub sign: u64,
    pub exponent: u64,
    pub fraction: u64,
    pub quiet: u64,
}
impl Shape {
    pub fn new(double: bool) -> Self {
        Self::for_format(if double {
            super::format::Format::Double
        } else {
            super::format::Format::Single
        })
    }
    pub(super) fn for_format(format: super::format::Format) -> Self {
        Self {
            sign: format.sign(),
            exponent: format.exponent(),
            fraction: format.fraction_mask(),
            quiet: format.quiet(),
        }
    }
    pub fn default_nan(self) -> u64 {
        self.exponent | self.quiet
    }
    pub fn subnormal(self, bits: u64) -> bool {
        bits & self.exponent == 0 && bits & self.fraction != 0
    }
}
#[derive(Clone, Copy)]
pub(super) struct Operand {
    pub bits: u64,
    pub nan: bool,
    pub signaling: bool,
}
impl Operand {
    pub fn zero(self, shape: Shape) -> bool {
        self.bits & !shape.sign == 0
    }
    pub fn infinity(self, shape: Shape) -> bool {
        self.bits & !shape.sign == shape.exponent
    }
}
pub(super) fn unpack(
    state: &mut GuestState,
    fpcr: u32,
    double: bool,
    bits: u64,
) -> Result<Operand, SemanticFault> {
    let shape = Shape::new(double);
    let bits = if double {
        bits
    } else {
        bits & u64::from(u32::MAX)
    };
    if shape.subnormal(bits) && fpcr & (1 << 24) != 0 {
        exception(state, fpcr, FpException::InputDenormal)?;
        Ok(Operand {
            bits: bits & shape.sign,
            nan: false,
            signaling: false,
        })
    } else {
        let nan = bits & shape.exponent == shape.exponent && bits & shape.fraction != 0;
        Ok(Operand {
            bits,
            nan,
            signaling: nan && bits & shape.quiet == 0,
        })
    }
}
pub(super) fn process_nan(
    state: &mut GuestState,
    fpcr: u32,
    shape: Shape,
    value: Operand,
) -> Result<u64, SemanticFault> {
    if value.signaling {
        exception(state, fpcr, FpException::InvalidOperation)?;
    }
    Ok(if fpcr & (1 << 25) != 0 {
        shape.default_nan()
    } else {
        value.bits | shape.quiet
    })
}

pub(super) fn process_nans(
    state: &mut GuestState,
    fpcr: u32,
    shape: Shape,
    operands: &[Operand],
) -> Result<Option<u64>, SemanticFault> {
    // ARM chooses the first signaling NaN, then the first quiet NaN.
    operands
        .iter()
        .find(|value| value.signaling)
        .or_else(|| operands.iter().find(|value| value.nan))
        .map(|&value| process_nan(state, fpcr, shape, value))
        .transpose()
}

pub(super) fn multiply_add_nan(
    state: &mut GuestState,
    fpcr: u32,
    shape: Shape,
    [addend, n, m]: [Operand; 3],
) -> Result<Option<u64>, SemanticFault> {
    let invalid_product = n.infinity(shape) && m.zero(shape) || n.zero(shape) && m.infinity(shape);
    if let Some(result) = process_nans(state, fpcr, shape, &[addend, n, m])? {
        if addend.nan && !addend.signaling && invalid_product {
            exception(state, fpcr, FpException::InvalidOperation)?;
            return Ok(Some(shape.default_nan()));
        }
        return Ok(Some(result));
    }
    if invalid_product
        || addend.infinity(shape)
            && (n.infinity(shape) || m.infinity(shape))
            && (addend.bits ^ n.bits ^ m.bits) & shape.sign != 0
    {
        exception(state, fpcr, FpException::InvalidOperation)?;
        return Ok(Some(shape.default_nan()));
    }
    Ok(None)
}

pub(crate) fn arithmetic(
    state: &mut GuestState,
    double: bool,
    operation: Arithmetic,
    a: u64,
    b: u64,
    standard: bool,
) -> Result<u64, SemanticFault> {
    let fpcr = control(state, standard);
    let shape = Shape::new(double);
    let a = unpack(state, fpcr, double, a)?;
    let b = if matches!(operation, Arithmetic::Sqrt) {
        a
    } else {
        unpack(state, fpcr, double, b)?
    };
    if let Some(result) = process_nans(state, fpcr, shape, &[a, b])? {
        return Ok(result);
    }
    arithmetic_number(state, double, fpcr, operation, a, b)
}

// NaNs and input flushing are resolved by the instruction-specific caller.
fn arithmetic_number(
    state: &mut GuestState,
    double: bool,
    fpcr: u32,
    operation: Arithmetic,
    a: Operand,
    b: Operand,
) -> Result<u64, SemanticFault> {
    let shape = Shape::new(double);
    let a_inf = a.infinity(shape);
    let b_inf = b.infinity(shape);
    let a_zero = a.zero(shape);
    let b_zero = b.zero(shape);
    let opposite = (a.bits ^ b.bits) & shape.sign != 0;
    let invalid = match operation {
        Arithmetic::Add => a_inf && b_inf && opposite,
        Arithmetic::Subtract => a_inf && b_inf && !opposite,
        Arithmetic::Multiply => a_inf && b_zero || a_zero && b_inf,
        Arithmetic::Divide => a_inf && b_inf || a_zero && b_zero,
        Arithmetic::Sqrt => a.bits & shape.sign != 0 && !a_zero,
    };
    if invalid {
        exception(state, fpcr, FpException::InvalidOperation)?;
        return Ok(shape.default_nan());
    }
    if matches!(operation, Arithmetic::Divide) && b_zero && !a_inf {
        exception(state, fpcr, FpException::DivideByZero)?;
    }
    // Inputs have already been flushed by ARM's unpack rule. Compute without
    // x86 FTZ so an exact subnormal can produce ARM UFC without spurious IXC.
    let (mut result, status) =
        arithmetic_with_status(fpcr & !(1 << 24), double, operation, a.bits, b.bits);
    let mut flags = (status & 1) | ((status & 0x3c) >> 1);
    let minimum_normal = if double { 1 << 52 } else { 1 << 23 };
    if result & !shape.sign == minimum_normal
        && flags & (1 << 4) != 0
        && tiny_before_rounding(double, operation, a.bits, b.bits)
    {
        flags |= 1 << 3;
    }
    if fpcr & (1 << 24) != 0 && (shape.subnormal(result) || flags & (1 << 3) != 0) {
        flags = (flags | (1 << 3)) & !(1 << 4);
        result &= shape.sign;
    }
    accumulate(state, fpcr, flags)?;
    Ok(result)
}

// ARM detects tininess before rounding. SSE and APFloat report it after
// rounding, so the smallest-normal boundary needs a wider exact comparison.
fn tiny_before_rounding(double: bool, operation: Arithmetic, a: u64, b: u64) -> bool {
    macro_rules! wider {
        ($narrow:ty, $wide:ty, $minimum:expr) => {{
            let widen = |bits: u64| -> $wide {
                <$narrow>::from_bits(u128::from(bits))
                    .convert(&mut false)
                    .value
            };
            let n = widen(a);
            let m = widen(b);
            let value = match operation {
                Arithmetic::Multiply => n.mul_r(m, Round::NearestTiesToEven).value,
                Arithmetic::Divide => n.div_r(m, Round::NearestTiesToEven).value,
                _ => return false,
            };
            value.abs() < widen($minimum)
        }};
    }
    if double {
        wider!(Double, Quad, 1 << 52)
    } else {
        wider!(Single, Double, 1 << 23)
    }
}

pub(crate) fn multiply_add(
    state: &mut GuestState,
    double: bool,
    addend: u64,
    n: u64,
    m: u64,
    standard: bool,
) -> Result<u64, SemanticFault> {
    let fpcr = control(state, standard);
    let shape = Shape::new(double);
    let addend = unpack(state, fpcr, double, addend)?;
    let n = unpack(state, fpcr, double, n)?;
    let m = unpack(state, fpcr, double, m)?;
    if let Some(result) = multiply_add_nan(state, fpcr, shape, [addend, n, m])? {
        return Ok(result);
    }
    let (mut result, mut flags) =
        super::fused::numeric_with_status(double, fpcr, addend.bits, n.bits, m.bits);
    let minimum_normal = if double { 1 << 52 } else { 1 << 23 };
    if result & !shape.sign == minimum_normal
        && flags & (1 << 4) != 0
        && fused_tiny_before_rounding(double, addend.bits, n.bits, m.bits)
    {
        flags |= 1 << 3;
    }
    let largest = if double {
        0x7fefffffffffffff
    } else {
        0x7f7fffff
    };
    if result & !shape.sign == largest
        && flags & (1 << 4) != 0
        && fused_overflow_before_rounding(double, addend.bits, n.bits, m.bits)
    {
        // APFloat returns only IXC when directed overflow clamps to finite.
        flags |= 1 << 2;
    }
    if fpcr & (1 << 24) != 0 && (shape.subnormal(result) || flags & (1 << 3) != 0) {
        flags = (flags | (1 << 3)) & !(1 << 4);
        result &= shape.sign;
    }
    accumulate(state, fpcr, flags)?;
    Ok(result)
}

fn fused_tiny_before_rounding(double: bool, addend: u64, n: u64, m: u64) -> bool {
    // Directed widening preserves the side of this representable threshold,
    // even when a tiny product would disappear under wider nearest rounding.
    macro_rules! wider {
        ($narrow:ty, $wide:ty, $minimum:expr) => {{
            let widen = |bits: u64| -> $wide {
                <$narrow>::from_bits(u128::from(bits))
                    .convert(&mut false)
                    .value
            };
            let value = widen(n)
                .mul_add_r(widen(m), widen(addend), Round::TowardZero)
                .value;
            value.abs() < widen($minimum)
        }};
    }
    if double {
        wider!(Double, Quad, 1 << 52)
    } else {
        wider!(Single, Double, 1 << 23)
    }
}

fn fused_overflow_before_rounding(double: bool, addend: u64, n: u64, m: u64) -> bool {
    // Test the next binade, not merely a value above the largest finite number.
    // Toward-zero widening preserves which side of that threshold contains the sum.
    macro_rules! wider {
        ($narrow:ty, $wide:ty, $limit:expr) => {{
            let widen = |bits: u64| -> $wide {
                <$narrow>::from_bits(u128::from(bits))
                    .convert(&mut false)
                    .value
            };
            let value = widen(n)
                .mul_add_r(widen(m), widen(addend), Round::TowardZero)
                .value;
            value.abs() >= <$wide>::from_bits($limit)
        }};
    }
    if double {
        wider!(Double, Quad, 0x43ff_u128 << 112)
    } else {
        wider!(Single, Double, 0x47f0000000000000)
    }
}

pub(crate) fn multiply_extended(
    state: &mut GuestState,
    double: bool,
    a: u64,
    b: u64,
) -> Result<u64, SemanticFault> {
    let fpcr = state.registers.fpcr();
    let shape = Shape::new(double);
    let a = unpack(state, fpcr, double, a)?;
    let b = unpack(state, fpcr, double, b)?;
    if let Some(result) = process_nans(state, fpcr, shape, &[a, b])? {
        return Ok(result);
    }
    if a.infinity(shape) && b.zero(shape) || a.zero(shape) && b.infinity(shape) {
        return Ok(if double {
            0x4000000000000000
        } else {
            0x40000000
        } | ((a.bits ^ b.bits) & shape.sign));
    }
    arithmetic_number(state, double, fpcr, Arithmetic::Multiply, a, b)
}

// The A64 reciprocal-square-root step rounds (3 + n*m)/2 only once.
// Here n is already negated and both operands are finite/classified.
pub(super) fn reciprocal_sqrt_step(
    state: &mut GuestState,
    double: bool,
    fpcr: u32,
    n: u64,
    m: u64,
) -> Result<u64, SemanticFault> {
    let round = match (fpcr >> 22) & 3 {
        0 => Round::NearestTiesToEven,
        1 => Round::TowardPositive,
        2 => Round::TowardNegative,
        _ => Round::TowardZero,
    };
    macro_rules! wider {
        ($narrow:ty, $wide:ty, $three:expr, $limit:expr) => {{
            let widen = |bits: u64| -> $wide {
                <$narrow>::from_bits(u128::from(bits))
                    .convert(&mut false)
                    .value
            };
            let wide_round = if round == Round::NearestTiesToEven {
                Round::TowardZero
            } else {
                round
            };
            let sum = widen(n).mul_add_r(widen(m), widen($three), wide_round);
            let mut wide = sum.value.scalbn_r(-1, wide_round);
            let inexact = sum.status.bits() & (1 << 4) != 0;
            if inexact && round == Round::NearestTiesToEven {
                // Round-to-odd retains a discarded tail through narrowing and
                // prevents a wider rounded midpoint from creating a false tie.
                wide = <$wide>::from_bits(wide.to_bits() | 1);
            }
            let result: rustc_apfloat::StatusAnd<$narrow> = wide.convert_r(round, &mut false);
            let mut flags = u32::from(result.status.bits()) | if inexact { 1 << 4 } else { 0 };
            if wide.abs() >= <$wide>::from_bits($limit) {
                flags |= (1 << 2) | (1 << 4);
            }
            (result.value.to_bits() as u64, flags)
        }};
    }
    let (result, flags) = if double {
        wider!(Double, Quad, 0x4008000000000000, 0x43ff_u128 << 112)
    } else {
        wider!(Single, Double, 0x40400000, 0x47f0000000000000)
    };
    // Near cancellation, a product of two p-bit inputs differs from three by
    // at least 2^(-2p+2). Thus a nonzero step cannot be a narrow subnormal.
    accumulate(state, fpcr, flags)?;
    Ok(result)
}

// Nonfused instructions commit product exceptions before processing the addend.
pub(crate) fn multiply_accumulate(
    state: &mut GuestState,
    double: bool,
    addend: u64,
    n: u64,
    m: u64,
    subtract: bool,
    standard: bool,
) -> Result<u64, SemanticFault> {
    let mut product = arithmetic(state, double, Arithmetic::Multiply, n, m, standard)?;
    // FPNeg applies after product rounding, including to a propagated NaN.
    if subtract {
        product ^= Shape::new(double).sign;
    }
    arithmetic(state, double, Arithmetic::Add, addend, product, standard)
}
