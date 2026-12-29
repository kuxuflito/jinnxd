use super::{
    GuestState, SemanticFault,
    format::Format,
    software::{self, Operand, Shape},
};
use crate::{guest::FpException, x86_64::fp_environment::Arithmetic};
use rustc_apfloat::{Float, Round, StatusAnd, ieee::Half};

/// FPCR.FZ16: flush half-precision denormals to zero.
pub(in crate::guest) const FLUSH: u32 = 1 << 19;
/// FPCR.RMode, the rounding mode field.
const ROUNDING_SHIFT: u32 = 22;
const ROUNDING_MASK: u32 = 3;
/// FPCR.UFE: underflow trap enable.
const UNDERFLOW_TRAP: u32 = 1 << 11;
/// FPSR.OFC: cumulative overflow.
const OVERFLOW: u32 = 1 << 2;
const FRACTION_BITS: u32 = Format::Half.fraction();
const SIGN: u64 = Format::Half.sign();
const FRACTION_MASK: u64 = Format::Half.fraction_mask();
const HIDDEN_BIT: u64 = 1 << FRACTION_BITS;
const EXPONENT_BIAS: i32 = Format::Half.bias();
const MIN_EXPONENT: i32 = 1 - EXPONENT_BIAS;
const UNIT_SCALE: u32 = (FRACTION_BITS as i32 - MIN_EXPONENT) as u32;
const UNDERFLOW: u32 = 1 << 3;
const INEXACT: u32 = 1 << 4;

fn unpack(bits: u64, fpcr: u32) -> Operand {
    let shape = Shape::for_format(Format::Half);
    let bits = bits & u64::from(u16::MAX);
    let bits = if fpcr & FLUSH != 0 && shape.subnormal(bits) {
        bits & shape.sign
    } else {
        bits
    };
    let nan = bits & shape.exponent == shape.exponent && bits & shape.fraction != 0;
    Operand {
        bits,
        nan,
        signaling: nan && bits & shape.quiet == 0,
    }
}

fn rounding(fpcr: u32) -> Round {
    match (fpcr >> ROUNDING_SHIFT) & ROUNDING_MASK {
        0 => Round::NearestTiesToEven,
        1 => Round::TowardPositive,
        2 => Round::TowardNegative,
        _ => Round::TowardZero,
    }
}

// Every finite half is an integer multiple of 2^-24, with magnitude below 2^40.
fn units(bits: u64) -> i128 {
    let exponent = (bits & Format::Half.exponent()) >> FRACTION_BITS;
    let fraction = bits & FRACTION_MASK;
    let magnitude = if exponent == 0 {
        i128::from(fraction)
    } else {
        i128::from(HIDDEN_BIT | fraction) << (exponent - 1)
    };
    if bits & SIGN == 0 {
        magnitude
    } else {
        -magnitude
    }
}

// The exact magnitude is numerator / denominator in units of 2^-48.
// Denominators are positive; all products, sums and thresholds fit in u128.
struct Exact {
    numerator: u128,
    denominator: u128,
}
impl Exact {
    fn integer(value: i128) -> Self {
        Self {
            numerator: value.unsigned_abs(),
            denominator: 1,
        }
    }
    fn tiny(&self) -> bool {
        self.numerator != 0
            && self.numerator < self.denominator << (2 * UNIT_SCALE as i32 + MIN_EXPONENT)
    }
    fn overflow(&self) -> bool {
        self.numerator >= self.denominator << (2 * UNIT_SCALE as i32 + EXPONENT_BIAS + 1)
    }
}

fn finish(
    state: &mut GuestState,
    fpcr: u32,
    result: StatusAnd<Half>,
    exact: Option<Exact>,
) -> Result<u64, SemanticFault> {
    let bits = result.value.to_bits() as u64;
    let mut flags = u32::from(result.status.bits());
    if let Some(exact) = exact {
        if exact.tiny() && fpcr & FLUSH != 0 {
            // FZ16 writes UFC directly, including when UFE is enabled.
            state.registers.fpsr |= UNDERFLOW;
            return Ok(bits & SIGN);
        }
        if exact.tiny() && (flags & INEXACT != 0 || fpcr & UNDERFLOW_TRAP != 0) {
            flags |= UNDERFLOW;
        }
        if exact.overflow() {
            flags |= OVERFLOW | INEXACT;
        }
    }
    software::accumulate(state, fpcr, flags)?;
    Ok(bits)
}

pub(crate) fn arithmetic(
    state: &mut GuestState,
    operation: Arithmetic,
    n: u64,
    m: u64,
) -> Result<u64, SemanticFault> {
    let fpcr = state.registers.fpcr();
    let shape = Shape::for_format(Format::Half);
    let n = unpack(n, fpcr);
    let m = if matches!(operation, Arithmetic::Sqrt) {
        n
    } else {
        unpack(m, fpcr)
    };
    if let Some(result) = software::process_nans(state, fpcr, shape, &[n, m])? {
        return Ok(result);
    }
    if matches!(operation, Arithmetic::Sqrt) {
        return square_root(state, fpcr, n);
    }
    let exact = if n.infinity(shape) || m.infinity(shape) {
        None
    } else {
        let (a, b) = (units(n.bits), units(m.bits));
        match operation {
            Arithmetic::Add => Some(Exact::integer((a + b) << UNIT_SCALE)),
            Arithmetic::Subtract => Some(Exact::integer((a - b) << UNIT_SCALE)),
            Arithmetic::Multiply => Some(Exact::integer(a * b)),
            Arithmetic::Divide if b != 0 => Some(Exact {
                numerator: a.unsigned_abs() << (2 * UNIT_SCALE),
                denominator: b.unsigned_abs(),
            }),
            _ => None,
        }
    };
    let (n, m) = (
        Half::from_bits(u128::from(n.bits)),
        Half::from_bits(u128::from(m.bits)),
    );
    let round = rounding(fpcr);
    let result = match operation {
        Arithmetic::Add => n.add_r(m, round),
        Arithmetic::Subtract => n.sub_r(m, round),
        Arithmetic::Multiply => n.mul_r(m, round),
        Arithmetic::Divide => n.div_r(m, round),
        Arithmetic::Sqrt => unreachable!(),
    };
    finish(state, fpcr, result, exact)
}

pub(crate) fn multiply_add(
    state: &mut GuestState,
    addend: u64,
    n: u64,
    m: u64,
) -> Result<u64, SemanticFault> {
    let fpcr = state.registers.fpcr();
    let shape = Shape::for_format(Format::Half);
    let (addend, n, m) = (unpack(addend, fpcr), unpack(n, fpcr), unpack(m, fpcr));
    if let Some(result) = software::multiply_add_nan(state, fpcr, shape, [addend, n, m])? {
        return Ok(result);
    }
    let exact = if [addend, n, m].into_iter().any(|v| v.infinity(shape)) {
        None
    } else {
        Some(Exact::integer(
            units(n.bits) * units(m.bits) + (units(addend.bits) << UNIT_SCALE),
        ))
    };
    let result = Half::from_bits(u128::from(n.bits)).mul_add_r(
        Half::from_bits(u128::from(m.bits)),
        Half::from_bits(u128::from(addend.bits)),
        rounding(fpcr),
    );
    finish(state, fpcr, result, exact)
}

fn square_root(state: &mut GuestState, fpcr: u32, n: Operand) -> Result<u64, SemanticFault> {
    let shape = Shape::for_format(Format::Half);
    if n.zero(shape) {
        return Ok(n.bits);
    }
    if n.bits & shape.sign != 0 {
        software::exception(state, fpcr, FpException::InvalidOperation)?;
        return Ok(shape.default_nan());
    }
    if n.infinity(shape) {
        return Ok(n.bits);
    }
    let exponent = ((n.bits & Format::Half.exponent()) >> FRACTION_BITS) as i32;
    let (significand, power) = if exponent == 0 {
        (n.bits & FRACTION_MASK, -(UNIT_SCALE as i32))
    } else {
        (
            (n.bits & FRACTION_MASK) | HIDDEN_BIT,
            exponent - EXPONENT_BIAS - FRACTION_BITS as i32,
        )
    };
    let result_exponent = (63 - significand.leading_zeros() as i32 + power).div_euclid(2);
    // Scale the square root to an 11-bit significand. The radicand is an
    // integer below 2^22, so integer sqrt and its remainder decide rounding.
    let radicand = significand << (power - 2 * result_exponent + 2 * FRACTION_BITS as i32);
    let mut root = radicand.isqrt();
    let remainder = radicand - root * root;
    let increment = match rounding(fpcr) {
        Round::NearestTiesToEven => remainder > root,
        Round::TowardPositive => remainder != 0,
        _ => false,
    };
    root += u64::from(increment);
    if remainder != 0 {
        software::exception(state, fpcr, FpException::Inexact)?;
    }
    // Carry from 2048 advances the exponent through the same integer addition.
    Ok(((result_exponent + EXPONENT_BIAS - 1) as u64 * HIDDEN_BIT) + root)
}
