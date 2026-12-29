//! Reciprocal approximation and refinement paths, selected per instruction form.
use super::super::{FpException, decode::Entry};
use super::{GuestState, SemanticFault, SemanticOptions, software};
use crate::x86_64::fp_environment::Arithmetic;
use software::Shape;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Estimate {
    Reciprocal,
    ReciprocalSqrt,
    ReciprocalExponent,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Refine {
    Reciprocal,
    ReciprocalSqrt,
}

/// Integer VRECPE/VRSQRTE (F clear), which have no implementation.
pub(in crate::guest) fn integer_form(entry: &Entry, word: u32) -> bool {
    matches!(entry.emitter, "Vrecpe" | "Vrsqrte") && word & 256 == 0
}
impl Estimate {
    pub(in crate::guest) fn decode(name: &str) -> Option<Self> {
        match name {
            "Frecpe_S" | "Frecpe_V" | "Vrecpe" => Some(Self::Reciprocal),
            "Frsqrte_S" | "Frsqrte_V" | "Vrsqrte" => Some(Self::ReciprocalSqrt),
            "Frecpx_S" => Some(Self::ReciprocalExponent),
            _ => None,
        }
    }
    pub(crate) fn evaluate(
        self,
        state: &mut GuestState,
        double: bool,
        value: u64,
        _options: SemanticOptions,
        a32: bool,
    ) -> Result<u64, SemanticFault> {
        let fpcr = software::control(state, a32);
        let shape = Shape::new(double);
        let operand = software::unpack(state, fpcr, double, value)?;
        if operand.nan {
            return software::process_nan(state, fpcr, shape, operand);
        }
        let bits = operand.bits;
        let sign = bits & shape.sign;
        let fraction_bits = if double { 52 } else { 23 };
        let exponent_mask = if double { 2047u32 } else { 255 };
        let mut exponent = ((bits & shape.exponent) >> fraction_bits) as u32;
        if matches!(self, Self::ReciprocalExponent) {
            let inverted = (!exponent) & exponent_mask;
            let result = if inverted == exponent_mask {
                exponent_mask - 1
            } else {
                inverted
            };
            return Ok(sign | (u64::from(result) << fraction_bits));
        }
        if operand.zero(shape) {
            software::exception(state, fpcr, FpException::DivideByZero)?;
            return Ok(sign | shape.exponent);
        }
        if matches!(self, Self::ReciprocalSqrt) && sign != 0 {
            software::exception(state, fpcr, FpException::InvalidOperation)?;
            return Ok(shape.default_nan());
        }
        if operand.infinity(shape) {
            return Ok(if matches!(self, Self::Reciprocal) {
                sign
            } else {
                0
            });
        }
        let mut fraction = (bits & shape.fraction) << if double { 0 } else { 29 };
        if matches!(self, Self::Reciprocal) {
            // The overflow and flush bounds are exact powers of two: below 2^-128 (2^-1024)
            // overflows, from 2^126 (2^1022) flushes.
            let lower = if double {
                0x0004000000000000
            } else {
                0x00200000
            };
            let upper = if double {
                0x7fd0000000000000
            } else {
                0x7e800000
            };
            if bits & !shape.sign < lower {
                let infinity = match (fpcr >> 22) & 3 {
                    0 => true,
                    1 => sign == 0,
                    2 => sign != 0,
                    _ => false,
                };
                software::exception(state, fpcr, FpException::Overflow)?;
                software::exception(state, fpcr, FpException::Inexact)?;
                return Ok(sign
                    | if infinity {
                        shape.exponent
                    } else {
                        shape.exponent - 1
                    });
            }
            if fpcr & (1 << 24) != 0 && bits & !shape.sign >= upper {
                software::exception(state, fpcr, FpException::Underflow)?;
                return Ok(sign);
            }
            if exponent == 0 {
                if fraction & 0x0008000000000000 == 0 {
                    fraction = (fraction & 0x0003ffffffffffff) << 2;
                    exponent = exponent.wrapping_sub(1);
                } else {
                    fraction = (fraction & 0x0007ffffffffffff) << 1;
                }
            }
            let scaled = ((fraction & 0x000ff00000000000) | 0x0010000000000000) >> 44;
            let estimate = u64::from(RECIPROCAL_ESTIMATES[(scaled - 256) as usize]) + 256;
            fraction = (estimate & 255) << 44;
            let mut result_exponent = (if double { 2045u32 } else { 253 }).wrapping_sub(exponent);
            if result_exponent == 0 {
                fraction = (fraction | (1 << 52)) >> 1;
            } else if result_exponent == u32::MAX {
                fraction = (fraction | (1 << 52)) >> 2;
                result_exponent = 0;
            }
            Ok(sign
                | (u64::from(result_exponent & exponent_mask) << fraction_bits)
                | ((fraction >> if double { 0 } else { 29 }) & shape.fraction))
        } else {
            if exponent == 0 {
                while fraction & 0x0008000000000000 == 0 {
                    fraction = (fraction & 0x0007ffffffffffff) << 1;
                    exponent = exponent.wrapping_sub(1);
                }
                fraction = (fraction & 0x0007ffffffffffff) << 1;
            }
            let scaled = if exponent & 1 == 0 {
                ((fraction & 0x000ff00000000000) | (1 << 52)) >> 44
            } else {
                ((fraction & 0x000fe00000000000) | (1 << 52)) >> 45
            };
            let estimate = sqrt_estimate(scaled as u32);
            let result_exponent = (if double { 3068u32 } else { 380 }).wrapping_sub(exponent) >> 1;
            Ok(
                (u64::from(result_exponent & exponent_mask) << fraction_bits)
                    | (u64::from(estimate & 255) << if double { 44 } else { 15 }),
            )
        }
    }
}
// The reciprocal estimate table: entry i, indexed by the leading eight fraction bits, holds the
// estimate for the scaled operand 256 + i, less 256.
static RECIPROCAL_ESTIMATES: [u8; 256] = {
    let mut values = [0; 256];
    let mut index = 0;
    while index < values.len() {
        let source = (index as u32 + 256) * 2 + 1;
        values[index] = ((((1u32 << 19) / source + 1) >> 1) - 256) as u8;
        index += 1;
    }
    values
};
// The reciprocal square-root estimate table, computed once from the midpoint of each input
// interval.
static SQRT_ESTIMATES: [u8; 384] = {
    let mut values = [0; 384];
    let mut index = 0;
    while index < values.len() {
        let scaled = index as u32 + 128;
        let midpoint = if scaled < 256 {
            scaled * 2 + 1
        } else {
            ((scaled >> 1) * 2 + 1) * 2
        };
        let quotient = (1u32 << 28).div_ceil(midpoint);
        let root = quotient.isqrt();
        let ceiling = root + (root * root < quotient) as u32;
        values[index] = ((ceiling >> 1) - 256) as u8;
        index += 1;
    }
    values
};
fn sqrt_estimate(scaled: u32) -> u32 {
    256 + u32::from(SQRT_ESTIMATES[(scaled - 128) as usize])
}
impl Refine {
    pub(in crate::guest) fn decode(name: &str) -> Option<Self> {
        match name {
            "Frecps_S" | "Frecps_V" | "Vrecps" => Some(Self::Reciprocal),
            "Frsqrts_S" | "Frsqrts_V" | "Vrsqrts" => Some(Self::ReciprocalSqrt),
            _ => None,
        }
    }
    pub(crate) fn evaluate(
        self,
        state: &mut GuestState,
        double: bool,
        n: u64,
        m: u64,
        _options: SemanticOptions,
        a32: bool,
    ) -> Result<u64, SemanticFault> {
        let shape = Shape::new(double);
        let sqrt = matches!(self, Self::ReciprocalSqrt);
        let constant = if double {
            if sqrt {
                0x4008000000000000
            } else {
                0x4000000000000000
            }
        } else if sqrt {
            0x40400000
        } else {
            0x40000000
        };
        let fpcr = software::control(state, a32);
        // A64 fused helpers negate the first input before unpacking and NaN selection.
        let n = software::unpack(state, fpcr, double, n ^ if !a32 { shape.sign } else { 0 })?;
        let m = software::unpack(state, fpcr, double, m)?;
        if let Some(result) = software::process_nans(state, fpcr, shape, &[n, m])? {
            return Ok(result);
        }
        let zero_infinity =
            n.zero(shape) && m.infinity(shape) || n.infinity(shape) && m.zero(shape);
        if a32 {
            let product = if zero_infinity {
                0
            } else {
                software::arithmetic(state, double, Arithmetic::Multiply, n.bits, m.bits, true)?
            };
            let mut result =
                software::arithmetic(state, double, Arithmetic::Subtract, constant, product, true)?;
            if sqrt {
                result = software::arithmetic(
                    state,
                    double,
                    Arithmetic::Multiply,
                    result,
                    if double {
                        0x3fe0000000000000
                    } else {
                        0x3f000000
                    },
                    true,
                )?;
            }
            return Ok(result);
        }
        if zero_infinity {
            return Ok(if sqrt {
                if double {
                    0x3ff8000000000000
                } else {
                    0x3fc00000
                }
            } else {
                constant
            });
        }
        if n.infinity(shape) || m.infinity(shape) {
            return Ok(shape.exponent | ((n.bits ^ m.bits) & shape.sign));
        }
        if sqrt {
            software::reciprocal_sqrt_step(state, double, fpcr, n.bits, m.bits)
        } else {
            software::multiply_add(state, double, constant, n.bits, m.bits, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Operation, View};
    use super::*;
    use crate::guest::{DecodedInstruction, ExecutionMode, Semantics};
    use std::collections::HashSet;

    #[test]
    fn reference_covers_admitted_estimate_and_refinement_widths() {
        let mut covered = HashSet::new();
        for row in crate::test_fixture("guest-floating-estimate-source.tsv.zst").lines() {
            let fields: Vec<_> = row.split('\t').collect();
            assert_eq!(
                fields[15], "-",
                "expected the recorded execution to complete"
            );
            assert_eq!(fields[17], "-", "recorded execution failed");
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let word = u32::from_str_radix(fields[1], 16).unwrap();
            let Semantics::Floating(value) =
                DecodedInstruction::decode(mode, word).unwrap().semantics()
            else {
                panic!("expected validated floating operands");
            };
            let family = match value.operation {
                Operation::Estimate(Estimate::Reciprocal) => "reciprocal",
                Operation::Estimate(Estimate::ReciprocalSqrt) => "sqrt",
                Operation::Estimate(Estimate::ReciprocalExponent) => "exponent",
                Operation::Refine(Refine::Reciprocal) => "reciprocal_refine",
                Operation::Refine(Refine::ReciprocalSqrt) => "sqrt_refine",
                _ => panic!("unexpected estimate corpus operation"),
            };
            let view = match value.view {
                View::A64 { scalar: true, .. } => "scalar",
                View::A64 {
                    scalar: false,
                    quad: false,
                }
                | View::A32Vector { quad: false } => "vector64",
                View::A64 {
                    scalar: false,
                    quad: true,
                }
                | View::A32Vector { quad: true } => "vector128",
                View::A32Scalar => panic!("A32 registrations are vector forms"),
            };
            covered.insert((mode, family, value.double(), view));
        }
        assert!(
            !covered
                .iter()
                .any(|(mode, _, double, _)| *mode != ExecutionMode::A64 && *double)
        );
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for family in ["reciprocal", "sqrt", "reciprocal_refine", "sqrt_refine"] {
                for double in [false, true] {
                    if mode != ExecutionMode::A64 && double {
                        continue;
                    }
                    for view in ["scalar", "vector64", "vector128"] {
                        if mode != ExecutionMode::A64 && view == "scalar" {
                            continue;
                        }
                        if mode == ExecutionMode::A64 && double && view == "vector64" {
                            continue;
                        }
                        assert!(
                            covered.contains(&(mode, family, double, view)),
                            "missing {mode:?} {family} double={double} {view}"
                        );
                    }
                }
            }
        }
        for double in [false, true] {
            assert!(covered.contains(&(ExecutionMode::A64, "exponent", double, "scalar")));
        }
    }
}
