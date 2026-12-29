//! Integer and fixed-point conversion with one architectural rounding step.
use super::super::decode::Entry;
use super::round::Mode;
use super::{ExecutionMode, GuestState, SemanticFault, SemanticOptions, software};
use rustc_apfloat::{
    Float, FloatConvert, Round as NumericRound,
    ieee::{Double, Quad, Single},
};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Direction {
    FloatToInteger(Mode),
    IntegerToFloat,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum View {
    General,
    Scalar,
    Vector { quad: bool },
    A32Scalar,
    A32Vector { quad: bool },
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntegerConversion {
    pub(crate) direction: Direction,
    pub(crate) view: View,
    pub(crate) signed: bool,
    pub(crate) double: bool,
    pub(crate) integer_bits: u8,
    pub(crate) fractional_bits: u8,
    pub(crate) rd: u8,
    pub(crate) rn: u8,
}
impl IntegerConversion {
    pub(in crate::guest) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        let mut value = Self {
            direction: Direction::IntegerToFloat,
            view: View::Scalar,
            signed: true,
            double: word & (1 << 22) != 0,
            integer_bits: if word & (1 << 22) != 0 { 64 } else { 32 },
            fractional_bits: 0,
            rd: (word & 31) as u8,
            rn: ((word >> 5) & 31) as u8,
        };
        if mode == ExecutionMode::A64 {
            let (to_integer, signed, rounding, general, scalar, fixed) = match entry.emitter {
                "Fcvtas_Gp" => (true, true, Mode::Away, true, true, false),
                "Fcvtas_S" => (true, true, Mode::Away, false, true, false),
                "Fcvtas_V" => (true, true, Mode::Away, false, false, false),
                "Fcvtau_Gp" => (true, false, Mode::Away, true, true, false),
                "Fcvtau_S" => (true, false, Mode::Away, false, true, false),
                "Fcvtau_V" => (true, false, Mode::Away, false, false, false),
                "Fcvtms_Gp" => (true, true, Mode::Minus, true, true, false),
                "Fcvtms_V" => (true, true, Mode::Minus, false, false, false),
                "Fcvtmu_Gp" => (true, false, Mode::Minus, true, true, false),
                "Fcvtns_Gp" => (true, true, Mode::Nearest, true, true, false),
                "Fcvtns_S" => (true, true, Mode::Nearest, false, true, false),
                "Fcvtns_V" => (true, true, Mode::Nearest, false, false, false),
                "Fcvtnu_S" => (true, false, Mode::Nearest, false, true, false),
                "Fcvtnu_V" => (true, false, Mode::Nearest, false, false, false),
                "Fcvtps_Gp" => (true, true, Mode::Plus, true, true, false),
                "Fcvtpu_Gp" => (true, false, Mode::Plus, true, true, false),
                "Fcvtzs_Gp" => (true, true, Mode::Zero, true, true, false),
                "Fcvtzs_Gp_Fixed" => (true, true, Mode::Zero, true, true, true),
                "Fcvtzs_S" => (true, true, Mode::Zero, false, true, false),
                "Fcvtzs_V" => (true, true, Mode::Zero, false, false, false),
                "Fcvtzs_V_Fixed" => (true, true, Mode::Zero, false, false, true),
                "Fcvtzu_Gp" => (true, false, Mode::Zero, true, true, false),
                "Fcvtzu_Gp_Fixed" => (true, false, Mode::Zero, true, true, true),
                "Fcvtzu_S" => (true, false, Mode::Zero, false, true, false),
                "Fcvtzu_V" => (true, false, Mode::Zero, false, false, false),
                "Fcvtzu_V_Fixed" => (true, false, Mode::Zero, false, false, true),
                "Scvtf_Gp" => (false, true, Mode::Zero, true, true, false),
                "Scvtf_Gp_Fixed" => (false, true, Mode::Zero, true, true, true),
                "Scvtf_S" => (false, true, Mode::Zero, false, true, false),
                "Scvtf_S_Fixed" => (false, true, Mode::Zero, false, true, true),
                "Scvtf_V" => (false, true, Mode::Zero, false, false, false),
                "Scvtf_V_Fixed" => (false, true, Mode::Zero, false, false, true),
                "Ucvtf_Gp" => (false, false, Mode::Zero, true, true, false),
                "Ucvtf_Gp_Fixed" => (false, false, Mode::Zero, true, true, true),
                "Ucvtf_S" => (false, false, Mode::Zero, false, true, false),
                "Ucvtf_S_Fixed" => (false, false, Mode::Zero, false, true, true),
                "Ucvtf_V" => (false, false, Mode::Zero, false, false, false),
                "Ucvtf_V_Fixed" => (false, false, Mode::Zero, false, false, true),
                _ => return None,
            };
            value.signed = signed;
            if general {
                value.view = View::General;
                value.integer_bits = if word & (1 << 31) != 0 { 64 } else { 32 };
                if fixed {
                    value.fractional_bits = (64 - ((word >> 10) & 63)) as u8;
                }
            } else {
                value.view = if scalar {
                    View::Scalar
                } else {
                    View::Vector {
                        quad: word & (1 << 30) != 0,
                    }
                };
                if fixed {
                    let immediate = (word >> 16) & 127;
                    let size = 31 - (immediate >> 3).leading_zeros();
                    value.double = size & 1 != 0;
                    value.integer_bits = if value.double { 64 } else { 32 };
                    value.fractional_bits = ((8 << (size + 1)) - immediate) as u8;
                }
            }
            if to_integer {
                value.direction = Direction::FloatToInteger(rounding);
            }
        } else {
            value.view = View::A32Scalar;
            value.integer_bits = 32;
            value.double = (word >> 8) & 3 == 3;
            let single_d = ((word >> 22) & 1) | ((word >> 11) & 30);
            let single_m = ((word >> 5) & 1) | ((word << 1) & 30);
            let double_d = ((word >> 18) & 16) | ((word >> 12) & 15);
            let double_m = ((word >> 1) & 16) | (word & 15);
            match entry.emitter {
                "Vcvt_FI" | "Vcvt_RM" => {
                    let opc = (word >> 7) & 1;
                    let opc2 = (word >> 16) & 7;
                    let to_integer = opc2 & 4 != 0;
                    value.rd = if to_integer || !value.double {
                        single_d
                    } else {
                        double_d
                    } as u8;
                    value.rn = if !to_integer || !value.double {
                        single_m
                    } else {
                        double_m
                    } as u8;
                    if to_integer {
                        let rounding = if entry.emitter == "Vcvt_RM" {
                            value.signed = opc != 0;
                            match opc2 & 3 {
                                0 => Mode::Away,
                                1 => Mode::Nearest,
                                2 => Mode::Plus,
                                _ => Mode::Minus,
                            }
                        } else {
                            value.signed = opc2 & 1 != 0;
                            if opc == 0 { Mode::Guest } else { Mode::Zero }
                        };
                        value.direction = Direction::FloatToInteger(rounding);
                    } else {
                        value.signed = opc != 0;
                    }
                }
                "Vcvt_V" | "Vcvt_V_Fixed" => {
                    value.view = View::A32Vector {
                        quad: word & 64 != 0,
                    };
                    value.rd = double_d as u8;
                    value.rn = double_m as u8;
                    value.double = false;
                    let to_integer = if entry.emitter == "Vcvt_V" {
                        value.signed = word & 128 == 0;
                        word & 256 != 0
                    } else {
                        value.signed =
                            word & (1 << if mode == ExecutionMode::Thumb { 28 } else { 24 }) == 0;
                        value.fractional_bits = (64 - ((word >> 16) & 63)) as u8;
                        word & 256 != 0
                    };
                    if to_integer {
                        value.direction = Direction::FloatToInteger(Mode::Zero);
                    }
                }
                _ => return None,
            }
        }
        Some(value)
    }
    pub(crate) fn evaluate(
        self,
        state: &mut GuestState,
        input: u64,
        _options: SemanticOptions,
    ) -> Result<u64, SemanticFault> {
        let fpcr = software::control(state, matches!(self.view, View::A32Vector { .. }));
        let round = |mode| match mode {
            Mode::Nearest => NumericRound::NearestTiesToEven,
            Mode::Plus => NumericRound::TowardPositive,
            Mode::Minus => NumericRound::TowardNegative,
            Mode::Zero => NumericRound::TowardZero,
            Mode::Away => NumericRound::NearestTiesToAway,
            Mode::Guest => match (fpcr >> 22) & 3 {
                0 => NumericRound::NearestTiesToEven,
                1 => NumericRound::TowardPositive,
                2 => NumericRound::TowardNegative,
                _ => NumericRound::TowardZero,
            },
        };
        let (result, flags) = match self.direction {
            Direction::FloatToInteger(rounding) => {
                let operand = software::unpack(state, fpcr, self.double, input)?;
                if operand.nan {
                    software::exception(state, fpcr, super::super::FpException::InvalidOperation)?;
                    return Ok(0);
                }
                let value: Quad = if self.double {
                    Double::from_bits(u128::from(operand.bits))
                        .convert(&mut false)
                        .value
                } else {
                    Single::from_bits(u128::from(operand.bits))
                        .convert(&mut false)
                        .value
                };
                let value = value.scalbn(i32::from(self.fractional_bits));
                if self.signed {
                    let result = value.to_i128_r(
                        usize::from(self.integer_bits),
                        round(rounding),
                        &mut false,
                    );
                    (result.value as u64, result.status.bits())
                } else {
                    let result = value.to_u128_r(
                        usize::from(self.integer_bits),
                        round(rounding),
                        &mut false,
                    );
                    (result.value as u64, result.status.bits())
                }
            }
            Direction::IntegerToFloat => {
                let input = if self.integer_bits == 32 {
                    u64::from(input as u32)
                } else {
                    input
                };
                let value = if self.signed {
                    let input = if self.integer_bits == 32 {
                        i128::from(input as i32)
                    } else {
                        i128::from(input as i64)
                    };
                    Quad::from_i128(input).value
                } else {
                    Quad::from_u128(u128::from(input)).value
                };
                let value = value.scalbn(-i32::from(self.fractional_bits));
                if self.double {
                    let result: rustc_apfloat::StatusAnd<Double> =
                        value.convert_r(round(Mode::Guest), &mut false);
                    (result.value.to_bits() as u64, result.status.bits())
                } else {
                    let result: rustc_apfloat::StatusAnd<Single> =
                        value.convert_r(round(Mode::Guest), &mut false);
                    (result.value.to_bits() as u64, result.status.bits())
                }
            }
        };
        software::accumulate(state, fpcr, u32::from(flags))?;
        Ok(
            if self.integer_bits == 32 && matches!(self.direction, Direction::FloatToInteger(_)) {
                u64::from(result as u32)
            } else {
                result
            },
        )
    }
    pub(in crate::guest) fn execute(
        self,
        state: &mut GuestState,
        options: SemanticOptions,
    ) -> Result<(), SemanticFault> {
        if matches!(self.view, View::General) {
            let input = match self.direction {
                Direction::FloatToInteger(_) => state.registers.v[usize::from(self.rn)][0],
                Direction::IntegerToFloat => {
                    if self.rn == 31 {
                        0
                    } else {
                        state.registers.x[usize::from(self.rn)]
                    }
                }
            };
            let result = self.evaluate(state, input, options)?;
            match self.direction {
                Direction::FloatToInteger(_) => {
                    if self.rd != 31 {
                        state.registers.x[usize::from(self.rd)] = result;
                    }
                }
                Direction::IntegerToFloat => state.registers.v[usize::from(self.rd)] = [result, 0],
            }
            return Ok(());
        }
        if matches!(self.view, View::A32Scalar) {
            let input_double =
                self.double && matches!(self.direction, Direction::FloatToInteger(_));
            let input = if input_double {
                state.read_d(self.rn)
            } else {
                u64::from(state.read_s(self.rn))
            };
            let result = self.evaluate(state, input, options)?;
            if self.double && matches!(self.direction, Direction::IntegerToFloat) {
                state.write_d(self.rd, result);
            } else {
                state.write_s(self.rd, result as u32);
            }
            return Ok(());
        }
        let (source, mut result, count) = match self.view {
            View::A32Vector { quad } => (
                [
                    state.read_d(self.rn),
                    if quad { state.read_d(self.rn + 1) } else { 0 },
                ],
                [0, 0],
                if quad { 4 } else { 2 },
            ),
            View::Scalar => (state.registers.v[usize::from(self.rn)], [0, 0], 1),
            View::Vector { quad } => (
                state.registers.v[usize::from(self.rn)],
                [0, 0],
                if quad { 128 } else { 64 } / usize::from(self.integer_bits),
            ),
            View::General | View::A32Scalar => unreachable!(),
        };
        let bits = usize::from(self.integer_bits);
        for lane in 0..count {
            let shift = lane * bits;
            let input = source[shift / 64] >> (shift % 64) & (u64::MAX >> (64 - bits));
            let output = self.evaluate(state, input, options)?;
            result[shift / 64] |= output << (shift % 64);
        }
        if let View::A32Vector { quad } = self.view {
            state.write_d(self.rd, result[0]);
            if quad {
                state.write_d(self.rd + 1, result[1]);
            }
        } else {
            state.registers.v[usize::from(self.rd)] = result;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{DecodedInstruction, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recorded_conversion_views_and_physical_aliases() {
        let data = crate::test_fixture("guest-floating-integer-register-source.tsv.zst");
        let mut views = HashSet::new();
        let mut high = HashSet::new();
        let mut aliases = HashSet::new();
        let (mut zero_input, mut discarded_output) = (false, false);
        for row in data.lines() {
            let fields: Vec<_> = row.split('\t').collect();
            assert_eq!(fields[15], "-", "intended conversion instead called a trap");
            assert_eq!(fields[17], "-", "recorded conversion failed");
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let word = u32::from_str_radix(fields[1], 16).unwrap();
            let decoded = DecodedInstruction::decode(mode, word).unwrap();
            let Semantics::IntegerConvert(value) = decoded.semantics() else {
                panic!("intended conversion {mode:?} {word:08x} was not admitted");
            };
            let to_integer = matches!(value.direction, Direction::FloatToInteger(_));
            let view = match value.view {
                View::General => "general",
                View::Scalar => "scalar",
                View::Vector { quad: false } => "vector64",
                View::Vector { quad: true } => "vector128",
                View::A32Scalar if value.double => "a32_double",
                View::A32Scalar => "a32_single",
                View::A32Vector { quad: false } => "a32_vector64",
                View::A32Vector { quad: true } => "a32_vector128",
            };
            views.insert((mode, view));
            if value.rd >= 30 && value.rn >= 30 {
                high.insert((mode, view));
            }
            if matches!(value.view, View::General) {
                zero_input |= !to_integer && value.rn == 31;
                discarded_output |= to_integer && value.rd == 31;
            }
            if matches!(value.view, View::A32Scalar) && value.double {
                let source_bits = if to_integer { 64 } else { 32 };
                let destination_bits = if to_integer { 32 } else { 64 };
                let source_start = u32::from(value.rn) * source_bits;
                let destination_start = u32::from(value.rd) * destination_bits;
                if source_start < destination_start + destination_bits
                    && destination_start < source_start + source_bits
                {
                    aliases.insert((mode, to_integer));
                }
            }
        }
        for (mode, expected_views) in [
            (
                ExecutionMode::A64,
                &["general", "scalar", "vector64", "vector128"][..],
            ),
            (
                ExecutionMode::Arm,
                &["a32_single", "a32_double", "a32_vector64"][..],
            ),
            (
                ExecutionMode::Thumb,
                &["a32_single", "a32_double", "a32_vector64"][..],
            ),
        ] {
            for view in expected_views {
                assert!(
                    views.contains(&(mode, *view)),
                    "missing {mode:?} {view} admission coverage"
                );
                assert!(
                    high.contains(&(mode, *view)),
                    "missing high-register {mode:?} {view} coverage"
                );
            }
        }
        for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
            for to_integer in [false, true] {
                assert!(
                    aliases.contains(&(mode, to_integer)),
                    "missing actual overlapping S/D conversion"
                );
            }
        }
        assert!(zero_input && discarded_output);
    }
}
