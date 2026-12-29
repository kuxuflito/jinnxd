use super::{
    GuestState, SemanticFault,
    software::{self, Shape},
};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Mode {
    Nearest,
    Plus,
    Minus,
    Zero,
    Away,
    Guest,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Round {
    pub(crate) mode: Mode,
    pub(crate) exact: bool,
}
impl Round {
    pub(super) fn decode(name: &str, word: u32) -> Option<Self> {
        let mode = match name {
            "Frinta_S" | "Frinta_V" | "Vrinta_V" => Mode::Away,
            "Frinti_S" | "Frinti_V" | "Frintx_S" | "Frintx_V" | "Vrintr_S" | "Vrintx_S" => {
                Mode::Guest
            }
            "Frintm_S" | "Frintm_V" | "Vrintm_V" => Mode::Minus,
            "Frintn_S" | "Frintn_V" | "Vrintn_V" => Mode::Nearest,
            "Frintp_S" | "Frintp_V" | "Vrintp_V" => Mode::Plus,
            "Frintz_S" | "Frintz_V" | "Vrint_Z" => Mode::Zero,
            "Vrint_RM" => match (word >> 16) & 3 {
                0 => Mode::Away,
                1 => Mode::Nearest,
                2 => Mode::Plus,
                _ => Mode::Minus,
            },
            _ => return None,
        };
        Some(Self {
            mode,
            exact: matches!(name, "Frintx_S" | "Frintx_V" | "Vrintx_S"),
        })
    }
    pub(crate) fn evaluate(
        self,
        state: &mut GuestState,
        double: bool,
        value: u64,
        standard: bool,
    ) -> Result<u64, SemanticFault> {
        let fpcr = software::control(state, standard);
        let operand = software::unpack(state, fpcr, double, value)?;
        let shape = Shape::new(double);
        if operand.nan {
            return software::process_nan(state, fpcr, shape, operand);
        }
        let mode = if matches!(self.mode, Mode::Guest) {
            match (fpcr >> 22) & 3 {
                0 => Mode::Nearest,
                1 => Mode::Plus,
                2 => Mode::Minus,
                _ => Mode::Zero,
            }
        } else {
            self.mode
        };
        let result = integral(double, operand.bits, mode);
        if self.exact && result != operand.bits {
            software::exception(state, fpcr, super::super::FpException::Inexact)?;
        }
        Ok(result)
    }
}

/// Pure integral rounding. Guest mode must be resolved by the caller; DN/FZ
/// and architectural exception accumulation are handled before/after this call.
pub(crate) fn integral(double: bool, value: u64, mode: Mode) -> u64 {
    let shape = Shape::new(double);
    let fraction = if double { 52 } else { 23 };
    let bias = if double { 1023 } else { 127 };
    let exponent = ((value & shape.exponent) >> fraction) as i32 - bias;
    if value & shape.exponent == shape.exponent {
        return if value & shape.fraction != 0 {
            value | shape.quiet
        } else {
            value
        };
    }
    if exponent >= fraction {
        return value;
    }
    let sign = value & shape.sign;
    let magnitude = value & !shape.sign;
    if exponent < 0 {
        let one = (bias as u64) << fraction;
        let half = ((bias - 1) as u64) << fraction;
        let increment = match mode {
            Mode::Nearest => magnitude > half,
            Mode::Plus => sign == 0 && magnitude != 0,
            Mode::Minus => sign != 0 && magnitude != 0,
            Mode::Away => magnitude >= half,
            Mode::Zero => false,
            Mode::Guest => unreachable!(),
        };
        return sign | if increment { one } else { 0 };
    }
    let unit = 1u64 << (fraction - exponent);
    let remainder = magnitude & (unit - 1);
    let base = magnitude & !(unit - 1);
    let increment = match mode {
        Mode::Nearest => remainder > unit / 2 || remainder == unit / 2 && base & unit != 0,
        Mode::Plus => sign == 0 && remainder != 0,
        Mode::Minus => sign != 0 && remainder != 0,
        Mode::Away => remainder >= unit / 2,
        Mode::Zero => false,
        Mode::Guest => unreachable!(),
    };
    sign | (base + if increment { unit } else { 0 })
}
