use super::super::{FpException, decode::Entry};
use super::{ExecutionMode, GuestState, SemanticFault, SemanticOptions, software};

use super::format::Format;

#[derive(Clone, Copy, Debug)]
pub(crate) enum View {
    Scalar,
    Widen { upper: bool },
    Narrow { upper: bool },
    A32 { top: bool },
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conversion {
    pub(crate) source: Format,
    pub(crate) destination: Format,
    pub(crate) view: View,
    pub(crate) rd: u8,
    pub(crate) rn: u8,
}
/// FCVT with an unallocated type pair (the same format twice, or type 2 on either side) does
/// nothing, matching the recorded runs; the architecture makes these encodings undefined.
pub(in crate::guest) fn unallocated_conversion(entry: &Entry, word: u32) -> bool {
    entry.emitter == "Fcvt_S"
        && !matches!(
            ((word >> 22) & 3, (word >> 15) & 3),
            (0, 1) | (1, 0) | (0, 3) | (3, 0) | (1, 3) | (3, 1)
        )
}
impl Conversion {
    pub(in crate::guest) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        let mut value = Self {
            source: Format::Single,
            destination: Format::Double,
            view: View::Scalar,
            rd: (word & 31) as u8,
            rn: ((word >> 5) & 31) as u8,
        };
        match entry.emitter {
            "Fcvt_S" => {
                value.source = match (word >> 22) & 3 {
                    0 => Format::Single,
                    1 => Format::Double,
                    3 => Format::Half,
                    _ => return None,
                };
                value.destination = match (word >> 15) & 3 {
                    0 => Format::Single,
                    1 => Format::Double,
                    3 => Format::Half,
                    _ => return None,
                };
            }
            "Fcvtl_V" => {
                value.source = if word & (1 << 22) != 0 {
                    Format::Single
                } else {
                    Format::Half
                };
                value.destination = if value.source == Format::Single {
                    Format::Double
                } else {
                    Format::Single
                };
                value.view = View::Widen {
                    upper: word & (1 << 30) != 0,
                };
            }
            "Fcvtn_V" => {
                value.source = if word & (1 << 22) != 0 {
                    Format::Double
                } else {
                    Format::Single
                };
                value.destination = if value.source == Format::Double {
                    Format::Single
                } else {
                    Format::Half
                };
                value.view = View::Narrow {
                    upper: word & (1 << 30) != 0,
                };
            }
            "Vcvt_FD" => {
                let double = (word >> 8) & 3 == 3;
                let rd = if double {
                    ((word >> 18) & 16) | ((word >> 12) & 15)
                } else {
                    ((word >> 22) & 1) | ((word >> 11) & 30)
                };
                value.rd = if double {
                    ((rd & 15) << 1) | (rd >> 4)
                } else {
                    ((rd & 1) << 4) | (rd >> 1)
                } as u8;
                value.rn = if double {
                    ((word >> 1) & 16) | (word & 15)
                } else {
                    ((word >> 5) & 1) | ((word << 1) & 30)
                } as u8;
                value.source = if double {
                    Format::Double
                } else {
                    Format::Single
                };
                value.destination = if double {
                    Format::Single
                } else {
                    Format::Double
                };
                value.view = View::A32 { top: false };
            }
            "Vcvt_TB" => {
                let double = word & (1 << 8) != 0;
                let to_half = word & (1 << 16) != 0;
                value.rd = if double && !to_half {
                    ((word >> 18) & 16) | ((word >> 12) & 15)
                } else {
                    ((word >> 22) & 1) | ((word >> 11) & 30)
                } as u8;
                value.rn = if double && to_half {
                    ((word >> 1) & 16) | (word & 15)
                } else {
                    ((word >> 5) & 1) | ((word << 1) & 30)
                } as u8;
                let full = if double {
                    Format::Double
                } else {
                    Format::Single
                };
                value.source = if to_half { full } else { Format::Half };
                value.destination = if to_half { Format::Half } else { full };
                value.view = View::A32 {
                    top: word & (1 << 7) != 0,
                };
            }
            _ => return None,
        }
        debug_assert!(mode == ExecutionMode::A64 || matches!(value.view, View::A32 { .. }));
        Some(value)
    }
    pub(crate) fn evaluate(
        self,
        state: &mut GuestState,
        value: u64,
        _options: SemanticOptions,
    ) -> Result<u64, SemanticFault> {
        convert(state, self.source, self.destination, value)
    }
    pub(in crate::guest) fn execute(
        self,
        state: &mut GuestState,
        options: SemanticOptions,
    ) -> Result<(), SemanticFault> {
        if let View::A32 { top } = self.view {
            let input = match self.source {
                Format::Half => {
                    u64::from((state.read_s(self.rn) >> if top { 16 } else { 0 }) as u16)
                }
                Format::Single => u64::from(state.read_s(self.rn)),
                Format::Double => state.read_d(self.rn),
            };
            let result = self.evaluate(state, input, options)?;
            match self.destination {
                Format::Half => {
                    let shift = if top { 16 } else { 0 };
                    let old = state.read_s(self.rd);
                    state.write_s(
                        self.rd,
                        (old & !(65535 << shift)) | ((result as u32) << shift),
                    );
                }
                Format::Single => state.write_s(self.rd, result as u32),
                Format::Double => state.write_d(self.rd, result),
            }
            return Ok(());
        }
        let source = state.registers.v[usize::from(self.rn)];
        let mut result = match self.view {
            View::Narrow { upper: true } => [state.registers.v[usize::from(self.rd)][0], 0],
            _ => [0, 0],
        };
        let count = match self.view {
            View::Scalar => 1,
            View::Widen { .. } => 128 / self.destination.bits(),
            View::Narrow { .. } => 128 / self.source.bits(),
            View::A32 { .. } => unreachable!(),
        };
        for lane in 0..count {
            let source_lane = lane
                + if matches!(self.view, View::Widen { upper: true }) {
                    count
                } else {
                    0
                };
            let shift = source_lane * self.source.bits();
            let input =
                source[shift / 64] >> (shift % 64) & (u64::MAX >> (64 - self.source.bits()));
            let output = self.evaluate(state, input, options)?;
            let target_lane = lane
                + if matches!(self.view, View::Narrow { upper: true }) {
                    count
                } else {
                    0
                };
            let shift = target_lane * self.destination.bits();
            result[shift / 64] |= output << (shift % 64);
        }
        state.registers.v[usize::from(self.rd)] = result;
        Ok(())
    }
}

// Conversion works on the source significand directly, avoiding intermediate
// floating-point rounding when a double is narrowed to half.
fn convert(
    state: &mut GuestState,
    source: Format,
    destination: Format,
    value: u64,
) -> Result<u64, SemanticFault> {
    let fpcr = state.registers.fpcr();
    let alternative = fpcr & (1 << 26) != 0;
    let sign = if value & source.sign() != 0 {
        destination.sign()
    } else {
        0
    };
    let mut exponent = (value & source.exponent()) >> source.fraction();
    let fraction = value & source.fraction_mask();
    let source_max = source.exponent() >> source.fraction();
    if exponent == source_max && !(source == Format::Half && alternative) {
        if fraction != 0 {
            if fraction & source.quiet() == 0 || destination == Format::Half && alternative {
                software::exception(state, fpcr, FpException::InvalidOperation)?;
            }
            if destination == Format::Half && alternative {
                return Ok(sign);
            }
            if fpcr & (1 << 25) != 0 {
                return Ok(destination.exponent() | destination.quiet());
            }
            let payload = if source.fraction() > destination.fraction() {
                fraction >> (source.fraction() - destination.fraction())
            } else {
                fraction << (destination.fraction() - source.fraction())
            };
            return Ok(sign | destination.exponent() | destination.quiet() | payload);
        }
        if destination == Format::Half && alternative {
            software::exception(state, fpcr, FpException::InvalidOperation)?;
            return Ok(sign | 0x7fff);
        }
        return Ok(sign | destination.exponent());
    }
    if exponent == 0 && (fraction == 0 || source != Format::Half && fpcr & (1 << 24) != 0) {
        if fraction != 0 {
            software::exception(state, fpcr, FpException::InputDenormal)?;
        }
        return Ok(sign);
    }
    let (unbiased, significand) = if exponent == 0 {
        let highest = 63 - fraction.leading_zeros();
        (
            highest as i32 + 1 - source.bias() - source.fraction() as i32,
            fraction << (source.fraction() - highest),
        )
    } else {
        (
            exponent as i32 - source.bias(),
            (1 << source.fraction()) | fraction,
        )
    };
    let minimum = 1 - destination.bias();
    let tiny = unbiased < minimum;
    if tiny && destination != Format::Half && fpcr & (1 << 24) != 0 {
        software::exception(state, fpcr, FpException::Underflow)?;
        return Ok(sign);
    }
    let shift =
        source.fraction() as i32 - destination.fraction() as i32 + (minimum - unbiased).max(0);
    let (mut mantissa, inexact, nearest) = if shift <= 0 {
        (significand << -shift, false, false)
    } else {
        let remainder = if shift >= 64 {
            significand
        } else {
            significand & ((1 << shift) - 1)
        };
        let base = if shift >= 64 { 0 } else { significand >> shift };
        let nearest = shift < 64
            && (remainder > (1 << (shift - 1)) || remainder == (1 << (shift - 1)) && base & 1 != 0);
        (base, remainder != 0, nearest)
    };
    if tiny && (inexact || fpcr & (1 << 11) != 0) {
        software::exception(state, fpcr, FpException::Underflow)?;
    }
    let rounding = (fpcr >> 22) & 3;
    let increment = match rounding {
        0 => nearest,
        1 => inexact && sign == 0,
        2 => inexact && sign != 0,
        _ => false,
    };
    let mut biased = (unbiased + destination.bias()).max(0);
    if increment {
        mantissa += 1;
    }
    let unit = 1 << destination.fraction();
    if biased == 0 && mantissa >= unit {
        biased = 1;
    }
    if mantissa >= unit * 2 {
        biased += 1;
        mantissa >>= 1;
    }
    exponent = destination.exponent() >> destination.fraction();
    if destination == Format::Half && alternative {
        exponent += 1;
    }
    if biased >= exponent as i32 {
        if destination == Format::Half && alternative {
            software::exception(state, fpcr, FpException::InvalidOperation)?;
            return Ok(sign | 0x7fff);
        }
        software::exception(state, fpcr, FpException::Overflow)?;
        software::exception(state, fpcr, FpException::Inexact)?;
        return Ok(sign
            | if rounding == 0 || rounding == 1 && sign == 0 || rounding == 2 && sign != 0 {
                destination.exponent()
            } else {
                destination.exponent() - 1
            });
    }
    if inexact {
        software::exception(state, fpcr, FpException::Inexact)?;
    }
    Ok(sign | (biased as u64) << destination.fraction() | mantissa & destination.fraction_mask())
}
