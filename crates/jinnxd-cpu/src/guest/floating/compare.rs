use super::super::{FpException, GuestState, SemanticFault};
use super::software::{control, exception, unpack};
use crate::x86_64::fp_environment::compare as native_compare;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Predicate {
    Equal,
    GreaterEqual,
    Greater,
    LessEqual,
    Less,
}
impl Predicate {
    pub(crate) fn requires_avx(self) -> bool {
        matches!(self, Self::GreaterEqual | Self::Greater)
    }
    pub(crate) fn test(self, rank: u8) -> bool {
        match self {
            Self::Equal => rank == 6,
            Self::GreaterEqual => rank == 2 || rank == 6,
            Self::Greater => rank == 2,
            Self::LessEqual => rank == 8 || rank == 6,
            Self::Less => rank == 8,
        }
    }
    pub(crate) fn software(
        self,
        state: &mut GuestState,
        double: bool,
        a: u64,
        b: u64,
        standard: bool,
    ) -> Result<bool, SemanticFault> {
        // LE/LT evaluate GE/GT with reversed operands, including the unpack order.
        let (a, b, predicate) = match self {
            Self::LessEqual => (b, a, Self::GreaterEqual),
            Self::Less => (b, a, Self::Greater),
            _ => (a, b, self),
        };
        let rank = software_rank(state, double, a, b, !matches!(self, Self::Equal), standard)?;
        Ok(predicate.test(rank))
    }
}

pub(crate) fn software_rank(
    state: &mut GuestState,
    double: bool,
    a: u64,
    b: u64,
    signal_nan: bool,
    standard: bool,
) -> Result<u8, SemanticFault> {
    // A32 vector operations use the standard FPSCR value: AHP plus DN/FZ, nearest rounding and
    // masked exception enables. Scalar operations use guest FPCR.
    let fpcr = control(state, standard);
    let a = unpack(state, fpcr, double, a)?;
    let b = unpack(state, fpcr, double, b)?;
    if a.nan || b.nan {
        if a.signaling || b.signaling || signal_nan {
            exception(state, fpcr, FpException::InvalidOperation)?;
        }
        Ok(3)
    } else {
        // Values are already unpacked; compare without DAZ so unflushed subnormals remain numbers.
        // The helper restores host status.
        Ok(native_compare(0, double, a.bits, b.bits))
    }
}
