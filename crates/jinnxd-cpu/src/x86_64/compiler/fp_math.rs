//! Operand-only rounding and saturating-conversion helpers that translated code calls. They run
//! under the guest MXCSR, which translated code keeps loaded around Guest helpers
//! (`fp_mode::Env::Guest`): its RC is the guest RMode and its DAZ and FTZ are the guest FZ. With
//! SSE4.1 each helper rounds with ROUNDSS/ROUNDSD (ties away from zero adds the largest value below
//! one half, then truncates). Without SSE4.1 they compute with integer arithmetic and read RC and
//! DAZ from that MXCSR. They neither publish guest registers nor read or modify stored FPSR.
#![deny(clippy::float_arithmetic)]
use super::super::{Abi, NativeAssembler};
use super::artifact::symbols::{Address, Symbol};
use crate::guest::floating::round::{Mode, integral};
use dynasmrt::{DynasmApi, dynasm};

/// Rounding by the guest RMode.
const GUEST: u8 = 5;
pub(super) const ROUND_NEAREST: u8 = 6;
pub(super) const ROUND_PLUS: u8 = 7;
pub(super) const ROUND_MINUS: u8 = 8;
pub(super) const ROUND_ZERO: u8 = 9;

/// ROUNDSS/ROUNDSD with `IMMEDIATE`: 4 rounds by MXCSR.RC; 8 to 11 round to
/// nearest, toward minus, toward plus and toward zero without the precision
/// exception. Requires SSE4.1.
#[inline(always)]
fn round_immediate<const IMMEDIATE: u8>(bits: u64, double: bool) -> u64 {
    let mut value = bits;
    // SAFETY: helpers with native rounding are selected only on hosts with
    // SSE4.1 (`symbol_address`). The instruction reads MXCSR, which the Guest
    // contract holds at the guest mode (so the block is not `pure`), and only
    // reads and writes the operand register; it rounds in place, so it carries
    // no dependency on another register's upper bits.
    unsafe {
        if double {
            core::arch::asm!(
                "roundsd {value}, {value}, {immediate}",
                value = inout(xmm_reg) value,
                immediate = const IMMEDIATE,
                options(nomem, nostack, preserves_flags),
            );
        } else {
            core::arch::asm!(
                "roundss {value}, {value}, {immediate}",
                value = inout(xmm_reg) value,
                immediate = const IMMEDIATE,
                options(nomem, nostack, preserves_flags),
            );
        }
    }
    if double {
        value
    } else {
        u64::from(value as u32)
    }
}

/// Rounding to nearest with ties away from zero: `truncate(value + copysign(0.5 - ulp, value))`,
/// the addition rounding by MXCSR.RC. Requires SSE4.1.
#[inline(always)]
fn half_away_native(bits: u64, double: bool) -> u64 {
    macro_rules! away {
        ($suffix:literal, $sign:expr, $half:expr) => {{
            let mut value = bits;
            // SAFETY: helpers with native rounding are selected only on hosts
            // with SSE4.1 (`symbol_address`). The instructions read MXCSR,
            // which the Guest contract holds at the guest mode (so the block
            // is not `pure`), and only read and write their operand registers.
            unsafe {
                core::arch::asm!(
                    "andps {sign}, {value}",
                    "orps {sign}, {half}",
                    concat!("add", $suffix, " {value}, {sign}"),
                    concat!("round", $suffix, " {value}, {value}, 11"),
                    value = inout(xmm_reg) value,
                    sign = inout(xmm_reg) $sign => _,
                    half = in(xmm_reg) $half,
                    options(nomem, nostack, preserves_flags),
                );
            }
            value
        }};
    }
    if double {
        away!("sd", 1_u64 << 63, 0x3fdf_ffff_ffff_ffff_u64)
    } else {
        u64::from(away!("ss", 1_u64 << 31, 0x3eff_ffff_u64) as u32)
    }
}

/// The helper's rounding with SSE4.1.
#[inline(always)]
fn round_native(bits: u64, double: bool, mode: u8) -> u64 {
    match mode {
        // To nearest even and the guest RMode: the guest MXCSR's RC is that RMode, so MXCSR
        // rounding gives each of them.
        0 | GUEST => round_immediate::<4>(bits, double),
        1 | ROUND_PLUS => round_immediate::<10>(bits, double),
        2 | ROUND_MINUS => round_immediate::<9>(bits, double),
        3 | ROUND_ZERO => round_immediate::<11>(bits, double),
        4 => half_away_native(bits, double),
        ROUND_NEAREST => round_immediate::<8>(bits, double),
        _ => unreachable!("rounding helper mode"),
    }
}

/// The ambient MXCSR's controls as the FPCR fields the integer path reads:
/// RMode from RC, with toward plus and toward minus swapped back, and FZ from
/// DAZ.
fn ambient_controls() -> u32 {
    let mut mxcsr = 0_u32;
    // SAFETY: STMXCSR writes this live, initialized four-byte value and
    // changes no controls.
    unsafe {
        core::arch::asm!("stmxcsr [{value}]", value = in(reg) &mut mxcsr, options(nostack));
    }
    let rounding = match (mxcsr >> 13) & 3 {
        1 => 2,
        2 => 1,
        rounding => rounding,
    };
    rounding << 22 | ((mxcsr >> 6) & 1) << 24
}

fn guest_rounding(fpcr: u32) -> u8 {
    ((fpcr >> 22) & 3) as u8
}

fn guest_mode(fpcr: u32) -> Mode {
    match guest_rounding(fpcr) {
        0 => Mode::Nearest,
        1 => Mode::Plus,
        2 => Mode::Minus,
        _ => Mode::Zero,
    }
}

/// DAZ under FZ.
fn flush_input(bits: u64, double: bool, fpcr: u32) -> u64 {
    let layout = Layout::of(double);
    if fpcr & (1 << 24) != 0 && bits & layout.exponent == 0 {
        bits & layout.sign
    } else {
        bits
    }
}

/// The IEEE layout of the operand width.
struct Layout {
    sign: u64,
    exponent: u64,
    /// Explicit significand bits: 23 or 52.
    fraction: u32,
    bias: i32,
}
impl Layout {
    const fn of(double: bool) -> Self {
        if double {
            Self {
                sign: 1 << 63,
                exponent: 0x7ff0_0000_0000_0000,
                fraction: 52,
                bias: 1023,
            }
        } else {
            Self {
                sign: 1 << 31,
                exponent: 0x7f80_0000,
                fraction: 23,
                bias: 127,
            }
        }
    }
    /// The smallest magnitude whose unit is one: every float at least this
    /// large is integral.
    const fn integral_magnitude(&self) -> u64 {
        ((self.bias + self.fraction as i32) as u64) << self.fraction
    }
}

/// `half_away_native` in integer arithmetic. Below the integral magnitudes the
/// sum rounds half away from zero, except that an exact half stays at the
/// integral part under a rounding toward zero magnitude: the sum then lies
/// within half a unit of the next integer. Integral magnitudes move to the
/// next float only under a rounding away from zero. NaNs are quieted as SSE
/// addition propagates its NaN operand.
fn round_half_away(bits: u64, double: bool, fpcr: u32) -> u64 {
    let layout = Layout::of(double);
    let rounding = guest_rounding(fpcr);
    let bits = flush_input(bits, double, fpcr);
    let sign = bits & layout.sign;
    // Directed rounding away from zero for this sign.
    let away = rounding == 1 && sign == 0 || rounding == 2 && sign != 0;
    let tie_stays = rounding != 0 && !away;
    let magnitude = bits & !layout.sign;
    if magnitude >= layout.exponent {
        let quiet = 1 << (layout.fraction - 1);
        return if magnitude > layout.exponent {
            bits | quiet
        } else {
            bits
        };
    }
    if magnitude >= layout.integral_magnitude() {
        // The next float; the largest finite one overflows to infinity.
        return if away { bits + 1 } else { bits };
    }
    let exponent = (magnitude >> layout.fraction) as i32 - layout.bias;
    let up = match exponent {
        -1 => magnitude >= (((layout.bias - 1) as u64) << layout.fraction) + u64::from(tie_stays),
        0.. => {
            let unit = 1_u64 << (layout.fraction as i32 - exponent);
            magnitude & (unit - 1) >= (unit >> 1) + u64::from(tie_stays)
        }
        _ => false,
    };
    integral(double, bits, if up { Mode::Away } else { Mode::Zero })
}

/// The helper's rounding without SSE4.1, by the ambient controls.
fn round_integer(bits: u64, double: bool, mode: u8) -> u64 {
    let fpcr = ambient_controls();
    let direction = match mode {
        0 | GUEST => guest_mode(fpcr),
        1 | ROUND_PLUS => Mode::Plus,
        2 | ROUND_MINUS => Mode::Minus,
        3 | ROUND_ZERO => Mode::Zero,
        4 => return round_half_away(bits, double, fpcr),
        ROUND_NEAREST => Mode::Nearest,
        _ => unreachable!("rounding helper mode"),
    };
    integral(double, flush_input(bits, double, fpcr), direction)
}

/// Rounds `bits` by `mode`: 0..=4 nearest even, plus, minus, zero and ties away; `GUEST`; or a
/// fixed-mode replacement for an unavailable ROUND instruction. `native` selects ROUNDSS/ROUNDSD,
/// available with SSE4.1.
#[inline(always)]
fn round(bits: u64, double: bool, mode: u8, native: bool) -> u64 {
    if native {
        round_native(bits, double, mode)
    } else {
        round_integer(bits, double, mode)
    }
}

/// The value the saturating conversion converts: FCVTZ (mode 3) passes directly, the other forms
/// round first at the original FP width.
#[inline(always)]
fn conversion_input(bits: u64, double: bool, mode: u8, native: bool) -> u64 {
    if mode == 3 {
        bits
    } else {
        round(bits, double, mode, native)
    }
}

macro_rules! helpers {
    ($ty:ty, $double:expr, $round_sysv:ident, $round_win:ident, $sat_sysv:ident, $sat_win:ident) => {
        extern "sysv64" fn $round_sysv<const M: u8, const N: bool>(value: $ty) -> $ty {
            <$ty>::from_bits(round(u64::from(value.to_bits()), $double, M, N) as _)
        }
        extern "win64" fn $round_win<const M: u8, const N: bool>(value: $ty) -> $ty {
            <$ty>::from_bits(round(u64::from(value.to_bits()), $double, M, N) as _)
        }
        extern "sysv64" fn $sat_sysv<const B: u8, const S: bool, const M: u8, const N: bool>(
            value: $ty,
        ) -> u64 {
            let bits = conversion_input(u64::from(value.to_bits()), $double, M, N);
            saturate!(<$ty>::from_bits(bits as _), B, S)
        }
        extern "win64" fn $sat_win<const B: u8, const S: bool, const M: u8, const N: bool>(
            value: $ty,
        ) -> u64 {
            let bits = conversion_input(u64::from(value.to_bits()), $double, M, N);
            saturate!(<$ty>::from_bits(bits as _), B, S)
        }
    };
}
// Truncating, saturating conversion (NaN to zero). It does not depend on the
// rounding mode, and DAZ yields the zero truncation gives a denormal.
macro_rules! saturate {
    ($value:expr, $bits:expr, $signed:expr) => {
        match ($bits, $signed) {
            (32, true) => u64::from($value as i32 as u32),
            (32, false) => u64::from($value as u32),
            (64, true) => $value as i64 as u64,
            (64, false) => $value as u64,
            _ => unreachable!(),
        }
    };
}
helpers!(f32, false, round32_sysv, round32_win, sat32_sysv, sat32_win);
helpers!(f64, true, round64_sysv, round64_win, sat64_sysv, sat64_win);

fn round_address<const M: u8, const N: bool>(double: bool, abi: Abi) -> usize {
    match (double, abi) {
        (false, Abi::SystemV) => round32_sysv::<M, N> as *const () as usize,
        (false, Abi::Windows) => round32_win::<M, N> as *const () as usize,
        (true, Abi::SystemV) => round64_sysv::<M, N> as *const () as usize,
        (true, Abi::Windows) => round64_win::<M, N> as *const () as usize,
    }
}
fn address<const M: u8, const N: bool>(double: bool, bits: u8, signed: bool, abi: Abi) -> usize {
    macro_rules! sat_address {
        ($bits:literal, $signed:literal) => {
            match (double, abi) {
                (false, Abi::SystemV) => sat32_sysv::<$bits, $signed, M, N> as *const () as usize,
                (false, Abi::Windows) => sat32_win::<$bits, $signed, M, N> as *const () as usize,
                (true, Abi::SystemV) => sat64_sysv::<$bits, $signed, M, N> as *const () as usize,
                (true, Abi::Windows) => sat64_win::<$bits, $signed, M, N> as *const () as usize,
            }
        };
    }
    match (bits, signed) {
        (0, _) => round_address::<M, N>(double, abi),
        (32, false) => sat_address!(32, false),
        (32, true) => sat_address!(32, true),
        (64, false) => sat_address!(64, false),
        (64, true) => sat_address!(64, true),
        _ => unreachable!(),
    }
}
fn host_address<const N: bool>(double: bool, bits: u8, signed: bool, abi: Abi, mode: u8) -> usize {
    match mode {
        0 => address::<0, N>(double, bits, signed, abi),
        1 => address::<1, N>(double, bits, signed, abi),
        2 => address::<2, N>(double, bits, signed, abi),
        3 => address::<3, N>(double, bits, signed, abi),
        4 => address::<4, N>(double, bits, signed, abi),
        GUEST => address::<GUEST, N>(double, bits, signed, abi),
        ROUND_NEAREST if bits == 0 => round_address::<ROUND_NEAREST, N>(double, abi),
        ROUND_PLUS if bits == 0 => round_address::<ROUND_PLUS, N>(double, abi),
        ROUND_MINUS if bits == 0 => round_address::<ROUND_MINUS, N>(double, abi),
        ROUND_ZERO if bits == 0 => round_address::<ROUND_ZERO, N>(double, abi),
        _ => unreachable!(),
    }
}

/// The helper for this host: native rounding where SSE4.1 is present.
pub(super) fn symbol_address(double: bool, bits: u8, signed: bool, abi: Abi, mode: u8) -> usize {
    if std::is_x86_feature_detected!("sse4.1") {
        host_address::<true>(double, bits, signed, abi, mode)
    } else {
        host_address::<false>(double, bits, signed, abi, mode)
    }
}

/// The operand arrives in XMM0.
pub(super) fn emit(
    asm: &mut NativeAssembler,
    double: bool,
    bits: u8,
    signed: bool,
    abi: Abi,
    mode: u8,
) {
    let address = symbol_address(double, bits, signed, abi, mode);
    let symbol = Symbol::Math {
        double,
        bits,
        signed,
        mode,
    };
    super::fp_mode::guest_only(super::fp_mode::Callee::Helper(symbol));
    super::artifact::record_symbol(asm.offset().0 + 2, Address::new(address, symbol));
    dynasm!(asm;.arch x64;mov rax,QWORD address as i64;call rax);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calls `helper` under the guest MXCSR of `fpcr`, as translated code
    /// does, and restores the caller's MXCSR.
    fn under_guest<T>(fpcr: u32, helper: impl FnOnce() -> T) -> T {
        let mut saved = 0_u32;
        let guest = crate::a64::guest_mxcsr(fpcr);
        // SAFETY: STMXCSR writes the live `saved`; LDMXCSR loads the derived
        // guest value, whose exceptions are masked.
        unsafe {
            core::arch::asm!(
                "stmxcsr [{saved}]",
                "ldmxcsr [{guest}]",
                saved = in(reg) &mut saved,
                guest = in(reg) &guest,
                options(nostack),
            );
        }
        let result = helper();
        // SAFETY: reloads the MXCSR this thread had before the call.
        unsafe {
            core::arch::asm!("ldmxcsr [{saved}]", saved = in(reg) &saved, options(nostack));
        }
        result
    }

    /// The rounding has no range check: NaNs come back quieted, and the ties-away addition moves
    /// the largest finite value to infinity when MXCSR rounds away from zero, which matches the
    /// recorded runs (FRINTA of `0x7f7fffff` and `0x7fefffffffffffff` under RMode +inf).
    #[test]
    fn math_rounding_quiets_nans_and_overflows_max_finite() {
        const PLUS: u32 = 1 << 22;
        const MINUS: u32 = 2 << 22;
        let f32_cases: [(u8, u32, u32, u32); 6] = [
            (4, PLUS, 0x7f7f_ffff, 0x7f80_0000),
            (4, MINUS, 0xff7f_ffff, 0xff80_0000),
            (4, 0, 0x7f7f_ffff, 0x7f7f_ffff),
            (4, PLUS, 0x4b80_0001, 0x4b80_0002),
            (0, 0, 0x7f80_0001, 0x7fc0_0001),
            (4, 0, 0xffa0_0000, 0xffe0_0000),
        ];
        let f64_cases: [(u8, u32, u64, u64); 3] = [
            (4, PLUS, 0x7fef_ffff_ffff_ffff, 0x7ff0_0000_0000_0000),
            (0, 0, 0x7ff0_0000_0000_0001, 0x7ff8_0000_0000_0001),
            (4, 0, 0xfff4_0000_0000_0000, 0xfffc_0000_0000_0000),
        ];
        let native = std::is_x86_feature_detected!("sse4.1");
        for (mode, fpcr, input, expected) in f32_cases {
            for path in [false, true].into_iter().filter(|&path| native || !path) {
                let result = under_guest(fpcr, || round(u64::from(input), false, mode, path));
                assert_eq!(
                    result,
                    u64::from(expected),
                    "f32 {input:08x} mode {mode} native {path}"
                );
            }
        }
        for (mode, fpcr, input, expected) in f64_cases {
            for path in [false, true].into_iter().filter(|&path| native || !path) {
                let result = under_guest(fpcr, || round(input, true, mode, path));
                assert_eq!(
                    result, expected,
                    "f64 {input:016x} mode {mode} native {path}"
                );
            }
        }
    }
}
