//! Controlled native arithmetic with complete caller FP environment restoration.
#![deny(clippy::float_arithmetic)]
use crate::a64::guest_mxcsr;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
    Sqrt,
}

fn read_mxcsr() -> u32 {
    let mut value = 0u32;
    // SAFETY: SSE2 is a supported-host baseline; this initialized 32-bit
    // storage stays live through the asm and its address never escapes.
    unsafe {
        core::arch::asm!("stmxcsr [{value}]", value = in(reg) &mut value, options(nostack));
    }
    value
}

/// Returns raw result bits and the exception status of this operation only.
pub(crate) fn arithmetic_with_status(
    fpcr: u32,
    double: bool,
    operation: Arithmetic,
    a: u64,
    b: u64,
) -> (u64, u32) {
    // Every exception is masked, so caller traps cannot escape; the complete
    // caller state, including its masks, is restored.
    let saved = read_mxcsr();
    let guest = guest_mxcsr(fpcr);
    let mut status = 0_u32;
    let b = if matches!(operation, Arithmetic::Sqrt) {
        a
    } else {
        b
    };
    macro_rules! native {
        ($ty:ty, $bits:ty, $instruction:literal) => {{
            let mut value = <$ty>::from_bits(a as $bits);
            let right = <$ty>::from_bits(b as $bits);
            // SAFETY: Saved MXCSR came from this thread; guest mode uses only
            // valid control bits with exceptions masked. Both 32-bit operands
            // remain live, and the final instruction restores all caller
            // control/status.
            unsafe {
                core::arch::asm!(
                    "ldmxcsr [{guest}]",
                    concat!($instruction, " {value}, {right}"),
                    "stmxcsr [{status}]",
                    "ldmxcsr [{saved}]",
                    guest = in(reg) &guest, saved = in(reg) &saved, status = in(reg) &mut status,
                    value = inout(xmm_reg) value, right = in(xmm_reg) right,
                    options(nostack),
                );
            }
            (value.to_bits() as u64, status & 0x3f)
        }};
    }
    match (double, operation) {
        (false, Arithmetic::Add) => native!(f32, u32, "addss"),
        (false, Arithmetic::Subtract) => native!(f32, u32, "subss"),
        (false, Arithmetic::Multiply) => native!(f32, u32, "mulss"),
        (false, Arithmetic::Divide) => native!(f32, u32, "divss"),
        (false, Arithmetic::Sqrt) => native!(f32, u32, "sqrtss"),
        (true, Arithmetic::Add) => native!(f64, u64, "addsd"),
        (true, Arithmetic::Subtract) => native!(f64, u64, "subsd"),
        (true, Arithmetic::Multiply) => native!(f64, u64, "mulsd"),
        (true, Arithmetic::Divide) => native!(f64, u64, "divsd"),
        (true, Arithmetic::Sqrt) => native!(f64, u64, "sqrtsd"),
    }
}

/// Fast-FP comparison flags; unordered yields ARM NZCV 0011.
pub(crate) fn compare(fpcr: u32, double: bool, a: u64, b: u64) -> u8 {
    let saved = read_mxcsr();
    let guest = guest_mxcsr(fpcr);
    macro_rules! native {
        ($ty:ty, $bits:ty, $instruction:literal) => {{
            let left = <$ty>::from_bits(a as $bits);
            let right = <$ty>::from_bits(b as $bits);
            let unordered: u8;
            let equal: u8;
            let less: u8;
            // SAFETY: SSE2 is the host baseline. Both initialized MXCSR words
            // remain live; guest exception masks are valid and saved state is
            // restored.
            unsafe {
                core::arch::asm!(
                    "ldmxcsr [{guest}]", concat!($instruction, " {left}, {right}"),
                    "setp {unordered}", "sete {equal}", "setb {less}",
                    "ldmxcsr [{saved}]",
                    guest=in(reg)&guest, saved=in(reg)&saved,
                    left=in(xmm_reg)left, right=in(xmm_reg)right,
                    unordered=out(reg_byte)unordered, equal=out(reg_byte)equal,
                    less=out(reg_byte)less, options(nostack),
                );
            }
            if unordered != 0 { 3 } else if equal != 0 { 6 } else if less != 0 { 8 } else { 2 }
        }};
    }
    if double {
        native!(f64, u64, "ucomisd")
    } else {
        native!(f32, u32, "ucomiss")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: restores the valid MXCSR captured on this thread into
            // live storage.
            unsafe {
                core::arch::asm!("ldmxcsr [{value}]", value = in(reg) &self.0, options(nostack));
            }
        }
    }
    fn arithmetic(fpcr: u32, double: bool, operation: Arithmetic, a: u64, b: u64) -> u64 {
        arithmetic_with_status(fpcr, double, operation, a, b).0
    }

    fn seed_host(value: u32) -> Restore {
        let restore = Restore(read_mxcsr());
        // SAFETY: test values use defined MXCSR bits with all exception
        // traps masked.
        unsafe {
            core::arch::asm!("ldmxcsr [{value}]", value = in(reg) &value, options(nostack));
        }
        restore
    }

    fn x87_control() -> u16 {
        let mut value = 0u16;
        // SAFETY: FNSTCW writes two bytes into this initialized, live stack
        // value.
        unsafe {
            core::arch::asm!("fnstcw [{value}]",value=in(reg)&mut value,options(nostack));
        }
        value
    }

    #[test]
    fn architectural_estimates_restore_host_environment_and_status() {
        use crate::guest::{GuestState, SemanticOptions, floating::estimate::Estimate};
        let seed = 0x1fa5 | 0x8000 | 0x4000 | 0x40;
        let _restore = seed_host(seed);
        let x87 = x87_control();
        for operation in [Estimate::Reciprocal, Estimate::ReciprocalSqrt] {
            for (input, expected, flags) in [
                (0, 0x7f800000, 2),
                (0x80000000, 0xff800000, 2),
                (1, 0x7f800000, 0x82),
                (0x7f812345, 0x7fc12345, 1),
                (0x3f800000, 0x3f7f8000, 0),
            ] {
                let mut state = GuestState::default();
                state.registers.set_fpcr(1 << 24);
                state.registers.fpsr = 0xf8000000;
                assert_eq!(
                    operation
                        .evaluate(
                            &mut state,
                            false,
                            input,
                            SemanticOptions::SSE2_FAST_FP,
                            false
                        )
                        .unwrap(),
                    expected
                );
                assert_eq!(state.registers.fpsr, 0xf8000000 | flags);
                assert_eq!(read_mxcsr(), seed);
                assert_eq!(x87_control(), x87);
            }
        }
    }

    #[test]
    fn architectural_minmax_restores_host_environment() {
        use crate::guest::{GuestState, floating::minmax::MinMax};
        let seed = 0x1fa5 | 0x8000 | 0x4000 | 0x40;
        let _restore = seed_host(seed);
        let x87 = x87_control();
        for (double, a, b, expected, fpsr) in [
            (false, 0x3f800000, 0x40000000, 0x40000000, 0),
            (false, 0x7f812345, 0x3f800000, 0x7fc12345, 1),
            (
                true,
                0x3ff0000000000000,
                0x4000000000000000,
                0x4000000000000000,
                0,
            ),
            (
                true,
                0x7ff0123456789abc,
                0x3ff0000000000000,
                0x7ff8123456789abc,
                1,
            ),
        ] {
            let mut state = GuestState::default();
            let operation = MinMax {
                maximum: true,
                number: false,
                raw: false,
            };
            assert_eq!(
                operation.evaluate(&mut state, double, a, b, false).unwrap(),
                expected
            );
            assert_eq!(state.registers.fpsr, fpsr);
            assert_eq!(read_mxcsr(), seed);
            assert_eq!(x87_control(), x87);
        }
    }

    #[test]
    fn comparisons_preserve_host_flags_controls_and_x87() {
        let seed = 0x1fa5 | 0x8000 | 0x4000;
        let _restore = seed_host(seed);
        let x87 = x87_control();
        for (a, b, expected) in [
            (0x3f800000, 0x40000000, 8),
            (0x40000000, 0x3f800000, 2),
            (0, 0x80000000, 6),
            (0x7fc12345, 0, 3),
            (0x7f812345, 0, 3),
        ] {
            assert_eq!(compare(0, false, a, b), expected);
            assert_eq!(read_mxcsr(), seed);
        }
        assert_eq!(compare(0, false, 1, 0), 2);
        assert_eq!(compare(1 << 24, false, 1, 0), 6);
        assert_eq!(compare(0, true, 0x3ff0000000000000, 0), 2);
        assert_eq!(read_mxcsr(), seed);
        assert_eq!(x87_control(), x87);
    }

    #[test]
    fn guest_rounding_controls_native_result_and_restores_host_bits() {
        let seed = 0x1fa5 | 0x8000 | 0x4000;
        let _restore = seed_host(seed);
        let x87 = x87_control();
        for (mode, expected) in [
            (0, 0x3f800000),
            (1, 0x3f800001),
            (2, 0x3f800000),
            (3, 0x3f800000),
        ] {
            assert_eq!(
                arithmetic(mode << 22, false, Arithmetic::Add, 0x3f800000, 0x33800000),
                expected
            );
            assert_eq!(read_mxcsr(), seed);
        }
        assert_eq!(
            arithmetic(
                2 << 22,
                true,
                Arithmetic::Add,
                0xbff0000000000000,
                0xbca0000000000000
            ),
            0xbff0000000000001
        );
        assert_eq!(read_mxcsr(), seed);
        assert_eq!(x87_control(), x87);
    }

    #[test]
    fn flush_modes_and_native_exception_flags_do_not_leak_to_host() {
        let seed = 0x1f80 | 0x40 | 0x2000;
        let _restore = seed_host(seed);
        assert_eq!(arithmetic(0, false, Arithmetic::Add, 1, 1), 2);
        assert_eq!(arithmetic(1 << 24, false, Arithmetic::Add, 1, 1), 0);
        assert_eq!(
            arithmetic(0, false, Arithmetic::Multiply, 0x00800000, 0x3f000000),
            0x00400000
        );
        assert_eq!(
            arithmetic(1 << 24, false, Arithmetic::Multiply, 0x00800000, 0x3f000000),
            0
        );
        assert_eq!(
            arithmetic(0, false, Arithmetic::Divide, 0x3f800000, 0),
            0x7f800000
        );
        assert_eq!(
            arithmetic(0, true, Arithmetic::Sqrt, 0x4010000000000000, 0),
            0x4000000000000000
        );
        assert_eq!(read_mxcsr(), seed);
    }
}
