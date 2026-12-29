use super::*;
use crate::{
    a64::Nzcv,
    guest::{DecodedInstruction, GuestState, SemanticOptions, SystemRegisters},
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

// Every profile keeps the interpreter's architectural checks. Compiled checks cover the software FP
// helper paths and the finite native cases that agree with the architecture. Native results that
// differ from it are checked against the recorded rows in `tests_fp_strategy`, not held to a
// stronger precision policy.
#[test]
fn scalar_arithmetic_matches_hardware_confirmed_unicorn_corpus() {
    scalar_corpus(&["add", "sub", "mul", "div", "sqrt", "nmul"], 736, false);
}

#[test]
fn fused_arithmetic_matches_hardware_checked_unicorn() {
    scalar_corpus(&["madd", "msub", "nmadd", "nmsub"], 912, true);
}

#[test]
fn minmax_matches_hardware_confirmed_unicorn_corpus() {
    scalar_corpus(&["max", "min", "maxnm", "minnm"], 144, false);
}

#[test]
fn comparisons_and_select_match_hardware_checked_unicorn() {
    scalar_corpus(&["cmp", "cmpe", "ccmp", "ccmpe", "csel"], 124, false);
}

#[test]
fn integral_rounding_matches_hardware_confirmed_unicorn_corpus() {
    scalar_corpus(
        &[
            "rintn", "rintp", "rintm", "rintz", "rinta", "rintx", "rinti",
        ],
        308,
        false,
    );
}

fn scalar_corpus(families: &[&str], expected_count: usize, fma_variants: bool) {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 39).unwrap();
    let mut checked = 0;
    let mut compiled_profiles = [0usize; 2];
    for (case, row) in crate::test_fixture("scalar-fp-hardware-unicorn.tsv")
        .lines()
        .enumerate()
    {
        let f: Vec<_> = row.split('\t').collect();
        if !families.contains(&f[0]) {
            continue;
        }
        let num = |i| u64::from_str_radix(f[i], 16).unwrap();
        let word = num(1) as u32;
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.v =
            std::array::from_fn(|i| [0xfedcba9876543200 + i as u64, 0x123456789abcdef0 + i as u64]);
        for i in 1..=3 {
            initial.registers.v[i][0] = num(i + 1);
        }
        initial.registers.set_fpcr(num(5) as u32);
        initial.registers.fpsr = num(6) as u32;
        initial.registers.set_nzcv(Nzcv::from_bits(num(7) as u32));
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.registers.v[0] = [num(9), num(10)];
        expected.registers.set_nzcv(Nzcv::from_bits(num(11) as u32));
        expected.registers.set_fpcr(num(12) as u32);
        expected.registers.fpsr = num(13) as u32;
        let mut profiles = Vec::new();
        for fast_fp in [false, true] {
            for &fma in if fma_variants {
                &[false, true][..]
            } else {
                &[false][..]
            } {
                profiles.push(SemanticOptions {
                    fast_fp,
                    fma,
                    ..SemanticOptions::SSE2_FAST_FP
                });
            }
        }
        // The production profile, with every feature path this host supports.
        profiles.push(SemanticOptions::host());
        for options in profiles {
            let mut actual = initial.clone();
            DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options)
                .unwrap()
                .execute(&mut actual, &memory, SystemRegisters::default())
                .unwrap();
            assert_eq!(
                actual, expected,
                "semantic case {case}: {} {word:08x} {options:?}",
                f[0]
            );
            let decoded =
                DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options).unwrap();
            let software = matches!(decoded.semantics(),crate::guest::Semantics::Floating(value)
                if !matches!(value.operation,crate::guest::floating::Operation::Round(_))
                && !super::tests_reference::native_strategy(value,options));
            let double = word & (1 << 22) != 0;
            let finite_inputs = (1..=3).all(|i| {
                let bits = initial.registers.v[i][0];
                let (exponent, max, absolute) = if double {
                    ((bits >> 52) & 2047, 2047, bits & 0x7fffffffffffffff)
                } else {
                    ((bits >> 23) & 255, 255, bits & 0x7fffffff)
                };
                absolute == 0 || exponent > 0 && exponent < max
            });
            // With no architectural exception and ordinary controls, these
            // finite native cases agree. Fused arithmetic additionally
            // needs the selected FMA instruction; separate mul/add may differ.
            let native_agrees = initial.registers.fpcr() == 0
                && expected.registers.fpsr == initial.registers.fpsr
                && finite_inputs
                && (!matches!(f[0], "madd" | "msub" | "nmadd" | "nmsub") || options.fma);
            if !(software || native_agrees || f[0] == "csel") {
                continue;
            }
            compiled_profiles[usize::from(!software)] += 1;
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                for abi in [Abi::SystemV, Abi::Windows] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    code.execute(&mut actual).unwrap();
                    assert_eq!(
                        actual, expected,
                        "graph native case {case}: {word:08x} {tier:?} {abi:?} {options:?}"
                    );
                }
            }
        }
        checked += 1;
    }
    assert_eq!(checked, expected_count);
    eprintln!(
        "hardware rows={checked}, compiled software profiles={}, agreeing native profiles={}, families={families:?}",
        compiled_profiles[0], compiled_profiles[1]
    );
}

#[test]
fn fpsr_system_roundtrip_retains_nzcv_and_masks_reserved_bits() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 39).unwrap();
    let words = [0xd51b4420u32, 0xd53b4421];
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = u64::MAX;
    let mut expected = initial.clone();
    expected.pc += 8;
    expected.registers.fpsr = 0xf800009f;
    expected.registers.x[1] = 0xf800009f;
    let mut actual = initial.clone();
    for word in words {
        DecodedInstruction::decode(ExecutionMode::A64, word)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
    }
    assert_eq!(actual, expected);
}

#[test]
fn arithmetic_trap_keeps_prefix_and_private_destination() {
    for operation in [0x1e222820, 0x1f020c20, 0x1e222020, 0x5e22dc20] {
        guarded_arithmetic_trap(operation);
    }
}

fn guarded_arithmetic_trap(operation: u32) {
    use crate::guest::{FpException, SemanticFault};
    let words = [0xd28000e0_u32, operation];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
    initial.registers.v[1][0] = 0x7f812345;
    initial.registers.v[2][0] = 0x3f800000;
    initial.registers.set_fpcr(1 << 8);
    initial.registers.fpsr = 0x08000010;
    let mut expected = initial.clone();
    expected.registers.x[0] = 7;
    expected.pc = 0x1004;
    // Unicorn does not validate trap delivery. This checks our explicit
    // unsupported-trap boundary and native prefix/state ownership only.
    let check = |fault: crate::guest::SemanticFault, actual: &GuestState| {
        assert!(matches!(
            fault,
            SemanticFault::UnsupportedFloatingPointTrap {
                address: 0x1004,
                exception: FpException::InvalidOperation
            }
        ));
        assert_eq!(actual, &expected);
    };
    for fast_fp in [false, true] {
        // With fast FP, FMULX is the only operation that calls the software FP helper.
        if fast_fp && operation != 0x5e22dc20 {
            continue;
        }
        let options = SemanticOptions {
            fast_fp,
            fma: true,
            ..SemanticOptions::SSE2_FAST_FP
        };
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                check(
                    code.execute(&mut actual)
                        .map(|run| run.event)
                        .map_err(|fault| fault.fault)
                        .unwrap_err(),
                    &actual,
                );
            }
        }
    }
}

#[test]
fn scalar_floating_paths_match_independent_corpus() {
    scalar_corpus(
        &[
            "add", "sub", "mul", "div", "sqrt", "nmul", "madd", "msub", "nmadd", "nmsub", "max",
            "min", "maxnm", "minnm", "rintn", "rintp", "rintm", "rintz", "rinta", "rintx", "rinti",
            "cmp", "cmpe", "ccmp", "ccmpe", "csel",
        ],
        2224,
        true,
    );
}

#[test]
fn math_rounding_keeps_host_fp_and_withholds_native_status() {
    let mut saved = 0_u32;
    let mut saved_x87 = 0_u16;
    // SAFETY: Valid live initialized control-word buffers; this does not modify memory elsewhere.
    unsafe {
        core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]", mxcsr=in(reg)&mut saved,
        x87=in(reg)&mut saved_x87, options(nostack));
    }
    struct Restore(u32, u16);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: Restore the valid control words captured on this thread.
            unsafe {
                core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]", mxcsr=in(reg)&self.0,
                x87=in(reg)&self.1, options(nostack));
            }
        }
    }
    let _restore = Restore(saved, saved_x87);
    let seed_x87 = saved_x87 & !0x0c00 | 0x0400;
    for word in [0x1e274020_u32, 0x1e27c020, 0x1e264020] {
        for sse41 in [false, true] {
            for fast_fp in [false, true] {
                let options = SemanticOptions {
                    sse41,
                    fast_fp,
                    ..SemanticOptions::SSE2_FAST_FP
                };
                for abi in [Abi::SystemV, Abi::Windows] {
                    for tier in [Optimization::Baseline, Optimization::Optimized] {
                        let code = CompiledGraph::compile_for_abi(
                            0x1000,
                            0x1000,
                            ExecutionMode::A64,
                            &word.to_le_bytes(),
                            options,
                            tier,
                            abi,
                        )
                        .unwrap();
                        for host in [0x1f80_u32, 0x7fbf, 0xbfc1, 0xdf82] {
                            for fpcr in [0, 1 << 24, 1 << 25] {
                                for input in [0x3fc00000_u64, 0x7f812345, 1] {
                                    let mut initial = GuestState {
                                        pc: 0x1000,
                                        ..Default::default()
                                    };
                                    initial.registers.v[0] =
                                        [0x1122334455667788, 0x8877665544332211];
                                    initial.registers.v[1][0] = input;
                                    initial.registers.set_fpcr(fpcr);
                                    initial.registers.fpsr = 0xf8000000;
                                    let mut expected = initial.clone();
                                    expected.pc += 4;
                                    expected.registers.v[0] = [
                                        match input {
                                            0x3fc00000 => 0x40000000,
                                            0x7f812345 => 0x7fc12345,
                                            _ => 0,
                                        },
                                        0,
                                    ];
                                    // The native and math helper paths leave stored FPSR unchanged;
                                    // DN does not make the math helper's NaN payload default.
                                    let mut actual = initial;
                                    let mut observed = 0_u32;
                                    let mut observed_x87 = 0_u16;
                                    // SAFETY: The control bits are valid masked controls and sticky flags.
                                    unsafe {
                                        core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]",
                                        mxcsr=in(reg)&host, x87=in(reg)&seed_x87, options(nostack));
                                    }
                                    code.execute(&mut actual).unwrap();
                                    // SAFETY: Live writable initialized control-word buffers.
                                    unsafe {
                                        core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]",
                                        mxcsr=in(reg)&mut observed, x87=in(reg)&mut observed_x87, options(nostack));
                                    }
                                    assert_eq!((observed, observed_x87), (host, seed_x87));
                                    assert_eq!(
                                        actual, expected,
                                        "{word:08x}/{abi:?}/{tier:?}/{sse41}/{fast_fp}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn frintx_ignores_enabled_inexact_and_keeps_stored_status() {
    let words = [0xd28000e0_u32, 0x1e274020];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    for sse41 in [false, true] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let options = SemanticOptions {
                    sse41,
                    ..SemanticOptions::SSE2_FAST_FP
                };
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                actual.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
                actual.registers.v[1][0] = 0x3fc00000;
                actual.registers.set_fpcr(1 << 12);
                actual.registers.fpsr = 0xf8000001;
                let mut expected = actual.clone();
                expected.pc += 8;
                expected.registers.v[0] = [0x40000000, 0];
                expected.registers.x[0] = 7;
                // FRINTX calls the math helper, which has no trap or status contract.
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn multiply_extended_keeps_host_fp_and_accumulates_status() {
    let mut saved = 0_u32;
    let mut saved_x87 = 0_u16;
    // SAFETY: Valid live initialized control-word buffers; this does not modify memory elsewhere.
    unsafe {
        core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]", mxcsr=in(reg)&mut saved,
        x87=in(reg)&mut saved_x87, options(nostack));
    }
    struct Restore(u32, u16);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: Restore the valid control words captured on this thread.
            unsafe {
                core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]", mxcsr=in(reg)&self.0,
                x87=in(reg)&self.1, options(nostack));
            }
        }
    }
    let _restore = Restore(saved, saved_x87);
    let seed_x87 = saved_x87 & !0x0c00 | 0x0400;
    for (double, n, m, fpcr, result, flags) in [
        (
            false,
            0x3f800001_u64,
            0x3f800001_u64,
            0,
            0x3f800002_u64,
            0x10,
        ),
        (false, 0x3f800001, 0x3f800001, 1 << 22, 0x3f800003, 0x10),
        (
            true,
            0x3ff0000000000001,
            0x3ff0000000000001,
            0,
            0x3ff0000000000002,
            0x10,
        ),
        (
            true,
            0x3ff0000000000001,
            0x3ff0000000000001,
            1 << 22,
            0x3ff0000000000003,
            0x10,
        ),
        (false, 0, 0x7f800000, 0, 0x40000000, 0),
        (false, 0x80000000, 0x7f800000, 0, 0xc0000000, 0),
        (true, 0, 0x7ff0000000000000, 0, 0x4000000000000000, 0),
        (false, 0x7fc12345, 0x7f812345, 0, 0x7fc12345, 1),
        (false, 0x7fc12345, 0x7f812345, 1 << 25, 0x7fc00000, 1),
        (false, 1, 0x7f800000, 1 << 24, 0x40000000, 0x80),
        (false, 0x00800000, 0x3f000000, 0, 0x00400000, 0),
        (false, 0x00800000, 0x3f000000, 1 << 24, 0, 8),
        (false, 0x00800000, 0x3f7fffff, 0, 0x00800000, 0x18),
    ] {
        let word = if double { 0x5e62dc20_u32 } else { 0x5e22dc20 };
        for fast_fp in [false, true] {
            let options = SemanticOptions {
                fast_fp,
                ..SemanticOptions::SSE2_FAST_FP
            };
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    for host in [0x1f80_u32, 0x7fbf, 0xbfc1, 0xdf82] {
                        let mut actual = GuestState {
                            pc: 0x1000,
                            ..Default::default()
                        };
                        actual.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
                        actual.registers.v[1][0] = n;
                        actual.registers.v[2][0] = m;
                        actual.registers.set_fpcr(fpcr);
                        actual.registers.fpsr = 0xf8000000;
                        let mut expected = actual.clone();
                        expected.pc += 4;
                        expected.registers.v[0] = [result, 0];
                        expected.registers.fpsr |= flags;
                        let mut observed = 0_u32;
                        let mut observed_x87 = 0_u16;
                        // SAFETY: Valid masked controls and live control-word buffers.
                        unsafe {
                            core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]",
                                mxcsr=in(reg)&host, x87=in(reg)&seed_x87, options(nostack));
                        }
                        code.execute(&mut actual).unwrap();
                        // SAFETY: Live writable control-word buffers.
                        unsafe {
                            core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]",
                                mxcsr=in(reg)&mut observed, x87=in(reg)&mut observed_x87, options(nostack));
                        }
                        assert_eq!((observed, observed_x87), (host, seed_x87));
                        assert_eq!(actual, expected, "{word:08x}/{abi:?}/{tier:?}/{fast_fp}");
                    }
                }
            }
        }
    }
}

#[test]
fn multiply_extended_inexact_keeps_prefix_and_destination() {
    use crate::guest::{FpException, SemanticFault};
    let words = [0xd28000e0_u32, 0x5e22dc20];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    for fast_fp in [false, true] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let options = SemanticOptions {
                    fast_fp,
                    ..SemanticOptions::SSE2_FAST_FP
                };
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                actual.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
                actual.registers.v[1][0] = 0x3f800001;
                actual.registers.v[2][0] = 0x3f800001;
                actual.registers.set_fpcr(1 << 12);
                actual.registers.fpsr = 0xf8000001;
                let mut expected = actual.clone();
                expected.pc += 4;
                expected.registers.x[0] = 7;
                // Unicorn masks enables. This validates the explicit unsupported-trap
                // contract and prefix ownership; it is not a hardware trap comparison.
                let fault = code.execute(&mut actual).unwrap_err();

                assert!(matches!(
                    fault.fault,
                    SemanticFault::UnsupportedFloatingPointTrap {
                        address: 0x1004,
                        exception: FpException::Inexact
                    }
                ));
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn reciprocal_flush_trap_keeps_prefix_and_destination() {
    use crate::guest::{FpException, SemanticFault};
    let words = [0xd28000e0_u32, 0x5ea1d820];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    for fast_fp in [false, true] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let options = SemanticOptions {
                    fast_fp,
                    ..SemanticOptions::SSE2_FAST_FP
                };
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                actual.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
                actual.registers.v[1][0] = 0x7f000000;
                actual.registers.set_fpcr((1 << 24) | (1 << 11));
                actual.registers.fpsr = 0xf8000001;
                let mut expected = actual.clone();
                expected.pc += 4;
                expected.registers.x[0] = 7;
                // Unicorn masks enables. This validates the explicit unsupported-trap
                // contract and prefix ownership; it is not a hardware trap comparison.
                let fault = code.execute(&mut actual).unwrap_err();

                assert!(matches!(
                    fault.fault,
                    SemanticFault::UnsupportedFloatingPointTrap {
                        address: 0x1004,
                        exception: FpException::Underflow
                    }
                ));
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn refinement_keeps_host_fp_and_accumulates_status() {
    let mut saved = 0_u32;
    let mut saved_x87 = 0_u16;
    // SAFETY: Valid live initialized control-word buffers; this does not modify memory elsewhere.
    unsafe {
        core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]", mxcsr=in(reg)&mut saved,
        x87=in(reg)&mut saved_x87, options(nostack));
    }
    struct Restore(u32, u16);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: Restore the valid control words captured on this thread.
            unsafe {
                core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]", mxcsr=in(reg)&self.0,
                x87=in(reg)&self.1, options(nostack));
            }
        }
    }
    let _restore = Restore(saved, saved_x87);
    let seed_x87 = saved_x87 & !0x0c00 | 0x0400;
    for (double, sqrt, n, m, fpcr, result, flags) in [
        (
            false,
            false,
            0x3f800001_u64,
            0x3f800001_u64,
            0,
            0x3f7ffffc_u64,
            0x10,
        ),
        (false, true, 0x3f800001, 0x3f800001, 0, 0x3f7ffffe, 0x10),
        (
            true,
            false,
            0x3ff0000000000001,
            0x3ff0000000000001,
            0,
            0x3feffffffffffffc,
            0x10,
        ),
        (
            true,
            true,
            0x3ff0000000000001,
            0x3ff0000000000001,
            0,
            0x3feffffffffffffe,
            0x10,
        ),
        (false, false, 0, 0x7f800000, 0, 0x40000000, 0),
        (false, true, 0, 0x7f800000, 0, 0x3fc00000, 0),
        (false, true, 0x7fc12345, 0x3f800000, 0, 0xffc12345, 0),
        (false, true, 0x7fc12345, 0x3f800000, 1 << 25, 0x7fc00000, 0),
        (false, true, 0x7fc12345, 0x7f854321, 0, 0x7fc54321, 1),
        (false, true, 1, 1, 0, 0x3fc00000, 0x10),
        (false, true, 1, 1, 1 << 24, 0x3fc00000, 0x80),
        (false, true, 0xff000000, 0x40000000, 0, 0x7f000000, 0x10),
        (false, true, 0x40400000, 0x3f800000, 0, 0, 0),
        (false, true, 0x40400000, 0x3f800000, 2 << 22, 0x80000000, 0),
        (false, true, 0xff7fffff, 0x40800000, 0, 0x7f800000, 0x14),
        (
            false,
            true,
            0xff7fffff,
            0x40800000,
            3 << 22,
            0x7f7fffff,
            0x14,
        ),
    ] {
        let word = match (double, sqrt) {
            (false, false) => 0x5e22fc20_u32,
            (false, true) => 0x5ea2fc20,
            (true, false) => 0x5e62fc20,
            (true, true) => 0x5ee2fc20,
        };
        for (fast_fp, fma) in [(false, false), (true, false), (true, true)]
            .into_iter()
            .filter(|&(_, fma)| {
                !fma || std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx")
            })
        {
            let options = SemanticOptions {
                fast_fp,
                fma,
                avx: fma,
                ..SemanticOptions::SSE2_FAST_FP
            };
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    for host in [0x1f80_u32, 0x7fbf, 0xbfc1, 0xdf82] {
                        let mut actual = GuestState {
                            pc: 0x1000,
                            ..Default::default()
                        };
                        actual.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
                        actual.registers.v[1][0] = n;
                        actual.registers.v[2][0] = m;
                        actual.registers.set_fpcr(fpcr);
                        actual.registers.fpsr = 0xf8000000;
                        let mut expected = actual.clone();
                        expected.pc += 4;
                        expected.registers.v[0] = [result, 0];
                        expected.registers.fpsr |= flags;
                        let mut observed = 0_u32;
                        let mut observed_x87 = 0_u16;
                        // SAFETY: Valid masked controls and live control-word buffers.
                        unsafe {
                            core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]",
                                mxcsr=in(reg)&host, x87=in(reg)&seed_x87, options(nostack));
                        }
                        code.execute(&mut actual).unwrap();
                        // SAFETY: Live writable control-word buffers.
                        unsafe {
                            core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]",
                                mxcsr=in(reg)&mut observed, x87=in(reg)&mut observed_x87, options(nostack));
                        }
                        assert_eq!((observed, observed_x87), (host, seed_x87));
                        assert_eq!(actual, expected, "{word:08x}/{abi:?}/{tier:?}/{fast_fp}");
                    }
                }
            }
        }
    }
}

#[test]
fn refinement_inexact_trap_keeps_prefix_and_destination() {
    use crate::guest::{FpException, SemanticFault};
    let words = [0xd28000e0_u32, 0x5ea2fc20];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    for (fast_fp, fma) in [(false, false), (true, false), (true, true)]
        .into_iter()
        .filter(|&(_, fma)| {
            !fma || std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx")
        })
    {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let options = SemanticOptions {
                    fast_fp,
                    fma,
                    avx: fma,
                    ..SemanticOptions::SSE2_FAST_FP
                };
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                actual.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
                actual.registers.v[1][0] = 0x3f800001;
                actual.registers.v[2][0] = 0x3f800001;
                actual.registers.set_fpcr(1 << 12);
                actual.registers.fpsr = 0xf8000001;
                let mut expected = actual.clone();
                expected.pc += 4;
                expected.registers.x[0] = 7;
                // Unicorn masks enables. This validates the explicit unsupported-trap
                // contract and prefix ownership; it is not a hardware trap comparison.
                let fault = code.execute(&mut actual).unwrap_err();

                assert!(matches!(
                    fault.fault,
                    SemanticFault::UnsupportedFloatingPointTrap {
                        address: 0x1004,
                        exception: FpException::Inexact
                    }
                ));
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn nonfused_preserves_host_environment_and_two_stage_status() {
    let mut saved = 0_u32;
    let mut saved_x87 = 0_u16;
    // SAFETY: Live initialized control-word buffers.
    unsafe {
        core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]", mxcsr=in(reg)&mut saved,
            x87=in(reg)&mut saved_x87, options(nostack));
    }
    struct Restore(u32, u16);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: Restore the valid control words captured on this thread.
            unsafe {
                core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]", mxcsr=in(reg)&self.0,
                    x87=in(reg)&self.1, options(nostack));
            }
        }
    }
    let _restore = Restore(saved, saved_x87);
    let seed_x87 = saved_x87 & !0x0c00 | 0x0400;
    // Raw results independently confirmed by the live nonfused gate. The
    // cancellation rows distinguish two rounds from a fused multiplication.
    for (word, n, m, addend, fpcr, result, flags) in [
        (
            0xee010a02_u32,
            0x3f800001_u64,
            0x3f800001,
            0x40000000,
            0,
            0x40400001_u64,
            0x10,
        ),
        (
            0xee010a02,
            0x3f800001,
            0x3f800001,
            0x40000000,
            1 << 22,
            0x40400002,
            0x10,
        ),
        (
            0xee010a42,
            0x3f800001,
            0x3f800001,
            0x40000000,
            1 << 22,
            0x3f7ffffa,
            0x10,
        ),
        (
            0xee110a42,
            0x3f800001,
            0x3f800001,
            0x40000000,
            1 << 22,
            0xc0400001,
            0x10,
        ),
        (0xee010a02, 0x3f800001, 0x3f7ffffe, 0xbf800000, 0, 0, 0x10),
        (
            0xee010b02,
            0x3ff0000000000001,
            0x3feffffffffffffe,
            0xbff0000000000000,
            0,
            0,
            0x10,
        ),
        (
            0xee010b02,
            0x3ff0000000000001,
            0x3ff0000000000001,
            0x4000000000000000,
            0,
            0x4008000000000001,
            0x10,
        ),
        (
            0xee010a42, 0x7fc12345, 0x3f800000, 0x40000000, 0, 0xffc12345, 0,
        ),
        (
            0xee010a42,
            0x7fc12345,
            0x3f800000,
            0x40000000,
            1 << 25,
            0x7fc00000,
            0,
        ),
        (
            0xee010a02,
            0x00800000,
            0x3f000000,
            0x3f800000,
            1 << 24,
            0x3f800000,
            8,
        ),
        (
            0xf2010d12,
            0x3f800001,
            0x3f800001,
            0x40000000,
            1 << 22,
            0x40400001,
            0x10,
        ),
        (
            0xf2210d12, 0x7fc12345, 0x3f800000, 0x40000000, 0, 0x7fc00000, 0,
        ),
        (
            0xf2010d12, 0x00800000, 0x3f000000, 0x3f800000, 0, 0x3f800000, 8,
        ),
    ] {
        let vector = word >> 28 == 15;
        let double = !vector && word & 0x100 != 0;
        for fast_fp in [false, true] {
            let options = SemanticOptions {
                fast_fp,
                ..SemanticOptions::SSE2_FAST_FP
            };
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        ExecutionMode::Arm,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    for host in [0x1f80_u32, 0x7fbf, 0xbfc1, 0xdf82] {
                        let mut actual = GuestState {
                            pc: 0x1000,
                            mode: ExecutionMode::Arm,
                            ..Default::default()
                        };
                        actual.registers.v = [[0x1122334455667788, 0x8877665544332211]; 32];
                        if double {
                            actual.write_d(0, addend);
                            actual.write_d(1, n);
                            actual.write_d(2, m);
                        } else if vector {
                            let pair = |bits| bits | bits << 32;
                            actual.write_d(0, pair(addend));
                            actual.write_d(1, pair(n));
                            actual.write_d(2, pair(m));
                        } else {
                            actual.write_s(0, addend as u32);
                            actual.write_s(2, n as u32);
                            actual.write_s(4, m as u32);
                        }
                        actual.registers.set_fpcr(fpcr);
                        actual.registers.fpsr = 0x08000000;
                        // With fast FP, separate SSE MUL and ADD/SUB keep operand NaN
                        // payloads, ignore DN and use the guest MXCSR even for vector forms.
                        // The software rows are the architectural results measured
                        // independently.
                        let result = if fast_fp {
                            match (word, n, fpcr) {
                                (0xee010a42 | 0xf2210d12, 0x7fc12345, _) => 0x7fc12345,
                                (0xf2010d12, 0x3f800001, 0x00400000) => 0x40400002,
                                _ => result,
                            }
                        } else {
                            result
                        };
                        let mut expected = actual.clone();
                        expected.pc += 4;
                        if double {
                            expected.write_d(0, result);
                        } else if vector {
                            expected.write_d(0, result | result << 32);
                        } else {
                            expected.write_s(0, result as u32);
                        }
                        if !fast_fp {
                            expected.registers.fpsr |= flags;
                        }
                        let mut observed = 0_u32;
                        let mut observed_x87 = 0_u16;
                        // SAFETY: Valid masked controls and live control-word buffers.
                        unsafe {
                            core::arch::asm!("ldmxcsr [{mxcsr}]", "fldcw [{x87}]",
                            mxcsr=in(reg)&host, x87=in(reg)&seed_x87, options(nostack));
                        }
                        code.execute(&mut actual).unwrap();
                        // SAFETY: Live writable control-word buffers.
                        unsafe {
                            core::arch::asm!("stmxcsr [{mxcsr}]", "fnstcw [{x87}]",
                            mxcsr=in(reg)&mut observed, x87=in(reg)&mut observed_x87, options(nostack));
                        }
                        assert_eq!((observed, observed_x87), (host, seed_x87));
                        assert_eq!(actual, expected, "{word:08x}/{abi:?}/{tier:?}/{fast_fp}");
                    }
                }
            }
        }
    }
}

#[test]
fn nonfused_product_traps_before_invalid_addend() {
    use crate::guest::{FpException, SemanticFault};
    let words = [0xe3a00007_u32, 0xee010a02];
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    // Without fast FP, the software FP helper takes the precise trap boundary.
    for fast_fp in [false] {
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let options = SemanticOptions {
                    fast_fp,
                    ..SemanticOptions::SSE2_FAST_FP
                };
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::Arm,
                    &bytes,
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = GuestState {
                    pc: 0x1000,
                    mode: ExecutionMode::Arm,
                    ..Default::default()
                };
                actual.registers.x[0] = 0x1122334455667788;
                actual.write_s(0, 0x7f800001);
                actual.write_s(2, 0x00800000);
                actual.write_s(4, 0x3f000000);
                actual.registers.set_fpcr((1 << 24) | (1 << 11) | (1 << 8));
                actual.registers.fpsr = 0x08000080;
                let mut expected = actual.clone();
                expected.pc += 4;
                expected.write_r(0, 7);
                // Unicorn masks enables: this checks the explicit unsupported-
                // trap contract, not an independently observed hardware trap.
                let fault = code.execute(&mut actual).unwrap_err();

                assert!(matches!(
                    fault.fault,
                    SemanticFault::UnsupportedFloatingPointTrap {
                        address: 0x1004,
                        exception: FpException::Underflow
                    }
                ));
                assert_eq!(actual, expected);
            }
        }
    }
}
