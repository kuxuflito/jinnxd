use super::super::{super::Abi, CompiledGraph, Optimization};
use crate::guest::{
    DecodedInstruction, ExecutionMode, GuestState, SemanticOptions, SystemRegisters,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

// Round toward zero, every exception masked, DAZ and two status bits: none of
// it may reach guest results or FPSR, and all of it must come back.
pub(super) const HOST: u32 = 0x7f80 | 0x40 | 0x24;

pub(super) fn mxcsr() -> u32 {
    let mut value = 0_u32;
    // SAFETY: STMXCSR writes four bytes into this initialized, live word.
    unsafe { core::arch::asm!("stmxcsr [{value}]", value = in(reg) &mut value, options(nostack)) };
    value
}
pub(super) struct HostMxcsr(u32);
impl HostMxcsr {
    pub(super) fn set(value: u32) -> Self {
        let restore = Self(mxcsr());
        // SAFETY: Test values contain only defined MXCSR bits with every
        // exception masked; the drop restores the value saved on this thread.
        unsafe { core::arch::asm!("ldmxcsr [{value}]", value = in(reg) &value, options(nostack)) };
        restore
    }
}
impl Drop for HostMxcsr {
    fn drop(&mut self) {
        // SAFETY: Restores the MXCSR value read on this thread.
        unsafe { core::arch::asm!("ldmxcsr [{value}]", value = in(reg) &self.0, options(nostack)) };
    }
}

thread_local! {
    static HELPER_MXCSR: std::cell::Cell<Vec<u32>> = const { std::cell::Cell::new(Vec::new()) };
}
fn record_helper_mxcsr() {
    HELPER_MXCSR.with(|seen| {
        let mut values = seen.take();
        values.push(mxcsr());
        seen.set(values);
    });
}
struct Inspect;
impl Inspect {
    fn start() -> Self {
        HELPER_MXCSR.with(|seen| seen.set(Vec::new()));
        crate::x86_64::compiler::tests_helpers::INSPECTOR
            .with(|hook| hook.set(Some(record_helper_mxcsr)));
        Self
    }
    fn calls(&self) -> Vec<u32> {
        HELPER_MXCSR.with(|seen| seen.take())
    }
}
impl Drop for Inspect {
    fn drop(&mut self) {
        crate::x86_64::compiler::tests_helpers::INSPECTOR.with(|hook| hook.set(None));
    }
}

pub(super) fn memory() -> GuestAddressSpace {
    GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 39).unwrap()
}
// Value expectations use architectural execution for these chosen inputs. Native operations leave
// stored FPSR unchanged; software FP helper calls keep their software status. This is the
// translated code's contract, not hardware FPSR.
fn semantic(words: &[u32], mode: ExecutionMode, initial: &GuestState) -> GuestState {
    let memory = memory();
    let mut state = initial.clone();
    for &word in words {
        let decoded =
            DecodedInstruction::decode_with_options(mode, word, SemanticOptions::host()).unwrap();
        let status = state.registers.fpsr;
        decoded
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
        use crate::guest::{Semantics, floating::Operation};
        if matches!(
            decoded.semantics(),
            Semantics::FloatConvert(_) | Semantics::IntegerConvert(_)
        ) || matches!(decoded.semantics(),Semantics::Floating(value) if matches!(value.operation,Operation::Native(_)|Operation::MultiplyAdd {..}))
        {
            state.registers.fpsr = status;
        }
    }
    state
}
pub(super) fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
// Runs the words as one graph unit per tier and ABI with the host MXCSR seeded,
// returning each final state and the MXCSR seen after every return.
fn graphs(words: &[u32], mode: ExecutionMode, initial: &GuestState) -> Vec<(GuestState, u32)> {
    graphs_with_observation(words, mode, initial, false)
}
fn observed_graphs(
    words: &[u32],
    mode: ExecutionMode,
    initial: &GuestState,
) -> Vec<(GuestState, u32)> {
    graphs_with_observation(words, mode, initial, true)
}
fn graphs_with_observation(
    words: &[u32],
    mode: ExecutionMode,
    initial: &GuestState,
    observe: bool,
) -> Vec<(GuestState, u32)> {
    let mut results = Vec::new();
    for tier in [Optimization::Baseline, Optimization::Optimized] {
        for abi in [Abi::SystemV, Abi::Windows] {
            let code = CompiledGraph::compile_for_abi(
                initial.pc,
                initial.pc,
                mode,
                &bytes(words),
                SemanticOptions::host(),
                tier,
                abi,
            )
            .unwrap();
            let code = if observe {
                crate::x86_64::compiler::graph::tests_helpers::observed(&code).unwrap()
            } else {
                code
            };
            let mut state = initial.clone();
            let _host = HostMxcsr::set(HOST);
            code.execute(&mut state).unwrap();
            let after = mxcsr();
            results.push((state, after));
        }
    }
    results
}
pub(super) fn a64(fpcr: u32) -> GuestState {
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    state.registers.set_fpcr(fpcr);
    state
}

// FADD s0, s1, s2; MSR FPCR, x1; FADD s3, s1, s2, then FADD s4, s1, s2 in a
// second unit. 1 + 2^-24 is a rounding tie: nearest-even keeps 1.0, upward
// rounding gives the next value.
#[test]
fn fpcr_writes_change_later_rounding_within_and_after_unit() {
    const NEAREST: u32 = 0;
    const UPWARD: u32 = 1 << 22;
    for (before, after, first, second) in [
        (NEAREST, UPWARD, 0x3f800000, 0x3f800001),
        (UPWARD | 1 << 24, NEAREST, 0x3f800001, 0x3f800000),
    ] {
        let words = [0x1e222820, 0xd51b4401, 0x1e222823];
        let mut initial = a64(before);
        initial.registers.x[1] = u64::from(after);
        initial.registers.v[1][0] = 0x3f800000;
        initial.registers.v[2][0] = 0x33800000;
        let expected = semantic(&words, ExecutionMode::A64, &initial);
        assert_eq!(expected.registers.v[0][0], first);
        assert_eq!(expected.registers.v[3][0], second);
        assert_eq!(expected.registers.fpsr, 0);
        let next = [0x1e222824];
        let following = semantic(&next, ExecutionMode::A64, &expected);
        assert_eq!(following.registers.v[4][0], second);
        for (state, host) in graphs(&words, ExecutionMode::A64, &initial) {
            assert_eq!(state, expected);
            assert_eq!(host, HOST);
            for (state, host) in graphs(&next, ExecutionMode::A64, &state) {
                assert_eq!(state, following);
                assert_eq!(host, HOST);
            }
        }
    }
}

// FADD s0, s1, s2 (inexact); MSR FPCR, x1; FADD s3, s4, s4 (exact); MRS x0,
// FPSR. Reloading the guest mode after the FPCR write must keep the inexact
// stored status rather than publishing the native inexact flag.
#[test]
fn fpcr_writes_do_not_publish_native_exception_status() {
    let words = [0x1e222820, 0xd51b4401, 0x1e242883, 0xd53b4420];
    for (before, after) in [(0, 1 << 22), (1 << 24, 0), (3 << 22, 1 << 24 | 2 << 22)] {
        let mut initial = a64(before);
        initial.registers.x[1] = after;
        initial.registers.v[1][0] = 0x3f800000;
        initial.registers.v[2][0] = 0x33800001;
        initial.registers.v[4][0] = 0x3f800000;
        let expected = semantic(&words, ExecutionMode::A64, &initial);
        assert_eq!((expected.registers.x[0], expected.registers.fpsr), (0, 0));
        for (state, host) in graphs(&words, ExecutionMode::A64, &initial) {
            assert_eq!(state, expected, "FPCR {before:x} to {after:x}");
            assert_eq!(host, HOST);
        }
    }
}

// A64: FADD s0, s1, s2 (inexact); MRS x3, FPSR; MSR FPSR, xzr; FADD s4, s1, s1.
// A32: VADD.F32 s0, s0, s1 (inexact); VMRS r3, FPSCR; VMSR FPSCR, r4;
// VADD.F32 s2, s2, s2. Reads see stored status; writes replace it.
#[test]
fn fpsr_reads_observe_only_stored_status_and_writes_replace_it() {
    let words = [0x1e222820, 0xd53b4423, 0xd51b443f, 0x1e212824];
    let mut initial = a64(0);
    initial.registers.v[1][0] = 0x3f800000;
    initial.registers.v[2][0] = 0x33800001;
    let expected = semantic(&words, ExecutionMode::A64, &initial);
    assert_eq!((expected.registers.x[3], expected.registers.fpsr), (0, 0));
    for (state, host) in graphs(&words, ExecutionMode::A64, &initial) {
        assert_eq!(state, expected);
        assert_eq!(host, HOST);
    }
    let words = [0xee300a20, 0xeef13a10, 0xeee14a10, 0xee311a01];
    let mut initial = GuestState {
        pc: 0x1000,
        mode: ExecutionMode::Arm,
        ..Default::default()
    };
    initial.registers.v[0] = [0x33800001_3f800000, 0x3f800000];
    let expected = semantic(&words, ExecutionMode::Arm, &initial);
    assert_eq!(expected.registers.x[3], 0);
    assert_eq!((expected.registers.fpcr(), expected.registers.fpsr), (0, 0));
    for (state, host) in graphs(&words, ExecutionMode::Arm, &initial) {
        assert_eq!(state, expected);
        assert_eq!(host, HOST);
    }
}

// FADD s0, s1, s1 overflows natively; FMULX s3, s5, s6 goes through the software FP helper, and
// FADD s7, s8, s9 rounds a tie natively, under FZ and upward rounding. The helper runs under the
// guest MXCSR and takes FPCR from the state. The native path does not publish overflow status, and
// the guest rounding must hold after the helper: the caller's MXCSR rounds toward zero and the last
// FADD sets only IXC.
#[test]
fn software_fp_helpers_keep_controls_without_native_status() {
    let words = [0x1e212820, 0x5e26dca3, 0x1e292907];
    let mut initial = a64(1 << 22 | 1 << 24);
    initial.registers.v[1][0] = 0x7f7fffff;
    initial.registers.v[5][0] = 0x7fc00001;
    initial.registers.v[6][0] = 0x3f800000;
    initial.registers.v[8][0] = 0x3f800000;
    initial.registers.v[9][0] = 0x33800000;
    let expected = semantic(&words, ExecutionMode::A64, &initial);
    assert_eq!(expected.registers.v[0][0], 0x7f800000);
    assert_eq!(expected.registers.v[7][0], 0x3f800001);
    assert_eq!(expected.registers.fpsr, 0);
    let inspect = Inspect::start();
    for (state, host) in observed_graphs(&words, ExecutionMode::A64, &initial) {
        assert_eq!(state, expected);
        assert_eq!(host, HOST);
    }
    // One helper call in each of the four units, under FZ (FTZ and DAZ) and
    // upward rounding with every exception masked, whatever status is pending.
    const GUEST: u32 = 0x8000 | 0x4000 | 0x1f80 | 0x40;
    let controls: Vec<_> = inspect.calls().iter().map(|value| value & !0x3f).collect();
    assert_eq!(controls, [GUEST; 4]);
}

// Zero lanes, FZ, A32 vector arithmetic and inexact truncation stay native;
// A64 native operations keep their direct path even at tiny results.
#[test]
fn ordinary_zero_flush_and_a32_vector_operands_stay_native() {
    let zero_lane = [0x3fc00000_00000000, 0x40400000_3f800000];
    let other = [0x40000000_3f800000, 0x3f000000_40800000];
    for (mode, word, fpcr, n, m, native) in [
        // FADD, FMUL, FMLA v0.4s, v1.4s, v2.4s with a zero lane.
        (ExecutionMode::A64, 0x4e22d420, 0, zero_lane, other, true),
        (ExecutionMode::A64, 0x6e22dc20, 0, zero_lane, other, true),
        (ExecutionMode::A64, 0x4e22cc20, 0, zero_lane, other, true),
        // FADD s0, s1, s2 under FZ, with a zero and with ordinary inputs.
        (
            ExecutionMode::A64,
            0x1e222820,
            1 << 24,
            zero_lane,
            other,
            true,
        ),
        (ExecutionMode::A64, 0x1e222820, 1 << 24, other, other, true),
        // FSUB s0, s1, s2 whose exact difference is tiny: flushed under FZ.
        (
            ExecutionMode::A64,
            0x1e223820,
            1 << 24,
            [0x00c00000, 0],
            [0x00800000, 0],
            false,
        ),
        (
            ExecutionMode::A64,
            0x1e223820,
            0,
            [0x00c00000, 0],
            [0x00800000, 0],
            false,
        ),
        // FADD d0, d1, d2 under FZ: a tiny sum flushes with UFC alone, which
        // SSE would report with PE too. Exponent 53 is the smallest admitted.
        (
            ExecutionMode::A64,
            0x1e622820,
            1 << 24,
            [0x0018000000000000, 0],
            [0x8010000000000000, 0],
            false,
        ),
        (
            ExecutionMode::A64,
            0x1e622820,
            1 << 24,
            [0x0350000000000001, 0],
            [0x8350000000000000, 0],
            true,
        ),
        (
            ExecutionMode::A64,
            0x1e622820,
            1 << 24,
            [0x0340000000000001, 0],
            [0x8340000000000000, 0],
            false,
        ),
        // FSQRT s0, s1 of +0; FCVTZS w0, s1 of 1.5; FCVT d0, s1.
        (
            ExecutionMode::A64,
            0x1e21c020,
            1 << 24,
            zero_lane,
            other,
            true,
        ),
        (
            ExecutionMode::A64,
            0x1e380020,
            0,
            [0x3fc00000, 0],
            other,
            true,
        ),
        (ExecutionMode::A64, 0x1e22c020, 1 << 24, other, other, true),
        // VADD.F32 q0, q1, q2 under each FZ setting, and with FPSCR rounding
        // under the guest MXCSR rounding mode.
        (ExecutionMode::Arm, 0xf2020d44, 0, zero_lane, other, true),
        (ExecutionMode::Arm, 0xf2020d44, 1 << 24, other, other, true),
        (ExecutionMode::Arm, 0xf2020d44, 3 << 22, other, other, true),
    ] {
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            ..Default::default()
        };
        initial.registers.set_fpcr(fpcr);
        initial.registers.v[1] = n;
        initial.registers.v[2] = m;
        initial.registers.v[0] = [0x3e800000_3e800000; 2];
        let expected = semantic(&[word], mode, &initial);
        let inspect = Inspect::start();
        for (state, host) in observed_graphs(&[word], mode, &initial) {
            assert_eq!(state, expected, "{word:08x} FPCR={fpcr:x}");
            assert_eq!(host, HOST);
        }
        let calls = inspect.calls();
        assert_eq!(
            calls.is_empty(),
            mode == ExecutionMode::A64 || native,
            "{word:08x} FPCR={fpcr:x}"
        );
    }
}
