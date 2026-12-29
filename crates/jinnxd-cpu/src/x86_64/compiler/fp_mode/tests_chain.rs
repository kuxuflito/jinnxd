use super::super::{Optimization, tests_link::NativeFixture};
use super::tests::{HOST, HostMxcsr, a64, mxcsr};
use crate::{
    guest::{GuestEvent, GuestState, NativeCallbackResult, NativeEventHandler},
    x86_64::Abi,
};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug)]
enum Ending {
    Event,
    MissingTarget,
}

#[test]
fn fp_chain_keeps_controls_at_all_return_boundaries() {
    // The middle body has no FP arithmetic. Its status accesses and control
    // reload must work while native exception status remains private.
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            for direct in [false, true] {
                for ending in [Ending::Event, Ending::MissingTarget] {
                    let fixture = NativeFixture::new(abi);
                    let final_words = match ending {
                        Ending::Event => vec![0x1e222823, 0xd53b4425, 0xd4000021],
                        Ending::MissingTarget => vec![0x1e222823, 0xd61f00c0],
                    };
                    let units = [
                        vec![0x1e222820, if direct { 0x140003ff } else { 0xd61f0100 }],
                        vec![
                            0xd53b4424,
                            0xd51b443f,
                            0xd51b4401,
                            if direct { 0x140003fd } else { 0xd61f0120 },
                        ],
                        final_words,
                    ];
                    for (index, words) in units.iter().enumerate() {
                        fixture.publish(fixture.compile(0x1000 * (index as u64 + 1), words, tier));
                    }
                    let mut state = a64(0);
                    state.registers.v[1][0] = 0x3f800000;
                    state.registers.v[2][0] = 0x33800000; // half-ulp tie
                    state.registers.x[1] = 1 << 22; // round upward
                    state.registers.x[6] = 1 << 40;
                    state.registers.x[8] = 0x2000;
                    state.registers.x[9] = 0x3000;
                    let memory = super::tests::memory();
                    let host = HostMxcsr::set(HOST);
                    let result = fixture.run(&mut state, Some(&memory), None);
                    assert_eq!(mxcsr(), HOST);
                    drop(host);
                    match ending {
                        Ending::Event => assert!(matches!(
                            result.unwrap().event,
                            Some(GuestEvent::SupervisorCall {
                                address: 0x3008,
                                immediate: 1
                            })
                        )),
                        Ending::MissingTarget => {
                            let run = result.unwrap();
                            assert_eq!((run.next, state.pc), (0, 1 << 40));
                            assert!(run.event.is_none());
                        }
                    }
                    assert_eq!(state.registers.v[0][0], 0x3f800000);
                    assert_eq!(state.registers.x[4], 0);
                    assert_eq!(state.registers.v[3][0], 0x3f800001);
                    assert_eq!(state.registers.fpsr, 0);
                    if matches!(ending, Ending::Event) {
                        assert_eq!(state.registers.x[5], 0);
                    }
                }
            }
        }
    }
}

#[test]
fn fp_chain_unresolved_target_restores_host() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let fixture = NativeFixture::new(abi);
        fixture.publish(fixture.compile(0x1000, &[0xd61f00c0], Optimization::Baseline));
        let mut state = a64(1 << 22 | 1 << 24);
        state.registers.x[6] = 0x2000;
        let host = HostMxcsr::set(HOST);
        let run = fixture.run(&mut state, None, None).unwrap();
        assert_eq!(mxcsr(), HOST);
        drop(host);
        // A failed resolution returns no target; the context keeps the address.
        assert_eq!((run.next, state.pc), (0, 0x2000));
        assert!(run.event.is_none());
        assert_eq!(state.registers.fpsr, 0);
    }
}

// LDMXCSR and STMXCSR with a memory operand: 0F AE /2 and /3.
#[cfg(target_os = "linux")]
fn mxcsr_instructions(code: &[u8]) -> usize {
    code.windows(3)
        .filter(|w| {
            w[0] == 0x0f && w[1] == 0xae && w[2] >> 6 != 3 && matches!((w[2] >> 3) & 7, 2 | 3)
        })
        .count()
}

#[cfg(target_os = "linux")]
fn unit_mxcsr_instructions(abi: Abi, words: &[u32]) -> usize {
    let fixture = NativeFixture::new(abi);
    let unit = fixture.compile(0x1000, words, Optimization::Optimized);
    let range = unit.0.code_range();
    // SAFETY: the owner keeps the published code mapped while it lives.
    let code = unsafe { std::slice::from_raw_parts(range.start as *const u8, range.len()) };
    mxcsr_instructions(code)
}

#[test]
#[cfg(target_os = "linux")]
fn guest_helpers_need_no_mxcsr_and_svc_needs_two() {
    // LDR x3, [x1] through the checked memory helper, FRINTN s0, s1 through
    // the math helper (no SSE4.1 in the fixture options), FMULX s3, s5, s6
    // through the software FP helper, MRS x0, CNTPCT_EL0. System V, whose polls call the
    // shared stub; a Windows unit calls the synchronization callback, a Host
    // callee, in place.
    let words = [0xf9400023, 0x1e244020, 0x5e26dca3, 0xd53be020, 0xd65f03c0];
    assert_eq!(unit_mxcsr_instructions(Abi::SystemV, &words), 0);
    // SVC #0; RET: the event callback is the unit's only Host call.
    assert_eq!(
        unit_mxcsr_instructions(Abi::SystemV, &[0xd4000001, 0xd65f03c0]),
        2
    );
}

// FADD s0, s1, s2; SVC #1; FADD s3, s1, s2; SVC #2. 1 + 2^-24 is a rounding
// tie: nearest keeps 1.0, upward gives the next value. The host MXCSR rounds
// toward zero. The first callback may write FPCR, as a debugger does while the
// thread is suspended in the kernel.
#[test]
fn callbacks_use_host_fp_and_resume_context_fp() {
    struct Kernel {
        state: usize,
        write: Option<u32>,
        seen: Mutex<Vec<u32>>,
    }
    impl NativeEventHandler for Kernel {
        fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
            self.seen.lock().unwrap().push(mxcsr());
            match event {
                GuestEvent::SupervisorCall { immediate: 1, .. } => {
                    if let Some(fpcr) = self.write {
                        // SAFETY: the synchronous invocation admits this
                        // callback on its single cell; generated code holds
                        // no Rust reference to it.
                        unsafe { (*(self.state as *mut GuestState)).registers.set_fpcr(fpcr) };
                    }
                    NativeCallbackResult::Continue
                }
                _ => NativeCallbackResult::Stop,
            }
        }
        fn synchronize(&self) -> NativeCallbackResult {
            NativeCallbackResult::Continue
        }
    }
    const NEAREST: u32 = 0;
    const UPWARD: u32 = 1 << 22;
    let words = [0x1e222820, 0xd4000021, 0x1e222823, 0xd4000041];
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            for (initial, write, first, second) in [
                (NEAREST, Some(UPWARD), 0x3f800000, 0x3f800001),
                (UPWARD | 1 << 24, None, 0x3f800001, 0x3f800001),
                (UPWARD, Some(NEAREST), 0x3f800001, 0x3f800000),
            ] {
                let fixture = NativeFixture::new(abi);
                fixture.publish(fixture.compile(0x1000, &words, tier));
                // SAFETY: no run is active; this write is the only access.
                let state = unsafe { &mut *fixture.state() };
                *state = a64(initial);
                state.registers.v[1][0] = 0x3f800000;
                state.registers.v[2][0] = 0x33800000;
                let kernel = Kernel {
                    state: fixture.state() as usize,
                    write,
                    seen: Mutex::new(Vec::new()),
                };
                let host = HostMxcsr::set(HOST);
                let next = fixture.run_with(None, None, &kernel).unwrap();
                // SAFETY: the run returned; this read is the only access.
                let state = unsafe { &*fixture.state() };
                assert_eq!(mxcsr(), HOST);
                drop(host);
                assert_eq!(next, 0);
                assert_eq!(*kernel.seen.lock().unwrap(), [HOST, HOST]);
                assert_eq!(
                    (state.registers.v[0][0], state.registers.v[3][0]),
                    (first, second),
                    "{abi:?} {tier:?} FPCR {initial:x} then {write:x?}"
                );
            }
        }
    }
}
