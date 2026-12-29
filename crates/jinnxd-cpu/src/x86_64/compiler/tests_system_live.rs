use super::*;
use crate::guest::{GuestState, SemanticFault, SemanticOptions, SystemRegisterSource};
use std::cell::Cell;

struct Source {
    counter: Cell<u64>,
    frequency: Cell<u64>,
    panic_at: Option<u64>,
}
impl Source {
    fn new() -> Self {
        Self {
            counter: Cell::new(0x1234567800000001),
            frequency: Cell::new(19200000),
            panic_at: None,
        }
    }
}
impl SystemRegisterSource for Source {
    fn counter(&self) -> u64 {
        let value = self.counter.get();
        assert_ne!(Some(value), self.panic_at, "counter provider failed");
        self.counter.set(value.wrapping_add(1));
        value
    }
    fn frequency(&self) -> u64 {
        let value = self.frequency.get();
        self.frequency.set(value.wrapping_add(1));
        value
    }
}

fn initial(mode: ExecutionMode) -> GuestState {
    let mut state = GuestState {
        pc: 0x1000,
        mode,
        tpidr_el0: 0x1234,
        ..Default::default()
    };
    state.registers.x = std::array::from_fn(|i| 0xfedcba9876543200 + i as u64);
    state.registers.v = std::array::from_fn(|i| [u64::MAX - i as u64, i as u64]);
    state
}

#[test]
fn live_stream_samples_discarded_reads_and_keeps_state() {
    for (mode, words) in [
        (
            ExecutionMode::A64,
            vec![
                0xd53be020u32,
                0xd53be001,
                0xd53be03f,
                0xd53be042,
                0xd53be003,
            ],
        ),
        (ExecutionMode::Arm, vec![0xec510f0e, 0xec532f0e]),
    ] {
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut expected = initial(mode);
        expected.pc = 0x1000 + words.len() as u64 * 4;
        if mode == ExecutionMode::A64 {
            expected.registers.x[0] = 0x1234567800000001;
            expected.registers.x[1] = 19200000;
            expected.registers.x[2] = 0x1234567800000003;
            expected.registers.x[3] = 19200001;
        } else {
            expected.registers.x[0] = 0xfedcba9800000001;
            expected.registers.x[1] = 0xfedcba9812345678;
            expected.registers.x[2] = 0xfedcba9800000002;
            expected.registers.x[3] = 0xfedcba9812345678;
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    mode,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial(mode);
                let run = graph
                    .execute_with_system_source(&mut actual, &Source::new())
                    .unwrap();

                assert!(run.event.is_none());
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn live_input_panic_retains_completed_prefix_and_faulting_pc() {
    let words = [0xd53be020u32, 0xd53be041];
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut expected = initial(ExecutionMode::A64);
    expected.pc = 0x1004;
    expected.registers.x[0] = 0x1234567800000001;
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let source = Source {
                panic_at: Some(0x1234567800000002),
                ..Source::new()
            };
            let mut actual = initial(ExecutionMode::A64);
            let result = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap()
            .execute_with_system_source(&mut actual, &source)
            .map(|run| run.event)
            .map_err(|fault| fault.fault);
            let fault = result.unwrap_err();
            assert!(matches!(
                fault,
                SemanticFault::SystemInputPanicked { address: 0x1004 }
            ));
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn predication_does_not_sample_unexecuted_counter_reads() {
    for abi in [Abi::SystemV, Abi::Windows] {
        // EQ MRRC is skipped because the initial Z flag is clear.
        let words = [0x0c510f0eu32, 0xec532f0e];
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut expected = initial(ExecutionMode::Arm);
        expected.pc = 0x1008;
        expected.registers.x[2] = 0xfedcba9800000001;
        expected.registers.x[3] = 0xfedcba9812345678;
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::Arm,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            let source = Source::new();
            let mut actual = initial(ExecutionMode::Arm);
            graph
                .execute_with_system_source(&mut actual, &source)
                .unwrap();
            assert_eq!(source.counter.get(), 0x1234567800000002);
            assert_eq!(source.frequency.get(), 19200000);
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn allocated_a32_counter_failure_publishes_sparse_prefix() {
    use crate::guest::{DecodedInstruction, SystemRegisters};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    // MOV R4,#3; UADD8 R5,R1,R2; SSAT R6,#8,R1; MRRC R2,R3,CNTPCT.
    let words = [0xe3a04003u32, 0xe6515f92, 0xe6a76011, 0xec532f0e];
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut expected = initial(ExecutionMode::Arm);
    for word in &words[..3] {
        DecodedInstruction::decode(expected.mode, *word)
            .unwrap()
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
    }
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::Arm,
                &bytes,
                SemanticOptions::host(),
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial(ExecutionMode::Arm);
            let source = Source {
                panic_at: Some(0x1234567800000001),
                ..Source::new()
            };
            let error = graph
                .execute_with_system_source(&mut actual, &source)
                .unwrap_err();
            assert!(matches!(
                error.fault,
                SemanticFault::SystemInputPanicked { address: 0x100c }
            ));
            assert_eq!(actual, expected, "{abi:?}/{tier:?}");
        }
    }
}

#[test]
fn allocated_system_homes_hints_and_monitor_preserve_state() {
    use crate::guest::{DecodedInstruction, SystemRegisters};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    for (mode, words) in [
        (
            ExecutionMode::A64,
            vec![
                0xd51b4201u32,
                0xd53b4202,
                0xd51bd043,
                0xd53bd044,
                0xd51bd0a5,
                0xd53bd0a6,
                0xd53bd067,
                0xd53b0028,
                0xd53b00e9,
                0xd503201f,
                0xd5033f5f,
                0xd5033bbf,
            ],
        ),
        (
            ExecutionMode::Arm,
            vec![0xe320f000, 0xf57ff01f, 0xf57ff05f, 0xee070fba],
        ),
    ] {
        let mut before = initial(mode);
        before.registers.x[1] = 0xb0000000;
        before.exclusive.address = 0x4321;
        let mut expected = before.clone();
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        for word in &words {
            DecodedInstruction::decode(mode, *word)
                .unwrap()
                .execute(&mut expected, &memory, SystemRegisters::default())
                .unwrap();
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    mode,
                    &bytes,
                    SemanticOptions::host(),
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = before.clone();
                graph.execute(&mut actual).unwrap();
                assert_eq!(actual, expected, "{mode:?}/{abi:?}/{tier:?}");
            }
        }
    }
}

#[test]
fn allocated_counter_keeps_guest_fp_and_restores_failed_caller() {
    fn mxcsr() -> u32 {
        let mut value = 0u32;
        // SAFETY: STMXCSR writes the local four-byte output only.
        unsafe {
            core::arch::asm!("stmxcsr [{value}]", value=in(reg)&mut value, options(nostack));
        }
        value
    }
    struct Controls {
        seen: Cell<u32>,
        panic: bool,
    }
    impl SystemRegisterSource for Controls {
        fn counter(&self) -> u64 {
            let controls = mxcsr() & 0xe040;
            self.seen.set(controls);
            assert!(!self.panic, "counter provider failed");
            u64::from(controls)
        }
        fn frequency(&self) -> u64 {
            self.counter()
        }
    }
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &0xd53be020u32.to_le_bytes(),
                SemanticOptions::host(),
                tier,
                abi,
            )
            .unwrap();
            for panic in [false, true] {
                let source = Controls {
                    seen: Cell::new(0),
                    panic,
                };
                let mut state = initial(ExecutionMode::A64);
                state.registers.set_fpcr((3 << 22) | (1 << 24));
                let host = mxcsr();
                let result = graph.execute_with_system_source(&mut state, &source);
                assert_eq!(mxcsr(), host);
                assert_eq!(source.seen.get(), 0xe040);
                if panic {
                    assert!(matches!(
                        result.unwrap_err().fault,
                        SemanticFault::SystemInputPanicked { address: 0x1000 }
                    ));
                    assert_eq!(state.pc, 0x1000);
                } else {
                    result.unwrap();
                    assert_eq!(state.registers.x[0], 0xe040);
                }
            }
        }
    }
}

#[test]
fn outer_entry_rejects_untrusted_counter_without_fallback() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for trusted in [false, true] {
            let dynamic = Source::new();
            let fixed = crate::guest::SystemRegisters::default();
            let source: &dyn SystemRegisterSource = if trusted { &fixed } else { &dynamic };
            let fixture = super::tests_link::NativeFixture::new(abi);
            let capabilities = link::Capabilities {
                system_source: Some(source),
                ..Default::default()
            };
            // This scope only checks admission; no generated call or callback runs.
            let context = fixture.install(&capabilities, None);
            assert_eq!(context.admit_native_system(), trusted);
        }
    }
}
