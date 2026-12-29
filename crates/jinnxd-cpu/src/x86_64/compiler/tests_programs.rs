use super::{
    tests_reference::{number, state},
    *,
};
use crate::guest::{GuestEvent, GuestState, SemanticOptions};

fn mode(fields: &[&str]) -> ExecutionMode {
    match fields[0] {
        "a64" => ExecutionMode::A64,
        "arm" => ExecutionMode::Arm,
        "thumb" => ExecutionMode::Thumb,
        _ => panic!(),
    }
}
fn stored_bytes(fields: &[&str], mode: ExecutionMode) -> Vec<u8> {
    let mut bytes = Vec::new();
    for word in fields[1].split(',').map(|word| number(word) as u32) {
        let storage = usize::from(crate::guest::instruction_fetch_size(mode, word as u16));
        bytes.extend_from_slice(&word.to_le_bytes()[..storage]);
    }
    // The decoder reads a full word even at a final Thumb instruction.
    bytes.extend_from_slice(&[0; 3]);
    bytes
}
fn callback(event: Option<GuestEvent>) -> String {
    match event {
        Some(GuestEvent::Breakpoint { address, immediate }) => {
            format!("break:{address:x}:{immediate:x}")
        }
        Some(GuestEvent::Undefined { address, word }) => format!("und:{address:x}:{word:x}"),
        None => "-".into(),
        _ => panic!("unexpected recorded program event"),
    }
}

#[test]
fn graph_terminal_split_fails_the_translation() {
    for row in crate::test_fixture("compiler-layout-errors-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert!(fields[17].starts_with("ArgumentException:Can't split at right block address."));
        let mode = mode(&fields);
        let bytes = stored_bytes(&fields, mode);
        for abi in [Abi::SystemV, Abi::Windows] {
            for optimization in [Optimization::Baseline, Optimization::Optimized] {
                assert!(matches!(
                    CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        mode,
                        &bytes,
                        SemanticOptions::SSE2_FAST_FP,
                        optimization,
                        abi
                    ),
                    Err(CompileError::ControlFlow {
                        address: 0x1002,
                        reason: "block split has no instruction suffix"
                    })
                ));
            }
        }
    }
}

#[test]
fn graph_branch_targets_preserve_guest_width_boundaries() {
    let mut covered = [false; 3];
    for row in crate::test_fixture("compiler-branch-boundaries-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let mode = mode(&fields);
        let bytes = stored_bytes(&fields, mode);
        let entry = number(fields[20]);
        let family = match fields[19] {
            "boundary-compare-high-bit" => 0,
            "boundary-direct-wide" => 1,
            "boundary-direct-wrapped-base" => 2,
            _ => panic!("unknown branch boundary"),
        };
        covered[family] = true;
        for abi in [Abi::SystemV, Abi::Windows] {
            for optimization in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    entry,
                    entry,
                    mode,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    optimization,
                    abi,
                )
                .unwrap();
                let mut actual = state(&fields, false, mode);
                actual.pc = entry;
                let mut result = code.execute(&mut actual).unwrap();

                if result.event.is_none() {
                    // Blocks outside the function require a second native body.
                    // The first native graph must return the exact wide target;
                    // a second native graph then executes the trap there.
                    let (target, word) = match family {
                        0 => (0xffffffff80001004, 0xffffffffu32),
                        1 => (0x100000000, 0xe7ffdefeu32),
                        2 => (0, 0xe7ffdefeu32),
                        _ => unreachable!(),
                    };
                    assert_eq!(actual.pc, target);

                    let continuation = CompiledGraph::compile_for_abi(
                        target,
                        target,
                        mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
                        optimization,
                        abi,
                    )
                    .unwrap();
                    result = continuation.execute(&mut actual).unwrap();
                }

                assert_eq!(
                    actual,
                    state(&fields, true, mode),
                    "{} {abi:?} {optimization:?}",
                    fields[19]
                );
                assert_eq!(callback(result.event), fields[15]);
            }
        }
    }
    assert!(covered.into_iter().all(|value| value));
}

#[test]
fn graph_helper_fault_commits_ssa_homes_and_exact_count() {
    use crate::guest::{FpException, SemanticFault, SemanticOptions};
    for abi in [Abi::SystemV, Abi::Windows] {
        for optimization in [Optimization::Baseline, Optimization::Optimized] {
            let words: [u32; 4] = [0xd2800020, 0x14000001, 0x1e222820, 0xd4200020];
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let code = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &bytes,
                SemanticOptions {
                    fast_fp: false,
                    ..SemanticOptions::SSE2_FAST_FP
                },
                optimization,
                abi,
            )
            .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.set_fpcr(1 << 8);
            state.registers.fpsr = 0x80;
            state.registers.v[0] = [0x8877665544332211, 0xabcdef0123456789];
            state.registers.v[1][0] = 0x7f800001;
            state.registers.v[2][0] = 0x3f800000;
            let mut expected = state.clone();
            expected.pc = 0x1008;
            expected.registers.x[0] = 1;
            let fault = code.execute(&mut state).unwrap_err();
            assert!(matches!(
                fault.fault,
                SemanticFault::UnsupportedFloatingPointTrap {
                    address: 0x1008,
                    exception: FpException::InvalidOperation
                }
            ));
            assert_eq!(state, expected);
        }
    }
}

#[test]
fn unsupported_graph_reports_address_mode_and_word() {
    let inputs = [
        (ExecutionMode::Arm, 0xe3a00001u32, 0xf3bbe4aeu32, 4),
        (ExecutionMode::Arm, 0xe3a00001, 0xf3bbe42e, 4),
        (ExecutionMode::Thumb, 0x2001, 0xe4aeffbb, 2),
        (ExecutionMode::Thumb, 0x2001, 0xe42effbb, 2),
    ];
    for (mode, prefix, word, width) in inputs {
        let mut bytes = prefix.to_le_bytes()[..width].to_vec();
        bytes.extend_from_slice(&word.to_le_bytes());
        for abi in [Abi::SystemV, Abi::Windows] {
            let result = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                mode,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                Optimization::Baseline,
                abi,
            );
            let error = result
                .err()
                .expect("integer estimates have no native emitter");
            assert!(matches!(
                error,
                CompileError::UnsupportedAt { address, mode: actual_mode, word: actual_word }
                if address == 0x1000 + width as u64 && actual_mode == mode && actual_word == word
            ));
        }
    }
}

#[test]
fn production_capture_executes_complete_recorded_programs() {
    use crate::dispatch::{
        lifecycle::{CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture},
        provider::{
            CaptureError, CapturedRequest, Compatibility, CompilationTier, CompileProvider,
            ExecutableTranslation, TranslationError,
        },
    };
    use crate::guest::SystemRegisters;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, PAGE_SIZE};
    use std::sync::Arc;

    struct TierProvider {
        compiler: OptimizingProvider,
        tier: CompilationTier,
    }
    impl CompileProvider for TierProvider {
        fn compatibility(&self) -> Compatibility {
            self.compiler.compatibility()
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            bound: u32,
            _: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.compiler.capture(memory, entry, mode, bound)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            _: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            self.compiler.compile(captured, self.tier)
        }
    }
    for (index, row) in crate::test_fixture("compiler-block-source.tsv.zst")
        .lines()
        .enumerate()
    {
        let fields: Vec<_> = row.split('\t').collect();
        let mode = mode(&fields);
        let bytes = stored_bytes(&fields, mode);
        let mut memory =
            GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
        memory.map(0x1000, 0, PAGE_SIZE).unwrap();
        memory.write(0x1000, &bytes).unwrap();
        let memory = Arc::new(memory);
        let provider = OptimizingProvider::default();
        let captured = provider.capture(&*memory, 0x1000, mode, 128).unwrap();
        assert!(crate::dispatch::provider::capture_matches(&*memory, &captured.request).unwrap());
        for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
            let engine = CpuEngine::new(
                memory.clone(),
                Arc::new(TierProvider {
                    compiler: OptimizingProvider::default(),
                    tier,
                }),
                ProcessArchitecture::running(mode),
                CpuOptions {
                    workers: 0,
                    ..Default::default()
                },
            );
            let mut context =
                ExecutionContext::with_control(Default::default(), state(&fields, false, mode));
            context.state.pc = 0x1000;
            // Production calls and returns enter separate table cells.
            let exit = engine.run_until_interrupt_with_memory_and_system_source(
                &mut context,
                &*memory,
                &SystemRegisters::default(),
            );
            assert_eq!(
                context.state,
                state(&fields, true, mode),
                "{index} {mode:?} {tier:?}"
            );
            let event = match exit {
                ExecutionExit::Event(event) => Some(event),
                exit => panic!("{index} {mode:?} {tier:?}: {exit:?}"),
            };
            assert_eq!(callback(event), fields[15], "{index} {mode:?} {tier:?}");
        }
    }
}
