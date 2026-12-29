use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions};

#[test]
fn integer_estimates_have_no_native_emitter() {
    for (mode, word) in [
        (ExecutionMode::Arm, 0xf3bb_e42e),
        (ExecutionMode::Arm, 0xf3bb_e4ae),
        (ExecutionMode::Thumb, 0xe42e_ffbb),
        (ExecutionMode::Thumb, 0xe4ae_ffbb),
    ] {
        for fast_fp in [false, true] {
            let options = SemanticOptions {
                fast_fp,
                ..SemanticOptions::SSE2_FAST_FP
            };
            assert!(DecodedInstruction::decode_with_options(mode, word, options).is_err());
        }
    }
}

#[test]
fn a32_signs_match_unicorn_across_abis_and_tiers() {
    let data = crate::test_fixture("guest-floating-sign-unicorn.tsv");
    let mut it_cases = 0;
    let mut executed = 0;
    for row in data.lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields[15], "-");
        let mode = match fields[0] {
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => panic!("unexpected sign fixture mode"),
        };
        let word = number(fields[1]) as u32;
        let mut initial = state(&fields, false, mode);
        initial.pc = 0x1000;
        let input_status = number(fields[2]);
        initial.a32.it = (((input_status >> 25) & 3) | ((input_status >> 8) & 0xfc)) as u8;
        let mut expected = state(&fields, true, mode);
        let output_status = number(fields[9]);
        expected.a32.it = (((output_status >> 25) & 3) | ((output_status >> 8) & 0xfc)) as u8;
        it_cases += usize::from(initial.a32.it != 0);
        for fast_fp in [false, true] {
            let options = SemanticOptions {
                fast_fp,
                ..SemanticOptions::SSE2_FAST_FP
            };
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let graph = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        mode,
                        &word.to_le_bytes(),
                        options,
                        tier,
                        abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    let result = graph.execute(&mut actual).unwrap();

                    assert!(result.event.is_none());
                    assert_eq!(
                        actual, expected,
                        "graph {mode:?}/{word:08x}/{fast_fp}/{abi:?}/{tier:?}"
                    );
                }
            }
        }
        executed += 1;
    }
    assert_eq!(it_cases, 8);
    assert_eq!(executed, 1160);
}

thread_local! { static HELPER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
fn count_helper_call() {
    HELPER_CALLS.with(|calls| calls.set(calls.get() + 1));
}

// The production provider must reach the FMA, SSE4.1 and F16C forms on hosts
// that have them. SSE2 FMADD stays native and unfused; FRINT uses an operand-only math helper
// call. Only the other SSE2 cases call the software FP helper. These finite, exact inputs give the
// same result on every path.
#[test]
fn options_run_host_feature_forms_without_software_helpers() {
    use crate::dispatch::provider::CompileProvider;
    struct RestoreInspector;
    impl Drop for RestoreInspector {
        fn drop(&mut self) {
            crate::x86_64::compiler::tests_helpers::INSPECTOR.with(|hook| hook.set(None));
        }
    }
    let _restore = RestoreInspector;
    crate::x86_64::compiler::tests_helpers::INSPECTOR
        .with(|hook| hook.set(Some(count_helper_call)));
    let host = SemanticOptions::host();
    assert_eq!(
        OptimizingProvider::default().compatibility(),
        OptimizingProvider::with_options(host).compatibility()
    );
    for (word, feature) in [
        (0x1f020c20_u32, host.fma), // FMADD s0, s1, s2, s3
        (0x1e244020, host.sse41),   // FRINTN s0, s1
        (0x1e226820, host.sse41),   // FMAXNM s0, s1, s2
        (0x6e22d420, host.sse41),   // FADDP v0.4s, v1.4s, v2.4s
        (0x1e23c020, host.f16c),    // FCVT h0, s1
    ] {
        let mut results = Vec::new();
        for options in [SemanticOptions::SSE2_FAST_FP, host] {
            let code = CompiledGraph::compile(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                &word.to_le_bytes(),
                options,
                Optimization::Optimized,
            )
            .unwrap();
            let code = super::graph::tests_helpers::observed(&code).unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.v[1] = [0x3f8000003fc00000, 0x4040000040800000];
            state.registers.v[2] = [0x3f40000040100000, 0x40a0000040c00000];
            state.registers.v[3][0] = 0x3f400000;
            HELPER_CALLS.with(|calls| calls.set(0));
            code.execute(&mut state).unwrap();
            let helpers = HELPER_CALLS.with(|calls| calls.get());
            assert_eq!(
                helpers == 0,
                matches!(word, 0x1f020c20 | 0x1e244020) || options == host && feature,
                "{word:08x} {options:?}: {helpers} software FP helper calls"
            );
            results.push(state);
        }
        assert_eq!(results[0], results[1], "{word:08x}");
    }
}
