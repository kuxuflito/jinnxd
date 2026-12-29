//! Compiled FP strategies checked against the recorded rows; the checks need private decoded FP
//! policy fields. The interpreter's checks against recorded FP runs are in
//! `tests/guest_reference_execution.rs`.
use super::{
    CompiledGraph, Optimization,
    tests_reference::{fp_strategy_state, state},
};
use crate::guest::{DecodedInstruction, ExecutionMode, SemanticOptions, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};
fn hex(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}
fn mode(f: &[&str]) -> ExecutionMode {
    match f[0] {
        "a64" => ExecutionMode::A64,
        "arm" => ExecutionMode::Arm,
        "thumb" => ExecutionMode::Thumb,
        _ => unreachable!(),
    }
}
fn strategies(data: &str, options: SemanticOptions) {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 39).unwrap();
    for (index, row) in data.lines().enumerate() {
        let f: Vec<_> = row.split('\t').collect();
        let word = hex(f[1]) as u32;
        let initial = state(&f, false, mode(&f));
        let mut expected = initial.clone();
        let outcome = DecodedInstruction::decode_with_options(initial.mode, word, options)
            .unwrap()
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
        // The expected state is the recorded row or the interpreter's result (`fp_strategy_state`);
        // the emitted path never chooses its own expected result.
        expected = fp_strategy_state(&f, initial.mode, options);
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile(
                initial.pc,
                initial.pc,
                initial.mode,
                &word.to_le_bytes(),
                options,
                tier,
            )
            .unwrap();
            let mut actual = initial.clone();
            let run = code.execute(&mut actual).unwrap();
            assert_eq!((run.event), (outcome.event));
            assert_eq!(
                actual, expected,
                "FP strategy {index}/{word:08x}/{options:?}/{tier:?}"
            );
        }
    }
}

#[test]
fn basic_fp_native_strategies_agree_on_recorded_inputs() {
    strategies(
        &crate::test_fixture("guest-floating-source.tsv.zst"),
        SemanticOptions::SSE2_FAST_FP,
    );
}

#[test]
fn fp_strategy_comparisons_flags_and_register_aliases() {
    strategies(
        &crate::test_fixture("guest-floating-comparison-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: false,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_no_avx_comparisons_include_software_flags() {
    strategies(
        &crate::test_fixture("guest-floating-comparison-no-avx-source.tsv.zst"),
        SemanticOptions::SSE2_FAST_FP,
    );
}

#[test]
fn fp_strategy_slow_comparisons_include_software_flags() {
    strategies(
        &crate::test_fixture("guest-floating-comparison-slow-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: false,
            avx: true,
            fma: false,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn invalid_size_vclt_compares_native_strategies() {
    let fixture = crate::test_fixture("guest-a32-vclt-source.tsv.zst");
    let rows: Vec<_> = fixture.lines().collect();
    for (profile, fast_fp) in [("default", true), ("slow", false)] {
        let data = rows
            .iter()
            .filter_map(|row| row.strip_prefix(&format!("{profile}\t")))
            .collect::<Vec<_>>()
            .join("\n");
        strategies(
            &data,
            SemanticOptions {
                sse3: false,
                fast_fp,
                avx: true,
                fma: false,
                sse41: false,
                f16c: false,
                ssse3: false,
                ..SemanticOptions::SSE2_FAST_FP
            },
        );
    }
}

#[test]
fn slow_arithmetic_results_nan_propagation_and_flags() {
    strategies(
        &crate::test_fixture("guest-floating-slow-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: false,
            avx: true,
            fma: false,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_fma_multiply_accumulate_results_and_state() {
    strategies(
        &crate::test_fixture("guest-floating-accumulate-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_no_fma_multiply_accumulate_paths() {
    strategies(
        &crate::test_fixture("guest-floating-accumulate-no-fma-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: false,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_slow_multiply_accumulate_paths() {
    strategies(
        &crate::test_fixture("guest-floating-accumulate-slow-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: false,
            avx: true,
            fma: true,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_minmax_results_nan_priority_and_state() {
    assert_eq!(
        crate::test_fixture("guest-floating-minmax-source.tsv.zst")
            .lines()
            .count(),
        5760
    );
    strategies(
        &crate::test_fixture("guest-floating-minmax-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_slow_minmax_results_flags_and_state() {
    assert_eq!(
        crate::test_fixture("guest-floating-minmax-slow-source.tsv.zst")
            .lines()
            .count(),
        5120
    );
    strategies(
        &crate::test_fixture("guest-floating-minmax-slow-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: false,
            avx: true,
            fma: true,
            sse41: true,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_no_sse41_minmax_results_flags_and_state() {
    assert_eq!(
        crate::test_fixture("guest-floating-minmax-no-sse41-source.tsv.zst")
            .lines()
            .count(),
        5120
    );
    strategies(
        &crate::test_fixture("guest-floating-minmax-no-sse41-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_rounding_results_flags_and_lanes() {
    assert_eq!(
        crate::test_fixture("guest-floating-rounding-source.tsv.zst")
            .lines()
            .count(),
        9216
    );
    strategies(
        &crate::test_fixture("guest-floating-rounding-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_no_sse41_rounding_results_flags_and_lanes() {
    assert_eq!(
        crate::test_fixture("guest-floating-rounding-no-sse41-source.tsv.zst")
            .lines()
            .count(),
        9216
    );
    strategies(
        &crate::test_fixture("guest-floating-rounding-no-sse41-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: false,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn fp_strategy_element_selection_distinct_lanes_and_overlap() {
    strategies(
        &crate::test_fixture("guest-floating-elements-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn no_fma_element_selection_distinct_lanes_and_overlap() {
    strategies(
        &crate::test_fixture("guest-floating-elements-no-fma-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: false,
            sse41: true,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn slow_element_selection_distinct_lanes_and_overlap() {
    strategies(
        &crate::test_fixture("guest-floating-elements-slow-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: false,
            avx: true,
            fma: true,
            sse41: true,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn strategies_over_recorded_float_width_conversions_and_aliases() {
    strategies(
        &crate::test_fixture("guest-floating-width-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn no_f16c_float_width_conversions_and_aliases() {
    strategies(
        &crate::test_fixture("guest-floating-width-no-f16c-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: false,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn width_conversion_selects_distinct_registers() {
    strategies(
        &crate::test_fixture("guest-floating-width-register-default-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            f16c: true,
            ssse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn no_f16c_width_conversion_selects_distinct_registers() {
    strategies(
        &crate::test_fixture("guest-floating-width-register-no-f16c-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            f16c: false,
            ssse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn strategies_over_recorded_integer_and_fixed_point_conversions() {
    strategies(
        &crate::test_fixture("guest-floating-integer-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn integer_and_fixed_point_conversions_without_sse41() {
    strategies(
        &crate::test_fixture("guest-floating-integer-no-sse41-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: false,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn integer_conversion_register_overlap_and_zero_registers() {
    strategies(
        &crate::test_fixture("guest-floating-integer-register-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
    strategies(
        &crate::test_fixture("guest-floating-integer-register-no-sse41-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: false,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn reciprocal_strategies_check_recorded_refinements() {
    strategies(
        &crate::test_fixture("guest-floating-estimate-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: true,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn slow_estimate_fp_strategies_agree_on_recorded_inputs() {
    strategies(
        &crate::test_fixture("guest-floating-estimate-slow-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: false,
            avx: true,
            fma: true,
            sse41: true,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn reciprocal_estimate_strategies_without_sse41() {
    strategies(
        &crate::test_fixture("guest-floating-estimate-no-sse41-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: true,
            sse41: false,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn reciprocal_refinement_strategies_without_fma() {
    strategies(
        &crate::test_fixture("guest-floating-estimate-no-fma-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: true,
            avx: true,
            fma: false,
            sse41: true,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}
