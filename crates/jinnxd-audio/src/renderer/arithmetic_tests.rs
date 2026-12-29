use super::*;

fn fallback<T>(run: impl FnOnce() -> T) -> T {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_SCALAR.with(|force| force.set(false));
        }
    }
    FORCE_SCALAR.with(|force| force.set(true));
    let _restore = Restore;
    run()
}

fn same(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.to_bits() == expected.to_bits(),
            "sample {i}: {actual:?} != {expected:?}"
        );
    }
}

fn samples() -> Vec<f32> {
    [
        0.5,
        -0.5,
        1.5,
        -1.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0,
        3.5,
        -3.5,
        2_147_483_648.0,
        -2_147_483_648.0,
        16_777_216.0,
        -16_777_216.0,
        12.3,
        -12.3,
        2.5,
        -2.5,
        f32::INFINITY,
        f32::NAN,
    ]
    .to_vec()
}

#[test]
fn mix_and_volume_keep_vector_rounding_tail_and_self_mix() {
    let initial = samples();
    let mut expected = initial.clone();
    fallback(|| volume(&mut expected, 0.5));
    let mut actual = initial.clone();
    volume(&mut actual, 0.5);
    same(&actual, &expected);
    assert_eq!(actual[0], 1.0);
    assert_eq!(actual[16], 1.0);
    for self_mix in [false, true] {
        let mut actual = initial.clone();
        actual.extend(std::iter::repeat_n(1.25, initial.len()));
        let mut expected = actual.clone();
        let output = if self_mix { 0 } else { initial.len() };
        fallback(|| mix(&mut expected, 0, output, initial.len(), 0.5));
        mix(&mut actual, 0, output, initial.len(), 0.5);
        same(&actual, &expected);
    }
}

#[test]
fn dot20_keeps_two_pairwise_eight_lane_sums_and_sequential_tail() {
    for shift in 0..5 {
        let coefficients =
            std::array::from_fn(|i| [0.123, -0.756, 0.234, 0.999, -0.871][(i + shift) % 5]);
        let history = std::array::from_fn(|i| [1e10, -1e10, 0.25, -0.75, 12345.0][i % 5]);
        let actual = dot20(&coefficients, &history);
        let expected = fallback(|| dot20(&coefficients, &history));
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn auxiliary_conversion_keeps_command_boundary_across_fragments() {
    let input = samples();
    let mut expected = vec![0; input.len()];
    fallback(|| to_int(&input, &mut expected, 0, 16));
    assert_eq!(expected[0], 0);
    assert_eq!(expected[2], 2);
    assert_eq!(expected[10], i32::MIN);
    assert_eq!(expected[16..], [2, -2, i32::MAX, 0]);
    let mut actual = vec![0; input.len()];
    for (first, end) in [(0, 3), (3, 11), (11, 17), (17, 20)] {
        to_int(&input[first..end], &mut actual[first..end], first, 16);
    }
    assert_eq!(actual, expected);
    let mut floats = vec![0.0; input.len()];
    to_float(&actual, &mut floats);
    same(
        &floats,
        &actual.iter().map(|&i| i as f32).collect::<Vec<_>>(),
    );
}

#[test]
fn production_dispatch_counts_native_work_in_all_five_families() {
    if !avx() {
        return;
    }
    NATIVE_LANES.with(|counts| counts.set([0; 5]));
    let mut buffer = vec![0.5; 480];
    mix(&mut buffer, 0, 240, 240, 0.5);
    volume(&mut buffer[..240], 0.5);
    let input = [0.25; 160];
    let mut output = [0.0; 240];
    let mut state = super::super::upsample::UpsamplerState::default();
    state.upsample(&mut output, &input).unwrap();
    let mut integers = [0; 240];
    to_int(&buffer[..240], &mut integers, 0, 240);
    to_float(&integers, &mut buffer[..240]);
    assert_eq!(&buffer[..240], &[1.0; 240]);
    assert_eq!(&buffer[240..], &[1.5; 240]);
    assert_eq!(output[30], 0.25);
    assert_eq!(state.history, [0.25; 20]);
    assert_eq!(state.phase, 0);
    let counts = NATIVE_LANES.with(std::cell::Cell::get);
    assert_eq!(counts, [240, 240, 2560, 240, 240]);
    eprintln!("renderer native lanes (mix, volume, dot, float-to-int, int-to-float): {counts:?}");
}

#[test]
#[cfg(target_arch = "x86_64")]
fn sse_dispatch_preserves_the_eight_lane_profile() {
    if !sse41() {
        return;
    }
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_AVX_OFF.with(|force| force.set(false));
        }
    }
    FORCE_AVX_OFF.with(|force| force.set(true));
    let _restore = Restore;
    NATIVE_LANES.with(|counts| counts.set([0; 5]));
    mix_and_volume_keep_vector_rounding_tail_and_self_mix();
    dot20_keeps_two_pairwise_eight_lane_sums_and_sequential_tail();
    auxiliary_conversion_keeps_command_boundary_across_fragments();
    let counts = NATIVE_LANES.with(std::cell::Cell::get);
    assert!(counts.iter().all(|&count| count > 0));
    eprintln!(
        "renderer SSE native lanes (mix, volume, dot, float-to-int, int-to-float): {counts:?}"
    );
}
