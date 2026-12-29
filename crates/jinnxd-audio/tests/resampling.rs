use jinnxd_audio::{ResampleError, ResampleQuality, resample};

#[test]
fn low_quality_uses_integral_positions_and_preserves_amplitude() {
    let mut output = [0.0; 3];
    let mut phase = 0.0;
    assert_eq!(
        resample(
            &[100, 200, 300, 400],
            &mut output,
            1.5,
            &mut phase,
            ResampleQuality::Low
        ),
        Ok(4)
    );
    assert_eq!(output, [100.0, 200.0, 400.0]);
    assert_eq!(phase, 0.5);
    assert_eq!(ResampleQuality::Low.history_len(), 4);
    assert_eq!(ResampleQuality::Default.history_len(), 4);
    assert_eq!(ResampleQuality::High.history_len(), 8);
}

#[test]
fn independent_q15_impulses_and_nearest_even_ties() {
    let cases = [
        (
            ResampleQuality::Default,
            [16384, 0, 0, 0, 0, 0, 0, 0],
            -34.0,
        ),
        (ResampleQuality::Default, [0, 0, 16384, 0, 0, 0, 0, 0], 34.0), // 69/2
        (ResampleQuality::Default, [0, 0, 0, 16384, 0, 0, 0, 0], -2.0), // -5/2
        (ResampleQuality::High, [16384, 0, 0, 0, 0, 0, 0, 0], -6.0),
        (ResampleQuality::High, [0, 16384, 0, 0, 0, 0, 0, 0], 24.0), // 47/2
        (ResampleQuality::High, [0, -16384, 0, 0, 0, 0, 0, 0], -24.0),
    ];
    for (quality, input, expected) in cases {
        let mut phase = 0.0;
        let mut output = [0.0];
        assert_eq!(
            resample(&input, &mut output, 0.0, &mut phase, quality),
            Ok(0)
        );
        assert_eq!(output, [expected]);
        assert_eq!(phase, 0.0);
    }
}

#[test]
fn caller_reuses_history_and_explicit_starvation_padding() {
    for quality in [
        ResampleQuality::Default,
        ResampleQuality::High,
        ResampleQuality::Low,
    ] {
        let history_len = quality.history_len();
        let mut window = [0i16; 24];
        for (i, sample) in window.iter_mut().enumerate() {
            *sample = (i as i16 + 1) * 100;
        }
        let mut full = [0.0; 16];
        resample(&window, &mut full, 0.5, &mut 0.25, quality).unwrap();
        let mut chunks = [0.0; 16];
        let mut phase = 0.25;
        let consumed = resample(
            &window[..history_len + 4],
            &mut chunks[..8],
            0.5,
            &mut phase,
            quality,
        )
        .unwrap();
        assert_eq!(consumed, 4);
        let mut next = [0i16; 16];
        next[..history_len].copy_from_slice(&window[consumed..consumed + history_len]);
        next[history_len..history_len + 4]
            .copy_from_slice(&window[consumed + history_len..consumed + history_len + 4]);
        resample(
            &next[..history_len + 4],
            &mut chunks[8..],
            0.5,
            &mut phase,
            quality,
        )
        .unwrap();
        assert_eq!(chunks, full);
        assert_eq!(phase, 0.25);
        // Replacing the next decoded samples with zeros is explicitly caller work.
        next[history_len..].fill(0);
        let mut starving = [0.0; 8];
        resample(&next, &mut starving, 1.0, &mut 0.0, quality).unwrap();
        assert_eq!(starving[7], 0.0);
    }
}

#[test]
fn exact_read_extent_and_final_progression_beyond_input() {
    for (quality, taps) in [
        (ResampleQuality::Default, 4),
        (ResampleQuality::High, 8),
        (ResampleQuality::Low, 1),
    ] {
        let input = vec![1; taps];
        let mut output = [123.0];
        let mut phase = 0.25;
        assert_eq!(
            resample(&input, &mut output, 100.0, &mut phase, quality),
            Ok(100)
        );
        let mut output = [123.0];
        let mut phase = 0.25;
        assert_eq!(
            resample(&input[..taps - 1], &mut output, 100.0, &mut phase, quality),
            Err(ResampleError::InputTooShort)
        );
        assert_eq!(output, [123.0]);
        assert_eq!(phase, 0.25);
    }
}

#[test]
fn invalid_requests_are_atomic_and_empty_ones_keep_phase() {
    let nan = f32::from_bits(0x7fc00123);
    for (ratio, initial_phase, expected) in [
        (-1.0, 0.25, ResampleError::InvalidRatio),
        (f32::INFINITY, 0.25, ResampleError::InvalidRatio),
        (nan, 0.25, ResampleError::InvalidRatio),
        (1.0, nan, ResampleError::InvalidPhase),
        (1.0, -0.25, ResampleError::InvalidPhase),
        (1.0, 1.0, ResampleError::InvalidPhase),
        (2147483648.0, 0.25, ResampleError::SizeOverflow),
        (f32::MAX, 0.25, ResampleError::SizeOverflow),
    ] {
        let mut output = [f32::from_bits(0x7fc00567); 9];
        let mut phase = initial_phase;
        assert_eq!(
            resample(
                &[1; 32],
                &mut output,
                ratio,
                &mut phase,
                ResampleQuality::Default
            ),
            Err(expected)
        );
        assert!(output.iter().all(|v| v.to_bits() == 0x7fc00567));
        assert_eq!(phase.to_bits(), initial_phase.to_bits());
    }
    for quality in [
        ResampleQuality::Default,
        ResampleQuality::High,
        ResampleQuality::Low,
    ] {
        let mut phase = -0.0;
        assert_eq!(resample(&[], &mut [], 1.0, &mut phase, quality), Ok(0));
        assert_eq!(phase.to_bits(), (-0.0f32).to_bits());
        assert_eq!(
            resample(&[], &mut [], -1.0, &mut phase, quality),
            Err(ResampleError::InvalidRatio)
        );
        let mut output = [123.0; 9];
        let mut phase = 0.25;
        assert_eq!(
            resample(&[1; 8], &mut output, 1.5, &mut phase, quality),
            Err(ResampleError::InputTooShort)
        );
        assert_eq!(output, [123.0; 9]);
        assert_eq!(phase, 0.25);
    }
}

#[test]
fn input_lifetime_ends_with_the_call() {
    let mut output = [0.0; 4];
    let mut phase = 0.0;
    {
        let input = vec![32767; 12];
        resample(&input, &mut output, 1.0, &mut phase, ResampleQuality::High).unwrap();
    }
    assert!(output.iter().all(|v| *v > 32000.0));
}

#[test]
fn high_quality_filter_can_exceed_the_i16_range() {
    // Absolute row-zero coefficients sum to 33059; all products are positive.
    // 32767 * 33059 / 32768 rounds to 33058 rather than clipping to PCM16.
    let input = [-32767, 32767, -32767, 32767, 32767, -32767, 32767, 0];
    let mut output = [0.0];
    resample(&input, &mut output, 0.0, &mut 0.0, ResampleQuality::High).unwrap();
    assert_eq!(output, [33058.0]);
}
