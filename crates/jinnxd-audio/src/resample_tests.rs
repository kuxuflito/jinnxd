use super::*;
use serde_json::Value;

#[test]
fn scalar_and_simd_samples_and_phase_match_recording() {
    let mut checked = [0; 3];
    for line in include_str!("../../../tests/fixtures/audio-resampling.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let request = &record["request"];
        let quality = match request["quality"].as_u64().unwrap() {
            0 => ResampleQuality::Default,
            1 => ResampleQuality::High,
            2 => ResampleQuality::Low,
            _ => panic!("unknown fixture quality"),
        };
        let path = match quality {
            ResampleQuality::Default if record["sse"].as_bool().unwrap() => Evaluation::Sse,
            ResampleQuality::High if record["avx"].as_bool().unwrap() => Evaluation::Avx,
            _ => Evaluation::Scalar,
        };
        // A forced path runs only where the host supports its features.
        if path != Evaluation::Scalar && evaluation(quality) != path {
            continue;
        }
        let input: Vec<i16> = request["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i16)
            .collect();
        let from_bits = |v: &Value| f32::from_bits(v.as_i64().unwrap() as u32);
        let ratio = from_bits(&request["ratioBits"]);
        let mut phase = from_bits(&request["phaseBits"]);
        for chunk in record["chunks"].as_array().unwrap() {
            let expected = chunk["outputBits"].as_array().unwrap();
            let mut output = vec![f32::NAN; expected.len()];
            let offset = chunk["offset"].as_u64().unwrap() as usize;
            let consumed = resample_evaluated(
                &input[offset..],
                &mut output,
                ratio,
                &mut phase,
                quality,
                path,
            )
            .unwrap();
            assert!(consumed <= i32::MAX as usize);
            let actual: Vec<u32> = output.iter().map(|v| v.to_bits()).collect();
            let expected: Vec<u32> = expected
                .iter()
                .map(|v| v.as_i64().unwrap() as u32)
                .collect();
            assert_eq!(
                actual, expected,
                "{} {} samples",
                record["mode"], request["id"]
            );
            assert_eq!(
                phase.to_bits(),
                chunk["phaseBits"].as_i64().unwrap() as u32,
                "{} {} phase",
                record["mode"],
                request["id"]
            );
        }
        checked[path as usize] += 1;
    }
    assert!(checked[Evaluation::Scalar as usize] > 0);
    #[cfg(target_arch = "x86_64")]
    {
        if evaluation(ResampleQuality::Default) == Evaluation::Sse {
            assert!(checked[Evaluation::Sse as usize] > 0);
        }
        if evaluation(ResampleQuality::High) == Evaluation::Avx {
            assert!(checked[Evaluation::Avx as usize] > 0);
        }
    }
}

#[test]
fn unit_ratio_keeps_phase_through_sse_bulk_and_scalar_tail() {
    let quality = ResampleQuality::Default;
    let input = [100, -200, 300, -400, 500, -600, 700, -800, 900];
    let mut phase = 0.375;
    let mut scalar = [0.0; 5];
    assert_eq!(
        resample_evaluated(
            &input,
            &mut scalar,
            1.0,
            &mut phase,
            quality,
            Evaluation::Scalar
        ),
        Ok(5)
    );
    assert_eq!(phase, 0.375);
    if evaluation(quality) != Evaluation::Sse {
        return;
    }
    let mut native = [0.0; 5];
    let mut phase = 0.375;
    assert_eq!(
        resample_evaluated(
            &input,
            &mut native,
            1.0,
            &mut phase,
            quality,
            Evaluation::Sse
        ),
        Ok(5)
    );
    assert_eq!(phase, 0.375);
    assert_ne!(&native[..4], &scalar[..4]);
    assert_eq!(native[4], scalar[4]);
    let mut chunks = [0.0; 5];
    let mut phase = 0.375;
    resample_evaluated(
        &input,
        &mut chunks[..3],
        1.0,
        &mut phase,
        quality,
        Evaluation::Sse,
    )
    .unwrap();
    resample_evaluated(
        &input[3..],
        &mut chunks[3..],
        1.0,
        &mut phase,
        quality,
        Evaluation::Sse,
    )
    .unwrap();
    assert_eq!(chunks, scalar);
}

#[test]
fn scalar_and_feature_dispatch_return_their_exact_progression() {
    let input = [1; 64];
    for quality in [
        ResampleQuality::Default,
        ResampleQuality::High,
        ResampleQuality::Low,
    ] {
        for ratio in [0.0, 0.5, 1.0, 1.5, 2.25] {
            for count in [0, 1, 3, 4, 5, 8] {
                let mut output = [0.0; 8];
                let mut phase = 0.25;
                let consumed = resample_evaluated(
                    &input,
                    &mut output[..count],
                    ratio,
                    &mut phase,
                    quality,
                    Evaluation::Scalar,
                )
                .unwrap();
                let expected = 0.25 + ratio * count as f32;
                assert_eq!(consumed, expected as usize);
                assert_eq!(phase, expected.fract());
                let mut native = [0.0; 8];
                let mut native_phase = 0.25;
                let native_consumed = resample(
                    &input,
                    &mut native[..count],
                    ratio,
                    &mut native_phase,
                    quality,
                )
                .unwrap();
                assert_eq!(native_consumed, consumed);
                assert_eq!(native_phase, phase);
            }
        }
    }
}

#[test]
fn renderer_ratio_one_proof_preserves_checked_extents_and_phase() {
    for quality in [
        ResampleQuality::Default,
        ResampleQuality::High,
        ResampleQuality::Low,
    ] {
        for count in [0, 1, 3, 4, 5, 240] {
            let extent = if count == 0 {
                0
            } else {
                count - 1 + quality.taps()
            };
            let input: Vec<_> = (0..extent).map(|i| (i as i16) * 31 - 9000).collect();
            for phase_bits in [0, (-0.0f32).to_bits(), 0.375f32.to_bits()] {
                let mut checked = vec![7.0; count];
                let mut voice = checked.clone();
                let mut checked_phase = f32::from_bits(phase_bits);
                let mut voice_phase = checked_phase;
                let expected = resample(&input, &mut checked, 1.0, &mut checked_phase, quality);
                let actual = resample_voice(&input, &mut voice, 1.0, &mut voice_phase, quality);
                assert_eq!(actual, expected);
                assert_eq!(voice, checked);
                assert_eq!(voice_phase.to_bits(), checked_phase.to_bits());
            }
            if extent > 0 {
                let mut output = vec![7.0; count];
                let mut phase = 0.0;
                assert_eq!(
                    resample_voice(&input[..extent - 1], &mut output, 1.0, &mut phase, quality),
                    Err(ResampleError::InputTooShort)
                );
                assert!(output.iter().all(|sample| *sample == 7.0));
                assert_eq!(phase.to_bits(), 0);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn four_output_batch_matches_individual_native_reductions() {
    if evaluation(ResampleQuality::Default) != Evaluation::Sse {
        return;
    }
    let input: Vec<_> = (0..1024).map(|i| (i * 7919) as i16).collect();
    for ratio in [0.0, 0.91, 1.0, 1.27, 2.25] {
        for count in [4, 5, 240] {
            let mut phase = 0.375;
            let mut actual = vec![0.0; count];
            let mut expected = actual.clone();
            let table = table(ResampleQuality::Default, ratio);
            let (consumed, final_phase) = positions(
                count,
                ratio,
                phase,
                Evaluation::Sse,
                |i, index, row, paired| {
                    let samples = &input[index..index + 4];
                    let coefficients = &table[row * 4..row * 4 + 4];
                    expected[i] = if paired {
                        // The executing host supports SSE3/SSE4.1 and slices prove the loads.
                        unsafe { x86::default_filter(samples, coefficients) }
                    } else {
                        filter(samples, coefficients, Evaluation::Scalar)
                    };
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(
                resample(
                    &input,
                    &mut actual,
                    ratio,
                    &mut phase,
                    ResampleQuality::Default
                ),
                Ok(consumed)
            );
            assert_eq!(phase.to_bits(), final_phase.to_bits());
            assert_eq!(
                actual
                    .iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|sample| sample.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn rounded_renderer_count_does_not_bound_general_pitch() {
    let ratio = f32::from_bits(0x33d6bf95);
    let initial_phase = f32::from_bits(0x3f7ffe45);
    let mut output = [7.0; 240];
    // Repeated binary32 additions reach sample one, while the renderer's
    // single multiplication/addition says no new samples are needed.
    assert_eq!((initial_phase + ratio * output.len() as f32).trunc(), 0.0);
    let mut phase = initial_phase;
    assert_eq!(
        resample_voice(
            &[1; 4],
            &mut output,
            ratio,
            &mut phase,
            ResampleQuality::Default
        ),
        Err(ResampleError::InputTooShort)
    );
    assert_eq!(phase.to_bits(), initial_phase.to_bits());
    assert_eq!(output, [7.0; 240]);
}
