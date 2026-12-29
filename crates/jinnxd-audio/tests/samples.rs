use jinnxd_audio::{AdpcmContext, DecodeError, decode_adpcm, decode_pcm_float, decode_pcm16};

#[test]
fn pcm_channel_offsets_endian_and_output_tail() {
    let bytes = [0x00, 0x80, 0xFF, 0x7F, 0x34, 0x12, 0xCC, 0xED, 1, 0, 2, 0];
    let mut out = [99; 4];
    assert_eq!(decode_pcm16(&bytes, 1..3, 1, 2, &mut out), Ok(2));
    assert_eq!(out, [-4660, 2, 99, 99]);
    assert_eq!(decode_pcm16(&bytes, 0..3, 0, 2, &mut out[..1]), Ok(1));
    assert_eq!(out[0], -32768);
}

#[test]
fn float_truncation_clipping_and_nonfinite_samples() {
    let samples = [
        -2.0f32,
        -1.0,
        -0.5,
        -0.0,
        0.5,
        1.0,
        2.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(1),
    ];
    let input: Vec<u8> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut out = [42; 12];
    assert_eq!(
        decode_pcm_float(&input, 0..samples.len(), 0, 1, &mut out),
        Ok(11)
    );
    assert_eq!(
        out,
        [
            -32768, -32767, -16383, 0, 16383, 32767, 32767, -32768, 32767, 0, 0, 42
        ]
    );
}

#[test]
fn adpcm_signed_nibbles_and_frame_headers() {
    let input = [0x00, 0x17, 0x8F, 0xE2, 0x34, 0x56, 0x9A, 0xBC, 0x02, 0x17];
    let mut state = AdpcmContext::default();
    let mut output = [99; 18];
    assert_eq!(
        decode_adpcm(&input, 0..16, &[0; 16], &mut state, &mut output),
        Ok(16)
    );
    assert_eq!(
        output,
        [
            1, 7, -8, -1, -2, 2, 3, 4, 5, 6, -7, -6, -5, -4, 4, 28, 99, 99
        ]
    );
    assert_eq!(
        state,
        AdpcmContext {
            pred_scale: 2,
            history0: 28,
            history1: 4
        }
    );
}

#[test]
fn q11_ties_round_up_and_history_is_saturated() {
    let mut state = AdpcmContext {
        pred_scale: 0,
        history0: -1,
        history1: 0,
    };
    let mut output = [99; 3];
    decode_adpcm(&[0, 0x01, 0x00], 0..3, &[1024, 0], &mut state, &mut output).unwrap();
    // -0.5 rounds to 0, then 1 + 0 to 1, then +0.5 to 1.
    assert_eq!(output, [0, 1, 1]);
    state = AdpcmContext {
        pred_scale: 0,
        history0: 30000,
        history1: 0,
    };
    decode_adpcm(&[0, 0, 0], 0..3, &[4096, 0], &mut state, &mut output).unwrap();
    assert_eq!(output, [32767; 3]);
    assert_eq!(state.history1, 32767);
    state.history0 = -30000;
    decode_adpcm(&[0, 0, 0], 0..3, &[4096, 0], &mut state, &mut output).unwrap();
    assert_eq!(output, [-32768; 3]);
}

#[test]
fn both_predictor_histories_and_missing_coefficient_entries() {
    let mut state = AdpcmContext {
        pred_scale: 0x10,
        history0: 100,
        history1: 20,
    };
    let mut output = [0; 3];
    decode_adpcm(
        &[0x10, 0, 0],
        0..3,
        &[0, 0, 2048, -1024],
        &mut state,
        &mut output,
    )
    .unwrap();
    assert_eq!(output, [90, 40, -5]);
    state = AdpcmContext {
        pred_scale: 0,
        history0: 100,
        history1: 300,
    };
    decode_adpcm(&[0x10, 0, 0], 0..3, &[0, 0, 2048], &mut state, &mut output).unwrap();
    assert_eq!(output, [100; 3]);
    decode_adpcm(&[0xF0, 0x1F], 0..2, &[], &mut state, &mut output).unwrap();
    assert_eq!(output, [1, -1, 100]);
}

#[test]
fn mid_frame_decode_uses_context_and_can_restore_loop_history() {
    let input = [0xFF, 0x12, 0x34];
    let saved = AdpcmContext::from_le_bytes([0x00, 0xAB, 10, 0, 0xFE, 0xFF]);
    assert_eq!(saved.history1, -2);
    let mut state = saved;
    let mut first = [0; 3];
    decode_adpcm(&input, 1..4, &[2048, 0], &mut state, &mut first).unwrap();
    assert_eq!(first, [12, 15, 19]);
    assert_eq!(
        state,
        AdpcmContext {
            pred_scale: 0,
            history0: 19,
            history1: 15
        }
    );
    let mut repeated = [0; 3];
    state = saved;
    decode_adpcm(&input, 1..4, &[2048, 0], &mut state, &mut repeated).unwrap();
    assert_eq!(repeated, first);
    // Without restoring the loop context, decoding intentionally carries history.
    decode_adpcm(&input, 1..4, &[2048, 0], &mut state, &mut repeated).unwrap();
    assert_eq!(repeated, [21, 24, 28]);
}

#[test]
fn arbitrary_chunks_match_whole_decode_and_final_history() {
    let input = [
        0x23, 0x17, 0x8F, 0xE2, 0x34, 0x56, 0x9A, 0xBC, 0x10, 0x12, 0x89, 0x34, 0x76, 0xFE, 0x21,
        0x35,
    ];
    let coefficients = [0, 0, 1024, -512, 2048, -1024];
    let initial = AdpcmContext {
        pred_scale: 0,
        history0: 20,
        history1: -10,
    };
    let mut whole_state = initial;
    let mut whole = [0; 28];
    decode_adpcm(&input, 0..28, &coefficients, &mut whole_state, &mut whole).unwrap();
    for chunk in 1..29 {
        let mut state = initial;
        let mut actual = [0; 28];
        let mut offset = 0;
        while offset < 28 {
            let end = (offset + chunk).min(28);
            let count = decode_adpcm(
                &input,
                offset..28,
                &coefficients,
                &mut state,
                &mut actual[offset..end],
            )
            .unwrap();
            offset += count;
        }
        assert_eq!(actual, whole, "chunk {chunk}");
        assert_eq!(state, whole_state);
    }
}

#[test]
fn errors_and_empty_calls_are_atomic() {
    let initial = AdpcmContext {
        pred_scale: -1,
        history0: 123,
        history1: -456,
    };
    let mut state = initial;
    let mut out = [999; 4];
    assert_eq!(
        decode_adpcm(&[0, 0], 0..4, &[], &mut state, &mut out),
        Err(DecodeError::InputTooShort)
    );
    assert_eq!(
        decode_adpcm(
            &[],
            std::ops::Range { start: 2, end: 1 },
            &[],
            &mut state,
            &mut out
        ),
        Err(DecodeError::InvalidRange)
    );
    assert_eq!(
        decode_adpcm(&[], usize::MAX - 1..usize::MAX, &[], &mut state, &mut out),
        Err(DecodeError::InputTooShort)
    );
    assert_eq!(decode_adpcm(&[], 0..0, &[], &mut state, &mut out), Ok(0));
    assert_eq!(
        decode_adpcm(&[], 0..usize::MAX, &[], &mut state, &mut []),
        Ok(0)
    );
    assert_eq!(out, [999; 4]);
    assert_eq!(state, initial);
    for decoder in [decode_pcm16, decode_pcm_float] {
        assert_eq!(
            decoder(&[0; 15], 0..4, 1, 2, &mut out),
            Err(DecodeError::InputTooShort)
        );
        assert_eq!(
            decoder(&[], 0..0, 0, 0, &mut out),
            Err(DecodeError::InvalidChannel)
        );
        assert_eq!(
            decoder(&[], 0..1, 2, 2, &mut out),
            Err(DecodeError::InvalidChannel)
        );
        assert_eq!(
            decoder(&[], usize::MAX - 1..usize::MAX, 0, 1, &mut out),
            Err(DecodeError::SizeOverflow)
        );
        assert_eq!(
            decoder(&[], 0..1, 0, usize::MAX, &mut out),
            Err(DecodeError::SizeOverflow)
        );
        assert_eq!(decoder(&[], 3..3, 0, 1, &mut out), Ok(0));
        assert_eq!(out, [999; 4]);
    }
}

#[test]
fn state_and_samples_do_not_borrow_expired_input() {
    let mut context = AdpcmContext::default();
    let mut output = [0; 2];
    {
        let input = vec![0, 0x12];
        decode_adpcm(&input, 0..2, &[2048, 0], &mut context, &mut output).unwrap();
    }
    assert_eq!(output, [1, 3]);
    decode_adpcm(&[0, 0x00], 0..2, &[2048, 0], &mut context, &mut output).unwrap();
    assert_eq!(output, [3, 3]);
}
