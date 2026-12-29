//! Replays the recorded compressor and limiter commands over regenerated mix
//! buffers. Compares every buffer, fault, effect state and statistics value.
use super::test_alloc::counted;
use super::*;
use base64ct::{Base64, Encoding};
use serde_json::Value;

fn decode(value: &Value) -> Vec<u8> {
    Base64::decode_vec(value.as_str().unwrap()).unwrap()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn same_float(actual: f32, expected: f32) -> bool {
    // Operand order decides the sign of a NaN produced from two NaNs; payloads match.
    let difference = actual.to_bits() ^ expected.to_bits();
    difference == 0 || (actual.is_nan() && expected.is_nan() && difference == 1 << 31)
}

fn assert_floats(context: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            same_float(a, e),
            "{context}[{i}]: {a:e} ({:#010x}) != {e:e} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

const SPECIALS: [u32; 8] = [
    0xFFC00000, 0x7F800000, 0xFF800000, 0x7149F2CA, 0xF149F2CA, 0x80000000, 0x00006CE4, 0x7F7FFFFF,
];

/// The recording's signal generator: integer hashing and single-precision products.
fn sample(signal: [u32; 3], buffer: u32, i: u32) -> f32 {
    let [kind, amp, seed] = signal;
    let h = hash(seed ^ hash(buffer.wrapping_mul(0x9E3779B9).wrapping_add(i)));
    let amp = f32::from_bits(amp);
    let pcm = f32::from((h >> 16) as u16 as i16);
    // Kind 7 picks a kind per buffer, excluding the special values of kind 5.
    let kind = if kind == 7 {
        [0, 1, 2, 3, 4, 6][(hash(seed.wrapping_add(buffer)) % 6) as usize]
    } else {
        kind
    };
    match kind {
        0 => 0.0,
        1 => pcm * amp,
        2 => {
            let sign = if (i / (2 + seed % 37)).is_multiple_of(2) {
                32767.0
            } else {
                -32767.0
            };
            sign * amp
        }
        3 => {
            if h.is_multiple_of(29) {
                pcm * amp
            } else {
                0.0
            }
        }
        4 => (i as i32 - 120) as f32 * amp,
        5 => {
            if h.is_multiple_of(13) {
                f32::from_bits(SPECIALS[((h >> 8) % 8) as usize])
            } else {
                pcm * amp
            }
        }
        _ => 32767.0 * amp * if buffer.is_multiple_of(2) { 1.0 } else { -1.0 },
    }
}

fn signal_buffers(record: &Value, buffer_count: usize, sample_count: usize) -> Vec<f32> {
    let signal: [u32; 3] = std::array::from_fn(|i| record["signal"][i].as_u64().unwrap() as u32);
    (0..buffer_count)
        .flat_map(|b| (0..sample_count).map(move |i| sample(signal, b as u32, i as u32)))
        .collect()
}

enum Effect {
    Compressor {
        state: CompressorState,
        statistics: CompressorStatistics,
    },
    Limiter {
        version2: bool,
        state: LimiterState,
        statistics: LimiterStatistics,
    },
}

#[derive(Debug, Default)]
struct Summary {
    quanta: usize,
    compressor: usize,
    limiter1: usize,
    limiter2: usize,
    changed_buffers: usize,
    faults: usize,
    skipped: usize,
    not_generated: usize,
    disabled: usize,
    statistics: usize,
    initialized_limiters: usize,
}

/// Fault reasons the renderer reports for each exception name the recording
/// stores.
fn expected_reasons(exception: &str) -> &'static [&'static str] {
    match exception {
        "NullReferenceException" => &["limiter state"],
        "IndexOutOfRangeException" => &["limiter channel", "limiter delay"],
        "OverflowException" => &["limiter delay length"],
        other => panic!("unexpected recorded exception {other}"),
    }
}

impl Effect {
    fn new(record: &Value) -> Self {
        let initial = decode(&record["initialStatistics"]);
        match record["effect"].as_str().unwrap() {
            "compressor" => Effect::Compressor {
                state: CompressorState::default(),
                statistics: CompressorStatistics::decode(&initial).unwrap(),
            },
            name => Effect::Limiter {
                version2: name == "limiter2",
                state: LimiterState::default(),
                statistics: LimiterStatistics::decode(&initial).unwrap(),
            },
        }
    }

    /// Runs the quantum's command as the generator would: only for a valid
    /// channel count, preparing limiter storage for every stored parameter,
    /// and with an unfit offset for buffers past the mix and voice buffers.
    fn process(
        &mut self,
        record: &Value,
        samples: &mut [f32],
        sample_count: usize,
    ) -> Result<(), RenderFault> {
        let bytes = decode(&record["parameter"]);
        let enabled = record["enabled"].as_bool().unwrap();
        let offset = record["offset"].as_u64().unwrap() as u32;
        let buffer_count = samples.len() / sample_count;
        let starts = |indices: [u16; CHANNEL_MAX]| {
            indices.map(|index| {
                let index = usize::from(index);
                if index < buffer_count {
                    index * sample_count
                } else {
                    usize::MAX
                }
            })
        };
        match self {
            Effect::Compressor { state, statistics } => {
                let parameter = CompressorParameter::decode(&bytes).unwrap();
                if !parameter.is_channel_count_valid() {
                    return Ok(());
                }
                if let Some(inject) = record["inject"].as_array() {
                    let bits = |i: usize| f32::from_bits(inject[i].as_u64().unwrap() as u32);
                    state.previous_target = bits(0);
                    state.gain_mean = bits(1);
                    state.previous_coefficient = bits(2);
                }
                let (inputs, outputs) = parameter.buffer_indices(offset);
                let mut buffers = EffectBuffers {
                    samples,
                    sample_count,
                    inputs: starts(inputs),
                    outputs: starts(outputs),
                };
                let statistics = parameter.statistics_enabled.then_some(statistics);
                let (result, allocations) =
                    counted(|| state.process(&parameter, enabled, statistics, &mut buffers));
                assert_eq!(allocations, 0);
                result
            }
            Effect::Limiter {
                version2,
                state,
                statistics,
            } => {
                let parameter = LimiterParameter::decode(&bytes).unwrap();
                if !parameter.is_channel_count_valid() {
                    return Ok(());
                }
                state.prepare(&parameter).unwrap();
                let (inputs, outputs) = parameter.buffer_indices(offset);
                let mut buffers = EffectBuffers {
                    samples,
                    sample_count,
                    inputs: starts(inputs),
                    outputs: starts(outputs),
                };
                let statistics = (*version2 && parameter.statistics_enabled).then_some(statistics);
                let (result, allocations) =
                    counted(|| state.process(&parameter, enabled, statistics, &mut buffers));
                assert_eq!(allocations, 0);
                result
            }
        }
    }

    fn compare(&self, context: &str, record: &Value, summary: &mut Summary) {
        let expected_statistics = floats(&decode(&record["statistics"]));
        match self {
            Effect::Compressor { state, statistics } => {
                let fields: Vec<f32> = record["state"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|bits| f32::from_bits(bits.as_u64().unwrap() as u32))
                    .collect();
                let actual = [
                    state.input_mean,
                    state.previous_target,
                    state.gain_mean,
                    state.gain_reduction,
                    state.knee_low,
                    state.knee_high,
                    state.previous_coefficient,
                    state.makeup_gain,
                    state.output_gain,
                ];
                assert_floats(&format!("{context}: state"), &actual, &fields);
                let actual = floats(&statistics.encode());
                assert_floats(
                    &format!("{context}: statistics"),
                    &actual,
                    &expected_statistics,
                );
            }
            Effect::Limiter {
                state, statistics, ..
            } => {
                let expected = &record["state"];
                assert_eq!(
                    state.is_initialized(),
                    !expected.is_null(),
                    "{context}: initialized"
                );
                if !expected.is_null() {
                    summary.initialized_limiters += 1;
                    let bits = |key: &str| -> Vec<f32> {
                        expected[key]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|bits| f32::from_bits(bits.as_u64().unwrap() as u32))
                            .collect()
                    };
                    assert_floats(
                        &format!("{context}: detector"),
                        state.detector_averages(),
                        &bits("detector"),
                    );
                    assert_floats(
                        &format!("{context}: gain"),
                        state.gain_averages(),
                        &bits("gain"),
                    );
                    let positions: Vec<i32> = expected["positions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| p.as_i64().unwrap() as i32)
                        .collect();
                    assert_eq!(state.delay_positions(), positions, "{context}: positions");
                    assert_eq!(
                        state.delay_line().len() as u64,
                        expected["length"].as_u64().unwrap(),
                        "{context}: delay length"
                    );
                    if !expected["delay"].is_null() {
                        assert_floats(
                            &format!("{context}: delay"),
                            state.delay_line(),
                            &floats(&decode(&expected["delay"])),
                        );
                    }
                }
                let actual = floats(&statistics.encode());
                assert_floats(
                    &format!("{context}: statistics"),
                    &actual,
                    &expected_statistics,
                );
            }
        }
    }
}

fn replay(records: &str) -> Summary {
    let profile = crate::test_support::host_math::profile();
    let mut summary = Summary::default();
    let mut effect = None;
    for line in records.lines() {
        let mut record: Value = serde_json::from_str(line).unwrap();
        crate::test_support::host_math::select(&mut record, profile);
        let context = format!(
            "{} {} quantum {}",
            record["scenario"].as_str().unwrap_or("trace"),
            record["trace"],
            record["quantum"]
        );
        if record["quantum"] == 0 {
            effect = Some(Effect::new(&record));
        }
        let effect = effect.as_mut().unwrap();
        let sample_count = record["sampleCount"].as_u64().unwrap() as usize;
        let buffer_count = record["bufferCount"].as_u64().unwrap() as usize;
        let mut buffers = signal_buffers(&record, buffer_count, sample_count);
        let mut expected = buffers.clone();
        for entry in record["changed"].as_array().unwrap() {
            let buffer = entry[0].as_u64().unwrap() as usize;
            let samples = floats(&decode(&entry[1]));
            expected[buffer * sample_count..(buffer + 1) * sample_count].copy_from_slice(&samples);
            summary.changed_buffers += 1;
        }

        let result = effect.process(&record, &mut buffers, sample_count);
        match (&result, record["fault"].as_str()) {
            (Ok(()), None) => {}
            (
                Err(RenderFault::IndexRange(reason) | RenderFault::MissingEffectState(reason)),
                Some(exception),
            ) => {
                assert!(
                    expected_reasons(exception).contains(reason),
                    "{context}: {reason} for {exception}"
                );
                summary.faults += 1;
            }
            (result, exception) => panic!("{context}: {result:?}, recorded {exception:?}"),
        }
        assert_floats(&format!("{context}: buffers"), &buffers, &expected);
        effect.compare(&context, &record, &mut summary);

        summary.quanta += 1;
        match record["effect"].as_str().unwrap() {
            "compressor" => summary.compressor += 1,
            "limiter1" => summary.limiter1 += 1,
            _ => summary.limiter2 += 1,
        }
        let generated = record["generated"].as_bool().unwrap();
        let skipped = record["skipped"].as_bool().unwrap();
        summary.not_generated += usize::from(!generated);
        summary.skipped += usize::from(skipped);
        if generated && !skipped {
            let enabled = record["enabled"].as_bool().unwrap();
            summary.disabled += usize::from(!enabled);
            let parameter = decode(&record["parameter"]);
            let statistics = match record["effect"].as_str().unwrap() {
                "compressor" => parameter[54] != 0,
                "limiter2" => parameter[65] != 0,
                _ => false,
            };
            summary.statistics += usize::from(enabled && statistics);
        }
    }
    summary
}

/// Every scripted scenario and the small random traces of the committed
/// recording.
#[test]
fn compressor_and_limiter_match_the_recording() {
    let summary = replay(include_str!(
        "../../../../../tests/fixtures/audio-renderer-dynamics.jsonl"
    ));
    println!("{summary:?}");
    assert!(summary.compressor > 50, "{summary:?}");
    assert!(
        summary.limiter1 > 20 && summary.limiter2 > 30,
        "{summary:?}"
    );
    assert!(summary.faults >= 8, "{summary:?}");
    assert!(
        summary.skipped > 0 && summary.not_generated > 0,
        "{summary:?}"
    );
    assert!(
        summary.disabled > 0 && summary.statistics > 10,
        "{summary:?}"
    );
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_dynamics_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-dynamics-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.quanta > 3000, "{summary:?}");
    assert!(
        summary.faults > 0 && summary.statistics > 500,
        "{summary:?}"
    );
}

fn buffers(samples: &mut [f32], sample_count: usize, channels: usize) -> EffectBuffers<'_> {
    EffectBuffers {
        samples,
        sample_count,
        inputs: std::array::from_fn(|c| c * sample_count),
        outputs: std::array::from_fn(|c| (c + channels) * sample_count),
    }
}

/// Six-channel quanta, an initialization into prepared storage and statistics
/// allocate nothing.
#[test]
fn processing_allocates_nothing() {
    const SAMPLES: usize = 240;
    let mut samples: Vec<f32> = (0..12 * SAMPLES)
        .map(|i| (i % 977) as f32 - 488.0)
        .collect();

    let mut parameter = CompressorParameter::decode(&[0; CompressorParameter::SIZE]).unwrap();
    parameter.channel_count = 6;
    parameter.threshold = -20.0;
    parameter.ratio = 4.0;
    parameter.input_gain = 0.1;
    parameter.attack_coefficient = 0.3;
    parameter.release_coefficient = 0.01;
    parameter.makeup_gain_enabled = true;
    parameter.statistics_reset = true;
    let mut state = CompressorState::default();
    let mut statistics = CompressorStatistics::default();
    let (result, allocations) = counted(|| {
        [0, 1, 2, 2].into_iter().try_for_each(|status| {
            parameter.status = status;
            let mut buffers = buffers(&mut samples, SAMPLES, 6);
            state.process(&parameter, true, Some(&mut statistics), &mut buffers)
        })
    });
    result.unwrap();
    assert_eq!(allocations, 0);
    assert!(statistics.maximum_mean > 0.0);

    let mut parameter = LimiterParameter::decode(&[0; LimiterParameter::SIZE]).unwrap();
    parameter.channel_count = 6;
    parameter.threshold = 0.001;
    parameter.input_gain = 1.0;
    parameter.output_gain = 1.0;
    parameter.attack_coefficient = 0.5;
    parameter.release_coefficient = 0.01;
    parameter.delay_sample_count_min = 240;
    parameter.delay_sample_count_max = 480;
    parameter.statistics_reset = true;
    let mut state = LimiterState::default();
    state.prepare(&parameter).unwrap();
    let mut statistics = LimiterStatistics::default();
    let (result, allocations) = counted(|| {
        [0, 2, 0, 2].into_iter().try_for_each(|status| {
            parameter.status = status;
            let mut buffers = buffers(&mut samples, SAMPLES, 6);
            state.process(&parameter, true, Some(&mut statistics), &mut buffers)
        })
    });
    result.unwrap();
    assert_eq!(allocations, 0);
    assert!(statistics.compression_gain_min[5] < 1.0);
}

/// An initialization without prepared storage faults without allocating and
/// keeps the previous state; a line above the cap is never prepared.
#[test]
fn unprepared_initialization_faults_without_allocating() {
    const SAMPLES: usize = 240;
    let mut samples = vec![1000.0f32; 4 * SAMPLES];
    let mut parameter = LimiterParameter::decode(&[0; LimiterParameter::SIZE]).unwrap();
    parameter.channel_count = 2;
    parameter.threshold = 0.01;
    parameter.input_gain = 1.0;
    parameter.output_gain = 1.0;
    parameter.attack_coefficient = 0.5;
    parameter.release_coefficient = 0.01;
    parameter.delay_sample_count_min = 16;
    parameter.delay_sample_count_max = 16;
    let mut state = LimiterState::default();
    let mut run = |state: &mut LimiterState, parameter: &LimiterParameter| {
        counted(|| {
            state.process(
                parameter,
                true,
                None,
                &mut buffers(&mut samples, SAMPLES, 2),
            )
        })
    };
    let (result, allocations) = run(&mut state, &parameter);
    assert!(matches!(
        result,
        Err(RenderFault::IndexRange("limiter unprepared delay memory"))
    ));
    assert_eq!(allocations, 0);
    assert!(!state.is_initialized());

    state.prepare(&parameter).unwrap();
    run(&mut state, &parameter).0.unwrap();
    let previous = state.clone();
    parameter.delay_sample_count_max = 64;
    let (result, allocations) = run(&mut state, &parameter);
    assert!(matches!(
        result,
        Err(RenderFault::IndexRange("limiter unprepared delay memory"))
    ));
    assert_eq!(allocations, 0);
    assert_eq!(state, previous);

    parameter.delay_sample_count_max = (limiter::LIMITER_DELAY_SAMPLES_MAX / 2 + 1) as i32;
    let (result, allocations) = counted(|| state.prepare(&parameter));
    assert!(matches!(
        result,
        Err(RenderFault::EffectMemory(EffectMemoryLimit::Cap))
    ));
    assert_eq!(allocations, 0);
    let (result, _) = run(&mut state, &parameter);
    assert!(matches!(
        result,
        Err(RenderFault::EffectMemory(EffectMemoryLimit::Cap))
    ));
    assert_eq!(state, previous);
}

/// A buffer past the mix buffers still applies the status, then skips the samples.
#[test]
fn unfit_buffers_apply_the_status_and_skip_samples() {
    const SAMPLES: usize = 16;
    let mut samples = vec![1000.0f32; 2 * SAMPLES];
    let mut parameter = LimiterParameter::decode(&[0; LimiterParameter::SIZE]).unwrap();
    parameter.channel_count = 1;
    parameter.delay_sample_count_min = 4;
    parameter.delay_sample_count_max = 4;
    parameter.statistics_reset = true;
    let mut state = LimiterState::default();
    state.prepare(&parameter).unwrap();
    let mut statistics = LimiterStatistics {
        input_max: [5.0; CHANNEL_MAX],
        compression_gain_min: [0.5; CHANNEL_MAX],
    };
    let mut buffers = buffers(&mut samples, SAMPLES, 1);
    buffers.outputs[0] = usize::MAX;
    state
        .process(&parameter, true, Some(&mut statistics), &mut buffers)
        .unwrap();
    assert!(state.is_initialized());
    assert_eq!(statistics.input_max, [0.0; CHANNEL_MAX]);
    assert!(samples.iter().all(|&s| s == 1000.0));
}
