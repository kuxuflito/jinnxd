//! Replays the recorded 3D reverb commands: buffer indices, state construction
//! and parameter updates, processed samples and faults.
//! Each quantum prepares the state for its parameter as an update would, then
//! processes it with allocation counting enabled.
use super::*;
use crate::renderer::EffectMemoryLimit;
use crate::renderer::effect_dsp::EffectBuffers;
use crate::renderer::effect_dsp::test_alloc::counted;
use base64ct::{Base64, Encoding};
use serde_json::Value;

/// The recording's SplitMix64 sample generator.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn fill(samples: &mut [f32], seed: u64, quantum: usize, record: &Value, sample_count: usize) {
    match record["fill"].as_str().unwrap() {
        "noise" => {
            let mut rng = Rng(seed.wrapping_mul(1_000_003).wrapping_add(quantum as u64));
            for sample in samples.iter_mut() {
                *sample = ((rng.next() >> 40) as i32 - (1 << 23)) as f32 / 256.0;
            }
        }
        "silence" => samples.fill(0.0),
        "keep" => {}
        other => panic!("unknown fill {other}"),
    }
    for special in record["specials"].as_array().unwrap() {
        let value = |i: usize| special[i].as_u64().unwrap() as usize;
        samples[value(0) * sample_count + value(1)] = f32::from_bits(value(2) as u32);
    }
}

fn same_float(actual: f32, expected: u32) -> bool {
    // Which NaN survives depends on operand order in both compilers; on x86
    // the default NaNs of both differ only in the sign bit.
    actual.to_bits() == expected
        || (actual.is_nan()
            && f32::from_bits(expected).is_nan()
            && actual.to_bits() ^ expected == 0x8000_0000)
}

/// One state word: floats compare under the NaN rule, integers exactly.
#[derive(Clone, Copy)]
enum Word {
    Float(f32),
    Int(u32),
}

fn snapshot_words(snapshot: &Reverb3dSnapshot) -> Vec<Word> {
    let mut words = vec![Word::Float(snapshot.dry_gain)];
    words.extend(snapshot.early_delay_time.map(Word::Int));
    words.extend([
        Word::Float(snapshot.previous_pre_delay_gain),
        Word::Float(snapshot.target_pre_delay_gain),
        Word::Float(snapshot.early_reflections_gain),
        Word::Float(snapshot.late_reverb_gain),
        Word::Int(snapshot.reflection_delay_time),
        Word::Float(snapshot.echo_late_reverb_decay),
    ]);
    for gains in [
        snapshot.decay_direct_fdn_gain,
        snapshot.decay_current_fdn_gain,
        snapshot.decay_current_output_gain,
    ] {
        words.extend(gains.map(Word::Float));
    }
    words.extend(snapshot.fdn_delay.map(Word::Int));
    words.extend(snapshot.sample_count_max.map(Word::Int));
    words
}

fn same_words(context: &str, actual: &[Word], expected: &Value) {
    let expected: Vec<u32> = expected
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        let same = match actual {
            Word::Float(value) => same_float(value, expected),
            Word::Int(value) => value == expected,
        };
        assert!(same, "{context}: word {i}, recorded {expected:#x}");
    }
}

#[derive(Debug, Default)]
struct Summary {
    traces: usize,
    quanta: usize,
    processed: usize,
    copied: usize,
    compared_samples: usize,
    nan_samples: usize,
    nan_payload_differences: usize,
    snapshots: usize,
    tap_faults: usize,
    missing_state_faults: usize,
    channels: [usize; 7],
}

fn replay(records: &str) -> Summary {
    let mut summary = Summary::default();
    for line in records.lines() {
        let trace: Value = serde_json::from_str(line).unwrap();
        let name = trace["name"].as_str().unwrap();
        let sample_count = trace["sampleCount"].as_u64().unwrap() as usize;
        let buffer_count = trace["bufferCount"].as_u64().unwrap() as usize;
        let buffer_offset = trace["bufferOffset"].as_u64().unwrap() as u32;
        let new_mapping = trace["newMapping"].as_bool().unwrap();
        let seed: u64 = trace["seed"].as_str().unwrap().parse().unwrap();
        let mut samples = vec![0.0f32; buffer_count * sample_count];
        let mut state = Reverb3dState::default();
        summary.traces += 1;
        for (q, record) in trace["quanta"].as_array().unwrap().iter().enumerate() {
            let context = format!("{name} quantum {q}");
            summary.quanta += 1;
            fill(&mut samples, seed, q, record, sample_count);
            let bytes = Base64::decode_vec(record["parameter"].as_str().unwrap()).unwrap();
            assert_eq!(bytes.len(), Reverb3dParameter::SIZE, "{context}");
            let parameter = Reverb3dParameter::decode(&bytes).unwrap();
            let enabled = record["enabled"].as_bool().unwrap();
            let channels = usize::from(parameter.channel_count);
            let (inputs, outputs) = parameter.buffer_indices(buffer_offset, new_mapping);
            for (key, indices) in [("inputs", &inputs), ("outputs", &outputs)] {
                let expected: Vec<u16> = record[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|index| index.as_u64().unwrap() as u16)
                    .collect();
                assert_eq!(&indices[..channels], &expected[..], "{context}: {key}");
            }

            state.prepare(&parameter).unwrap();
            let mut buffers = EffectBuffers {
                samples: &mut samples,
                sample_count,
                inputs: inputs.map(|index| usize::from(index) * sample_count),
                outputs: outputs.map(|index| usize::from(index) * sample_count),
            };
            let (result, allocations) =
                counted(|| state.process(&parameter, enabled, &mut buffers));
            assert_eq!(allocations, 0, "{context}: processing allocated");

            let expected = record["exception"].as_str();
            match (&result, expected) {
                (Ok(()), None) => {}
                (
                    Err(RenderFault::IndexRange("reverb 3d pre-delay")),
                    Some("IndexOutOfRangeException"),
                ) => summary.tap_faults += 1,
                (
                    Err(RenderFault::MissingEffectState("reverb 3d state")),
                    Some("NullReferenceException"),
                ) => summary.missing_state_faults += 1,
                _ => panic!("{context}: result {result:?}, recorded {expected:?}"),
            }
            if enabled && parameter.is_channel_count_valid() {
                summary.processed += 1;
            } else {
                summary.copied += 1;
            }
            summary.channels[channels] += 1;

            if record["snapshot"].is_null() {
                assert!(
                    state.is_initialized() != record["dynamic"].is_null(),
                    "{context}: state presence"
                );
            } else {
                assert!(state.is_initialized(), "{context}: no state");
                same_words(
                    &context,
                    &snapshot_words(&state.snapshot()),
                    &record["snapshot"],
                );
                summary.snapshots += 1;
            }
            if state.is_initialized() {
                let snapshot = state.snapshot();
                let mut words = vec![Word::Float(snapshot.previous_pre_delay_value)];
                words.extend(snapshot.previous_feedback_output_decayed.map(Word::Float));
                same_words(&format!("{context} dynamic"), &words, &record["dynamic"]);
            }

            let expected = Base64::decode_vec(record["samples"].as_str().unwrap()).unwrap();
            let buffers = record["buffers"].as_array().unwrap();
            assert_eq!(
                expected.len(),
                buffers.len() * sample_count * 4,
                "{context}"
            );
            for (b, buffer) in buffers.iter().enumerate() {
                let start = buffer.as_u64().unwrap() as usize * sample_count;
                for i in 0..sample_count {
                    let offset = (b * sample_count + i) * 4;
                    let bits = u32::from_le_bytes(expected[offset..offset + 4].try_into().unwrap());
                    let actual = samples[start + i];
                    assert!(
                        same_float(actual, bits),
                        "{context}: buffer {buffer} sample {i} is {actual} ({:#x}), recorded {} ({bits:#x})",
                        actual.to_bits(),
                        f32::from_bits(bits)
                    );
                    summary.compared_samples += 1;
                    if actual.is_nan() {
                        summary.nan_samples += 1;
                        if actual.to_bits() != bits {
                            summary.nan_payload_differences += 1;
                        }
                    }
                }
            }
        }
    }
    summary
}

#[test]
fn reverb3d_samples_states_and_faults_match_the_recording() {
    let summary = replay(include_str!(
        "../../../../../tests/fixtures/audio-renderer-reverb3d.jsonl"
    ));
    println!("{summary:?}");
    // Each outcome class must occur so a replay cannot pass by skipping it.
    assert!(summary.processed > 100, "{summary:?}");
    assert!(summary.copied > 5, "{summary:?}");
    assert!(summary.snapshots > 30, "{summary:?}");
    assert!(summary.tap_faults > 0, "{summary:?}");
    assert!(summary.missing_state_faults > 1, "{summary:?}");
    assert!(summary.nan_samples > 0, "{summary:?}");
    for channels in [1, 2, 4, 6] {
        assert!(summary.channels[channels] > 0, "{summary:?}");
    }
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_reverb3d_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-reverb3d-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.traces > 300, "{summary:?}");
    assert!(summary.compared_samples > 1_000_000, "{summary:?}");
    assert!(summary.tap_faults > 0, "{summary:?}");
}

fn parameter(channel_count: u16, status: u8) -> Reverb3dParameter {
    Reverb3dParameter {
        input: [0, 1, 2, 3, 4, 5],
        output: [0, 1, 2, 3, 4, 5],
        channel_count_max: 6,
        channel_count,
        sample_rate: 48000,
        room_hf: -100.0,
        hf_reference: 5000.0,
        decay_time: 1.49,
        hf_decay_ratio: 0.83,
        room_gain: -1000.0,
        reflections_gain: -2602.0,
        reverb_gain: 200.0,
        diffusion: 100.0,
        reflection_delay: 0.007,
        reverb_delay_time: 0.011,
        density: 100.0,
        dry_gain: 0.5,
        status,
    }
}

fn buffers(samples: &mut [f32]) -> EffectBuffers<'_> {
    EffectBuffers {
        samples,
        sample_count: 240,
        inputs: [0, 240, 480, 720, 960, 1200],
        outputs: [0, 240, 480, 720, 960, 1200],
    }
}

#[test]
fn buffers_past_the_samples_skip_only_the_samples() {
    let mut state = Reverb3dState::default();
    let built = parameter(6, STATUS_INVALID);
    state.prepare(&built).unwrap();
    let mut samples = vec![1.0f32; 6 * 240];
    let mut buffers = buffers(&mut samples);
    buffers.outputs[5] = usize::MAX;
    state.process(&built, true, &mut buffers).unwrap();
    // The status still builds the state, as for the other effects.
    assert!(state.is_initialized());
    assert!(samples.iter().all(|&sample| sample == 1.0));
}

#[test]
fn processing_never_allocates_after_prepare() {
    let mut state = Reverb3dState::default();
    let mut samples = vec![0.5f32; 6 * 240];
    for (status, sample_rate, enabled) in [
        (0, 48000, true),
        (2, 48000, true),
        (1, 48000, true),
        (0, 32000, true),
        (0, 48000, true),
        (0, 48000, false),
        (3, 48000, true),
    ] {
        let mut parameter = parameter(6, status);
        parameter.sample_rate = sample_rate;
        state.prepare(&parameter).unwrap();
        let (result, allocations) =
            counted(|| state.process(&parameter, enabled, &mut buffers(&mut samples)));
        result.unwrap();
        assert_eq!(allocations, 0, "status {status} at {sample_rate} Hz");
    }
}

#[test]
fn an_unprepared_build_faults_without_allocating() {
    let mut state = Reverb3dState::default();
    let mut samples = vec![0.5f32; 6 * 240];
    let (result, allocations) = counted(|| {
        state.process(
            &parameter(2, STATUS_INVALID),
            true,
            &mut buffers(&mut samples),
        )
    });
    assert!(
        matches!(
            result,
            Err(RenderFault::IndexRange("reverb 3d unprepared memory"))
        ),
        "{result:?}"
    );
    assert_eq!(allocations, 0);
    assert!(!state.is_initialized());
}

/// A guest rate near `u32::MAX` would need about 18 GB of delay memory.
#[test]
fn sample_rates_above_192_khz_fault_without_reserving() {
    let mut state = Reverb3dState::default();
    let mut samples = vec![0.5f32; 6 * 240];
    let built = parameter(2, STATUS_INVALID);
    state.prepare(&built).unwrap();
    state
        .process(&built, true, &mut buffers(&mut samples))
        .unwrap();
    let before = state.snapshot().sample_count_max;
    for sample_rate in [193_000, u32::MAX] {
        let mut huge = parameter(2, STATUS_INVALID);
        huge.sample_rate = sample_rate;
        let (prepared, allocations) = counted(|| state.prepare(&huge));
        assert!(
            matches!(
                prepared,
                Err(RenderFault::EffectMemory(EffectMemoryLimit::Cap))
            ),
            "{prepared:?}"
        );
        assert_eq!(allocations, 0, "{sample_rate} Hz reserved memory");
        let (result, allocations) =
            counted(|| state.process(&huge, true, &mut buffers(&mut samples)));
        assert!(
            matches!(
                result,
                Err(RenderFault::EffectMemory(EffectMemoryLimit::Cap))
            ),
            "{result:?}"
        );
        assert_eq!(allocations, 0);
        // The previous state is kept.
        assert_eq!(state.snapshot().sample_count_max, before);
    }
    let mut highest = parameter(2, STATUS_INVALID);
    highest.sample_rate = 192_999;
    state.prepare(&highest).unwrap();
    state
        .process(&highest, true, &mut buffers(&mut samples))
        .unwrap();
    assert_eq!(state.snapshot().sample_count_max[12], 192 * 400);
}
