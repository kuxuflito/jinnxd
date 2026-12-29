//! Replays the recorded delay and reverb commands through the delay and
//! reverb states. Each quantum refills twelve mix buffers from the trace seed,
//! prepares the state for the quantum's parameter as an update would, then
//! processes it with allocation counting enabled.
use super::delay_line::DelayLine;
use super::test_alloc::counted;
use super::*;
use base64ct::{Base64, Encoding};
use serde_json::Value;

const BUFFERS: usize = 12;
const SPECIALS: [u32; 10] = [
    0x7FC00000, 0x7F800000, 0xFF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x00000001, 0x80012345, 0x80000000,
    0x60AD78EC, 0x7FC12345,
];

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// The recording's buffer fill for one sample.
fn sample(fill: u64, seed: u64, quantum: usize, buffer: usize, index: usize) -> f32 {
    let key = ((quantum as u64) << 24) | ((buffer as u64) << 16) | index as u64;
    let r = mix(seed ^ mix(key));
    let pcm = ((r >> 48) as i32 - 32768) as f32;
    match fill {
        0 => pcm,
        1 => ((r >> 40) as i64 - (1 << 23)) as f32 / 256.0,
        2 if r & 15 == 0 => f32::from_bits(SPECIALS[((r >> 4) % 10) as usize]),
        2 => pcm,
        _ if r & 7 == 0 => pcm,
        _ => 0.0,
    }
}

fn decode(value: &Value) -> Vec<u8> {
    Base64::decode_vec(value.as_str().unwrap()).unwrap()
}

fn floats(value: &Value) -> Vec<u32> {
    decode(value)
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

/// NaNs the corpus can produce, ignoring the sign: the default NaN and the
/// fill's payload NaN.
fn known_nan(bits: u32) -> bool {
    matches!(bits & 0x7FFF_FFFF, 0x7FC0_0000 | 0x7FC1_2345)
}

fn same_float(actual: f32, expected: u32) -> bool {
    // When two NaNs meet, x86 keeps the first operand's, and a compiler may
    // commute the operands; negation flips a NaN's sign. Differences from the
    // recording are limited to such NaNs.
    actual.to_bits() == expected || (known_nan(actual.to_bits()) && known_nan(expected))
}

/// The exception name the recording stores for each fault.
fn recorded_exception(fault: &RenderFault) -> &'static str {
    match fault {
        RenderFault::MissingEffectState("delay state" | "reverb state") => "NullReferenceException",
        RenderFault::IndexRange("delay line" | "delay line tap" | "reverb early mode") => {
            "IndexOutOfRangeException"
        }
        RenderFault::IndexRange("reverb late mode") => "ArgumentOutOfRangeException",
        other => panic!("fault without a recorded exception: {other:?}"),
    }
}

fn bits(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|bits| bits.as_u64().unwrap() as u32)
        .collect()
}

fn compare_floats(context: &str, actual: &[f32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            same_float(actual, expected),
            "{context}[{i}]: {:#010x} != {expected:#010x}",
            actual.to_bits()
        );
    }
}

fn line_scalars(line: &DelayLine) -> [u64; 6] {
    [
        line.sample_rate,
        line.position,
        line.wrap,
        line.delay,
        line.delay_max,
        line.samples.len() as u32,
    ]
    .map(u64::from)
}

fn compare_lines(context: &str, lines: &[&DelayLine], expected: &Value) {
    let expected = expected.as_array().unwrap();
    assert_eq!(lines.len(), expected.len(), "{context}: line count");
    for (i, (line, expected)) in lines.iter().zip(expected).enumerate() {
        let expected: Vec<u64> = expected
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            line_scalars(line).as_slice(),
            expected,
            "{context}: line {i}"
        );
    }
}

enum Effect {
    Delay(Box<DelayState>),
    Reverb(Box<ReverbState>),
}

impl Effect {
    fn lines(&self) -> Vec<&DelayLine> {
        match self {
            Effect::Delay(state) => state.lines[..state.line_count].iter().collect(),
            Effect::Reverb(state) if state.initialized => state
                .fdn
                .iter()
                .chain(state.decay.iter().map(|decay| &decay.line))
                .chain([&state.pre_delay, &state.front_center])
                .collect(),
            _ => Vec::new(),
        }
    }

    fn compare(&self, context: &str, expected: &Value) {
        let lines = self.lines();
        if expected["lines"].is_null() {
            assert!(lines.is_empty(), "{context}: state is initialized");
        } else {
            compare_lines(context, &lines, &expected["lines"]);
        }
        match self {
            Effect::Delay(state) => {
                if !expected["lowPass"].is_null() {
                    compare_floats(
                        &format!("{context} low pass"),
                        &state.low_pass[..state.line_count],
                        &bits(&expected["lowPass"]),
                    );
                }
                let gains = [
                    state.feedback_gain,
                    state.feedback_base_gain,
                    state.feedback_cross_gain,
                    state.low_pass_feedback_gain,
                    state.low_pass_base_gain,
                ];
                compare_floats(
                    &format!("{context} gains"),
                    &gains,
                    &bits(&expected["gains"]),
                );
            }
            Effect::Reverb(state) if state.initialized => {
                let rates = state.decay.each_ref().map(|decay| decay.decay_rate);
                compare_floats(
                    &format!("{context} decay rates"),
                    &rates,
                    &bits(&expected["decayRates"]),
                );
                let early: Vec<u32> = bits(&expected["earlyDelay"]);
                assert_eq!(
                    state.early_delay.as_slice(),
                    early,
                    "{context}: early delays"
                );
                compare_floats(
                    &format!("{context} early gains"),
                    &state.early_gain,
                    &bits(&expected["earlyGain"]),
                );
                assert_eq!(
                    u64::from(state.late_pre_delay),
                    expected["latePreDelay"].as_u64().unwrap(),
                    "{context}: late pre-delay"
                );
                compare_floats(
                    &format!("{context} direct gains"),
                    &state.high_frequency_direct_gain,
                    &bits(&expected["direct"]),
                );
                compare_floats(
                    &format!("{context} previous gains"),
                    &state.high_frequency_previous_gain,
                    &bits(&expected["previousGain"]),
                );
                compare_floats(
                    &format!("{context} previous outputs"),
                    &state.previous_feedback,
                    &bits(&expected["previous"]),
                );
            }
            _ => {}
        }
    }
}

#[derive(Debug, Default)]
struct Summary {
    traces: usize,
    quanta: usize,
    faults: usize,
    disabled: usize,
    reinitializations: usize,
    compared_samples: usize,
    nan_samples: usize,
    /// NaN samples whose payload or sign differs from the recording.
    nan_payload_differences: usize,
    /// Traces that stop at a memory cap fault where the recording keeps
    /// processing.
    capped_traces: usize,
    line_samples: usize,
}

fn replay_trace(record: &Value, summary: &mut Summary) {
    let name = record["trace"].as_str().unwrap();
    let sample_count = record["sampleCount"].as_u64().unwrap() as usize;
    let buffer_offset = record["bufferOffset"].as_u64().unwrap() as u32;
    let new_mapping = record["newMapping"].as_bool().unwrap();
    let long_pre_delay = record["longPreDelay"].as_bool().unwrap();
    let fill = record["fill"].as_u64().unwrap();
    let seed = record["seed"].as_u64().unwrap();
    let mut effect = match record["effect"].as_str().unwrap() {
        "delay" => Effect::Delay(Box::default()),
        _ => Effect::Reverb(Box::default()),
    };
    let mut samples = vec![0.0f32; BUFFERS * sample_count];
    for (q, quantum) in record["quanta"].as_array().unwrap().iter().enumerate() {
        let context = format!("{name} quantum {q}");
        for (i, sample_value) in samples.iter_mut().enumerate() {
            *sample_value = sample(fill, seed, q, i / sample_count, i % sample_count);
        }
        let before = samples.clone();
        let bytes = decode(&quantum["parameter"]);
        let enabled = quantum["enabled"].as_bool().unwrap();
        let expected_inputs = bits(&quantum["inputs"]);
        let expected_outputs = bits(&quantum["outputs"]);
        let offsets =
            |indices: [u16; CHANNEL_MAX]| indices.map(|index| usize::from(index) * sample_count);
        let (result, allocations) = match &mut effect {
            Effect::Delay(state) => {
                let parameter = DelayParameter::decode(&bytes).unwrap();
                if parameter.status == STATUS_INVALID && enabled {
                    summary.reinitializations += 1;
                }
                let (inputs, outputs) = parameter.buffer_indices(buffer_offset, new_mapping);
                compare_indices(
                    &context,
                    &inputs,
                    &outputs,
                    &expected_inputs,
                    &expected_outputs,
                );
                // A cap fault here recurs when the command creates the state.
                let _ = state.prepare(&parameter);
                let mut buffers = EffectBuffers {
                    samples: &mut samples,
                    sample_count,
                    inputs: offsets(inputs),
                    outputs: offsets(outputs),
                };
                counted(|| state.process(&parameter, enabled, &mut buffers))
            }
            Effect::Reverb(state) => {
                let parameter = ReverbParameter::decode(&bytes).unwrap();
                if parameter.status == STATUS_INVALID && enabled {
                    summary.reinitializations += 1;
                }
                let (inputs, outputs) = parameter.buffer_indices(buffer_offset, new_mapping);
                compare_indices(
                    &context,
                    &inputs,
                    &outputs,
                    &expected_inputs,
                    &expected_outputs,
                );
                let _ = state.prepare(&parameter, long_pre_delay);
                let mut buffers = EffectBuffers {
                    samples: &mut samples,
                    sample_count,
                    inputs: offsets(inputs),
                    outputs: offsets(outputs),
                };
                counted(|| state.process(&parameter, enabled, long_pre_delay, &mut buffers))
            }
        };
        assert_eq!(allocations, 0, "{context}: processing allocated");
        let fault = quantum["fault"].as_str();
        if let Err(RenderFault::EffectMemory(EffectMemoryLimit::Cap)) = result {
            // Where the recording failed to allocate too, the cap fault stands
            // for that failure and the state is kept; otherwise the recording
            // processed past the cap, so the trace stops here.
            if !matches!(fault, Some("OverflowException" | "OutOfMemoryException")) {
                summary.capped_traces += 1;
                return;
            }
        } else {
            assert_eq!(
                result.as_ref().err().map(recorded_exception),
                fault,
                "{context}: {result:?}"
            );
        }
        summary.faults += usize::from(fault.is_some());
        summary.disabled += usize::from(!enabled);
        summary.quanta += 1;

        let mut expected: Vec<u32> = before.iter().map(|value| value.to_bits()).collect();
        for changed in quantum["changed"].as_array().unwrap() {
            let buffer = changed[0].as_u64().unwrap() as usize;
            let start = buffer * sample_count;
            expected[start..start + sample_count].copy_from_slice(&floats(&changed[1]));
        }
        compare_floats(&format!("{context} buffers"), &samples, &expected);
        summary.compared_samples += samples.len();
        summary.nan_samples += samples.iter().filter(|value| value.is_nan()).count();
        summary.nan_payload_differences += samples
            .iter()
            .zip(&expected)
            .filter(|&(value, &bits)| value.to_bits() != bits)
            .count();
        effect.compare(&context, &quantum["state"]);
    }
    if let Some(contents) = record["contents"].as_array() {
        let lines = effect.lines();
        assert_eq!(lines.len(), contents.len(), "{name}: line contents");
        for (i, (line, expected)) in lines.iter().zip(contents).enumerate() {
            compare_floats(
                &format!("{name} line {i}"),
                &line.samples,
                &floats(expected),
            );
            summary.line_samples += line.samples.len();
        }
    }
    summary.traces += 1;
}

fn compare_indices(
    context: &str,
    inputs: &[u16],
    outputs: &[u16],
    expected_inputs: &[u32],
    expected_outputs: &[u32],
) {
    let channels = expected_inputs.len();
    let widen = |indices: &[u16]| {
        indices[..channels]
            .iter()
            .map(|&index| u32::from(index))
            .collect::<Vec<_>>()
    };
    assert_eq!(widen(inputs), expected_inputs, "{context}: input indices");
    assert_eq!(
        widen(outputs),
        expected_outputs,
        "{context}: output indices"
    );
}

fn check_layout(record: &Value) {
    assert_eq!(record["delay"].as_u64(), Some(DelayParameter::SIZE as u64));
    assert_eq!(
        record["reverb"].as_u64(),
        Some(ReverbParameter::SIZE as u64)
    );
    let delay: Vec<u32> = bits(&record["delayOffsets"]);
    assert_eq!(delay, [14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52]);
    let reverb: Vec<u32> = bits(&record["reverbOffsets"]);
    assert_eq!(
        reverb,
        [14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]
    );
}

fn replay(records: &str) -> Summary {
    let mut summary = Summary::default();
    for line in records.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        match record["kind"].as_str().unwrap() {
            "effect-layout" => check_layout(&record),
            _ => replay_trace(&record, &mut summary),
        }
    }
    summary
}

#[test]
fn delay_and_reverb_match_the_recording() {
    let summary = replay(include_str!(
        "../../../../../tests/fixtures/audio-renderer-effect-dsp.jsonl"
    ));
    println!("{summary:?}");
    assert!(summary.traces >= 25, "{summary:?}");
    assert!(summary.faults > 10, "{summary:?}");
    assert!(summary.nan_samples > 0, "{summary:?}");
    assert!(summary.capped_traces > 0, "{summary:?}");
}

#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_effect_dsp_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-effect-dsp-full.jsonl"
    );
    let summary = replay(&std::fs::read_to_string(path).unwrap());
    println!("{summary:?}");
    assert!(summary.traces > 300, "{summary:?}");
    assert!(summary.quanta > 10_000, "{summary:?}");
}

#[track_caller]
fn assert_capped(result: Result<(), RenderFault>) {
    assert!(
        matches!(
            result,
            Err(RenderFault::EffectMemory(EffectMemoryLimit::Cap))
        ),
        "{result:?} is not the memory cap"
    );
}

fn assert_fault(result: Result<(), RenderFault>, label: &str) {
    assert!(
        matches!(&result, Err(RenderFault::IndexRange(actual)) if *actual == label),
        "{result:?} is not {label}"
    );
}

fn six_buffers(samples: &mut [f32]) -> EffectBuffers<'_> {
    let starts = [0, 240, 480, 720, 960, 1200];
    EffectBuffers {
        samples,
        sample_count: 240,
        inputs: starts,
        outputs: starts,
    }
}

fn reserved<'a>(lines: impl IntoIterator<Item = &'a DelayLine>) -> usize {
    lines.into_iter().map(|line| line.samples.capacity()).sum()
}

fn reverb_lines(state: &ReverbState) -> impl Iterator<Item = &DelayLine> {
    state
        .fdn
        .iter()
        .chain(state.decay.iter().map(|decay| &decay.line))
        .chain([&state.pre_delay, &state.front_center])
}

#[test]
fn reverb_sample_rates_above_the_cap_fault_without_reserving() {
    // -1 reads as 262,144 samples per millisecond: about 1 GB of lines without
    // the cap.
    let mut parameter = ReverbParameter {
        channel_count_max: 6,
        channel_count: 6,
        sample_rate: -1,
        decay_time: 1 << 14,
        ..Default::default()
    };
    let mut state = Box::<ReverbState>::default();
    let mut samples = vec![0.0f32; 240 * 6];
    let (result, allocations) = counted(|| state.prepare(&parameter, true));
    assert_capped(result);
    assert_eq!(allocations, 0);
    let (result, allocations) =
        counted(|| state.process(&parameter, true, true, &mut six_buffers(&mut samples)));
    assert_capped(result);
    assert_eq!(allocations, 0);
    assert!(!state.initialized);
    assert_eq!(reserved(reverb_lines(&state)), 0);

    parameter.sample_rate = 193 << 14;
    assert_capped(state.prepare(&parameter, true));
    parameter.sample_rate = (192 << 14) + 16383;
    state.prepare(&parameter, true).unwrap();
    state
        .process(&parameter, true, true, &mut six_buffers(&mut samples))
        .unwrap();
    assert_eq!(state.pre_delay.delay_max, 192 * 350);
}

#[test]
fn delay_lines_above_the_caps_fault_without_reserving() {
    let mut samples = vec![0.0f32; 240 * 6];
    let fast = DelayParameter {
        channel_count_max: 6,
        channel_count: 6,
        sample_rate: u32::MAX,
        delay_time_max: 1_000_000,
        delay_time: 10,
        ..Default::default()
    };
    let long = DelayParameter {
        sample_rate: 48_000 << 14,
        delay_time_max: 4001,
        ..fast
    };
    for parameter in [fast, long] {
        let mut state = Box::<DelayState>::default();
        let (result, allocations) = counted(|| state.prepare(&parameter));
        assert_capped(result);
        assert_eq!(allocations, 0);
        let (result, allocations) =
            counted(|| state.process(&parameter, true, &mut six_buffers(&mut samples)));
        assert_capped(result);
        assert_eq!(allocations, 0);
        assert_eq!(state.line_count, 0);
        assert_eq!(reserved(&state.lines), 0);
    }
    // One second at 192 kHz is the largest line.
    let largest = DelayParameter {
        sample_rate: 192_999 << 14,
        delay_time_max: 1000,
        ..fast
    };
    let mut state = Box::<DelayState>::default();
    state.prepare(&largest).unwrap();
    state
        .process(&largest, true, &mut six_buffers(&mut samples))
        .unwrap();
    assert_eq!(state.lines[5].delay_max, DELAY_SAMPLES_MAX);
}

#[test]
fn unprepared_storage_faults_without_allocation_or_state_change() {
    let small = DelayParameter {
        channel_count_max: 6,
        channel_count: 2,
        sample_rate: 48_000 << 14,
        delay_time_max: 10,
        delay_time: 5,
        in_gain: 1 << 14,
        out_gain: 1 << 14,
        ..Default::default()
    };
    let larger = DelayParameter {
        delay_time_max: 20,
        ..small
    };
    let mut samples = vec![1.0f32; 240 * 6];
    let mut state = Box::<DelayState>::default();
    let (result, allocations) =
        counted(|| state.process(&small, true, &mut six_buffers(&mut samples)));
    assert_fault(result, "delay unprepared memory");
    assert_eq!(allocations, 0);
    assert_eq!(state.line_count, 0);

    state.prepare(&small).unwrap();
    state
        .process(&small, true, &mut six_buffers(&mut samples))
        .unwrap();
    let position = state.lines[0].position;
    let (result, allocations) =
        counted(|| state.process(&larger, true, &mut six_buffers(&mut samples)));
    assert_fault(result, "delay unprepared memory");
    assert_eq!(allocations, 0);
    assert_eq!(state.lines[0].delay_max, 480);
    assert_eq!(state.lines[0].position, position);

    let reverb = ReverbParameter {
        channel_count_max: 6,
        channel_count: 2,
        sample_rate: 48 << 14,
        decay_time: 1 << 14,
        ..Default::default()
    };
    let mut state = Box::<ReverbState>::default();
    let (result, allocations) =
        counted(|| state.process(&reverb, true, false, &mut six_buffers(&mut samples)));
    assert_fault(result, "reverb unprepared memory");
    assert_eq!(allocations, 0);
    assert!(!state.initialized);
}

#[test]
fn a_skipped_quantum_still_applies_the_status() {
    let delay = DelayParameter {
        channel_count_max: 6,
        channel_count: 2,
        sample_rate: 48_000 << 14,
        delay_time_max: 10,
        delay_time: 5,
        ..Default::default()
    };
    let reverb = ReverbParameter {
        channel_count_max: 6,
        channel_count: 2,
        sample_rate: 48 << 14,
        decay_time: 1 << 14,
        ..Default::default()
    };
    let mut samples = vec![1.0f32; 240 * 6];
    let mut buffers = six_buffers(&mut samples);
    buffers.outputs[1] = usize::MAX;
    let mut delay_state = Box::<DelayState>::default();
    delay_state.prepare(&delay).unwrap();
    delay_state.process(&delay, true, &mut buffers).unwrap();
    assert_eq!(delay_state.line_count, 2);
    let mut reverb_state = Box::<ReverbState>::default();
    reverb_state.prepare(&reverb, false).unwrap();
    reverb_state
        .process(&reverb, true, false, &mut buffers)
        .unwrap();
    assert!(reverb_state.initialized);
    // An invalid status still faults.
    let bad_mode = ReverbParameter {
        early_mode: 5,
        ..reverb
    };
    assert_fault(
        reverb_state.process(&bad_mode, true, false, &mut buffers),
        "reverb early mode",
    );
    assert!(samples.iter().all(|&sample| sample == 1.0));
}
