//! Replays the recorded updates, command generation and processing of graphs
//! with delay, reverb, 3D reverb, limiter and compressor effects next to
//! biquad filter and buffer mix effects. Compares update replies with statuses
//! and result states, host faults, every mix buffer sample, each effect's
//! server fields, parameter status and processing state, the DSP result states
//! and a circular buffer sink's output.
use super::super::effect_dsp::test_alloc::counted;
use super::super::effect_dsp::{DelayState, ReverbState};
use super::{EffectState, EffectStates, Effects, Kind, Usage};
use crate::renderer::{EffectMemoryLimit, RenderFault, RendererConfiguration, RendererState};
use crate::test_support::mix_fixture::{WAVE_ADDRESS, decode, sparse, wave};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemoryError};
use serde_json::Value;

/// The recording's pool: the wave, the circular buffer region and the work buffers.
const POOL_SIZE: usize = 0x10000;
const CIRCULAR_REGION: u64 = 0x204000;
const REGION_BYTES: usize = 0x2000;

/// NaN values the corpus produces, ignoring the sign: x86's default NaN and
/// the recording's payload volume.
const KNOWN_NANS: [u32; 2] = [0x7FC0_0000, 0x7FC0_1234];

#[derive(Debug, Default)]
struct Summary {
    traces: usize,
    quanta: usize,
    rejected_updates: usize,
    update_faults: usize,
    generation_faults: usize,
    process_faults: usize,
    compared: usize,
    skipped_quanta: usize,
    /// Auxiliary and capture buffer effects compared after a quantum.
    rings: usize,
    /// Traces ended at a memory cap or budget where the recording continues.
    capped: usize,
    /// Initialized states compared, by type.
    delays: usize,
    reverbs: usize,
    reverbs_3d: usize,
    limiters: usize,
    compressors: usize,
    biquads: usize,
    /// Nonzero DSP result states compared.
    results: usize,
    line_samples: usize,
    regions: usize,
    nan_values: usize,
    nan_payload_differences: usize,
}

/// Bit equality, or two NaNs from the corpus's known values with either sign:
/// which NaN survives when two meet depends on each compiler's operand order.
fn same_float(actual: f32, expected: u32, summary: &mut Summary) -> bool {
    let known = |bits: u32| KNOWN_NANS.contains(&(bits & 0x7FFF_FFFF));
    if actual.to_bits() == expected {
        summary.nan_values += usize::from(actual.is_nan());
        return true;
    }
    if known(actual.to_bits()) && known(expected) {
        summary.nan_values += 1;
        summary.nan_payload_differences += 1;
        return true;
    }
    false
}

fn compare_floats(context: &str, actual: &[f32], expected: &[u32], summary: &mut Summary) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (i, (&value, &bits)) in actual.iter().zip(expected).enumerate() {
        assert!(
            same_float(value, bits, summary),
            "{context}[{i}]: {value} ({:#010x}), recorded {} ({bits:#010x})",
            value.to_bits(),
            f32::from_bits(bits)
        );
    }
}

fn words(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap() as u32)
        .collect()
}

fn float_bytes(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

/// Whether the renderer's fault is the one the recorded exception name stands
/// for.
fn same_fault(name: &str, fault: &RenderFault) -> bool {
    match (name, fault) {
        (
            "NullReferenceException",
            RenderFault::MissingEffectState(
                "delay state" | "reverb state" | "reverb 3d state" | "limiter state",
            ),
        ) => true,
        ("NullReferenceException", _) => false,
        ("IndexOutOfRangeException", RenderFault::IndexRange(_)) => true,
        ("ArgumentOutOfRangeException", RenderFault::IndexRange(_) | RenderFault::InputRange) => {
            true
        }
        (
            "OverflowException",
            RenderFault::Memory(GuestMemoryError::OutOfRange)
            | RenderFault::IndexRange("limiter delay length"),
        ) => true,
        ("NotImplementedException", RenderFault::Unsupported(_)) => true,
        ("DivideByZeroException", RenderFault::DivideByZero(_)) => true,
        _ => false,
    }
}

/// Faults without a recorded counterpart: the host memory caps.
fn capped(fault: &RenderFault) -> bool {
    matches!(fault, RenderFault::EffectMemory(_))
}

fn usage_value(usage: Usage) -> i64 {
    match usage {
        Usage::Invalid => 0,
        Usage::New => 1,
        Usage::Enabled => 2,
        Usage::Disabled => 3,
    }
}

fn compare_lines(
    context: &str,
    lines: &[&super::super::effect_dsp::DelayLine],
    expected: &Value,
    contents: &Value,
    summary: &mut Summary,
) {
    let expected = expected.as_array().unwrap();
    assert_eq!(lines.len(), expected.len(), "{context}: line count");
    for (i, (line, expected)) in lines.iter().zip(expected).enumerate() {
        let actual = [
            line.sample_rate,
            line.position,
            line.wrap,
            line.delay,
            line.delay_max,
            line.samples.len() as u32,
        ];
        assert_eq!(actual.as_slice(), words(expected), "{context}: line {i}");
    }
    if let Some(contents) = contents.as_array() {
        assert_eq!(lines.len(), contents.len(), "{context}: contents");
        for (i, (line, expected)) in lines.iter().zip(contents).enumerate() {
            compare_floats(
                &format!("{context} line {i} samples"),
                &line.samples,
                &float_bytes(&decode(expected)),
                summary,
            );
            summary.line_samples += line.samples.len();
        }
    }
}

fn compare_delay(context: &str, state: &DelayState, expected: &Value, summary: &mut Summary) {
    let snapshot = &expected["state"];
    if snapshot["lines"].is_null() {
        assert_eq!(state.line_count, 0, "{context}: delay created");
        return;
    }
    let lines: Vec<_> = state.lines[..state.line_count].iter().collect();
    compare_lines(
        context,
        &lines,
        &snapshot["lines"],
        &expected["contents"],
        summary,
    );
    compare_floats(
        &format!("{context} low pass"),
        &state.low_pass[..state.line_count],
        &words(&snapshot["lowPass"]),
        summary,
    );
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
        &words(&snapshot["gains"]),
        summary,
    );
    summary.delays += 1;
}

fn compare_reverb(context: &str, state: &ReverbState, expected: &Value, summary: &mut Summary) {
    let snapshot = &expected["state"];
    if snapshot["lines"].is_null() {
        assert!(!state.initialized, "{context}: reverb created");
        return;
    }
    assert!(state.initialized, "{context}: reverb not created");
    let lines: Vec<_> = state
        .fdn
        .iter()
        .chain(state.decay.iter().map(|decay| &decay.line))
        .chain([&state.pre_delay, &state.front_center])
        .collect();
    compare_lines(
        context,
        &lines,
        &snapshot["lines"],
        &expected["contents"],
        summary,
    );
    let rates = state.decay.each_ref().map(|decay| decay.decay_rate);
    compare_floats(
        &format!("{context} decay rates"),
        &rates,
        &words(&snapshot["decayRates"]),
        summary,
    );
    assert_eq!(
        state.early_delay.as_slice(),
        words(&snapshot["earlyDelay"]),
        "{context}: early delays"
    );
    compare_floats(
        &format!("{context} early gains"),
        &state.early_gain,
        &words(&snapshot["earlyGain"]),
        summary,
    );
    assert_eq!(
        i64::from(state.late_pre_delay),
        snapshot["latePreDelay"].as_i64().unwrap(),
        "{context}: late pre-delay"
    );
    compare_floats(
        &format!("{context} direct"),
        &state.high_frequency_direct_gain,
        &words(&snapshot["direct"]),
        summary,
    );
    compare_floats(
        &format!("{context} previous gains"),
        &state.high_frequency_previous_gain,
        &words(&snapshot["previousGain"]),
        summary,
    );
    compare_floats(
        &format!("{context} previous"),
        &state.previous_feedback,
        &words(&snapshot["previous"]),
        summary,
    );
    summary.reverbs += 1;
}

fn compare_state(
    context: &str,
    effects: &Effects,
    states: &EffectStates,
    index: usize,
    expected: &Value,
    summary: &mut Summary,
) {
    let kind = &effects.effects[index].kind;
    let state = &*states.state(index);
    if expected.is_null() {
        assert!(
            matches!(kind, Kind::Base | Kind::BufferMix(_) | Kind::Ring(_)),
            "{context}: the recording keeps no state for {kind:?}"
        );
        summary.rings += usize::from(matches!(kind, Kind::Ring(_)));
        return;
    }
    let context = &format!("{context} effect {index}");
    let status = match kind {
        Kind::Delay(p) => Some(p.status),
        Kind::Reverb(p) => Some(p.status),
        Kind::Reverb3d(p) => Some(p.status),
        Kind::Limiter(p) => Some(p.status),
        Kind::Compressor(p) => Some(p.status),
        _ => None,
    };
    if let Some(status) = status {
        assert_eq!(
            i64::from(status),
            expected["status"].as_i64().unwrap(),
            "{context}: parameter status"
        );
    }
    match (expected["type"].as_str().unwrap(), state) {
        ("biquad", EffectState::Biquad(states)) => {
            let actual: Vec<f32> = states.iter().flatten().copied().collect();
            compare_floats(
                context,
                &actual,
                &float_bytes(&decode(&expected["state"])),
                summary,
            );
            summary.biquads += 1;
        }
        ("delay", EffectState::Delay(state)) => compare_delay(context, state, expected, summary),
        ("reverb", EffectState::Reverb(state)) => compare_reverb(context, state, expected, summary),
        ("reverb3d", EffectState::Reverb3d(state)) => {
            if expected["snapshot"].is_null() {
                assert!(!state.is_initialized(), "{context}: 3D reverb created");
                return;
            }
            assert!(state.is_initialized(), "{context}: 3D reverb not created");
            let s = state.snapshot();
            let floats = |values: &[f32]| {
                values
                    .iter()
                    .map(|v| (v.to_bits(), true))
                    .collect::<Vec<_>>()
            };
            let ints = |values: &[u32]| values.iter().map(|v| (*v, false)).collect::<Vec<_>>();
            let mut actual = floats(&[s.dry_gain]);
            actual.extend(ints(&s.early_delay_time));
            actual.extend(floats(&[
                s.previous_pre_delay_gain,
                s.target_pre_delay_gain,
                s.early_reflections_gain,
                s.late_reverb_gain,
            ]));
            actual.extend(ints(&[s.reflection_delay_time]));
            actual.extend(floats(&[s.echo_late_reverb_decay]));
            actual.extend(floats(&s.decay_direct_fdn_gain));
            actual.extend(floats(&s.decay_current_fdn_gain));
            actual.extend(floats(&s.decay_current_output_gain));
            actual.extend(ints(&s.fdn_delay));
            actual.extend(ints(&s.sample_count_max));
            let expected_words = words(&expected["snapshot"]);
            assert_eq!(
                actual.len(),
                expected_words.len(),
                "{context}: snapshot length"
            );
            for (i, (&(bits, float), &expected)) in actual.iter().zip(&expected_words).enumerate() {
                let same = if float {
                    same_float(f32::from_bits(bits), expected, summary)
                } else {
                    bits == expected
                };
                assert!(
                    same,
                    "{context}: snapshot word {i} {bits:#x}, recorded {expected:#x}"
                );
            }
            let mut dynamic = vec![s.previous_pre_delay_value];
            dynamic.extend(s.previous_feedback_output_decayed);
            compare_floats(
                &format!("{context} dynamic"),
                &dynamic,
                &words(&expected["dynamic"]),
                summary,
            );
            summary.reverbs_3d += 1;
        }
        ("compressor", EffectState::Compressor(state)) => {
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
            compare_floats(context, &actual, &words(&expected["state"]), summary);
            summary.compressors += 1;
        }
        ("limiter", EffectState::Limiter(state)) => {
            let expected = &expected["state"];
            assert_eq!(
                state.is_initialized(),
                !expected.is_null(),
                "{context}: limiter created"
            );
            if expected.is_null() {
                return;
            }
            compare_floats(
                &format!("{context} detector"),
                state.detector_averages(),
                &words(&expected["detector"]),
                summary,
            );
            compare_floats(
                &format!("{context} gain"),
                state.gain_averages(),
                &words(&expected["gain"]),
                summary,
            );
            let positions: Vec<u32> = state.delay_positions().iter().map(|p| *p as u32).collect();
            assert_eq!(
                positions,
                words(&expected["positions"]),
                "{context}: positions"
            );
            assert_eq!(
                state.delay_line().len() as i64,
                expected["length"].as_i64().unwrap(),
                "{context}: delay length"
            );
            if !expected["delay"].is_null() {
                compare_floats(
                    &format!("{context} delay"),
                    state.delay_line(),
                    &float_bytes(&decode(&expected["delay"])),
                    summary,
                );
                summary.line_samples += state.delay_line().len();
            }
            summary.limiters += 1;
        }
        (name, state) => panic!("{context}: recorded {name}, state {state:?}"),
    }
}

enum Ended {
    Fault,
    Capped,
}

fn replay(records: &str) -> Summary {
    let profile = crate::test_support::host_math::profile();
    let mut summary = Summary::default();
    let mut state = None;
    let mut memory = None;
    let mut ended = None;
    for line in records.lines() {
        let mut record: Value = serde_json::from_str(line).unwrap();
        crate::test_support::host_math::select(&mut record, profile);
        let context = format!(
            "trace{} {} REV{} quantum{}",
            record["trace"], record["scenario"], record["revision"], record["quantum"]
        );
        if record["quantum"] == 0 {
            let config = RendererConfiguration::parse(&decode(&record["configuration"])).unwrap();
            state = Some(
                RendererState::new(
                    config,
                    crate::renderer::RendererPlatform::Switch,
                    config.work_buffer_size(),
                )
                .unwrap(),
            );
            let mut mapped =
                GuestAddressSpace::new(GuestBacking::new(POOL_SIZE).unwrap(), 32).unwrap();
            mapped.map(WAVE_ADDRESS, 0, POOL_SIZE as u64).unwrap();
            mapped.write(WAVE_ADDRESS, &wave(&record)).unwrap();
            memory = Some(mapped);
            ended = None;
            summary.traces += 1;
        }
        match ended {
            Some(Ended::Capped) => continue,
            Some(Ended::Fault) => panic!("{context}: record after the recorded fault"),
            None => {}
        }
        summary.quanta += 1;
        let state = state.as_mut().unwrap();
        let memory = memory.as_ref().unwrap();
        match record["control"].as_str() {
            Some("start") => state.start(),
            Some("stop") => state.stop(),
            _ => {}
        }
        let input = sparse(&record["input"]);
        let expected = sparse(&record["output"]);
        let mut output = vec![0x5a; expected.len()];
        let update = state.update(&input, &mut output, &mut []);
        match &update {
            Err(fault) if capped(fault) && record["updateFault"].is_null() => {
                summary.capped += 1;
                ended = Some(Ended::Capped);
                continue;
            }
            _ => {}
        }
        if let Some(fault) = record["updateFault"].as_str() {
            let actual = update.as_ref().err();
            assert!(
                actual.is_some_and(|actual| same_fault(fault, actual)),
                "{context}: expected {fault}, got {update:?}"
            );
            summary.update_faults += 1;
            ended = Some(Ended::Fault);
            continue;
        }
        let result = update.unwrap_or_else(|error| panic!("{context}: {error}"));
        summary.rejected_updates += usize::from(result != 0);
        assert_eq!(
            result,
            record["result"].as_u64().unwrap() as u32,
            "{context}"
        );
        let mismatch = output.iter().zip(&expected).position(|(a, b)| a != b);
        assert!(mismatch.is_none(), "{context}: update byte {mismatch:?}");

        let (render, allocations) = counted(|| state.render_quantum(memory).map(|_| ()));
        if let Some(fault) = record["generationFault"].as_str() {
            let actual = render.as_ref().err();
            assert!(
                actual.is_some_and(|actual| same_fault(fault, actual)),
                "{context}: expected {fault}, got {render:?}"
            );
            summary.generation_faults += 1;
            ended = Some(Ended::Fault);
            continue;
        }
        assert_eq!(allocations, 0, "{context}: quantum allocated");
        summary.skipped_quanta += usize::from(record["skipped"].as_u64().unwrap() > 0);
        if let Some(fault) = record["processFault"].as_str() {
            let actual = render.as_ref().err();
            assert!(
                actual.is_some_and(|actual| same_fault(fault, actual)),
                "{context}: expected {fault}, got {render:?}"
            );
            summary.process_faults += 1;
        } else {
            render.unwrap_or_else(|error| panic!("{context}: {error}"));
            compare_floats(
                &format!("{context} samples"),
                state.mix_buffers(),
                &float_bytes(&sparse(&record["samples"])),
                &mut summary,
            );
            summary.compared += 1;
        }

        let effects = state.effects();
        let states = state.effect_states();
        for (index, server) in record["server"].as_array().unwrap().iter().enumerate() {
            let effect = &effects.effects[index];
            let server = server.as_array().unwrap();
            let context = format!("{context} effect {index}");
            assert_eq!(
                i64::from(effect.kind.type_id()),
                server[0].as_i64().unwrap(),
                "{context}: type"
            );
            assert_eq!(
                usage_value(effect.usage),
                server[1].as_i64().unwrap(),
                "{context}: usage"
            );
            assert_eq!(
                effect.enabled,
                server[2].as_bool().unwrap(),
                "{context}: enabled"
            );
            assert_eq!(
                i64::from(effect.mix_id),
                server[3].as_i64().unwrap(),
                "{context}: mix"
            );
            assert_eq!(
                i64::from(effect.processing_order),
                server[4].as_i64().unwrap(),
                "{context}: order"
            );
            assert_eq!(
                effect.buffer_unmapped,
                server[5].as_bool().unwrap(),
                "{context}: unmapped"
            );
        }
        for (index, expected) in record["effects"].as_array().unwrap().iter().enumerate() {
            compare_state(&context, effects, states, index, expected, &mut summary);
        }
        if let Some(results) = record["results"].as_array() {
            assert_eq!(
                results.len(),
                states.results().len(),
                "{context}: result states"
            );
            for (index, (actual, expected)) in states.results().iter().zip(results).enumerate() {
                let expected = if expected.is_null() {
                    vec![0; actual.len()]
                } else {
                    summary.results += 1;
                    decode(expected)
                };
                compare_floats(
                    &format!("{context} effect {index} result state"),
                    &float_bytes(actual)
                        .into_iter()
                        .map(f32::from_bits)
                        .collect::<Vec<_>>(),
                    &float_bytes(&expected),
                    &mut summary,
                );
            }
        } else {
            assert!(
                states.results().is_empty(),
                "{context}: result states before REV9"
            );
        }
        if !record["memory"].is_null() {
            let mut guest = vec![0; REGION_BYTES];
            memory.read(CIRCULAR_REGION, &mut guest).unwrap();
            assert_eq!(
                guest,
                sparse(&record["memory"]),
                "{context}: circular buffer"
            );
            summary.regions += 1;
        }
    }
    summary
}

#[test]
fn wired_effect_replies_states_and_samples_match_the_recording() {
    let summary = replay(include_str!(
        "../../../../tests/fixtures/audio-renderer-effects-wired.jsonl"
    ));
    println!("{summary:?}");
    // Each outcome class must occur so a replay cannot pass by skipping it.
    assert!(summary.compared > 100, "{summary:?}");
    assert!(summary.update_faults > 0, "{summary:?}");
    assert!(summary.process_faults > 0, "{summary:?}");
    assert!(summary.rings > 0, "{summary:?}");
    assert!(summary.skipped_quanta > 0, "{summary:?}");
    assert!(summary.delays > 20, "{summary:?}");
    assert!(summary.reverbs > 20, "{summary:?}");
    assert!(summary.reverbs_3d > 10, "{summary:?}");
    assert!(summary.limiters > 10, "{summary:?}");
    assert!(summary.compressors > 10, "{summary:?}");
    assert!(summary.results > 10, "{summary:?}");
    assert!(summary.line_samples > 0, "{summary:?}");
    assert!(summary.regions > 0, "{summary:?}");
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_wired_effect_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-effects-wired-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.compared > 1000, "{summary:?}");
    assert!(summary.delays > 200, "{summary:?}");
    assert!(summary.reverbs > 200, "{summary:?}");
    assert!(summary.reverbs_3d > 100, "{summary:?}");
    assert!(summary.limiters > 100, "{summary:?}");
    assert!(summary.compressors > 100, "{summary:?}");
}

fn configuration(
    revision: u8,
    mix_buffers: u32,
    sub_mixes: u32,
    effects: u32,
) -> RendererConfiguration {
    let mut bytes = [0; RendererConfiguration::WIRE_SIZE];
    for (offset, value) in [
        (0, 48_000u32),
        (4, 240),
        (8, mix_buffers),
        (12, sub_mixes),
        (16, 1),
        (20, 1),
        (24, effects),
    ] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[48..].copy_from_slice(&[b'R', b'E', b'V', b'0' + revision]);
    RendererConfiguration::parse(&bytes).unwrap()
}

fn put(bytes: &mut [u8], offset: usize, value: &[u8]) {
    bytes[offset..offset + value.len()].copy_from_slice(value);
}

fn q14(value: f32) -> [u8; 4] {
    ((value * 16384.0) as i32).to_le_bytes()
}

/// A 192-byte effect parameter: type, new and enabled bytes, mix id,
/// processing order and a work buffer at the start of the request's pool.
fn effect(kind: u8, mix: i32, order: u32, specific: &[u8]) -> [u8; super::PARAMETER_SIZE] {
    let mut bytes = [0; super::PARAMETER_SIZE];
    bytes[..3].copy_from_slice(&[kind, 1, 1]);
    put(&mut bytes, 4, &mix.to_le_bytes());
    put(&mut bytes, 8, &WAVE_ADDRESS.to_le_bytes());
    put(&mut bytes, 16, &0x1000u64.to_le_bytes());
    put(&mut bytes, 24, &order.to_le_bytes());
    put(&mut bytes, 32, specific);
    bytes
}

/// Specific data with six channels on buffers 0 to 5.
fn six_channels() -> Vec<u8> {
    let mut bytes = vec![0; 160];
    for channel in 0..6 {
        bytes[channel] = channel as u8;
        bytes[6 + channel] = channel as u8;
    }
    put(&mut bytes, 12, &6u16.to_le_bytes());
    put(&mut bytes, 14, &6u16.to_le_bytes());
    bytes
}

fn delay(sample_rate: u32, delay_max_ms: u32) -> Vec<u8> {
    let mut bytes = six_channels();
    put(&mut bytes, 16, &delay_max_ms.to_le_bytes());
    put(&mut bytes, 20, &(delay_max_ms / 2).to_le_bytes());
    put(&mut bytes, 24, &(sample_rate << 14).to_le_bytes());
    for offset in [28, 32, 36, 40, 44, 48] {
        put(&mut bytes, offset, &q14(0.5));
    }
    bytes
}

fn reverb() -> Vec<u8> {
    let mut bytes = six_channels();
    put(&mut bytes, 16, &(48u32 << 14).to_le_bytes());
    put(&mut bytes, 20, &1u32.to_le_bytes());
    put(&mut bytes, 28, &q14(40.0));
    put(&mut bytes, 32, &2u32.to_le_bytes());
    put(&mut bytes, 40, &q14(1.5));
    for offset in [24, 36, 44, 48, 52, 56, 60] {
        put(&mut bytes, offset, &q14(0.5));
    }
    bytes
}

fn reverb_3d() -> Vec<u8> {
    let mut bytes = six_channels();
    put(&mut bytes, 20, &48_000u32.to_le_bytes());
    let floats = [
        -100.0f32, 5000.0, 1.49, 0.83, -1000.0, -2602.0, 200.0, 100.0, 0.007, 0.011, 100.0, 0.5,
    ];
    for (i, value) in floats.iter().enumerate() {
        put(&mut bytes, 24 + i * 4, &value.to_le_bytes());
    }
    bytes
}

/// A limiter or compressor (type 7 or 9) with statistics enabled.
fn dynamics(kind: u8) -> Vec<u8> {
    let mut bytes = six_channels();
    put(&mut bytes, 16, &48_000i32.to_le_bytes());
    if kind == 7 {
        for (offset, value) in [(36, 0.5f32), (40, 0.1), (44, 0.25), (48, 2.0), (52, 1.0)] {
            put(&mut bytes, offset, &value.to_le_bytes());
        }
        put(&mut bytes, 56, &48i32.to_le_bytes());
        put(&mut bytes, 60, &64i32.to_le_bytes());
        bytes[65] = 1;
    } else {
        for (offset, value) in [(20, -20.0f32), (24, 4.0), (36, 1.0), (40, 0.5), (44, 0.1)] {
            put(&mut bytes, offset, &value.to_le_bytes());
        }
        bytes[53] = 1;
        bytes[54] = 1;
    }
    bytes
}

/// A six-channel biquad filter effect with Q14 coefficients.
fn biquad() -> Vec<u8> {
    let mut bytes = six_channels();
    for (i, value) in [0.25f32, 0.5, 0.25, 0.5, -0.25].iter().enumerate() {
        put(
            &mut bytes,
            12 + i * 2,
            &((value * 16384.0) as i16).to_le_bytes(),
        );
    }
    bytes[22] = 6;
    bytes
}

/// A buffer mix effect with all 24 entries.
fn buffer_mix() -> Vec<u8> {
    let mut bytes = vec![0; 160];
    for entry in 0..24 {
        bytes[entry] = (entry % 6) as u8;
        bytes[24 + entry] = ((entry + 1) % 6) as u8;
        put(&mut bytes, 48 + entry * 4, &0.125f32.to_le_bytes());
    }
    put(&mut bytes, 144, &24u32.to_le_bytes());
    bytes
}

/// Auxiliary buffer or capture buffer specific data: channel `i` on buffer
/// `i`, rings of `storage` samples.
fn ring(channels: u32, storage: u32, send: u64, ret: u64) -> Vec<u8> {
    let mut bytes = vec![0; 160];
    for channel in 0..24 {
        bytes[channel] = channel as u8;
        bytes[24 + channel] = channel as u8;
    }
    put(&mut bytes, 48, &channels.to_le_bytes());
    put(&mut bytes, 56, &storage.to_le_bytes());
    put(&mut bytes, 64, &send.to_le_bytes());
    put(&mut bytes, 80, &ret.to_le_bytes());
    bytes
}

/// A mix parameter of six buffers, routed to `destination` with unit
/// volumes from each buffer to the same destination buffer.
fn mix(id: i32, buffers: u32, destination: i32) -> Vec<u8> {
    let mut bytes = vec![0; 2352];
    put(&mut bytes, 0, &1.0f32.to_le_bytes());
    put(&mut bytes, 4, &48_000u32.to_le_bytes());
    put(&mut bytes, 8, &buffers.to_le_bytes());
    bytes[12] = 1;
    put(&mut bytes, 16, &id.to_le_bytes());
    for buffer in 0..buffers as usize {
        put(
            &mut bytes,
            36 + (buffer * 24 + buffer) * 4,
            &1.0f32.to_le_bytes(),
        );
    }
    put(&mut bytes, 2340, &destination.to_le_bytes());
    put(&mut bytes, 2344, &u32::MAX.to_le_bytes());
    bytes
}

/// An Update request with one six-channel voice playing the pool's wave into
/// `voice_mix`, the effects and the mixes given. From REV7 the mixes are a
/// dirty-only section.
fn request(
    config: &RendererConfiguration,
    voice_mix: i32,
    effects: &[[u8; super::PARAMETER_SIZE]],
    mixes: &[Vec<u8>],
) -> Vec<u8> {
    let revision = config.revision_number() as u8;
    let pools = (4 + effects.len()) * 32;
    let mix_header = if config.supports_revision(7) { 32 } else { 0 };
    let sections = [
        (4, 16),
        (8, pools),
        (16, 112),
        (12, 368),
        (20, effects.len() * 192),
        (24, mix_header + mixes.len() * 2352),
        (28, 320),
        (32, 16),
    ];
    let total = 64 + sections.iter().map(|(_, size)| size).sum::<usize>();
    let mut bytes = vec![0; total];
    let magic = [b'R', b'E', b'V', b'0' + revision];
    put(&mut bytes, 0, &magic);
    for (offset, size) in sections {
        put(&mut bytes, offset, &(size as u32).to_le_bytes());
    }
    put(&mut bytes, 60, &(total as u32).to_le_bytes());
    put(&mut bytes, 64, &magic);
    let pool = 80;
    put(&mut bytes, pool, &WAVE_ADDRESS.to_le_bytes());
    put(&mut bytes, pool + 8, &(POOL_SIZE as u64).to_le_bytes());
    put(&mut bytes, pool + 16, &4u32.to_le_bytes());
    let resource = pool + pools;
    for buffer in 0..6 {
        put(&mut bytes, resource + 4 + buffer * 4, &0.5f32.to_le_bytes());
    }
    let voice = resource + 112;
    put(&mut bytes, voice + 8, &[1, 1, 0, 2]);
    put(&mut bytes, voice + 12, &48_000u32.to_le_bytes());
    put(&mut bytes, voice + 24, &6u32.to_le_bytes());
    put(&mut bytes, voice + 28, &1.0f32.to_le_bytes());
    put(&mut bytes, voice + 32, &1.0f32.to_le_bytes());
    put(&mut bytes, voice + 60, &1u32.to_le_bytes());
    put(&mut bytes, voice + 88, &voice_mix.to_le_bytes());
    put(&mut bytes, voice + 92, &u32::MAX.to_le_bytes());
    put(&mut bytes, voice + 96, &WAVE_ADDRESS.to_le_bytes());
    put(&mut bytes, voice + 104, &0x1000u64.to_le_bytes());
    put(&mut bytes, voice + 116, &300u32.to_le_bytes());
    put(&mut bytes, voice + 120, &[1]);
    for wave in 1..4 {
        put(&mut bytes, voice + 96 + wave * 56 + 26, &[1]);
    }
    for channel in 0..6 {
        put(&mut bytes, voice + 320 + channel * 4, &0u32.to_le_bytes());
    }
    let mut at = voice + 368;
    for parameter in effects {
        put(&mut bytes, at, parameter);
        at += 192;
    }
    if mix_header != 0 {
        put(&mut bytes, at + 4, &(mixes.len() as u32).to_le_bytes());
        at += mix_header;
    }
    for parameter in mixes {
        put(&mut bytes, at, parameter);
        at += 2352;
    }
    bytes
}

fn guest_memory() -> GuestAddressSpace {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(POOL_SIZE).unwrap(), 32).unwrap();
    memory.map(WAVE_ADDRESS, 0, POOL_SIZE as u64).unwrap();
    let wave: Vec<u8> = (0..0x800i16)
        .flat_map(|i| (i % 200 * 97 - 9000).to_le_bytes())
        .collect();
    memory.write(WAVE_ADDRESS, &wave).unwrap();
    memory
}

/// Every effect type with six channels, its largest command count and
/// statistics, in a sub mix and the final mix. A dirty-only update then moves
/// a delay to the final mix while the sub mix keeps its stale order, so the
/// delay runs in both. Every quantum renders without allocating, and every
/// state builds and processes.
#[test]
fn densest_effect_graph_renders_without_allocating() {
    let config = configuration(11, 12, 1, 14);
    let set = |mix: i32, base: u32| {
        [
            effect(3, mix, base, &delay(48, 100)),
            effect(4, mix, base + 1, &reverb()),
            effect(5, mix, base + 2, &reverb_3d()),
            effect(7, mix, base + 3, &dynamics(7)),
            effect(9, mix, base + 4, &dynamics(9)),
            effect(6, mix, base + 5, &biquad()),
            effect(1, mix, base + 6, &buffer_mix()),
        ]
    };
    let mut effects: Vec<_> = set(1, 0).into_iter().chain(set(0, 0)).collect();
    let mixes = [mix(0, 6, i32::MAX), mix(1, 6, 0)];
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    let mut output = vec![0; 0x4000];
    state.start();
    assert_eq!(
        state
            .update(&request(&config, 1, &effects, &mixes), &mut output, &mut [])
            .unwrap(),
        0
    );
    for quantum in 0..4 {
        if quantum == 2 {
            // The delay joins the final mix; only the final mix is sent.
            for parameter in &mut effects {
                parameter[1] = 0;
            }
            put(&mut effects[0], 4, &0i32.to_le_bytes());
            put(&mut effects[0], 24, &7u32.to_le_bytes());
            let update = request(&config, 1, &effects, &mixes[..1]);
            assert_eq!(state.update(&update, &mut output, &mut []).unwrap(), 0);
        }
        let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
        render.unwrap();
        assert_eq!(allocations, 0, "quantum {quantum}");
    }
    assert_eq!(
        state.effect_commands().len(),
        11,
        "the stale delay runs twice"
    );
    let effects = state.effects();
    let states = state.effect_states();
    for (index, slot) in states.states.iter().enumerate() {
        let slot = slot.lock().unwrap();
        let built = match &*slot {
            EffectState::Delay(s) => s.line_count == 6,
            EffectState::Reverb(s) => s.initialized,
            EffectState::Reverb3d(s) => s.is_initialized(),
            EffectState::Limiter(s) => s.is_initialized(),
            EffectState::Compressor(s) => s.gain_mean != 0.0,
            EffectState::Biquad(s) => s.iter().flatten().any(|v| *v != 0.0),
            EffectState::None => matches!(effects.effects[index].kind, Kind::BufferMix(_)),
        };
        assert!(built, "effect {index}: {slot:?}");
    }
    for index in [3, 4, 10, 11] {
        assert!(
            states.results()[index].iter().any(|byte| *byte != 0),
            "effect {index} statistics"
        );
    }
    assert!(
        state.mix_buffers()[..240 * 6]
            .iter()
            .any(|sample| *sample != 0.0)
    );
}

/// Auxiliary and capture buffers with all 24 channels in a sub mix and the
/// final mix render without allocating, also once a dirty-only update leaves
/// one in two effect orders. The samples the guest left in the return rings
/// reach the rings that follow.
#[test]
fn ring_effects_with_every_channel_render_without_allocating() {
    let config = configuration(11, 48, 1, 4);
    let slot = |index: u64| WAVE_ADDRESS + 0x1000 * (index + 1);
    let mut effects = vec![
        effect(2, 1, 0, &ring(24, 600, slot(0), slot(1))),
        effect(8, 1, 1, &ring(24, 600, slot(2), 0)),
        effect(2, 0, 0, &ring(24, 600, slot(3), slot(4))),
        effect(8, 0, 1, &ring(24, 600, slot(5), 0)),
    ];
    let mixes = [mix(0, 24, i32::MAX), mix(1, 24, 0)];
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    let returned: Vec<u8> = (1..=600i32).flat_map(|i| (i * 40).to_le_bytes()).collect();
    for index in [1, 4] {
        memory.write(slot(index) + 0x80, &returned).unwrap();
    }
    let mut output = vec![0; 0x4000];
    state.start();
    let update = request(&config, 1, &effects, &mixes);
    assert_eq!(state.update(&update, &mut output, &mut []).unwrap(), 0);
    for quantum in 0..8 {
        if quantum == 4 {
            // The first auxiliary buffer joins the final mix; only the final
            // mix is sent, so the sub mix keeps it in its order.
            for parameter in &mut effects {
                parameter[1] = 0;
            }
            put(&mut effects[0], 4, &0i32.to_le_bytes());
            put(&mut effects[0], 24, &2u32.to_le_bytes());
            let update = request(&config, 1, &effects, &mixes[..1]);
            assert_eq!(state.update(&update, &mut output, &mut []).unwrap(), 0);
        }
        let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
        render.unwrap();
        assert_eq!(allocations, 0, "quantum {quantum}");
        let expected = if quantum < 4 { 4 * 24 } else { 5 * 24 };
        assert_eq!(state.effect_commands().len(), expected, "quantum {quantum}");
    }
    for index in 0..6 {
        let mut samples = vec![0; 600 * 4];
        memory.read(slot(index) + 0x80, &mut samples).unwrap();
        // The sub mix is silent, but every send ring receives the returns
        // the auxiliary buffers before it read, the moved one in the final mix.
        assert!(samples.iter().any(|byte| *byte != 0), "ring {index}");
    }
}

/// The update reserves exactly what ring effects can generate: per effect
/// order entry one command per channel, each also an effect command. The final
/// mix's order counts twice, as a final mix before REV7 can also run as a sub
/// mix. A dirty-only update that leaves an auxiliary buffer in two orders
/// reserves it twice.
#[test]
fn ring_effects_reserve_one_command_per_channel_and_order_entry() {
    let config = configuration(11, 48, 1, 4);
    let slot = |index: u64| WAVE_ADDRESS + 0x1000 * (index + 1);
    let mut effects = vec![
        effect(2, 1, 0, &ring(24, 600, slot(0), slot(1))),
        effect(8, 1, 1, &ring(7, 600, slot(2), 0)),
        effect(2, 0, 0, &ring(3, 600, slot(3), slot(4))),
        effect(8, 0, 1, &ring(1, 600, slot(5), 0)),
    ];
    let mixes = [mix(0, 24, i32::MAX), mix(1, 24, 0)];
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    let mut output = vec![0; 0x4000];
    state.start();
    let update = request(&config, 1, &effects, &mixes);
    assert_eq!(state.update(&update, &mut output, &mut []).unwrap(), 0);
    // Ring commands generated, and the channels of the final mix's entries.
    for (quantum, generated, final_mix) in [(0, 35, 3 + 1), (1, 59, 3 + 1 + 24)] {
        if quantum == 1 {
            for parameter in &mut effects {
                parameter[1] = 0;
            }
            put(&mut effects[0], 4, &0i32.to_le_bytes());
            put(&mut effects[0], 24, &2u32.to_le_bytes());
            let update = request(&config, 1, &effects, &mixes[..1]);
            assert_eq!(state.update(&update, &mut output, &mut []).unwrap(), 0);
        }
        let reserved = generated + final_mix;
        assert_eq!(state.update_reserved_commands(), reserved);
        assert_eq!(state.update_reserved_effect_commands(), reserved);
        let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
        render.unwrap();
        assert_eq!(allocations, 0, "quantum {quantum}");
        let rings = state
            .command_trace()
            .filter(|c| matches!(c.kind, "AuxiliaryBuffer" | "CaptureBuffer"))
            .count();
        assert_eq!(rings, generated, "quantum {quantum}");
        assert_eq!(
            state.effect_commands().len(),
            generated,
            "quantum {quantum}"
        );
    }
}

/// Before REV7 a final mix whose id field is not zero also runs as a sub
/// mix, so its effects generate twice per quantum. Effect command storage is
/// reserved per effect order entry, which must count the final mix twice.
#[test]
fn final_mix_effects_generated_twice_do_not_allocate() {
    let config = configuration(5, 6, 1, 3);
    let effects = [
        effect(3, 1, 0, &delay(48, 20)),
        effect(4, 1, 1, &reverb()),
        effect(7, 1, 2, &dynamics(7)),
    ];
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    state.start();
    // The final mix's id field names the unused second mix, whose own walk
    // ends at its unused destination.
    let mut unused = mix(1, 0, i32::MAX);
    unused[12] = 0;
    let update = request(&config, 0, &effects, &[mix(1, 6, i32::MAX), unused]);
    assert_eq!(
        state
            .update(&update, &mut vec![0; 0x2000], &mut [])
            .unwrap(),
        0
    );
    for quantum in 0..2 {
        let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
        render.unwrap();
        assert_eq!(allocations, 0, "quantum {quantum}");
        assert_eq!(state.effect_commands().len(), 6);
    }
}

/// Before REV7 a final mix whose id field is not zero also runs as a sub mix.
/// Here that pass routes all 24 buffers into themselves, a six-buffer sub mix
/// that the voice plays into routes into all 24, the final mix's volume adds
/// a command per buffer, and empty buffer mix effects in both mixes take 99 of
/// the 100 performance details; the final mix's last volume detail must get
/// one, as its mix detail ends there. The graph renders without allocating. It would without
/// the reservation's extra mix too: the final mix pass routes nothing, so its
/// own share of the reservation covers the sub mix pass.
#[test]
fn final_mix_as_sub_mix_renders_without_allocation() {
    let effects = 16;
    let base = configuration(5, 30, 1, effects);
    let mut bytes = [0; RendererConfiguration::WIRE_SIZE];
    for (offset, value) in [
        (0, base.sample_rate),
        (4, base.sample_count),
        (8, base.mix_buffer_count),
        (12, base.sub_mix_count),
        (16, base.voice_count),
        (20, base.sink_count),
        (24, base.effect_count),
        (28, 1),
    ] {
        put(&mut bytes, offset, &value.to_le_bytes());
    }
    put(&mut bytes, 48, b"REV5");
    let config = RendererConfiguration::parse(&bytes).unwrap();
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    state.start();
    let mut last = mix(1, 24, 0);
    put(&mut last, 0, &0.5f32.to_le_bytes());
    let mut routed = mix(1, 6, 0);
    for parameter in [&mut last, &mut routed] {
        for volume in 0..24 * 24 {
            put(parameter, 36 + volume * 4, &0.5f32.to_le_bytes());
        }
    }
    // Both mixes' id fields name the sub mix, so both orders take the effects.
    let effects: Vec<_> = (0..effects).map(|order| effect(1, 1, order, &[])).collect();
    let update = request(&config, 1, &effects, &[last, routed]);
    assert_eq!(
        state
            .update(&update, &mut vec![0; 0x2000], &mut vec![0; 0x10000])
            .unwrap(),
        0
    );
    for quantum in 0..2 {
        let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
        render.unwrap();
        assert_eq!(allocations, 0, "quantum {quantum}");
    }
    let trace: Vec<_> = state.command_trace().collect();
    let count = |kind| trace.iter().filter(|c| c.kind == kind).count();
    assert_eq!(count("Mix"), 24 * 24 + 6 * 24);
    assert_eq!(count("Volume"), 24);
    // The voice, both sub mix passes and the final mix open entries; every
    // entry and detail has a start and an end command.
    assert_eq!(count("Performance"), 2 * (4 + 99));
}

/// A sub mix routes every buffer into every buffer of its destination. With
/// a destination wider than 24 buffers the volume indices overlap instead of
/// faulting, so twelve buffers route into 312: 3744 mix commands, which the
/// update reserves beyond the 576 of each mix.
#[test]
fn routing_into_a_wide_destination_renders_without_allocating() {
    let config = configuration(5, 324, 1, 0);
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    state.start();
    let mut routed = mix(1, 12, 0);
    for volume in 0..24 * 24 {
        put(&mut routed, 36 + volume * 4, &0.5f32.to_le_bytes());
    }
    let mut wide = mix(0, 0, i32::MAX);
    put(&mut wide, 8, &312u32.to_le_bytes());
    let update = request(&config, 1, &[], &[wide, routed]);
    assert_eq!(
        state
            .update(&update, &mut vec![0; 0x2000], &mut [])
            .unwrap(),
        0
    );
    for quantum in 0..2 {
        let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
        render.unwrap();
        assert_eq!(allocations, 0, "quantum {quantum}");
    }
    let mixes = state.command_trace().filter(|c| c.kind == "Mix").count();
    assert_eq!(mixes, 12 * 312);
    // The update reserves exactly the routing beyond the 576 of the mix.
    assert_eq!(state.update_reserved_commands(), mixes - 576);
}

/// An update that faults after its effect and mix sections applied keeps
/// rendering them, so the reservation still follows them.
#[test]
fn effects_from_faulted_update_render_without_allocation() {
    let count = 200;
    let config = configuration(11, 6, 0, count);
    let effects: Vec<_> = (0..count)
        .map(|order| effect(6, 0, order, &biquad()))
        .collect();
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    state.start();
    let update = request(&config, 0, &effects, &[mix(0, 6, i32::MAX)]);
    // The performance section is cut off after the sink section applied.
    let result = state.update(&update[..update.len() - 16], &mut vec![0; 0x8000], &mut []);
    assert!(result.is_err(), "{result:?}");
    let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
    render.unwrap();
    assert_eq!(allocations, 0);
}

fn budget_delay(order: u32) -> [u8; super::PARAMETER_SIZE] {
    // Six one-second lines at 192 kHz: 4.6 MB, the largest delay the caps allow.
    effect(3, 0, order, &delay(192_000, 1000))
}

/// Effect states share the session budget: an update whose state would
/// exceed it faults without allocating and keeps the other states. Replacing
/// an effect's type frees its storage for another effect only once the next
/// generation's capture releases the old slot from the quantum.
#[test]
fn effect_memory_budget_faults_update_and_frees_on_type_change() {
    let count = 15;
    let config = configuration(9, 2, 0, count);
    let mut effects = Effects::new(config).unwrap();
    let mut errors = super::super::voice::Errors::default();
    let mut context = super::EffectUpdate {
        pools: &[],
        force_mapping: true,
        errors: &mut errors,
        active: true,
    };
    let mut status = [0; 16 + 0x80];
    let mut quantum = effects.slots().share().unwrap();
    let one = 6 * 192_001 * 4;
    for index in 0..14 {
        effects
            .update(
                index,
                &budget_delay(index as u32),
                &mut context,
                &mut status,
            )
            .unwrap();
        assert_eq!(effects.state_bytes(), (index + 1) * one);
    }
    // The type change happens first: the new effect allocates its slot.
    let mut last = budget_delay(14);
    last[2] = 0;
    effects
        .update(14, &last, &mut context, &mut status)
        .unwrap();
    last[2] = 1;
    let (result, allocations) = counted(|| effects.update(14, &last, &mut context, &mut status));
    assert!(
        matches!(
            result,
            Err(RenderFault::EffectMemory(EffectMemoryLimit::Budget))
        ),
        "{result:?}"
    );
    assert_eq!(allocations, 0);
    assert_eq!(effects.state_bytes(), 14 * one);
    // A base effect in the first slot replaces it, but the quantum still
    // holds the old slot and its lines until the next capture.
    effects.capture(&mut quantum);
    let mut base = budget_delay(0);
    base[0] = 0;
    effects.update(0, &base, &mut context, &mut status).unwrap();
    assert_eq!(effects.state_bytes(), 14 * one);
    let held = effects.update(14, &last, &mut context, &mut status);
    assert!(
        matches!(
            held,
            Err(RenderFault::EffectMemory(EffectMemoryLimit::Budget))
        ),
        "{held:?}"
    );
    effects.capture(&mut quantum);
    assert_eq!(effects.state_bytes(), 13 * one);
    effects
        .update(14, &budget_delay(14), &mut context, &mut status)
        .unwrap();
    assert_eq!(effects.state_bytes(), 14 * one);
    // Renewing a charged effect at the budget counts its storage once.
    effects
        .update(14, &budget_delay(14), &mut context, &mut status)
        .unwrap();
    assert_eq!(effects.state_bytes(), 14 * one);
    // A type change on a captured slot keeps it charged until the next
    // capture. A slot prepared after that capture has no other holder, so the
    // following type change frees it at once and the slot fits again.
    effects.capture(&mut quantum);
    let mut base = budget_delay(14);
    base[0] = 0;
    effects
        .update(14, &base, &mut context, &mut status)
        .unwrap();
    effects.capture(&mut quantum);
    assert_eq!(effects.state_bytes(), 13 * one);
    effects
        .update(14, &budget_delay(14), &mut context, &mut status)
        .unwrap();
    assert_eq!(effects.state_bytes(), 14 * one);
    effects
        .update(14, &base, &mut context, &mut status)
        .unwrap();
    assert_eq!(effects.state_bytes(), 13 * one);
    effects
        .update(14, &budget_delay(14), &mut context, &mut status)
        .unwrap();
    assert_eq!(effects.state_bytes(), 14 * one);
    assert!(14 * one <= super::EFFECT_MEMORY_BUDGET && 15 * one > super::EFFECT_MEMORY_BUDGET);
}

/// One mix whose biquad effects generate more commands than the base
/// reservation per mix: the reservation counts every channel of every
/// biquad, so rendering does not allocate.
#[test]
fn many_biquad_effects_in_one_mix_do_not_allocate() {
    let count = 200;
    let config = configuration(11, 6, 0, count);
    let effects: Vec<_> = (0..count)
        .map(|order| effect(6, 0, order, &biquad()))
        .collect();
    let mut state = RendererState::new(
        config,
        crate::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let memory = guest_memory();
    state.start();
    let update = request(&config, 0, &effects, &[mix(0, 6, i32::MAX)]);
    assert_eq!(
        state
            .update(&update, &mut vec![0; 0x8000], &mut [])
            .unwrap(),
        0
    );
    for quantum in 0..2 {
        let (render, allocations) = counted(|| state.render_quantum(&memory).map(|_| ()));
        render.unwrap();
        assert_eq!(allocations, 0, "quantum {quantum}");
    }
}

/// A delay whose line rate exceeds the cap faults its update instead of
/// reserving, but only when its next generation would build the state.
#[test]
fn capped_parameters_fault_only_when_the_state_would_build() {
    let config = configuration(9, 2, 0, 1);
    let mut effects = Effects::new(config).unwrap();
    let mut errors = super::super::voice::Errors::default();
    let mut context = super::EffectUpdate {
        pools: &[],
        force_mapping: true,
        errors: &mut errors,
        active: true,
    };
    let mut status = [0; 16 + 0x80];
    let mut parameter = effect(3, 0, 0, &delay(193_000, 10));
    // Disabled, the state is not built: no reservation and no fault.
    parameter[2] = 0;
    effects
        .update(0, &parameter, &mut context, &mut status)
        .unwrap();
    assert_eq!(effects.state_bytes(), 0);
    parameter[2] = 1;
    let result = effects.update(0, &parameter, &mut context, &mut status);
    assert!(
        matches!(
            result,
            Err(RenderFault::EffectMemory(EffectMemoryLimit::Cap))
        ),
        "{result:?}"
    );
    assert_eq!(effects.state_bytes(), 0);
}
