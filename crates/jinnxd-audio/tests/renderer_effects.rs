//! Replays the recorded Update, command generation and processing of graphs with
//! voice biquad filters, biquad filter effects and buffer mix effects. Compares
//! update replies with effect statuses, host faults, every mix buffer sample,
//! every voice and effect filter state, and a circular buffer sink's output.
use jinnxd_audio::renderer::{BiquadState, RenderFault, RendererConfiguration, RendererState};
use jinnxd_audio::test_support::mix_fixture::{WAVE_ADDRESS, decode, sparse, wave};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemoryError};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
struct CountingAllocator;
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.get() {
            ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        }
        // Forward the unchanged request to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // The pointer and layout belong to the matching system allocation.
        unsafe { System.dealloc(pointer, layout) }
    }
}

/// The recording's pool, which holds the wave and the circular buffer region.
const POOL_SIZE: usize = 0x10000;
const CIRCULAR_REGION: u64 = 0x204000;
const REGION_BYTES: usize = 0x2000;

#[derive(Debug, Default)]
struct Replay {
    quanta: usize,
    rejected_updates: usize,
    compared: usize,
    update_faults: usize,
    generation_faults: usize,
    process_faults: usize,
    skipped_quanta: usize,
    voice_states: usize,
    effect_states: usize,
    regions: usize,
    nan_values: usize,
}

/// Compares floats bit for bit; any NaN matches any NaN, since which NaN
/// survives when two meet depends on each compiler's operand order.
fn compare_floats(
    actual: &[f32],
    expected: &[u8],
    context: &str,
    what: &str,
    summary: &mut Replay,
) {
    assert_eq!(actual.len() * 4, expected.len(), "{context}: {what} length");
    for (i, (value, expected)) in actual.iter().zip(expected.chunks(4)).enumerate() {
        let expected = f32::from_le_bytes(expected.try_into().unwrap());
        if expected.is_nan() {
            assert!(
                value.is_nan(),
                "{context}: {what} {i} is {value}, expected NaN"
            );
            summary.nan_values += 1;
        } else {
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "{context}: {what} {i} is {value}, expected {expected}"
            );
        }
    }
}

/// Whether a fault is the one the recorded exception name corresponds to:
/// NotImplemented for unsupported effect types, ArgumentOutOfRange for slices
/// and short reads, IndexOutOfRange for array indices.
fn host_exception<T: std::fmt::Debug>(name: &str, result: &Result<T, RenderFault>) -> bool {
    match name {
        "NotImplementedException" => matches!(result, Err(RenderFault::Unsupported(_))),
        "ArgumentOutOfRangeException" => matches!(
            result,
            Err(RenderFault::IndexRange(_) | RenderFault::InputRange)
        ),
        "IndexOutOfRangeException" => matches!(result, Err(RenderFault::IndexRange(_))),
        _ => false,
    }
}

fn flatten(states: &[BiquadState]) -> Vec<f32> {
    states.iter().flatten().copied().collect()
}

fn replay(records: &str) -> Replay {
    let mut summary = Replay::default();
    let mut state = None;
    let mut memory = None;
    let mut sample_count = 0;
    // Set after a recorded fault ends a trace.
    let mut ended = false;
    for line in records.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let context = format!(
            "trace{} {} REV{} quantum{}",
            record["trace"], record["scenario"], record["revision"], record["quantum"]
        );
        if record["quantum"] == 0 {
            let config = RendererConfiguration::parse(&decode(&record["configuration"])).unwrap();
            sample_count = config.sample_count as usize;
            state = Some(
                RendererState::new(
                    config,
                    jinnxd_audio::renderer::RendererPlatform::Switch,
                    config.work_buffer_size(),
                )
                .unwrap(),
            );
            let mut mapped =
                GuestAddressSpace::new(GuestBacking::new(POOL_SIZE).unwrap(), 32).unwrap();
            mapped.map(WAVE_ADDRESS, 0, POOL_SIZE as u64).unwrap();
            mapped.write(WAVE_ADDRESS, &wave(&record)).unwrap();
            memory = Some(mapped);
            ended = false;
        }
        assert!(!ended, "{context}: record after the recorded fault");
        summary.quanta += 1;
        let state = state.as_mut().unwrap();
        match record["control"].as_str() {
            Some("start") => state.start(),
            Some("stop") => state.stop(),
            _ => {}
        }
        let input = sparse(&record["input"]);
        let expected = sparse(&record["output"]);
        let mut output = vec![0x5a; expected.len()];
        let update = state.update(&input, &mut output, &mut []);
        if let Some(fault) = record["updateFault"].as_str() {
            assert!(
                host_exception(fault, &update),
                "{context}: expected {fault}, got {update:?}"
            );
            summary.update_faults += 1;
            ended = true;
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

        let submitted = Cell::new(false);
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let render = state
            .render_quantum_with_submission(memory.as_ref().unwrap(), 0, || submitted.set(true));
        COUNTING.set(false);
        if let Some(fault) = record["generationFault"].as_str() {
            assert!(
                host_exception(fault, &render) && !submitted.get(),
                "{context}: expected {fault}, got {render:?}"
            );
            summary.generation_faults += 1;
            ended = true;
            continue;
        }
        assert!(submitted.get(), "{context}: {render:?}");
        assert_eq!(ALLOCATIONS.get(), 0, "{context}: quantum allocated");
        summary.skipped_quanta += usize::from(record["skipped"].as_u64().unwrap() > 0);
        if let Some(fault) = record["processFault"].as_str() {
            let expected = match fault {
                "OverflowException" => matches!(
                    render,
                    Err(RenderFault::Memory(GuestMemoryError::OutOfRange))
                ),
                "IndexOutOfRangeException" => matches!(render, Err(RenderFault::IndexRange(_))),
                _ => false,
            };
            assert!(expected, "{context}: expected {fault}, got {render:?}");
            summary.process_faults += 1;
        } else {
            let samples = render.unwrap_or_else(|error| panic!("{context}: {error}"));
            let samples = samples.to_vec();
            compare_floats(
                &samples,
                &sparse(&record["samples"]),
                &context,
                &format!("sample (count {sample_count})"),
                &mut summary,
            );
            summary.compared += 1;
        }
        for (resource, expected) in record["voiceStates"].as_array().unwrap().iter().enumerate() {
            let actual = state.voice_biquad_states(resource).unwrap();
            let expected = decode(expected);
            compare_floats(
                &flatten(actual),
                &expected,
                &context,
                &format!("voice resource {resource} filter state"),
                &mut summary,
            );
            summary.voice_states += usize::from(expected.iter().any(|byte| *byte != 0));
        }
        for (effect, expected) in record["effectStates"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let actual = state.effect_biquad_states(effect);
            assert_eq!(
                actual.is_some(),
                !expected.is_null(),
                "{context}: effect {effect} kind"
            );
            if let Some(actual) = actual {
                let expected = decode(expected);
                compare_floats(
                    &flatten(&actual),
                    &expected,
                    &context,
                    &format!("effect {effect} filter state"),
                    &mut summary,
                );
                summary.effect_states += usize::from(expected.iter().any(|byte| *byte != 0));
            }
        }
        if !record["memory"].is_null() {
            let mut guest = vec![0; REGION_BYTES];
            memory
                .as_ref()
                .unwrap()
                .read(CIRCULAR_REGION, &mut guest)
                .unwrap();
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
fn filters_and_effects_replay_updates_states_and_samples() {
    let summary = replay(include_str!(
        "../../../tests/fixtures/audio-renderer-effects.jsonl"
    ));
    println!("{summary:?}");
    // Each outcome class must occur so a replay cannot pass by skipping it.
    assert!(summary.compared > 100, "{summary:?}");
    assert!(summary.rejected_updates > 0, "{summary:?}");
    assert!(summary.update_faults > 0, "{summary:?}");
    assert!(summary.generation_faults > 0, "{summary:?}");
    assert!(summary.skipped_quanta > 0, "{summary:?}");
    assert!(summary.voice_states > 50, "{summary:?}");
    assert!(summary.effect_states > 50, "{summary:?}");
    assert!(summary.regions > 0, "{summary:?}");
    assert!(summary.nan_values > 0, "{summary:?}");
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_effect_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-effects-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.compared > 1000, "{summary:?}");
    assert!(summary.voice_states > 500, "{summary:?}");
    assert!(summary.effect_states > 500, "{summary:?}");
    assert!(summary.generation_faults > 0, "{summary:?}");
    assert!(summary.skipped_quanta > 0, "{summary:?}");
}

/// Fifty six-channel voices with both filters and 25 buffer mix effects of 24
/// entries in an unrouted six-buffer final mix. Their filter and effect
/// commands exceed the reserve left unused by the final mix, so the quantum
/// allocates unless both filters per voice channel and 24 commands per effect
/// are reserved.
#[test]
fn reserved_commands_cover_voice_filters_and_effects() {
    const VOICES: usize = 50;
    const EFFECTS: usize = 25;
    let mut config = [0; RendererConfiguration::WIRE_SIZE];
    for (offset, value) in [
        (0, 48_000u32),
        (4, 40),
        (8, 6),
        (16, VOICES as u32),
        (20, 1),
        (24, EFFECTS as u32),
    ] {
        config[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    config[48..].copy_from_slice(b"REV1");
    let config = RendererConfiguration::parse(&config).unwrap();
    let pool_size = (VOICES * 4 + EFFECTS) * 32;
    let sections = [
        (4, 16),
        (8, pool_size),
        (16, VOICES * 112),
        (12, VOICES * 368),
        (20, EFFECTS * 192),
        (24, 2352),
        (28, 320),
        (32, 16),
    ];
    let total = 64 + sections.iter().map(|(_, size)| size).sum::<usize>();
    let mut request = vec![0; total];
    let mut put = |offset: usize, bytes: &[u8]| {
        request[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    put(0, b"REV1");
    for (offset, size) in sections {
        put(offset, &(size as u32).to_le_bytes());
    }
    put(60, &(total as u32).to_le_bytes());
    put(64, b"REV1");
    let pools = 80;
    put(pools, &WAVE_ADDRESS.to_le_bytes());
    put(pools + 8, &0x10000u64.to_le_bytes());
    put(pools + 16, &4u32.to_le_bytes());
    let resources = pools + pool_size;
    for i in 0..VOICES {
        for buffer in 0..6 {
            put(resources + i * 112 + 4 + buffer * 4, &0.5f32.to_le_bytes());
        }
    }
    let voices = resources + VOICES * 112;
    for i in 0..VOICES {
        let voice = voices + i * 368;
        put(voice + 8, &[1, 1, 0, 2]);
        put(voice + 12, &48_000u32.to_le_bytes());
        put(voice + 24, &6u32.to_le_bytes());
        put(voice + 28, &1.0f32.to_le_bytes());
        put(voice + 32, &1.0f32.to_le_bytes());
        // Both Q14 filters: an enable byte and numerators 1 and 0.5.
        for filter in [voice + 36, voice + 48] {
            put(filter, &[1]);
            put(filter + 2, &16384i16.to_le_bytes());
            put(filter + 4, &8192i16.to_le_bytes());
        }
        put(voice + 60, &1u32.to_le_bytes());
        put(voice + 96, &WAVE_ADDRESS.to_le_bytes());
        put(voice + 104, &0x1000u64.to_le_bytes());
        put(voice + 116, &300u32.to_le_bytes());
        put(voice + 120, &[1]);
        for wave in 1..4 {
            put(voice + 96 + wave * 56 + 26, &[1]);
        }
        for channel in 0..6 {
            put(voice + 320 + channel * 4, &(channel as u32).to_le_bytes());
        }
    }
    let effects = voices + VOICES * 368;
    for i in 0..EFFECTS {
        let effect = effects + i * 192;
        put(effect, &[1, 0, 1]);
        put(effect + 24, &(i as u32).to_le_bytes());
        for entry in 0..24 {
            put(effect + 32 + entry, &[(entry % 6) as u8]);
            put(effect + 56 + entry, &[((entry + 1) % 6) as u8]);
            put(effect + 80 + entry * 4, &0.125f32.to_le_bytes());
        }
        put(effect + 176, &24u32.to_le_bytes());
    }
    let mix = effects + EFFECTS * 192;
    put(mix, &1.0f32.to_le_bytes());
    put(mix + 4, &48_000u32.to_le_bytes());
    put(mix + 8, &6u32.to_le_bytes());
    put(mix + 12, &[1]);
    put(mix + 2340, &i32::MAX.to_le_bytes());
    put(mix + 2344, &u32::MAX.to_le_bytes());

    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let data: Vec<u8> = (0..2048i16)
        .flat_map(|i| (i % 200 * 97 - 9000).to_le_bytes())
        .collect();
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x10000).unwrap(), 32).unwrap();
    memory.map(WAVE_ADDRESS, 0, 0x10000).unwrap();
    memory.write(WAVE_ADDRESS, &data).unwrap();
    assert_eq!(
        state.update(&request, &mut [0; 0x2000], &mut []).unwrap(),
        0
    );
    for _ in 0..2 {
        ALLOCATIONS.set(0);
        COUNTING.set(true);
        let audible = state
            .render_quantum(&memory)
            .map(|samples| samples[..240].iter().any(|sample| *sample != 0.0));
        COUNTING.set(false);
        assert_eq!(ALLOCATIONS.get(), 0);
        assert!(audible.unwrap());
        assert!(
            state.voice_biquad_states(5).unwrap()[1]
                .iter()
                .any(|value| *value != 0.0)
        );
    }
}
