//! Replays the recorded Update, command generation and processing of graphs with
//! device and circular buffer sinks. Compares update replies, faults, the PCM
//! handed to the device, circular buffer guest memory and upsampler states.
use jinnxd_audio::device::{DirectOutput, PcmPlaybackQueue, PlaybackControl};
use jinnxd_audio::renderer::{
    DeviceChannels, RenderFault, RendererConfiguration, RendererState, UpsamplerState,
};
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

/// The recording maps a pooled 64 KiB region holding the wave and a circular buffer
/// region, plus 8 KiB outside every pool.
const POOL_SIZE: u64 = 0x10000;
const UNPOOLED_REGION: u64 = 0x220000;
const REGION_BYTES: usize = 0x2000;

fn memory(record: &Value) -> GuestAddressSpace {
    let mut memory = GuestAddressSpace::new(
        GuestBacking::new(POOL_SIZE as usize + REGION_BYTES).unwrap(),
        32,
    )
    .unwrap();
    memory.map(WAVE_ADDRESS, 0, POOL_SIZE).unwrap();
    memory
        .map(UNPOOLED_REGION, POOL_SIZE, REGION_BYTES as u64)
        .unwrap();
    memory.write(WAVE_ADDRESS, &wave(record)).unwrap();
    memory
}

fn same_float(actual: f32, expected: u32) -> bool {
    // Which NaN survives depends on operand order in both compilers.
    actual.to_bits() == expected || (actual.is_nan() && f32::from_bits(expected).is_nan())
}

fn compare_upsamplers(context: &str, state: &RendererState, sinks: usize, record: &Value) {
    let expected = record["upsamplers"].as_array().unwrap();
    let mut listed = expected.iter().peekable();
    for sink in 0..sinks {
        let actual = state.upsampler_states(sink);
        let entry = listed.next_if(|entry| entry["sink"].as_u64() == Some(sink as u64));
        let Some(entry) = entry else {
            assert!(actual.is_none(), "{context}: sink {sink} has an upsampler");
            continue;
        };
        let Some(states) = entry["states"].as_array() else {
            assert!(actual.is_none(), "{context}: sink {sink} has states");
            continue;
        };
        let actual: &[UpsamplerState] =
            actual.unwrap_or_else(|| panic!("{context}: sink {sink} has no upsampler"));
        assert_eq!(actual.len(), states.len(), "{context}: sink {sink}");
        for (channel, (actual, expected)) in actual.iter().zip(states).enumerate() {
            let label = format!("{context}: sink {sink} channel {channel}");
            assert!(
                same_float(actual.scale, expected["scale"].as_i64().unwrap() as u32),
                "{label}"
            );
            assert_eq!(
                i64::from(actual.phase),
                expected["phase"].as_i64().unwrap(),
                "{label}"
            );
            assert_eq!(
                actual.initialized,
                expected["initialized"].as_bool().unwrap(),
                "{label}"
            );
            let history = decode(&expected["history"]);
            for (i, (sample, bytes)) in actual.history.iter().zip(history.chunks(4)).enumerate() {
                let bits = u32::from_le_bytes(bytes.try_into().unwrap());
                assert!(same_float(*sample, bits), "{label} history {i}");
            }
        }
    }
    assert!(listed.next().is_none(), "{context}: unmatched upsampler");
}

#[derive(Debug, Default)]
struct Replay {
    quanta: usize,
    rejected_updates: usize,
    update_faults: usize,
    generation_faults: usize,
    process_faults: usize,
    skipped_quanta: usize,
    device_buffers: usize,
    surround_buffers: usize,
    upsampled_quanta: usize,
    circular_quanta: usize,
    compared_samples: usize,
}

fn replay(records: &str) -> Replay {
    let mut summary = Replay::default();
    let mut state = None;
    let mut guest = None;
    let mut sink_count = 0;
    let mut ended = false;
    for line in records.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let context = format!(
            "trace{} {} REV{} quantum{}",
            record["trace"], record["scenario"], record["revision"], record["quantum"]
        );
        if record["quantum"] == 0 {
            let config = RendererConfiguration::parse(&decode(&record["configuration"])).unwrap();
            sink_count = config.sink_count as usize;
            let mut created = RendererState::new(
                config,
                jinnxd_audio::renderer::RendererPlatform::Switch,
                config.work_buffer_size(),
            )
            .unwrap();
            created.set_device_channels(match record["channels"].as_u64().unwrap() {
                2 => DeviceChannels::Stereo,
                6 => DeviceChannels::Surround,
                other => panic!("{context}: {other} device channels"),
            });
            state = Some(created);
            guest = Some(memory(&record));
            ended = false;
        }
        assert!(!ended, "{context}: record after the recorded fault");
        summary.quanta += 1;
        let state = state.as_mut().unwrap();
        let guest = guest.as_ref().unwrap();
        let input = sparse(&record["input"]);
        let expected = sparse(&record["output"]);
        let mut output = vec![0x5a; expected.len()];
        let update = state.update(&input, &mut output, &mut []);
        if !record["updateFault"].is_null() {
            assert!(
                matches!(update, Err(RenderFault::IndexRange("sink type"))),
                "{context}: expected an update fault, got {update:?}"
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
        let render = state.render_quantum_with_submission(guest, 0, || submitted.set(true));
        COUNTING.set(false);
        let allocations = ALLOCATIONS.get();
        let render = render.map(<[f32]>::to_vec);
        if !record["generationFault"].is_null() {
            assert!(
                matches!(render, Err(RenderFault::IndexRange("sink input"))) && !submitted.get(),
                "{context}: expected a generation fault, got {render:?}"
            );
            summary.generation_faults += 1;
            ended = true;
            continue;
        }
        assert!(submitted.get(), "{context}: {render:?}");
        assert_eq!(allocations, 0, "{context}: quantum allocated");
        summary.skipped_quanta += usize::from(record["skipped"].as_u64().unwrap() > 0);
        if let Some(fault) = record["processFault"].as_str() {
            let expected = match fault {
                // Upsampler and device buffer slices, the pooled device array
                // and mix depop indices.
                "ArgumentOutOfRangeException" | "IndexOutOfRangeException" => {
                    matches!(render, Err(RenderFault::IndexRange(_)))
                }
                // The recording's software memory dereferences an unmapped page.
                "NullReferenceException" => matches!(
                    render,
                    Err(RenderFault::Memory(GuestMemoryError::Unmapped { .. }))
                ),
                // Negative PCM spans of resent shorter waves.
                "OverflowException" => matches!(
                    render,
                    Err(RenderFault::Memory(GuestMemoryError::OutOfRange))
                ),
                _ => false,
            };
            assert!(expected, "{context}: expected {fault}, got {render:?}");
            summary.process_faults += 1;
        } else if let Err(error) = &render {
            panic!("{context}: {error}");
        }

        let expected_buffers = record["device"].as_array().unwrap();
        let actual_buffers: Vec<_> = state.device_buffers().collect();
        assert_eq!(
            actual_buffers.len(),
            expected_buffers.len(),
            "{context}: device buffers"
        );
        for (i, (actual, expected)) in actual_buffers.iter().zip(expected_buffers).enumerate() {
            assert_eq!(
                u64::from(actual.channel_count),
                expected["channels"].as_u64().unwrap(),
                "{context}: device buffer {i}"
            );
            let samples: Vec<i16> = decode(&expected["data"])
                .chunks(2)
                .map(|bytes| i16::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            let mismatch = actual
                .samples
                .iter()
                .zip(&samples)
                .position(|(a, b)| a != b);
            assert_eq!(
                actual.samples.len(),
                samples.len(),
                "{context}: device buffer {i}"
            );
            assert!(
                mismatch.is_none(),
                "{context}: device buffer {i} sample {mismatch:?}"
            );
            summary.device_buffers += 1;
            summary.surround_buffers += usize::from(actual.channel_count == 6);
        }

        for region in record["memory"].as_array().unwrap() {
            let address = region["address"].as_u64().unwrap();
            let expected = sparse(&region["data"]);
            let mut actual = vec![0; expected.len()];
            guest.read(address, &mut actual).unwrap();
            let mismatch = actual.iter().zip(&expected).position(|(a, b)| a != b);
            assert!(
                mismatch.is_none(),
                "{context}: guest memory {address:#x} + {mismatch:?}"
            );
            summary.circular_quanta += usize::from(expected.iter().any(|byte| *byte != 0));
        }

        compare_upsamplers(&context, state, sink_count, &record);
        summary.upsampled_quanta += usize::from(
            (0..sink_count).any(|sink| state.upsampler_states(sink).is_some_and(|s| !s.is_empty())),
        );

        if let (Ok(actual), false) = (&render, record["samples"].is_null()) {
            let expected = sparse(&record["samples"]);
            assert_eq!(actual.len() * 4, expected.len(), "{context}");
            for (i, (sample, bytes)) in actual.iter().zip(expected.chunks(4)).enumerate() {
                let bits = u32::from_le_bytes(bytes.try_into().unwrap());
                assert!(same_float(*sample, bits), "{context}: mix sample {i}");
            }
            summary.compared_samples += 1;
        }
    }
    summary
}

#[test]
fn sinks_match_the_recorded_device_pcm_guest_memory_and_states() {
    let summary = replay(include_str!(
        "../../../tests/fixtures/audio-renderer-sinks.jsonl"
    ));
    println!("{summary:?}");
    // Each outcome class must occur so a replay cannot pass by skipping it.
    assert!(summary.device_buffers > 50, "{summary:?}");
    assert!(summary.surround_buffers > 0, "{summary:?}");
    assert!(summary.upsampled_quanta > 10, "{summary:?}");
    assert!(summary.circular_quanta > 10, "{summary:?}");
    assert!(summary.update_faults > 0, "{summary:?}");
    assert!(summary.generation_faults > 0, "{summary:?}");
    assert!(summary.process_faults > 0, "{summary:?}");
    assert!(summary.skipped_quanta > 0, "{summary:?}");
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_sink_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-sinks-full.jsonl"
    );
    let records = std::fs::read_to_string(path).unwrap();
    let summary = replay(&records);
    println!("{summary:?}");
    assert!(summary.device_buffers > 1000, "{summary:?}");
    assert!(summary.compared_samples > 1000, "{summary:?}");
    assert!(summary.circular_quanta > 500, "{summary:?}");
    assert!(summary.process_faults > 0, "{summary:?}");
}

fn trace(scenario: &str) -> Vec<Value> {
    include_str!("../../../tests/fixtures/audio-renderer-sinks.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|record| record["scenario"] == scenario)
        .collect()
}

fn traced_state(record: &Value) -> (RendererState, u32) {
    let config = RendererConfiguration::parse(&decode(&record["configuration"])).unwrap();
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        config.work_buffer_size(),
    )
    .unwrap();
    let channels = record["channels"].as_u64().unwrap() as u32;
    state.set_device_channels(if channels == 6 {
        DeviceChannels::Surround
    } else {
        DeviceChannels::Stereo
    });
    (state, channels)
}

/// Captured device buffers of one quantum as the queue should receive them:
/// in command order, a buffer without channels as a quantum of silence.
fn queued_pcm(record: &Value, channels: u32) -> Vec<i16> {
    let mut samples = Vec::new();
    for buffer in record["device"].as_array().unwrap() {
        if buffer["channels"] == 0 {
            samples.resize(samples.len() + 240 * channels as usize, 0);
            continue;
        }
        samples.extend(
            decode(&buffer["data"])
                .chunks(2)
                .map(|bytes| i16::from_le_bytes(bytes.try_into().unwrap())),
        );
    }
    samples
}

#[test]
fn completed_quanta_queue_buffers_once_without_allocation() {
    // Stereo and surround devices, an empty stereo sink, upsampling, two
    // device sinks in one quantum, a faulting device sink, and a faulting
    // device sink after one that appended its buffer.
    for scenario in [
        "device-stereo",
        "surround",
        "stereo-empty",
        "upsample-160",
        "multiple",
        "stereo-mono",
        "fault-after-device",
    ] {
        let records = trace(scenario);
        let (mut state, channels) = traced_state(&records[0]);
        let guest = memory(&records[0]);
        let (queue, mut consumer) = PcmPlaybackQueue::new(channels, 4800).unwrap();
        queue.start().unwrap();
        for record in &records {
            let context = format!("{scenario} quantum {}", record["quantum"]);
            let input = sparse(&record["input"]);
            let mut output = vec![0; sparse(&record["output"]).len()];
            state.update(&input, &mut output, &mut []).unwrap();
            ALLOCATIONS.set(0);
            COUNTING.set(true);
            let completed = state.render_quantum(&guest).is_ok();
            state.append_device_output(&*queue);
            // Buffers are handed over once; nothing replays them.
            state.append_device_output(&*queue);
            COUNTING.set(false);
            assert_eq!(ALLOCATIONS.get(), 0, "{context}");
            assert_eq!(completed, record["processFault"].is_null(), "{context}");
            let expected = if completed {
                queued_pcm(record, channels)
            } else {
                Vec::new()
            };
            let mut actual = vec![0; queue.queued_frames() as usize * channels as usize];
            consumer.render_i16(&mut actual);
            assert_eq!(actual.len(), expected.len(), "{context}");
            assert!(actual == expected, "{context}");
        }
        assert_eq!(queue.dropped_frames(), 0, "{scenario}");
    }
}

/// Manual check on the host's default output: renders the captured stereo
/// device sink trace's graph at the renderer's 5 ms grid, quietly, and reports
/// the consumption rate, underruns and dropped frames. `PLAYBACK_SECONDS` sets
/// the duration (default 3).
#[test]
#[ignore = "plays audio on the host's default output device"]
fn renderer_device_sink_plays_on_the_default_device() {
    use jinnxd_audio::native::NativePlayback;
    use std::time::{Duration, Instant};
    let seconds: u64 = std::env::var("PLAYBACK_SECONDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3);
    let record = &trace("device-stereo")[0];
    let (mut state, channels) = traced_state(record);
    let guest = memory(record);
    let input = sparse(&record["input"]);
    let mut output = vec![0; sparse(&record["output"]).len()];
    assert_eq!(state.update(&input, &mut output, &mut []).unwrap(), 0);
    let device = NativePlayback::open(channels, 9600).unwrap();
    assert!(device.route().is_some(), "no default output device");
    device.set_volume(0.05);
    device.start().unwrap();
    let start = Instant::now();
    let mut next = start;
    let mut quanta = 0u64;
    let mut steady = None;
    while start.elapsed() < Duration::from_secs(seconds) {
        // The renderer's host-clock grid: one quantum per 5 ms period.
        state.render_quantum(&guest).unwrap();
        state.append_device_output(&*device);
        quanta += 1;
        if steady.is_none() && start.elapsed() >= Duration::from_millis(500) {
            steady = Some((
                Instant::now(),
                device.underrun_frames(),
                device.consumed_frames(),
            ));
        }
        next += Duration::from_millis(5);
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
    }
    let (since, underruns, consumed) = steady.unwrap();
    let rate = (device.consumed_frames() - consumed) as f64 / since.elapsed().as_secs_f64();
    eprintln!(
        "route={:?} quanta={quanta} rate={rate:.1} Hz latency={:?} steady underrun frames={} dropped frames={} reopens={} recovered={}",
        device.route(),
        device.latency(),
        device.underrun_frames() - underruns,
        device.dropped_frames(),
        device.reopens(),
        device.recovered_errors()
    );
    device.stop().unwrap();
    device.close();
}
