//! Sinks through the renderer session's Update and one quantum: a circular
//! buffer sink returns mixed samples to the guest, and device sinks feed the
//! session's native output.
#[path = "../../../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use super::receiver_fixture::{Receiver, session};
use super::worker_tests::{renderer_with, run_quantum};
use super::*;
use jinnxd_audio::test_support::{
    fake_output::FakeOutput,
    mix_fixture::{decode as decode_base64, sparse, wave},
};
use jinnxd_audio::{
    device::{PcmPlaybackQueue, PlaybackControl},
    native::NativePlayback,
};
use jinnxd_ipc::ServiceSession;
use jinnxd_kernel::Permission;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use region_queries::RegionQueries;
use std::time::{Duration, Instant};

/// Guest addresses of the capture's pool and circular buffer region.
const CAPTURED_POOL: u64 = 0x200000;
const CAPTURED_REGION: u64 = 0x204000;
const REGION_BYTES: usize = 0x2000;
const WAIT: Duration = Duration::from_secs(5);

fn records(scenario: &str) -> Vec<serde_json::Value> {
    include_str!("../../../../../tests/fixtures/audio-renderer-sinks.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["scenario"] == scenario)
        .collect()
}

/// The host layout of the device the trace was captured with.
fn captured_layout(records: &[serde_json::Value]) -> DeviceChannels {
    if records[0]["channels"] == 6 {
        DeviceChannels::Surround
    } else {
        DeviceChannels::Stereo
    }
}

/// Writes the trace's wave at the returned pool address in the receiver heap.
fn write_wave(receiver: &Receiver, records: &[serde_json::Value]) -> u64 {
    let pool = receiver.heap + 0x10000;
    receiver.memory.write(pool, &wave(&records[0])).unwrap();
    pool
}

/// A session for the trace in its captured layout, with its wave written.
pub(super) fn traced_session(
    receiver: &Receiver,
    records: &[serde_json::Value],
) -> (Arc<RendererRuntime>, Arc<RendererSession>, u64) {
    let configuration = serde_json::json!({
        "configuration": decode_base64(&records[0]["configuration"]),
    });
    let (runtime, object) = renderer_with(
        receiver,
        &configuration,
        Arc::new(|_| panic!("manual worker test owns its device")),
        captured_layout(records),
    );
    (runtime, object, write_wave(receiver, records))
}

/// Sends the record's Update with the captured pool, wave and circular buffer
/// addresses relocated to `pool`, compares the reply, and starts the session
/// after the first.
fn update(
    receiver: &mut Receiver,
    renderer: &mut ServiceSession,
    record: &serde_json::Value,
    pool: u64,
) {
    send_update(receiver, renderer, record, pool);
    if record["quantum"] == 0 {
        assert_eq!(receiver.call(renderer, 5, &[], &[], &[], &[]).result, 0);
    }
}

/// Sends the record's Update with the captured pool, wave, effect work buffer
/// and circular buffer addresses relocated to `pool` and compares the reply.
pub(super) fn send_update(
    receiver: &mut Receiver,
    renderer: &mut ServiceSession,
    record: &serde_json::Value,
    pool: u64,
) {
    let (result, output) = update_reply(receiver, renderer, record, pool, |_, _| {});
    assert_eq!(result, record["result"].as_u64().unwrap() as u32);
    // Circular buffer sink statuses carry the offset written two quanta earlier.
    assert_eq!(
        output,
        sparse(&record["output"]),
        "{} quantum {}",
        record["scenario"],
        record["quantum"]
    );
}

/// Sends the record's Update relocated as `send_update` does, after `edit`
/// changed the input, given the offset of its effect section, and returns the
/// result and the output.
pub(super) fn update_reply(
    receiver: &mut Receiver,
    renderer: &mut ServiceSession,
    record: &serde_json::Value,
    pool: u64,
    edit: impl FnOnce(&mut [u8], usize),
) -> (u32, Vec<u8>) {
    let mut input = sparse(&record["input"]);
    let word = |input: &[u8], offset: usize| {
        u32::from_le_bytes(input[offset..offset + 4].try_into().unwrap()) as usize
    };
    let voice = 64 + word(&input, 4) + word(&input, 8) + word(&input, 16);
    let mut sink = voice + word(&input, 12) + word(&input, 20) + word(&input, 24);
    // REV15 voice parameters move the wave buffers 24 bytes later.
    let wave = voice
        + if record["revision"].as_i64().unwrap() >= 15 {
            120
        } else {
            96
        };
    for offset in [80, wave] {
        input[offset..offset + 8].copy_from_slice(&pool.to_le_bytes());
    }
    // Effect work buffers inside the captured pool move with it.
    let effects = voice + word(&input, 12);
    for effect in (effects..effects + word(&input, 20)).step_by(192) {
        let base = u64::from_le_bytes(input[effect + 8..effect + 16].try_into().unwrap());
        if (CAPTURED_POOL..CAPTURED_POOL + 0x10000).contains(&base) {
            let relocated = pool + (base - CAPTURED_POOL);
            input[effect + 8..effect + 16].copy_from_slice(&relocated.to_le_bytes());
        }
    }
    for _ in 0..word(&input, 28) / 320 {
        if input[sink] == 2 {
            let captured = u64::from_le_bytes(input[sink + 32..sink + 40].try_into().unwrap());
            let relocated = pool + (captured - CAPTURED_POOL);
            input[sink + 32..sink + 40].copy_from_slice(&relocated.to_le_bytes());
        }
        sink += 320;
    }
    edit(&mut input, effects);
    let input_address = receiver.heap + 0x20000;
    let output_address = receiver.heap + 0x30000;
    receiver.memory.write(input_address, &input).unwrap();
    let expected = sparse(&record["output"]);
    let reply = receiver.call(
        renderer,
        4,
        &[],
        &[],
        &[(input_address, input.len() as u64)],
        &[(output_address, expected.len() as u64), (0, 0)],
    );
    let mut output = vec![0; expected.len()];
    receiver.memory.read(output_address, &mut output).unwrap();
    (reply.result, output)
}

#[test]
fn circular_buffer_sink_writes_mixed_samples_to_guest_memory() {
    // A REV1 voice in a four-buffer final mix; a used circular buffer sink
    // writes two channels per quantum and wraps after the end of its buffer.
    // The guest maps the buffer read-only and tracks it: the device write
    // ignores CPU permissions and marks the tracked page modified.
    let records = records("circular");
    assert_eq!(records.len(), 8);
    let mut receiver = Receiver::new();
    let (runtime, object, pool) = traced_session(&receiver, &records);
    let mut renderer = session(object.clone());
    let region = pool + (CAPTURED_REGION - CAPTURED_POOL);
    receiver
        .memory
        .set_memory_permission(region, PAGE_SIZE, Permission::Read)
        .unwrap();
    let tracked = receiver
        .memory
        .begin_tracking(region, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    tracked.modified_ranges().unwrap();
    let (device, _consumer) = PcmPlaybackQueue::new(2, 512).unwrap();
    device.start().unwrap();
    let mut written = 0;
    for (quantum, record) in records.iter().enumerate() {
        update(&mut receiver, &mut renderer, record, pool);
        run_quantum(&object, device.clone());
        {
            let state = object.inner.lock().unwrap();
            assert!(state.retired.is_none());
        }
        assert_eq!(
            tracked.modified_ranges().unwrap().len(),
            1,
            "tracked write after quantum {quantum}"
        );
        let captured = record["memory"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["address"] == CAPTURED_REGION)
            .unwrap();
        let expected = sparse(&captured["data"]);
        assert_eq!(expected.len(), REGION_BYTES);
        let mut guest = vec![0; REGION_BYTES];
        receiver.memory.read(region, &mut guest).unwrap();
        assert_eq!(guest, expected, "guest buffer after quantum {quantum}");
        written = guest.iter().filter(|byte| **byte != 0).count();
    }
    // The guest observes the mixed PCM16 samples in its own memory.
    assert!(written > 0x80);
    // A circular buffer sink has no device output.
    assert_eq!(device.queued_frames(), 0);
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}

/// A native output in the renderer's layout on a scripted default device with
/// `device` channels, started.
fn native_output(
    requested: u32,
    device: u32,
) -> (Arc<NativePlayback>, jinnxd_audio::native::OutputSink) {
    let host = FakeOutput::new(Some(device));
    let output = NativePlayback::open_with(host.clone(), requested, 4800).unwrap();
    output.start().unwrap();
    (output, host.wait_stream(1, WAIT).sink)
}

/// Renders everything queued on `output` through its stream callback.
fn drain(
    output: &NativePlayback,
    sink: &jinnxd_audio::native::OutputSink,
    channels: u32,
) -> Vec<i16> {
    let consumed = output.consumed_frames();
    let mut samples = vec![0; 4800 * channels as usize];
    sink.render(&mut samples, channels as usize);
    samples.truncate((output.consumed_frames() - consumed) as usize * channels as usize);
    samples
}

fn device_pcm(record: &serde_json::Value, channels: u32) -> Vec<i16> {
    let mut samples = Vec::new();
    for buffer in record["device"].as_array().unwrap() {
        if buffer["channels"] == 0 {
            samples.resize(samples.len() + 240 * channels as usize, 0);
        } else {
            samples.extend(
                decode_base64(&buffer["data"])
                    .chunks(2)
                    .map(|bytes| i16::from_le_bytes(bytes.try_into().unwrap())),
            );
        }
    }
    samples
}

/// Runs a trace through the session in its captured layout, comparing the
/// output of a `device`-channel device after each quantum with `expected`,
/// then stops the session, whose quanta then hand nothing over.
fn play_trace(scenario: &str, device: u32, expected: impl Fn(&serde_json::Value) -> Vec<i16>) {
    let records = records(scenario);
    let mut receiver = Receiver::new();
    let (runtime, object, pool) = traced_session(&receiver, &records);
    let mut renderer = session(object.clone());
    let (output, sink) = native_output(captured_layout(&records).count(), device);
    for record in &records {
        update(&mut receiver, &mut renderer, record, pool);
        run_quantum(&object, output.clone());
        assert_eq!(
            drain(&output, &sink, device),
            expected(record),
            "{scenario} on {device} channels, quantum {}",
            record["quantum"]
        );
    }
    assert_eq!(
        receiver.call(&mut renderer, 6, &[], &[], &[], &[]).result,
        0
    );
    run_quantum(&object, output.clone());
    run_quantum(&object, output.clone());
    assert!(
        drain(&output, &sink, device).is_empty(),
        "{scenario} stopped"
    );
    assert_eq!(output.dropped_frames(), 0);
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
    output.close();
}

#[test]
fn device_sinks_feed_the_native_output_until_stopped() {
    // Stereo and surround device sinks, a six-input sink down-mixed for a
    // stereo layout, a stereo sink without inputs that queues a quantum of
    // silence instead of replaying earlier samples, and two device sinks that
    // each append a quantum per period.
    for (scenario, channels) in [
        ("device-stereo", 2),
        ("surround", 6),
        ("downmix", 2),
        ("stereo-empty", 2),
        ("multiple", 2),
    ] {
        play_trace(scenario, channels, |record| device_pcm(record, channels));
    }
}

#[test]
fn renderer_layout_plays_on_mono_four_and_eight_channel_devices() {
    // The renderer keeps its stereo layout; the callback fills front left and
    // right of wider devices and down-mixes for a mono device.
    let mono =
        |left: i16, right: i16| ((i64::from(left) * 32833 + i64::from(right) * 32833) >> 16) as i16;
    for device in [1u32, 4, 8] {
        play_trace("device-stereo", device, |record| {
            device_pcm(record, 2)
                .chunks_exact(2)
                .flat_map(|frame| {
                    let mut mapped = vec![0; device as usize];
                    if device == 1 {
                        mapped[0] = mono(frame[0], frame[1]);
                    } else {
                        mapped[..2].copy_from_slice(frame);
                    }
                    mapped
                })
                .collect()
        });
    }
}

#[test]
fn faulted_quantum_feeds_nothing() {
    // One input on a stereo device faults inside the device sink command; in
    // the second trace a device sink faults after another appended its buffer.
    for scenario in ["stereo-mono", "fault-after-device"] {
        let records = records(scenario);
        if scenario == "fault-after-device" {
            // The first sink's buffer is appended before the failure.
            assert_eq!(records[0]["device"].as_array().unwrap().len(), 1);
        }
        let mut receiver = Receiver::new();
        let (runtime, object, pool) = traced_session(&receiver, &records);
        let mut renderer = session(object.clone());
        let (output, sink) = native_output(2, 2);
        update(&mut receiver, &mut renderer, &records[0], pool);
        run_quantum(&object, output.clone());
        assert!(object.inner.lock().unwrap().retired.is_some());
        run_quantum(&object, output.clone());
        assert!(drain(&output, &sink, 2).is_empty(), "{scenario}");
        renderer.close().unwrap();
        runtime.shutdown().unwrap();
        output.close();
    }
}

/// Opens a renderer for `records` through `manager` with its wave written.
fn open_traced(
    receiver: &mut Receiver,
    manager: &mut jinnxd_ipc::ServiceSession,
    records: &[serde_json::Value],
) -> (jinnxd_ipc::ServiceSession, u64) {
    let configuration = decode_base64(&records[0]["configuration"]);
    let mut arguments = [0; 80];
    arguments[..52].copy_from_slice(&configuration);
    let work_size = RendererConfiguration::parse(&configuration)
        .unwrap()
        .work_buffer_size();
    arguments[64..72].copy_from_slice(&work_size.to_le_bytes());
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    receiver.send_pid = true;
    let reply = receiver.call(manager, 3, &arguments, &[process], &[], &[]);
    receiver.send_pid = false;
    assert_eq!(reply.result, 0);
    (
        receiver.children.pop().unwrap(),
        write_wave(receiver, records),
    )
}

#[test]
fn one_host_layout_sets_active_channels_outputs_and_device_mix() {
    // The device service's active channel count, the renderer's output
    // devices and its DSP channel count all use one host layout. The
    // same six-input device sink is down-mixed to stereo for a stereo layout
    // and keeps six channels for a surround layout.
    for (layout, scenario) in [
        (DeviceChannels::Stereo, "downmix"),
        (DeviceChannels::Surround, "surround"),
    ] {
        let records = records(scenario);
        assert_eq!(captured_layout(&records), layout);
        let mut receiver = Receiver::new();
        let outputs = Arc::new(Mutex::new(Vec::new()));
        let opened = outputs.clone();
        let runtime = RendererRuntime::with_control(
            &receiver.server,
            Arc::new(move |channels| {
                let (queue, consumer) = PcmPlaybackQueue::new(channels, 4800)?;
                opened.lock().unwrap().push((queue.clone(), consumer));
                Ok(queue)
            }),
            layout,
            Arc::default(),
            monotonic_renderer_ticks(jinnxd_content::GuestTarget::Nx1),
        )
        .unwrap();
        let mut manager = session(RendererManager::new(
            runtime.clone(),
            AudioDeviceRegistry::new(layout, jinnxd_audio::renderer::RendererPlatform::Switch),
            jinnxd_audio::renderer::RendererPlatform::Switch,
        ));
        assert_eq!(
            receiver
                .call(&mut manager, 2, &1u64.to_le_bytes(), &[], &[], &[])
                .result,
            0
        );
        let mut device = receiver.children.pop().unwrap();
        assert_eq!(
            receiver.call(&mut device, 5, &[], &[], &[], &[]).data,
            layout.count().to_le_bytes()
        );
        let (mut renderer, pool) = open_traced(&mut receiver, &mut manager, &records);
        let (output, mut consumer) = outputs.lock().unwrap().remove(0);
        assert_eq!(output.channel_count(), layout.count());
        // The first quantum after Start renders the first Update's graph.
        update(&mut receiver, &mut renderer, &records[0], pool);
        let deadline = Instant::now() + WAIT;
        while output.queued_frames() < 240 {
            assert!(Instant::now() < deadline, "no quantum reached the output");
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut played = vec![0; 240 * layout.count() as usize];
        consumer.render_i16(&mut played);
        assert_eq!(
            played,
            device_pcm(&records[0], layout.count()),
            "{scenario}"
        );
        renderer.close().unwrap();
        device.close().unwrap();
        manager.close().unwrap();
        runtime.shutdown().unwrap();
    }
}
