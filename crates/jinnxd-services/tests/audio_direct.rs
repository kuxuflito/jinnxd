#[path = "support/audio_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_audio::device::{DirectOutput, PcmPlaybackQueue, PlaybackControl};
use jinnxd_ipc::Service;
use jinnxd_memory::GuestMemory;
use jinnxd_services::audio::direct::DirectAudioSession;
use receiver_fixture::{Receiver, session};
use std::sync::Arc;

#[derive(serde::Deserialize)]
struct RecordedCase {
    name: String,
    pcm: Vec<i16>,
    played: u64,
    consumed: Vec<bool>,
    #[serde(rename = "beforePlayed")]
    before_played: Option<u64>,
    #[serde(rename = "beforeConsumed")]
    before_consumed: Option<Vec<bool>>,
    signaled: bool,
}
fn recorded_case(name: &str) -> RecordedCase {
    #[derive(serde::Deserialize)]
    struct Capture {
        cases: Vec<RecordedCase>,
    }
    let capture: Capture =
        serde_json::from_str(include_str!("data/audio-device-source.json")).unwrap();
    capture
        .cases
        .into_iter()
        .find(|case| case.name == name)
        .unwrap()
}

fn attach(receiver: &Receiver, object: Arc<DirectAudioSession>) -> Arc<DirectAudioSession> {
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    object.attach_host(&receiver.server, process).unwrap();
    object
}
fn output(receiver: &Receiver, device: Arc<dyn DirectOutput>) -> Arc<DirectAudioSession> {
    attach(
        receiver,
        DirectAudioSession::output(
            &receiver.server.scheduler_wake(),
            device,
            receiver.memory.clone(),
        ),
    )
}
fn output_channels(
    receiver: &Receiver,
    device: Arc<dyn DirectOutput>,
    channels: u32,
) -> Arc<DirectAudioSession> {
    attach(
        receiver,
        DirectAudioSession::output_channels(
            &receiver.server.scheduler_wake(),
            device,
            receiver.memory.clone(),
            channels,
        ),
    )
}
fn input(receiver: &Receiver, channels: u32) -> Arc<DirectAudioSession> {
    attach(
        receiver,
        DirectAudioSession::input(
            &receiver.server.scheduler_wake(),
            receiver.memory.clone(),
            channels,
        ),
    )
}

fn append(
    receiver: &mut Receiver,
    session: &mut jinnxd_ipc::ServiceSession,
    tag: u64,
    address: u64,
    frames: usize,
) -> u32 {
    append_bytes(receiver, session, 3, tag, address, frames * 4)
}
fn append_bytes(
    receiver: &mut Receiver,
    session: &mut jinnxd_ipc::ServiceSession,
    command: u32,
    tag: u64,
    address: u64,
    size: usize,
) -> u32 {
    let descriptor = receiver.heap + 0x4000;
    let mut bytes = [0; 40];
    bytes[8..16].copy_from_slice(&address.to_le_bytes());
    bytes[24..32].copy_from_slice(&(size as u64).to_le_bytes());
    receiver.memory.write(descriptor, &bytes).unwrap();
    receiver.auto_send = command == 7;
    let result = receiver
        .call(
            session,
            command,
            &tag.to_le_bytes(),
            &[],
            &[(descriptor, 40)],
            &[],
        )
        .result;
    receiver.auto_send = false;
    result
}
fn scalar(
    receiver: &mut Receiver,
    session: &mut jinnxd_ipc::ServiceSession,
    command: u32,
) -> Vec<u8> {
    let reply = receiver.call(session, command, &[], &[], &[], &[]);
    assert_eq!(reply.result, 0);
    reply.data
}
#[test]
fn output_snapshots_samples_until_complete_consumption() {
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output(&receiver, queue.clone());
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    receiver
        .memory
        .write(address, &[100, 0, 156, 255, 200, 0, 56, 255])
        .unwrap();
    assert_eq!(append(&mut receiver, &mut audio, 77, address, 2), 0);
    receiver.memory.write(address, &[0; 8]).unwrap();
    let event = receiver
        .call(&mut audio, 4, &[], &[], &[], &[])
        .copy_handles[0];
    let readable = receiver.server.readable_event_from_handle(event).unwrap();
    assert!(!readable.is_signaled());
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    let mut sample = [0; 2];
    callback.render_i16(&mut sample);
    assert_eq!(sample, [100, -100]);
    object.update();
    assert!(!readable.is_signaled());
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 1u32.to_le_bytes());
    callback.render_i16(&mut sample);
    assert_eq!(sample, [200, -200]);
    object.update();
    assert!(readable.is_signaled());
    assert_eq!(scalar(&mut receiver, &mut audio, 10), 2u64.to_le_bytes());
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 8)]);
    assert_eq!(reply.data, 1u32.to_le_bytes());
    let mut tag = [0; 8];
    receiver.memory.read(tags, &mut tag).unwrap();
    assert_eq!(tag, 77u64.to_le_bytes());
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 0u32.to_le_bytes());
    object.close().unwrap();
}
#[test]
fn empty_output_waits_for_native_consumption() {
    let reference = recorded_case("zero+frame");
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    assert_eq!(append(&mut receiver, &mut audio, 1, address, 0), 0);
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    callback.render_i16(&mut [0; 2]);
    object.update();
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 1u32.to_le_bytes());
    receiver.memory.write(address + 4, &[1, 2, 3, 4]).unwrap();
    assert_eq!(append(&mut receiver, &mut audio, 2, address + 4, 1), 0);
    let mut frame = [0; 2];
    callback.render_i16(&mut frame);
    assert_eq!(frame.as_slice(), reference.pcm);
    object.update();
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 0u32.to_le_bytes());
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 16)]);
    assert_eq!(reply.data, 2u32.to_le_bytes());
    let mut released = [0; 16];
    receiver.memory.read(tags, &mut released).unwrap();
    assert_eq!(
        released,
        [1u64, 2].map(u64::to_le_bytes).concat().as_slice()
    );
    object.close().unwrap();
}
#[test]
fn stop_releases_hardware_and_retains_pending_buffers() {
    let mut receiver = Receiver::new();
    let (queue, _) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    for tag in 1..=6 {
        assert_eq!(append(&mut receiver, &mut audio, tag, address, 1), 0);
    }
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 6u32.to_le_bytes());
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    assert_eq!(
        receiver.call(&mut audio, 1, &[], &[], &[], &[]).result,
        1177
    );
    assert_eq!(receiver.call(&mut audio, 2, &[], &[], &[], &[]).result, 0);
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 2u32.to_le_bytes());
    assert_eq!(scalar(&mut receiver, &mut audio, 10), 0u64.to_le_bytes());
    assert_eq!(scalar(&mut receiver, &mut audio, 11), [0]);
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 48)]);
    assert_eq!(reply.data, 4u32.to_le_bytes());
    let mut returned = [0; 32];
    receiver.memory.read(tags, &mut returned).unwrap();
    assert_eq!(
        returned,
        [1u64, 2, 3, 4].map(u64::to_le_bytes).concat().as_slice()
    );
    object.close().unwrap();
}
#[test]
fn input_queues_silence_and_rejects_uac_append() {
    let mut receiver = Receiver::new();
    let object = input(&receiver, 2);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    receiver.memory.write(address, &[7; 8]).unwrap();
    assert_eq!(append(&mut receiver, &mut audio, 9, address, 2), 0);
    let mut captured = [9; 8];
    receiver.memory.read(address, &mut captured).unwrap();
    assert_eq!(captured, [0; 8]);
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    object.update();
    assert_eq!(scalar(&mut receiver, &mut audio, 11), 0u32.to_le_bytes());
    let descriptor = receiver.heap + 0x4000;
    let copied = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    assert_eq!(
        receiver
            .call(
                &mut audio,
                7,
                &9u64.to_le_bytes(),
                &[copied],
                &[(descriptor, 40)],
                &[]
            )
            .result,
        4249
    );
    object.close().unwrap();
}

#[test]
fn duplicate_sample_addresses_group_completions() {
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    for tag in [91, 92] {
        assert_eq!(append(&mut receiver, &mut audio, tag, address, 1), 0);
    }
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    callback.render_i16(&mut [0; 2]);
    object.update();
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 2u32.to_le_bytes());
    callback.render_i16(&mut [0; 2]);
    object.update();
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 0u32.to_le_bytes());
    object.close().unwrap();
}

#[test]
fn released_entries_hold_ring_slots_until_tags_are_popped() {
    let mut receiver = Receiver::new();
    let (queue, _) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    for tag in 0..32 {
        assert_eq!(append(&mut receiver, &mut audio, tag, address, 1), 0);
    }
    assert_eq!(append(&mut receiver, &mut audio, 32, address, 1), 4249);
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    receiver.call(&mut audio, 2, &[], &[], &[], &[]);
    assert_eq!(append(&mut receiver, &mut audio, 32, address, 1), 4249);
    let contains = receiver.call(&mut audio, 6, &0u64.to_le_bytes(), &[], &[], &[]);
    assert_eq!(contains.data, [1]);
    let target = receiver.heap + 0x6000;
    receiver.call(&mut audio, 5, &[], &[], &[], &[(target, 8)]);
    assert_eq!(append(&mut receiver, &mut audio, 32, address, 1), 0);
    assert_eq!(
        receiver
            .call(&mut audio, 6, &0u64.to_le_bytes(), &[], &[], &[])
            .data,
        [0]
    );
}
#[test]
fn null_output_descriptor_returns_ring_full_without_side_effect() {
    let mut receiver = Receiver::new();
    let (queue, _) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object);
    let event = receiver
        .call(&mut audio, 4, &[], &[], &[], &[])
        .copy_handles[0];
    let readable = receiver.server.readable_event_from_handle(event).unwrap();
    let target = receiver.heap + 0x6000;
    receiver.memory.write(target, &[0xAA; 16]).unwrap();
    assert_eq!(
        receiver
            .call(&mut audio, 5, &[], &[], &[], &[(target, 16)])
            .data,
        [0; 4]
    );
    let mut actual = [0; 16];
    receiver.memory.read(target, &mut actual).unwrap();
    assert_eq!(&actual[..8], [0; 8]);
    assert_eq!(&actual[8..], [0xAA; 8]);
    assert_eq!(
        receiver
            .call(
                &mut audio,
                3,
                &55u64.to_le_bytes(),
                &[],
                &[(target, 0)],
                &[]
            )
            .result,
        4249
    );
    for command in [3, 7] {
        for size in [0, 8] {
            assert_eq!(
                append_bytes(&mut receiver, &mut audio, command, 66, 0, size),
                4249
            );
        }
    }
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 0u32.to_le_bytes());
    assert!(!readable.is_signaled());
}
#[test]
fn close_releases_handles_despite_retained_native_copies() {
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = DirectAudioSession::output(
        &receiver.server.scheduler_wake(),
        queue.clone(),
        receiver.memory.clone(),
    );
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    object.attach_host(&receiver.server, process).unwrap();
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    assert_eq!(append(&mut receiver, &mut audio, 1, address, 1), 0);
    let event = receiver
        .call(&mut audio, 4, &[], &[], &[], &[])
        .copy_handles[0];
    let readable = receiver.server.readable_event_from_handle(event).unwrap();
    object.close().unwrap();
    object.close().unwrap();
    assert!(readable.is_signaled());
    assert!(receiver.server.process_from_handle(process).is_none());
    assert!(receiver.server.readable_event_from_handle(event).is_none());
    callback.render_i16(&mut [9; 2]);
    assert_eq!(
        receiver.call(&mut audio, 1, &[], &[], &[], &[]).result,
        1177
    );
}
#[test]
fn started_flush_discards_hardware_and_retains_pending_entries() {
    let mut receiver = Receiver::new();
    let (queue, _) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object);
    let address = receiver.heap + 0x5000;
    for tag in 0..6 {
        append(&mut receiver, &mut audio, tag, address, 1);
    }
    let event = receiver
        .call(&mut audio, 4, &[], &[], &[], &[])
        .copy_handles[0];
    let readable = receiver.server.readable_event_from_handle(event).unwrap();
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    assert_eq!(scalar(&mut receiver, &mut audio, 11), [0]);
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 2u32.to_le_bytes());
    assert!(!readable.is_signaled());
}
#[test]
fn large_buffers_complete_after_incremental_native_upload() {
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 1).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    receiver
        .memory
        .write(address, &[1, 0, 255, 255, 2, 0, 254, 255, 3, 0, 253, 255])
        .unwrap();
    append(&mut receiver, &mut audio, 99, address, 3);
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    for expected in [1, 2, 3] {
        let mut sample = [0; 2];
        callback.render_i16(&mut sample);
        assert_eq!(sample, [expected, -expected]);
        object.update();
        assert_eq!(
            scalar(&mut receiver, &mut audio, 9),
            u32::from(expected != 3).to_le_bytes()
        );
    }
}
#[test]
fn surround_downmix_uses_fixed_coefficients_and_saturation() {
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let object = output_channels(&receiver, queue, 6);
    let mut audio = session(object);
    let address = receiver.heap + 0x5000;
    let descriptor = receiver.heap + 0x4000;
    let samples = [1000i16, -1000, 2000, 3000, 4000, -4000];
    receiver
        .memory
        .write(address, &samples.map(i16::to_le_bytes).concat())
        .unwrap();
    let mut bytes = [0; 40];
    bytes[8..16].copy_from_slice(&address.to_le_bytes());
    bytes[24..32].copy_from_slice(&12u64.to_le_bytes());
    receiver.memory.write(descriptor, &bytes).unwrap();
    assert_eq!(
        receiver
            .call(
                &mut audio,
                3,
                &77u64.to_le_bytes(),
                &[],
                &[(descriptor, 40)],
                &[]
            )
            .result,
        0
    );
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    let mut output = [0; 2];
    callback.render_i16(&mut output);
    assert_eq!(output, [5995, -1661]);
}

#[test]
fn raw_pcm_tails_join_frames_across_descriptors() {
    let reference = recorded_case("3+5");
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 1).unwrap();
    let object = output(&receiver, queue.clone());
    let mut audio = session(object.clone());
    let event = receiver
        .call(&mut audio, 4, &[], &[], &[], &[])
        .copy_handles[0];
    let readable = receiver.server.readable_event_from_handle(event).unwrap();
    let first = receiver.heap + 0x5000;
    let second = first + 0x100;
    receiver.memory.write(first, &[1, 2, 3]).unwrap();
    receiver.memory.write(second, &[4, 5, 6, 7, 8]).unwrap();
    assert_eq!(append_bytes(&mut receiver, &mut audio, 3, 10, first, 3), 0);
    assert_eq!(append_bytes(&mut receiver, &mut audio, 7, 20, second, 5), 0);
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    let mut frame = [0; 2];
    callback.render_i16(&mut frame);
    assert_eq!(frame.as_slice(), &reference.pcm[..2]);
    object.update();
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 0u32.to_le_bytes());
    assert_eq!(scalar(&mut receiver, &mut audio, 10), 1u64.to_le_bytes());
    callback.render_i16(&mut frame);
    assert_eq!(frame.as_slice(), &reference.pcm[2..]);
    object.update();
    assert_eq!(queue.consumed_frames(), 2);
    assert_eq!(
        scalar(&mut receiver, &mut audio, 10),
        reference.played.to_le_bytes()
    );
    assert_eq!(readable.is_signaled(), reference.signaled);
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 16)]);
    assert_eq!(reply.data, 2u32.to_le_bytes());
    assert_eq!(
        u32::from_le_bytes(reply.data.try_into().unwrap()) as usize,
        reference
            .consumed
            .iter()
            .filter(|consumed| **consumed)
            .count()
    );
    let mut released = [0; 16];
    receiver.memory.read(tags, &mut released).unwrap();
    assert_eq!(
        released,
        [10u64, 20].map(u64::to_le_bytes).concat().as_slice()
    );
    object.close().unwrap();
}
#[test]
fn stop_retains_raw_tail_for_the_next_descriptor() {
    let reference = recorded_case("stop2+2");
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 1).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    receiver.memory.write(address, &[1, 2, 3, 4]).unwrap();
    assert_eq!(
        append_bytes(&mut receiver, &mut audio, 3, 10, address, 2),
        0
    );
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    receiver.call(&mut audio, 2, &[], &[], &[], &[]);
    receiver.memory.write(address, &[9, 9]).unwrap();
    assert_eq!(
        append_bytes(&mut receiver, &mut audio, 3, 20, address + 2, 2),
        0
    );
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    let mut frame = [0; 2];
    callback.render_i16(&mut frame);
    assert_eq!(frame.as_slice(), reference.pcm);
    object.update();
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 0u32.to_le_bytes());
    assert_eq!(
        scalar(&mut receiver, &mut audio, 10),
        reference.played.to_le_bytes()
    );
    object.close().unwrap();
}

#[test]
fn raw_tail_prefix_bulk_and_suffix_resume_from_owned_snapshots() {
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 1).unwrap();
    let object = output(&receiver, queue);
    let mut audio = session(object.clone());
    let address = receiver.heap + 0x5000;
    let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    receiver.memory.write(address, &bytes).unwrap();
    for (tag, offset, size) in [(1, 0, 3), (2, 3, 10), (3, 13, 3)] {
        assert_eq!(
            append_bytes(&mut receiver, &mut audio, 3, tag, address + offset, size),
            0
        );
    }
    receiver.memory.write(address, &[0; 16]).unwrap();
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    for bytes in bytes.chunks_exact(4) {
        let mut frame = [0; 2];
        callback.render_i16(&mut frame);
        assert_eq!(
            frame,
            [
                i16::from_le_bytes([bytes[0], bytes[1]]),
                i16::from_le_bytes([bytes[2], bytes[3]]),
            ]
        );
        object.update();
    }
    // Descriptor accounting discards each partial frame even though
    // all four complete frames reached the native PCM queue.
    assert_eq!(scalar(&mut receiver, &mut audio, 10), 2u64.to_le_bytes());
    object.close().unwrap();
}

#[test]
fn mono_conversion_snapshots_saturation_and_partial_discard() {
    for (channels, samples, expected) in [
        (
            6,
            vec![
                32767i16, -32768, 0, 0, 32767, 0, 1000, -1000, 2000, 3000, 4000, -4000,
            ],
            [-1, 2171],
        ),
        (2, vec![32767i16, -32768, 1000, 1000], [-1, 1001]),
    ] {
        let mut receiver = Receiver::new();
        let (queue, mut callback) = PcmPlaybackQueue::new(1, 1).unwrap();
        let object = output_channels(&receiver, queue, channels);
        let mut audio = session(object.clone());
        let address = receiver.heap + 0x5000;
        let mut bytes = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<_>>();
        let partial = channels as usize * 2 - 1;
        bytes.extend(std::iter::repeat_n(255, partial));
        receiver.memory.write(address, &bytes).unwrap();
        assert_eq!(
            append_bytes(&mut receiver, &mut audio, 3, 1, address, bytes.len()),
            0
        );
        assert_eq!(
            append_bytes(&mut receiver, &mut audio, 7, 2, address, partial),
            0
        );
        receiver
            .memory
            .write(address, &vec![0; bytes.len()])
            .unwrap();
        assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
        for expected in expected {
            let mut frame = [0];
            callback.render_i16(&mut frame);
            assert_eq!(frame, [expected]);
            object.update();
        }
        let mut silence = [9];
        callback.render_i16(&mut silence);
        assert_eq!(silence, [0]);
        assert_eq!(scalar(&mut receiver, &mut audio, 10), 2u64.to_le_bytes());
        object.close().unwrap();
    }
}

#[test]
fn startup_memory_failure_retires_retained_audio_runtime() {
    use jinnxd_services::{audio::manager::DirectAudioRuntime, sdk::start_audio_user};
    let receiver = Receiver::new();
    let direct = DirectAudioRuntime::new(&receiver.server.scheduler_wake());
    direct.attach_host(&receiver.server).unwrap();
    let processes = Arc::new(std::sync::Mutex::new(
        crate::registry::create(0x60000).unwrap(),
    ));
    let failed = start_audio_user(
        &processes,
        direct.clone(),
        jinnxd_content::GuestTarget::Nx1,
        |_| panic!("memory failure precedes audio callback"),
    );
    assert!(failed.is_err());
    assert!(direct.attach_host(&receiver.server).is_err());
    jinnxd_kernel::shutdown_hosted(&processes).unwrap();
}
#[test]
fn surround_conversion_discards_partial_descriptor_frames() {
    let reference = recorded_case("converted6+6");
    let mut receiver = Receiver::new();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 8).unwrap();
    let object = output_channels(&receiver, queue.clone(), 6);
    let mut audio = session(object.clone());
    let event = receiver
        .call(&mut audio, 4, &[], &[], &[], &[])
        .copy_handles[0];
    let readable = receiver.server.readable_event_from_handle(event).unwrap();
    let address = receiver.heap + 0x5000;
    receiver
        .memory
        .write(address, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        .unwrap();
    assert_eq!(append_bytes(&mut receiver, &mut audio, 3, 1, address, 6), 0);
    assert_eq!(
        append_bytes(&mut receiver, &mut audio, 3, 2, address + 6, 6),
        0
    );
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    let mut frame = [9; 2];
    callback.render_i16(&mut frame);
    object.update();
    assert_eq!(frame, [0, 0]);
    assert_eq!(queue.consumed_frames() as usize * 2, reference.pcm.len());
    assert_eq!(
        scalar(&mut receiver, &mut audio, 10),
        reference.played.to_le_bytes()
    );
    assert_eq!(readable.is_signaled(), reference.signaled);
    // The front address prevents either hardware entry from being released.
    let expected_released = reference
        .consumed
        .iter()
        .take_while(|value| **value)
        .count();
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 16)]);
    assert_eq!(reply.data, (expected_released as u32).to_le_bytes());
    assert_eq!(
        scalar(&mut receiver, &mut audio, 9),
        (2 - expected_released as u32).to_le_bytes()
    );
    object.close().unwrap();
}

// Deterministically place a real native callback after the caller's counter
// snapshot and before the third descriptor is inserted into the driver queue.
struct CallbackDuringSnapshot {
    queue: Arc<PcmPlaybackQueue>,
    callback: std::sync::Mutex<jinnxd_audio::device::PlaybackConsumer>,
    armed: std::sync::atomic::AtomicBool,
    output: std::sync::Mutex<[i16; 4]>,
}
impl CallbackDuringSnapshot {
    /// Runs the armed callback after sampling the consumed count.
    fn consumed_frames(&self) -> u64 {
        let captured = self.queue.consumed_frames();
        if self.armed.swap(false, std::sync::atomic::Ordering::SeqCst) {
            self.callback
                .lock()
                .unwrap()
                .render_i16(&mut *self.output.lock().unwrap());
        }
        captured
    }
}
impl PlaybackControl for CallbackDuringSnapshot {
    fn channel_count(&self) -> u32 {
        self.queue.channel_count()
    }
    fn start(&self) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.start()
    }
    fn close(&self) {
        self.queue.close();
    }
}
impl DirectOutput for CallbackDuringSnapshot {
    fn append_pcm16(
        &self,
        samples: &[i16],
        channels: u32,
    ) -> Result<jinnxd_audio::device::PlaybackTicket, jinnxd_audio::device::DeviceError> {
        self.queue.append_pcm16(samples, channels)
    }
    fn prepare_direct_buffer(
        &self,
        address: u64,
        frames: u64,
    ) -> Result<jinnxd_audio::device::PreparedDirectBuffer, jinnxd_audio::device::DeviceError> {
        // The callback still occurs after an intentionally stale counter sample
        // and before descriptor enqueue; accounting now belongs to the callback.
        let _captured = self.consumed_frames();
        self.queue.prepare_direct_buffer(address, frames)
    }
    fn publish_direct_buffer(
        &self,
        prepared: jinnxd_audio::device::PreparedDirectBuffer,
    ) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.publish_direct_buffer(prepared)
    }
    fn direct_progress(&self) -> jinnxd_audio::device::DirectPlaybackProgress {
        self.queue.direct_progress()
    }
    fn refill_frames(&self, reserve: u64) -> u64 {
        self.queue.refill_frames(reserve)
    }
    fn wake_on_progress(&self, wake: jinnxd_audio::device::ProgressWake) {
        self.queue.wake_on_progress(wake);
    }
    fn stop(&self) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.stop()
    }
    fn volume(&self) -> f32 {
        self.queue.volume()
    }
    fn set_volume(&self, volume: f32) {
        self.queue.set_volume(volume);
    }
    fn status(&self) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.status()
    }
}
#[test]
fn prior_callback_excess_cannot_complete_new_buffers() {
    let reference = recorded_case("callback-before-third");
    let mut receiver = Receiver::new();
    let (queue, callback) = PcmPlaybackQueue::new(2, 8).unwrap();
    let device = Arc::new(CallbackDuringSnapshot {
        queue,
        callback: std::sync::Mutex::new(callback),
        armed: std::sync::atomic::AtomicBool::new(false),
        output: std::sync::Mutex::new([0; 4]),
    });
    let object = output(&receiver, device.clone());
    let mut audio = session(object.clone());
    let bytes = receiver.heap + 0x5000;
    receiver
        .memory
        .write(bytes, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        .unwrap();
    assert_eq!(append_bytes(&mut receiver, &mut audio, 3, 1, bytes, 3), 0);
    assert_eq!(
        append_bytes(&mut receiver, &mut audio, 3, 2, bytes + 3, 5),
        0
    );
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    device
        .armed
        .store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        append_bytes(&mut receiver, &mut audio, 3, 3, bytes + 8, 4),
        0
    );
    assert_eq!(
        device.output.lock().unwrap().as_slice(),
        &reference.pcm[..4]
    );
    object.update();
    assert_eq!(
        scalar(&mut receiver, &mut audio, 10),
        reference.before_played.unwrap().to_le_bytes()
    );
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 24)]);
    assert_eq!(reply.data, 2u32.to_le_bytes());
    let mut released = [0; 16];
    receiver.memory.read(tags, &mut released).unwrap();
    assert_eq!(
        released,
        [1u64, 2].map(u64::to_le_bytes).concat().as_slice()
    );
    for (index, consumed) in reference
        .before_consumed
        .as_ref()
        .unwrap()
        .iter()
        .enumerate()
    {
        let tag = (index as u64 + 1).to_le_bytes();
        let reply = receiver.call(&mut audio, 6, &tag, &[], &[], &[]);
        assert_eq!(reply.data, [u8::from(!consumed)]);
    }
    assert_eq!(scalar(&mut receiver, &mut audio, 9), 1u32.to_le_bytes());
    let mut third = [0; 2];
    device.callback.lock().unwrap().render_i16(&mut third);
    assert_eq!(third.as_slice(), &reference.pcm[4..]);
    object.update();
    assert_eq!(
        scalar(&mut receiver, &mut audio, 10),
        reference.played.to_le_bytes()
    );
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 24)]);
    assert_eq!(reply.data, 1u32.to_le_bytes());
    let mut released = [0; 8];
    receiver.memory.read(tags, &mut released).unwrap();
    assert_eq!(released, 3u64.to_le_bytes());
    object.close().unwrap();
}

fn released_tags(receiver: &mut Receiver, audio: &mut jinnxd_ipc::ServiceSession) -> Vec<u64> {
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(audio, 5, &[], &[], &[], &[(tags, 32)]);
    let count = u32::from_le_bytes(reply.data[..4].try_into().unwrap()) as usize;
    let mut bytes = [0; 32];
    receiver.memory.read(tags, &mut bytes).unwrap();
    bytes[..count * 8]
        .chunks_exact(8)
        .map(|tag| u64::from_le_bytes(tag.try_into().unwrap()))
        .collect()
}
/// SDL3's zombie device keeps consuming a lost default stream in real time and
/// migrates it to the next default (SDL_audio.c at SDL 3.5.0); the session
/// sees only ordinary completion.
#[test]
fn native_loss_keeps_guest_buffers_completing_across_reopen() {
    use jinnxd_audio::native::{NativePlayback, StreamEvent};
    use jinnxd_audio::test_support::fake_output::FakeOutput;
    use std::time::{Duration, Instant};
    let mut receiver = Receiver::new();
    let host = FakeOutput::new(Some(2));
    let device = NativePlayback::open_with(host.clone(), 2, 4800).unwrap();
    let object = output(&receiver, device);
    let mut audio = session(object.clone());
    let first = host.wait_stream(1, Duration::from_secs(5));
    let address = receiver.heap + 0x8000;
    receiver.memory.write(address, &[1; 960]).unwrap();
    receiver.memory.write(address + 960, &[2; 960]).unwrap();
    assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
    assert_eq!(append(&mut receiver, &mut audio, 1, address, 240), 0);
    assert_eq!(append(&mut receiver, &mut audio, 2, address + 960, 240), 0);
    let mut period = [0i16; 480];
    first.sink.render(&mut period, 2);
    assert_eq!(period, [0x0101; 480]);
    object.update();
    assert_eq!(released_tags(&mut receiver, &mut audio), [1]);

    // The rest plays out on the detached output until a stream reopens.
    first.sink.report(StreamEvent::Lost);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut released = Vec::new();
    while released.is_empty() {
        assert!(Instant::now() < deadline, "buffer 2 never completed");
        std::thread::sleep(Duration::from_millis(1));
        object.update();
        released = released_tags(&mut receiver, &mut audio);
    }
    assert_eq!(released, [2]);
    let second = host.wait_stream(2, Duration::from_secs(5));
    assert_eq!(second.channels, 2);
    receiver.memory.write(address, &[3; 960]).unwrap();
    assert_eq!(append(&mut receiver, &mut audio, 3, address, 240), 0);
    second.sink.render(&mut period, 2);
    assert_eq!(period, [0x0303; 480]);
    object.update();
    assert_eq!(released_tags(&mut receiver, &mut audio), [3]);
    assert_eq!(scalar(&mut receiver, &mut audio, 0), 0u32.to_le_bytes());
    assert_eq!(scalar(&mut receiver, &mut audio, 10), 720u64.to_le_bytes());
    object.close().unwrap();
    assert!(!second.live());
}

/// A stereo audout session keeps its layout on mono, four- and eight-channel
/// default devices: the callback fills front left and right, or down-mixes
/// to mono with the compatibility mixing coefficients.
#[test]
fn stereo_output_plays_on_mono_four_and_eight_channel_devices() {
    use jinnxd_audio::native::NativePlayback;
    use jinnxd_audio::test_support::fake_output::FakeOutput;
    use std::time::Duration;
    for (device, expected) in [
        (1u32, &[801i16][..]),
        (4, &[1000, 600, 0, 0][..]),
        (8, &[1000, 600, 0, 0, 0, 0, 0, 0][..]),
    ] {
        let mut receiver = Receiver::new();
        let host = FakeOutput::new(Some(device));
        let native = NativePlayback::open_with(host.clone(), 2, 4800).unwrap();
        let object = output(&receiver, native);
        let mut audio = session(object.clone());
        let stream = host.wait_stream(1, Duration::from_secs(5));
        let address = receiver.heap + 0x8000;
        let frames: Vec<u8> = [1000i16, 600]
            .repeat(240)
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        receiver.memory.write(address, &frames).unwrap();
        assert_eq!(receiver.call(&mut audio, 1, &[], &[], &[], &[]).result, 0);
        assert_eq!(append(&mut receiver, &mut audio, 1, address, 240), 0);
        let mut rendered = vec![0i16; 240 * device as usize];
        stream.sink.render(&mut rendered, device as usize);
        for (index, frame) in rendered.chunks_exact(device as usize).enumerate() {
            assert_eq!(frame, expected, "{device} channels, frame {index}");
        }
        object.update();
        assert_eq!(released_tags(&mut receiver, &mut audio), [1]);
        object.close().unwrap();
    }
}

/// Forwards to a playback queue but holds the worker's progress wake, so the
/// test decides when the device reports progress.
struct HeldWake {
    queue: Arc<PcmPlaybackQueue>,
    wake: std::sync::Mutex<Option<jinnxd_audio::device::ProgressWake>>,
}
impl PlaybackControl for HeldWake {
    fn channel_count(&self) -> u32 {
        self.queue.channel_count()
    }
    fn start(&self) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.start()
    }
    fn close(&self) {
        self.queue.close();
    }
}
impl DirectOutput for HeldWake {
    fn append_pcm16(
        &self,
        samples: &[i16],
        channels: u32,
    ) -> Result<jinnxd_audio::device::PlaybackTicket, jinnxd_audio::device::DeviceError> {
        self.queue.append_pcm16(samples, channels)
    }
    fn prepare_direct_buffer(
        &self,
        address: u64,
        frames: u64,
    ) -> Result<jinnxd_audio::device::PreparedDirectBuffer, jinnxd_audio::device::DeviceError> {
        self.queue.prepare_direct_buffer(address, frames)
    }
    fn publish_direct_buffer(
        &self,
        prepared: jinnxd_audio::device::PreparedDirectBuffer,
    ) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.publish_direct_buffer(prepared)
    }
    fn direct_progress(&self) -> jinnxd_audio::device::DirectPlaybackProgress {
        self.queue.direct_progress()
    }
    fn refill_frames(&self, reserve: u64) -> u64 {
        self.queue.refill_frames(reserve)
    }
    fn wake_on_progress(&self, wake: jinnxd_audio::device::ProgressWake) {
        *self.wake.lock().unwrap() = Some(wake);
    }
    fn stop(&self) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.stop()
    }
    fn volume(&self) -> f32 {
        self.queue.volume()
    }
    fn set_volume(&self, volume: f32) {
        self.queue.set_volume(volume);
    }
    fn status(&self) -> Result<(), jinnxd_audio::device::DeviceError> {
        self.queue.status()
    }
}

/// Opens a 48 kHz stereo session through `manager` and returns it with its
/// readable buffer event.
fn open_through_manager(
    receiver: &mut Receiver,
    manager: &mut jinnxd_ipc::ServiceSession,
) -> (
    jinnxd_ipc::ServiceSession,
    Arc<jinnxd_kernel::ReadableEvent>,
) {
    let name = receiver.heap + 0x5000;
    receiver.memory.write(name, &[0; 256]).unwrap();
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    let mut configuration = [0; 16];
    configuration[..4].copy_from_slice(&48_000u32.to_le_bytes());
    configuration[4..6].copy_from_slice(&2u16.to_le_bytes());
    let reply = receiver.call(
        manager,
        1,
        &configuration,
        &[process],
        &[(name, 256)],
        &[(name + 0x1000, 256)],
    );
    assert_eq!(reply.result, 0);
    let mut audio = receiver.children.pop().unwrap();
    let event = receiver
        .call(&mut audio, 4, &[], &[], &[], &[])
        .copy_handles[0];
    let readable = receiver.server.readable_event_from_handle(event).unwrap();
    (audio, readable)
}

/// Waits for the completion worker to signal `event`; the worker runs on
/// another thread, so the wait is bounded rather than timed.
fn await_release(event: &jinnxd_kernel::ReadableEvent) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !event.is_signaled() {
        assert!(
            std::time::Instant::now() < deadline,
            "buffer was never released"
        );
        std::thread::yield_now();
    }
}

#[test]
fn the_device_progress_wake_runs_the_completion_worker() {
    use jinnxd_services::audio::manager::{DirectAudioManager, DirectAudioRuntime};
    let mut receiver = Receiver::new();
    receiver.send_pid = true;
    let runtime = DirectAudioRuntime::new(&receiver.server.scheduler_wake());
    runtime.attach_host(&receiver.server).unwrap();
    let (queue, mut callback) = PcmPlaybackQueue::new(2, 64).unwrap();
    let device = Arc::new(HeldWake {
        queue,
        wake: std::sync::Mutex::new(None),
    });
    let opened = device.clone();
    let mut manager = session(DirectAudioManager::output(
        runtime.clone(),
        Arc::new(move |_| Ok(opened.clone() as Arc<dyn DirectOutput>)),
    ));
    let (mut audio, event) = open_through_manager(&mut receiver, &mut manager);
    let wake = device
        .wake
        .lock()
        .unwrap()
        .clone()
        .expect("wake registered");
    let samples = receiver.heap + 0x7000;
    receiver.memory.write(samples, &[1; 32]).unwrap();
    assert_eq!(append(&mut receiver, &mut audio, 5, samples, 8), 0);
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    let mut output = [0; 16];
    callback.render_i16(&mut output);
    assert!(device.direct_progress().playing_address.is_none());
    // The held wake is the device's report of the completed buffer.
    wake();
    await_release(&event);
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 8)]);
    assert_eq!(reply.data, 1u32.to_le_bytes());
    runtime.shutdown();
}

#[test]
fn queued_input_buffers_release_without_device_progress() {
    use jinnxd_services::audio::manager::{DirectAudioManager, DirectAudioRuntime};
    let mut receiver = Receiver::new();
    receiver.send_pid = true;
    let runtime = DirectAudioRuntime::new(&receiver.server.scheduler_wake());
    runtime.attach_host(&receiver.server).unwrap();
    let mut manager = session(DirectAudioManager::input(runtime.clone()));
    let (mut audio, event) = open_through_manager(&mut receiver, &mut manager);
    receiver.call(&mut audio, 1, &[], &[], &[], &[]);
    let samples = receiver.heap + 0x7000;
    assert_eq!(append(&mut receiver, &mut audio, 9, samples, 8), 0);
    await_release(&event);
    let tags = receiver.heap + 0x6000;
    let reply = receiver.call(&mut audio, 5, &[], &[], &[], &[(tags, 8)]);
    assert_eq!(reply.data, 1u32.to_le_bytes());
    runtime.shutdown();
}
