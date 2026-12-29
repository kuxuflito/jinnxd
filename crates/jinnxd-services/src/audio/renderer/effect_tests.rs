//! Voice filters and effects through the renderer session's Update and
//! quanta, observed by the guest through a circular buffer sink.
use super::receiver_fixture::{Receiver, session};
use super::sink_tests::{send_update, traced_session};
use super::worker_tests::run_quantum;
use jinnxd_audio::device::{PcmPlaybackQueue, PlaybackControl};
use jinnxd_audio::test_support::mix_fixture::sparse;
use jinnxd_memory::GuestMemory;

/// Guest addresses of the capture's pool and circular buffer region.
const CAPTURED_POOL: u64 = 0x200000;
const CAPTURED_REGION: u64 = 0x204000;
const REGION_BYTES: usize = 0x2000;

fn records(fixture: &str, scenario: &str) -> Vec<serde_json::Value> {
    fixture
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["scenario"] == scenario)
        .collect()
}

#[test]
fn filtered_effect_output_reaches_guest_memory() {
    // A REV5 voice with a Q14 filter in a two-buffer final mix whose biquad
    // filter effect swaps and filters both channels, disabled for one quantum.
    // A circular buffer sink writes the result to guest memory.
    let records = records(
        include_str!("../../../../../tests/fixtures/audio-renderer-effects.jsonl"),
        "session-circular",
    );
    assert_eq!(records.len(), 6);
    assert!(play(&records) > 0x80);
}

#[test]
fn delay_reverb_and_limiter_output_reaches_guest_memory() {
    // A REV11 voice in a two-buffer final mix with a delay, a reverb and a
    // limiter with statistics; the delay is disabled for one quantum and the
    // limiter resets its statistics once. Replies carry the limiter's result
    // state. A circular buffer sink writes the result to guest memory.
    let records = records(
        include_str!("../../../../../tests/fixtures/audio-renderer-effects-wired.jsonl"),
        "session-circular",
    );
    assert_eq!(records.len(), 6);
    assert!(play(&records) > 0x80);
}

/// Sends each record's Update through a session, runs one quantum after each
/// and compares the guest's circular buffer with the recording. Returns the
/// nonzero bytes the guest holds at the end.
fn play(records: &[serde_json::Value]) -> usize {
    let mut receiver = Receiver::new();
    let (runtime, object, pool) = traced_session(&receiver, records);
    let mut renderer = session(object.clone());
    let region = pool + (CAPTURED_REGION - CAPTURED_POOL);
    let (device, _consumer) = PcmPlaybackQueue::new(2, 512).unwrap();
    device.start().unwrap();
    // The session renders only while started; the capture started first too,
    // so effect statuses and elapsed frames match.
    assert_eq!(
        receiver.call(&mut renderer, 5, &[], &[], &[], &[]).result,
        0
    );
    let mut written = 0;
    for (quantum, record) in records.iter().enumerate() {
        send_update(&mut receiver, &mut renderer, record, pool);
        run_quantum(&object, device.clone());
        {
            let state = object.inner.lock().unwrap();
            assert!(state.retired.is_none());
        }
        let expected = sparse(&record["memory"]);
        let mut guest = vec![0; REGION_BYTES];
        receiver.memory.read(region, &mut guest).unwrap();
        assert_eq!(guest, expected, "guest buffer after quantum {quantum}");
        written = guest.iter().filter(|byte| **byte != 0).count();
    }
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
    written
}
