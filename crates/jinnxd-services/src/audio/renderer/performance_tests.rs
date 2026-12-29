//! Performance frames through the renderer session: generation stamps them
//! with the renderer's tick source, and Update copies them into the guest's
//! performance buffer.
use super::receiver_fixture::{Receiver, session};
use super::sink_tests::traced_session;
use super::worker_tests::run_quantum;
use jinnxd_audio::device::PcmPlaybackQueue;
use jinnxd_audio::test_support::mix_fixture::sparse;
use jinnxd_memory::GuestMemory;

/// Guest address of the capture's pool and wave.
const CAPTURED_POOL: u64 = 0x200000;
const FRAME_MAGIC: u32 = 0x4652_4550;

fn records(scenario: &str, revision: i64) -> Vec<serde_json::Value> {
    include_str!("../../../../../tests/fixtures/audio-renderer-performance.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["scenario"] == scenario && record["revision"] == revision)
        .collect()
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// The record's request with the pool and every voice's wave moved to `pool`.
fn relocated_request(record: &serde_json::Value, pool: u64) -> Vec<u8> {
    let mut input = sparse(&record["input"]);
    let voices =
        64 + word(&input, 4) as usize + word(&input, 8) as usize + word(&input, 16) as usize;
    // REV15 voice parameters are 24 bytes longer, before the wave buffers.
    let (voice_size, wave) = if record["revision"].as_i64().unwrap() >= 15 {
        (392, 120)
    } else {
        (368, 96)
    };
    let mut offsets = vec![80];
    offsets.extend(
        (0..word(&input, 12) as usize / voice_size).map(|v| voices + v * voice_size + wave),
    );
    for offset in offsets {
        let captured = u64::from_le_bytes(input[offset..offset + 8].try_into().unwrap());
        assert_eq!(captured, CAPTURED_POOL);
        input[offset..offset + 8].copy_from_slice(&pool.to_le_bytes());
    }
    input
}

#[test]
fn performance_frames_use_the_supplied_guest_ticks() {
    const TICKS: u64 = 0x1234_5678_9abc;
    let records = records("drop-order", 11);
    let mut receiver = Receiver::new();
    let (runtime, mut object, pool) = traced_session(&receiver, &records);
    std::sync::Arc::get_mut(&mut object).unwrap().ticks = std::sync::Arc::new(|| TICKS);
    let mut renderer = session(object.clone());
    let (device, _consumer) = PcmPlaybackQueue::new(2, 512).unwrap();
    let input_address = receiver.heap + 0x20000;
    let output_address = receiver.heap + 0x30000;
    let performance_address = receiver.heap + 0x40000;
    let mut frames = 0;
    let mut ticks = Vec::new();
    for (index, record) in records.iter().take(4).enumerate() {
        let input = relocated_request(record, pool);
        receiver.memory.write(input_address, &input).unwrap();
        let reply = receiver.call(
            &mut renderer,
            4,
            &[],
            &[],
            &[(input_address, input.len() as u64)],
            &[
                (output_address, sparse(&record["output"]).len() as u64),
                (performance_address, 0x10000),
            ],
        );
        assert_eq!(reply.result, 0);
        let mut performance = vec![0; 0x10000];
        receiver
            .memory
            .read(performance_address, &mut performance)
            .unwrap();
        let mut offset = 0;
        while offset + 48 <= performance.len() && word(&performance, offset) == FRAME_MAGIC {
            frames += 1;
            ticks.push(u64::from_le_bytes(
                performance[offset + 24..offset + 32].try_into().unwrap(),
            ));
            offset = word(&performance, offset + 12) as usize;
        }
        if index == 0 {
            receiver.call(&mut renderer, 5, &[], &[], &[], &[]);
        }
        run_quantum(&object, device.clone());
    }
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
    assert!(frames > 0, "no performance frame reached guest memory");
    // The first history frame starts at the previous rendering tick, zero.
    assert_eq!(ticks[0], 0);
    assert!(
        ticks.len() > 1 && ticks[1..].iter().all(|&tick| tick == TICKS),
        "frames used host ticks: {ticks:?}"
    );
}
