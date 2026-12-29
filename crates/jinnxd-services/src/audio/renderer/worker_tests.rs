use super::receiver_fixture::{Receiver, session};
use super::*;
use jinnxd_audio::device::{PcmPlaybackQueue, PlaybackControl};
use jinnxd_ipc::DispatchOutcome;
use jinnxd_kernel::{PageState, Permission};
use jinnxd_memory::GuestMemory;

pub(super) fn decode(record: &serde_json::Value, field: &str) -> Vec<u8> {
    record[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|byte| byte.as_u64().unwrap() as u8)
        .collect()
}
pub(super) fn records() -> [serde_json::Value; 2] {
    let mut records = include_str!("../../../../../tests/fixtures/audio-renderer-voices.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["revision"] == 5 && record["test"] == "pcm16");
    [records.next().unwrap(), records.next().unwrap()]
}
pub(super) fn renderer(
    receiver: &Receiver,
    record: &serde_json::Value,
) -> (Arc<RendererRuntime>, Arc<RendererSession>) {
    renderer_with(
        receiver,
        record,
        Arc::new(|_| panic!("manual worker test owns its device")),
        DeviceChannels::Stereo,
    )
}
/// An unregistered session mixing for `layout`; registering it opens
/// `opener`'s outputs and starts the renderer threads.
pub(super) fn renderer_with(
    receiver: &Receiver,
    record: &serde_json::Value,
    opener: RendererOpener,
    layout: DeviceChannels,
) -> (Arc<RendererRuntime>, Arc<RendererSession>) {
    let configuration = RendererConfiguration::parse(&decode(record, "configuration")).unwrap();
    let runtime = RendererRuntime::with_control(
        &receiver.server,
        opener,
        layout,
        Arc::default(),
        monotonic_renderer_ticks(jinnxd_content::GuestTarget::Nx1),
    )
    .unwrap();
    let id = runtime.acquire().unwrap();
    let renderer = Arc::new(RendererSession::new(
        id,
        &runtime,
        &receiver.server,
        runtime
            .open_graph(
                configuration,
                RendererPlatform::Switch,
                configuration.work_buffer_size(),
            )
            .unwrap(),
        receiver.memory.clone(),
        0,
        receiver
            .server
            .export_process(receiver.process.clone())
            .unwrap(),
    ));
    (runtime, renderer)
}
/// One quantum on the caller's thread as the renderer threads run it: the
/// session's command generation, then the processor's pass with `output`
/// as every session's device.
pub(super) fn run_quantum(session: &Arc<RendererSession>, output: Arc<dyn RendererOutput>) {
    let command_lists = CommandLists::default();
    session.send_commands(&command_lists);
    command_lists.process(&[output.clone(), output]);
}
/// Sends `record`'s Update and returns its result; output depends on how many
/// quanta the renderer threads ran.
pub(super) fn update_result(
    receiver: &mut Receiver,
    renderer: &mut jinnxd_ipc::ServiceSession,
    record: &serde_json::Value,
) -> u32 {
    let (input, input_address, output_address, size) = update_input(receiver, record);
    receiver
        .call(
            renderer,
            4,
            &[],
            &[],
            &[(input_address, input.len() as u64)],
            &[(output_address, size), (0, 0)],
        )
        .result
}
fn update_input(receiver: &mut Receiver, record: &serde_json::Value) -> (Vec<u8>, u64, u64, u64) {
    let mut input = decode(record, "input");
    let memory = receiver.heap + 0x10000;
    // The captured PCM16 case declares four pool addresses and one wave address.
    for offset in [80, 112, 144, 176, 416] {
        input[offset..offset + 8].copy_from_slice(&memory.to_le_bytes());
    }
    let input_address = receiver.heap + 0x1000;
    let output_address = receiver.heap + 0x4000;
    receiver.memory.write(input_address, &input).unwrap();
    let size = decode(record, "output").len() as u64;
    (input, input_address, output_address, size)
}
pub(super) fn update(
    receiver: &mut Receiver,
    renderer: &mut jinnxd_ipc::ServiceSession,
    record: &serde_json::Value,
) {
    let (input, input_address, output_address, _) = update_input(receiver, record);
    let expected = decode(record, "output");
    let reply = receiver.call(
        renderer,
        4,
        &[],
        &[],
        &[(input_address, input.len() as u64)],
        &[(output_address, expected.len() as u64), (0, 0)],
    );
    assert_eq!(reply.result, record["result"].as_u64().unwrap() as u32);
    let mut output = vec![0; expected.len()];
    receiver.memory.read(output_address, &mut output).unwrap();
    assert_eq!(output, expected);
}

#[test]
fn renderer_worker_executes_untracked_voice_without_pcm() {
    let mut receiver = Receiver::new();
    let records = records();
    let (runtime, object) = renderer(&receiver, &records[0]);
    let mut renderer = session(object.clone());
    let memory = receiver.heap + 0x10000;
    let data = decode(&records[0], "memory");
    receiver.memory.write(memory, &data).unwrap();
    receiver
        .memory
        .set_memory_permission(memory, data.len() as u64, Permission::None)
        .unwrap();
    update(&mut receiver, &mut renderer, &records[0]);
    assert_eq!(
        receiver.call(&mut renderer, 5, &[], &[], &[], &[]).result,
        0
    );
    let (device, _consumer) = PcmPlaybackQueue::new(2, 512).unwrap();
    device.start().unwrap();
    run_quantum(&object, device.clone());
    assert!(object.event.readable.is_signaled());
    assert!(object.inner.lock().unwrap().retired.is_none());
    assert_eq!(device.queued_frames(), 0);
    update(&mut receiver, &mut renderer, &records[1]);
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}

#[test]
fn unmapped_voice_retires_generation_and_keeps_error() {
    let mut receiver = Receiver::new();
    let records = records();
    let (runtime, object) = renderer(&receiver, &records[0]);
    let mut renderer = session(object.clone());
    let memory = receiver.heap + 0x10000;
    receiver
        .memory
        .write(memory, &decode(&records[0], "memory"))
        .unwrap();
    update(&mut receiver, &mut renderer, &records[0]);
    receiver.call(&mut renderer, 5, &[], &[], &[], &[]);
    let pages = receiver.memory.resolve_pages(memory, 4096).unwrap();
    receiver
        .memory
        .unmap_pages(memory, &pages, PageState::Heap)
        .unwrap();
    let (device, _consumer) = PcmPlaybackQueue::new(2, 512).unwrap();
    run_quantum(&object, device.clone());
    run_quantum(&object, device.clone());
    assert_eq!(device.queued_frames(), 0);
    let fault = match receiver.dispatch(&mut renderer, 0, &[], &[], &[], &[]) {
        DispatchOutcome::Fault(ServiceFault::Native(fault)) => fault,
        _ => panic!("worker memory exception must remain a native fault"),
    };
    let fault = fault.downcast_ref::<Arc<RenderFault>>().unwrap();
    assert!(matches!(
        fault.as_ref(),
        RenderFault::Memory(GuestMemoryError::Unmapped { .. })
    ));
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}

/// Sends each captured graph request through the renderer session, relocating
/// the pool and wave of every voice into the receiver heap, and runs a worker
/// quantum after each. Replies must match the recording and every quantum must
/// render without a fault or pending section.
fn replay_graph_records(records: &[serde_json::Value]) {
    use jinnxd_audio::test_support::mix_fixture::{decode as decode_base64, sparse, wave};
    let mut receiver = Receiver::new();
    let configuration = serde_json::json!({
        "configuration": decode_base64(&records[0]["configuration"]),
    });
    let (runtime, object) = renderer(&receiver, &configuration);
    let mut renderer = session(object.clone());
    let memory = receiver.heap + 0x10000;
    receiver.memory.write(memory, &wave(&records[0])).unwrap();
    let (device, _consumer) = PcmPlaybackQueue::new(2, 512).unwrap();
    device.start().unwrap();
    let input_address = receiver.heap + 0x20000;
    let output_address = receiver.heap + 0x30000;
    for (quantum, record) in records.iter().enumerate() {
        let mut input = sparse(&record["input"]);
        let word = |input: &[u8], offset: usize| {
            u32::from_le_bytes(input[offset..offset + 4].try_into().unwrap()) as usize
        };
        let voices = 64 + word(&input, 4) + word(&input, 8) + word(&input, 16);
        let voice_size = word(&input, 12) / (word(&input, 16) / 112);
        let mut offsets = vec![80];
        offsets.extend(
            (voices..voices + word(&input, 12))
                .step_by(voice_size)
                .map(|voice| voice + 96),
        );
        for offset in offsets {
            input[offset..offset + 8].copy_from_slice(&memory.to_le_bytes());
        }
        receiver.memory.write(input_address, &input).unwrap();
        let expected = sparse(&record["output"]);
        let reply = receiver.call(
            &mut renderer,
            4,
            &[],
            &[],
            &[(input_address, input.len() as u64)],
            &[(output_address, expected.len() as u64), (0, 0)],
        );
        assert_eq!(reply.result, record["result"].as_u64().unwrap() as u32);
        let mut output = vec![0; expected.len()];
        receiver.memory.read(output_address, &mut output).unwrap();
        assert_eq!(output, expected, "quantum {quantum}");
        if quantum == 0 {
            assert_eq!(
                receiver.call(&mut renderer, 5, &[], &[], &[], &[]).result,
                0
            );
        }
        run_quantum(&object, device.clone());
        let state = object.inner.lock().unwrap();
        assert!(state.retired.is_none());
    }
    // No sink is configured, so the executed graph emits no device frames.
    assert_eq!(device.queued_frames(), 0);
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}

fn scenario(fixture: &str, name: &str) -> Vec<serde_json::Value> {
    fixture
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["scenario"] == name)
        .collect()
}

#[test]
fn renderer_submix_routing_matches_recordings() {
    // A REV5 voice feeding a 32 kHz sub mix chain into the final mix, stopped at quantum 3.
    let records = scenario(
        include_str!("../../../../../tests/fixtures/audio-renderer-mixes.jsonl"),
        "chain-depop",
    );
    assert_eq!(records.len(), 8);
    replay_graph_records(&records);
}

#[test]
fn renderer_splitter_routing_matches_recordings() {
    // A REV5 two-channel voice split over four destinations into two sub
    // mixes and the final mix, with volume and routing changes, stopped at
    // quantum 4.
    let records = scenario(
        include_str!("../../../../../tests/fixtures/audio-renderer-splitters.jsonl"),
        "voice-fanout",
    );
    assert_eq!(records.len(), 7);
    replay_graph_records(&records);
}
