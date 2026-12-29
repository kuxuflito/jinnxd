//! Renderer system event and worker faults observed through CMIF and the live
//! update worker.
#[path = "support/audio_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_audio::{
    device::PcmPlaybackQueue,
    renderer::{DeviceChannels, RenderFault, RendererConfiguration},
};
use jinnxd_ipc::{DispatchOutcome, ServiceFault, ServiceSession};
use jinnxd_kernel::{KernelError, PageState, SvcCall};
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use jinnxd_services::audio::{
    device_service::AudioDeviceRegistry,
    renderer::{RendererManager, RendererRuntime, monotonic_renderer_ticks},
};
use receiver_fixture::{Receiver, session};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Devices = Arc<Mutex<Vec<Arc<PcmPlaybackQueue>>>>;

fn decode(record: &Value, field: &str) -> Vec<u8> {
    record[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|byte| byte.as_u64().unwrap() as u8)
        .collect()
}
/// First REV5 PCM16 voice update, attaching four pools and one wave.
fn pcm16() -> Value {
    include_str!("../../../tests/fixtures/audio-renderer-voices.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|record| record["revision"] == 5 && record["test"] == "pcm16")
        .unwrap()
}

/// Opens a renderer through the manager, which registers it with the live worker.
fn open(
    receiver: &mut Receiver,
    record: &Value,
) -> (Arc<RendererRuntime>, ServiceSession, Devices) {
    let devices = Devices::default();
    let opened = devices.clone();
    let runtime = RendererRuntime::with_control(
        &receiver.server,
        Arc::new(move |channels| {
            let (queue, _consumer) = PcmPlaybackQueue::new(channels, 512)?;
            opened.lock().unwrap().push(queue.clone());
            Ok(queue)
        }),
        DeviceChannels::Stereo,
        Arc::default(),
        monotonic_renderer_ticks(jinnxd_content::GuestTarget::Nx1),
    )
    .unwrap();
    let mut manager = session(RendererManager::new(
        runtime.clone(),
        AudioDeviceRegistry::new(
            DeviceChannels::Stereo,
            jinnxd_audio::renderer::RendererPlatform::Switch,
        ),
        jinnxd_audio::renderer::RendererPlatform::Switch,
    ));
    let configuration = decode(record, "configuration");
    let mut arguments = [0; 80];
    arguments[..52].copy_from_slice(&configuration);
    arguments[64..72].copy_from_slice(
        &RendererConfiguration::parse(&configuration)
            .unwrap()
            .work_buffer_size()
            .to_le_bytes(),
    );
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    receiver.send_pid = true;
    let reply = receiver.call(&mut manager, 3, &arguments, &[process], &[], &[]);
    receiver.send_pid = false;
    assert_eq!(reply.result, 0);
    manager.close().unwrap();
    (runtime, receiver.children.pop().unwrap(), devices)
}
/// Sends Update with the record's pool and wave addresses moved to `memory`.
fn update(receiver: &mut Receiver, renderer: &mut ServiceSession, mut input: Vec<u8>, memory: u64) {
    for offset in [80, 112, 144, 176, 416] {
        input[offset..offset + 8].copy_from_slice(&memory.to_le_bytes());
    }
    let input_address = receiver.heap + 0x1000;
    let output_address = receiver.heap + 0x4000;
    receiver.memory.write(input_address, &input).unwrap();
    let reply = receiver.call(
        renderer,
        4,
        &[],
        &[],
        &[(input_address, input.len() as u64)],
        &[(output_address, 4096), (0, 0)],
    );
    assert_eq!(reply.result, 0);
}
fn signaled(receiver: &mut Receiver, event: u32) -> bool {
    let scratch = receiver.thread.ipc_context().tls_address + 0x180;
    receiver
        .memory
        .write(scratch, &event.to_le_bytes())
        .unwrap();
    let result = {
        let _callback = receiver.thread.enter_callback();
        receiver.thread.call(SvcCall::WaitSynchronization {
            handles_ptr: scratch,
            handles_count: 1,
            timeout: 0,
        })
    }
    .unwrap()
    .result;
    assert!(result == 0 || result == u64::from(KernelError::TimedOut.result_code()));
    result == 0
}
/// Polls a scalar command until the worker's retained fault replaces its reply.
fn worker_fault(
    receiver: &mut Receiver,
    renderer: &mut ServiceSession,
) -> Box<dyn std::error::Error + Send + Sync> {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match receiver.dispatch(renderer, 0, &[], &[], &[], &[]) {
            DispatchOutcome::Fault(ServiceFault::Native(error)) => return error,
            DispatchOutcome::Reply(_) => {}
            _ => panic!("renderer command must reply or fault"),
        }
        assert!(Instant::now() < deadline, "worker did not run a quantum");
        std::thread::sleep(Duration::from_millis(1));
    }
}
fn render_fault<'a>(error: &'a (dyn std::error::Error + 'static)) -> Option<&'a RenderFault> {
    error
        .downcast_ref::<Arc<RenderFault>>()
        .map(|fault| fault.as_ref())
}

#[test]
fn copied_event_signals_before_a_dsp_memory_fault() {
    let mut receiver = Receiver::new();
    let record = pcm16();
    let (runtime, mut renderer, devices) = open(&mut receiver, &record);
    let event = receiver
        .call(&mut renderer, 7, &[], &[], &[], &[])
        .copy_handles[0];
    let memory = receiver.heap + 0x10000;
    receiver
        .memory
        .write(memory, &decode(&record, "memory"))
        .unwrap();
    let input = decode(&record, "input");
    let first_pcm_byte =
        memory + u64::from(u32::from_le_bytes(input[432..436].try_into().unwrap())) * 2;
    update(&mut receiver, &mut renderer, input, memory);
    assert!(!signaled(&mut receiver, event));
    let pages = receiver.memory.resolve_pages(memory, 4096).unwrap();
    receiver
        .memory
        .unmap_pages(memory, &pages, PageState::Heap)
        .unwrap();
    assert_eq!(
        receiver.call(&mut renderer, 5, &[], &[], &[], &[]).result,
        0
    );
    let fault = worker_fault(&mut receiver, &mut renderer);
    assert!(matches!(
        render_fault(fault.as_ref()),
        Some(RenderFault::Memory(GuestMemoryError::Unmapped { address }))
            if *address == first_pcm_byte
    ));
    assert!(signaled(&mut receiver, event));
    assert!(
        devices
            .lock()
            .unwrap()
            .iter()
            .all(|device| device.queued_frames() == 0)
    );
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}

#[test]
fn failed_command_generation_leaves_the_copied_event_unsignaled() {
    let mut receiver = Receiver::new();
    let record = pcm16();
    let (runtime, mut renderer, devices) = open(&mut receiver, &record);
    let event = receiver
        .call(&mut renderer, 7, &[], &[], &[], &[])
        .copy_handles[0];
    let memory = receiver.heap + 0x10000;
    receiver
        .memory
        .write(memory, &decode(&record, "memory"))
        .unwrap();
    // Wave buffer index 5 lies outside the voice's four wave buffers; one
    // pending flush makes command generation index it before any DSP access.
    let mut input = decode(&record, "input");
    input[384..388].copy_from_slice(&5u32.to_le_bytes());
    input[665] = 1;
    update(&mut receiver, &mut renderer, input, memory);
    assert_eq!(
        receiver.call(&mut renderer, 5, &[], &[], &[], &[]).result,
        0
    );
    let fault = worker_fault(&mut receiver, &mut renderer);
    assert!(matches!(
        render_fault(fault.as_ref()),
        Some(RenderFault::InputRange)
    ));
    assert!(!signaled(&mut receiver, event));
    assert!(
        devices
            .lock()
            .unwrap()
            .iter()
            .all(|device| device.queued_frames() == 0)
    );
    renderer.close().unwrap();
    runtime.shutdown().unwrap();
}
