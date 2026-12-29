#[path = "support/audio_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_audio::{
    device::{DeviceError, DirectOutput, PcmPlaybackQueue},
    renderer::{DeviceChannels, RenderFault, RendererConfiguration},
};
use jinnxd_ipc::{DispatchOutcome, ServiceFault};
use jinnxd_services::audio::{
    device_service::AudioDeviceRegistry,
    renderer::{RendererManager, RendererRuntime, monotonic_renderer_ticks},
};
use receiver_fixture::{Receiver, session};
use std::sync::{Arc, Mutex};

fn config() -> [u8; 52] {
    let mut bytes = [0; 52];
    for (offset, value) in [(0, 48_000u32), (4, 240), (8, 2), (16, 1), (20, 1)] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[48..].copy_from_slice(b"REV5");
    bytes
}
fn args(config: &[u8; 52], size: u64, address: u64) -> [u8; 80] {
    let mut bytes = [0; 80];
    bytes[..52].copy_from_slice(config);
    bytes[56..64].copy_from_slice(&address.to_le_bytes());
    bytes[64..72].copy_from_slice(&size.to_le_bytes());
    bytes
}
fn fault(outcome: DispatchOutcome) -> Box<dyn std::error::Error + Send + Sync> {
    match outcome {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => error,
        _ => panic!("expected a native exception, without a guest result"),
    }
}

#[test]
fn signed_backing_failure_precedes_revision_and_keeps_slot() {
    let mut receiver = Receiver::new();
    receiver.send_pid = true;
    let runtime = RendererRuntime::with_control(
        &receiver.server,
        Arc::new(|_| panic!("configuration fault must not open native output")),
        DeviceChannels::Stereo,
        Arc::default(),
        monotonic_renderer_ticks(jinnxd_content::GuestTarget::Nx1),
    )
    .unwrap();
    let manager = RendererManager::new(
        runtime.clone(),
        AudioDeviceRegistry::new(
            DeviceChannels::Stereo,
            jinnxd_audio::renderer::RendererPlatform::Switch,
        ),
        jinnxd_audio::renderer::RendererPlatform::Switch,
    );
    let mut manager = session(manager);
    let mut config = config();
    config[48..].copy_from_slice(&0x4056_4552u32.to_le_bytes());
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    assert!(matches!(
        fault(receiver.dispatch(
            &mut manager,
            3,
            &args(&config, 0x8000_0000, receiver.heap),
            &[process],
            &[],
            &[]
        ))
        .downcast_ref::<RenderFault>(),
        Some(RenderFault::InputRange)
    ));
    assert!(receiver.server.process_from_handle(process).is_some());
    // Numeric Initialize failures release their acquisition and copies; the prior exception did neither.
    for _ in 0..2 {
        let handle = receiver
            .server
            .export_process(receiver.process.clone())
            .unwrap();
        let reply = receiver.call(
            &mut manager,
            3,
            &args(&config, 0, receiver.heap),
            &[handle],
            &[],
            &[],
        );
        assert_eq!(reply.result, 1177);
        assert!(receiver.server.process_from_handle(handle).is_none());
    }
    runtime.shutdown().unwrap();
    receiver.server.close_handle(process).unwrap();
}

#[test]
fn native_open_faults_retain_slots_until_manager_cleanup() {
    let mut receiver = Receiver::new();
    receiver.send_pid = true;
    let opened = Arc::new(Mutex::new(Vec::new()));
    let outputs = opened.clone();
    let calls = Arc::new(Mutex::new(0));
    let attempts = calls.clone();
    let runtime = RendererRuntime::with_control(
        &receiver.server,
        Arc::new(move |channels| {
            let mut count = attempts.lock().unwrap();
            *count += 1;
            if *count % 2 == 0 {
                return Err(DeviceError::Closed);
            }
            let (queue, _consumer) = PcmPlaybackQueue::new(channels, 512)?;
            outputs.lock().unwrap().push(queue.clone());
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
    let config = config();
    let size = RendererConfiguration::parse(&config)
        .unwrap()
        .work_buffer_size();
    let failed_backing = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    assert!(matches!(
        fault(receiver.dispatch(
            &mut manager,
            3,
            &args(&config, 0x8000_0000, receiver.heap),
            &[failed_backing],
            &[],
            &[]
        ))
        .downcast_ref::<RenderFault>(),
        Some(RenderFault::InputRange)
    ));
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    assert!(matches!(
        fault(receiver.dispatch(
            &mut manager,
            3,
            &args(&config, size, receiver.heap),
            &[process],
            &[],
            &[]
        ))
        .downcast_ref::<DeviceError>(),
        Some(DeviceError::Closed)
    ));
    assert!(receiver.server.process_from_handle(process).is_some());
    let excess = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    assert_eq!(
        fault(receiver.dispatch(
            &mut manager,
            3,
            &args(&config, size, receiver.heap),
            &[excess],
            &[],
            &[]
        ))
        .to_string(),
        "renderer session capacity exhausted"
    );
    assert_eq!(*calls.lock().unwrap(), 2);
    assert!(
        opened
            .lock()
            .unwrap()
            .iter()
            .all(|output| output.status().is_err())
    );
    manager.close().unwrap();
    assert!(receiver.server.process_from_handle(process).is_some());
    runtime.shutdown().unwrap();
    assert!(receiver.server.process_from_handle(process).is_none());
    receiver.server.close_handle(failed_backing).unwrap();
    receiver.server.close_handle(excess).unwrap();
}
