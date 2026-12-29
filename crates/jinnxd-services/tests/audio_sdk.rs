#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_ipc::{
    CmifAlignment, CommandSpec, Message, Protocol, RequestContext, Service, ServiceReply,
    sm::ServiceName,
};
use jinnxd_kernel::{HostedThread, SvcCall, service_host::HostedRunError};
use jinnxd_memory::GuestMemory;
use jinnxd_services::{
    audio::{
        manager::{DirectAudioManager, DirectAudioRuntime},
        recorder::RecorderManager,
        snoop::AudioSnoopManager,
    },
    sdk::{AudioUserRoots, start_audio_user},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use support::{GuestRuntime, request};
const PORTS: [ServiceName; 5] = [
    ServiceName(*b"audren:u"),
    ServiceName(*b"audout:u"),
    ServiceName(*b"audin:u\0"),
    ServiceName(*b"audrec:u"),
    ServiceName(*b"auddev\0\0"),
];
// Registration only; renderer behavior is tested with the renderer's own root.
struct RendererPort;
impl Service for RendererPort {
    fn command(&self, _p: Protocol, _id: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _c: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!()
    }
}
#[test]
fn audio_sdk_owns_ports_arenas_and_orders_manager_shutdown() {
    let guest = GuestRuntime::new();
    let direct = DirectAudioRuntime::new(
        &guest
            .processes
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .wake_handle(),
    );
    let renderer_stopped = Arc::new(AtomicBool::new(false));
    let stopped = renderer_stopped.clone();
    let runtime = direct.clone();
    let owner = start_audio_user(
        &guest.processes,
        direct.clone(),
        jinnxd_content::GuestTarget::Nx1,
        move |_| {
            let output = DirectAudioManager::native_output(runtime.clone());
            let input = DirectAudioManager::input(runtime.clone());
            Ok(AudioUserRoots {
                renderer: Arc::new(RendererPort),
                output,
                input,
                recorder: Arc::new(RecorderManager),
                snoop: Arc::new(AudioSnoopManager::new(20)),
                switch2: None,
                renderer_shutdown: Arc::new(move || {
                    stopped.store(true, Ordering::Release);
                    Ok(())
                }),
            })
        },
    )
    .unwrap();
    let (client, thread) = guest.client();
    assert_ne!(owner.server().process_id(), client.identity().id);
    guest.execute(&client, thread, |thread, sm| {
        for name in PORTS {
            let handle = sm.get_service(thread, name)?;
            assert_eq!(pointer_size(thread, handle)?, 0xB40);
            close(thread, handle)?;
        }
        let snoop = sm.get_service(thread, PORTS[4])?;
        let reply = request(thread, snoop, 0, &[], false)?;
        let message = Message::decode(&reply).unwrap();
        assert_eq!(
            &message.cmif_data(CmifAlignment::MessageStart).unwrap()[16..20],
            [0; 4]
        );
        close(thread, snoop)?;
        Ok(())
    });
    assert!(!renderer_stopped.load(Ordering::Acquire));
    owner.shutdown().unwrap();
    assert!(renderer_stopped.load(Ordering::Acquire));
    let (client, thread) = guest.client();
    guest.execute(&client, thread, |thread, sm| {
        for name in PORTS {
            let port = sm.register_service(thread, name, 30, false)?;
            sm.unregister_service(thread, name)?;
            close(thread, port)?;
        }
        Ok(())
    });
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    assert_eq!(
        thread
            .call(SvcCall::CloseHandle {
                handle: handle as i32
            })?
            .result,
        0
    );
    Ok(())
}
fn pointer_size(thread: &mut HostedThread, handle: u32) -> Result<u16, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = [0; 0x100];
    bytes[..4].copy_from_slice(&5u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
    bytes[16..20].copy_from_slice(b"SFCI");
    bytes[24..28].copy_from_slice(&3u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(&raw[8..12], [0; 4]);
    Ok(u16::from_le_bytes(raw[16..18].try_into().unwrap()))
}

#[test]
fn sdk_output_uses_client_memory_and_reuses_events() {
    use jinnxd_audio::device::PcmPlaybackQueue;
    let guest = GuestRuntime::new();
    let direct = DirectAudioRuntime::new(
        &guest
            .processes
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .wake_handle(),
    );
    let (queue, callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let callback = Arc::new(std::sync::Mutex::new(callback));
    let (second, second_callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let second_callback = Arc::new(std::sync::Mutex::new(second_callback));
    let (unused, _unused_callback) = PcmPlaybackQueue::new(2, 512).unwrap();
    let devices = Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from([
        queue, unused, second,
    ])));
    let runtime = direct.clone();
    let owner = start_audio_user(
        &guest.processes,
        direct,
        jinnxd_content::GuestTarget::Nx1,
        move |_| {
            let output = DirectAudioManager::output(
                runtime.clone(),
                Arc::new(move |_| Ok(devices.lock().unwrap().pop_front().unwrap())),
            );
            Ok(AudioUserRoots {
                renderer: Arc::new(RendererPort),
                output,
                input: DirectAudioManager::input(runtime),
                recorder: Arc::new(RecorderManager),
                snoop: Arc::new(AudioSnoopManager::new(20)),
                switch2: None,
                renderer_shutdown: Arc::new(|| Ok(())),
            })
        },
    )
    .unwrap();
    let (client, thread) = guest.client();
    guest.execute(&client, thread, move |thread, sm| {
        let context = thread.ipc_context().clone();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let name = heap + 0x1000;
        let output_name = heap + 0x2000;
        let descriptor = heap + 0x3000;
        let samples = heap + 0x4000;
        context.process.memory.write(name, &[0; 256]).unwrap();
        context
            .process
            .memory
            .write(samples, &[9, 0, 247, 255])
            .unwrap();
        let mut buffer = [0; 40];
        buffer[8..16].copy_from_slice(&samples.to_le_bytes());
        buffer[24..32].copy_from_slice(&4u64.to_le_bytes());
        context.process.memory.write(descriptor, &buffer).unwrap();
        let root = sm.get_service(thread, PORTS[1])?;
        let mut parameters = [0; 16];
        parameters[4..6].copy_from_slice(&2u16.to_le_bytes());
        let first = audio_request(
            thread,
            root,
            AudioRequest {
                id: 1,
                data: &parameters,
                process: true,
                pid: true,
                input: Some((name, 256)),
                output: Some((output_name, 256)),
            },
        )?;
        assert_eq!(
            data(&first, 16),
            [48_000u32, 2, 2, 1].map(u32::to_le_bytes).concat()
        );
        let audio = moved(&first);
        let event = copied(&request(thread, audio, 4, &[], false)?);
        assert_eq!(
            wait(thread, event)?,
            u64::from(jinnxd_kernel::KernelError::TimedOut.result_code())
        );
        let reply = audio_request(
            thread,
            audio,
            AudioRequest {
                id: 3,
                data: &33u64.to_le_bytes(),
                input: Some((descriptor, 40)),
                ..AudioRequest::default()
            },
        )?;
        assert_eq!(result(&reply), 0);
        request(thread, audio, 1, &[], false)?;
        let mut output = [0; 2];
        callback.lock().unwrap().render_i16(&mut output);
        assert_eq!(output, [9, -9]);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while wait(thread, event)? != 0 {
            assert!(
                std::time::Instant::now() < until,
                "audio worker failed to signal actual guest event"
            );
            std::thread::yield_now();
        }
        let released = heap + 0x5000;
        let reply = audio_request(
            thread,
            audio,
            AudioRequest {
                id: 5,
                output: Some((released, 8)),
                ..AudioRequest::default()
            },
        )?;
        assert_eq!(data(&reply, 4), 1u32.to_le_bytes());
        let mut tag = [0; 8];
        context.process.memory.read(released, &mut tag).unwrap();
        assert_eq!(tag, 33u64.to_le_bytes());
        let later = audio_request(
            thread,
            root,
            AudioRequest {
                id: 1,
                data: &parameters,
                process: true,
                pid: true,
                input: Some((name, 256)),
                output: Some((output_name, 256)),
            },
        )?;
        let later = moved(&later);
        let later_event = copied(&request(thread, later, 4, &[], false)?);
        assert_eq!(
            wait(thread, later_event)?,
            u64::from(jinnxd_kernel::KernelError::TimedOut.result_code())
        );
        // Close slot 1 before slot 0. IDs are released immediately in this
        // order, so the next acquisition must reuse slot 0's retained event.
        assert_eq!(
            thread
                .call(SvcCall::ResetSignal {
                    handle: event as i32
                })?
                .result,
            0
        );
        close(thread, later)?;
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while wait(thread, later_event)? != 0 {
            assert!(std::time::Instant::now() < until);
            std::thread::yield_now();
        }
        close(thread, audio)?;
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while wait(thread, event)? != 0 {
            assert!(std::time::Instant::now() < until);
            std::thread::yield_now();
        }
        let next = audio_request(
            thread,
            root,
            AudioRequest {
                id: 1,
                data: &parameters,
                process: true,
                pid: true,
                input: Some((name, 256)),
                output: Some((output_name, 256)),
            },
        )?;
        let next = moved(&next);
        // Reusing the released slot clears its event, including retained client copies.
        assert_eq!(
            wait(thread, event)?,
            u64::from(jinnxd_kernel::KernelError::TimedOut.result_code())
        );
        assert_eq!(wait(thread, later_event)?, 0);
        audio_request(
            thread,
            next,
            AudioRequest {
                id: 3,
                data: &44u64.to_le_bytes(),
                input: Some((descriptor, 40)),
                ..AudioRequest::default()
            },
        )?;
        request(thread, next, 1, &[], false)?;
        second_callback.lock().unwrap().render_i16(&mut output);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while wait(thread, event)? != 0 {
            assert!(std::time::Instant::now() < until);
            std::thread::yield_now();
        }
        close(thread, next)?;
        close(thread, later_event)?;
        close(thread, event)?;
        close(thread, root)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}
#[test]
fn recorder_stubs_align_parameters_and_keep_output_and_event() {
    let guest = GuestRuntime::new();
    let direct = DirectAudioRuntime::new(
        &guest
            .processes
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .wake_handle(),
    );
    let runtime = direct.clone();
    let owner = start_audio_user(
        &guest.processes,
        direct,
        jinnxd_content::GuestTarget::Nx1,
        move |_| {
            Ok(AudioUserRoots {
                renderer: Arc::new(RendererPort),
                output: DirectAudioManager::native_output(runtime.clone()),
                input: DirectAudioManager::input(runtime),
                recorder: Arc::new(RecorderManager),
                snoop: Arc::new(AudioSnoopManager::new(20)),
                switch2: None,
                renderer_shutdown: Arc::new(|| Ok(())),
            })
        },
    )
    .unwrap();
    let (client, thread) = guest.client();
    guest.execute(&client, thread, |thread, sm| {
        let context = thread.ipc_context().clone();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let root = sm.get_service(thread, PORTS[3])?;
        let mut parameter = [0; 16];
        parameter[..4].copy_from_slice(&44_100u32.to_le_bytes());
        let reply = audio_request(
            thread,
            root,
            AudioRequest {
                id: 0,
                data: &parameter,
                process: true,
                ..AudioRequest::default()
            },
        )?;
        assert_eq!(
            data(&reply, 16),
            [44_100u32, 2, 0, 0].map(u32::to_le_bytes).concat()
        );
        let recorder = moved(&reply);
        let event = copied(&request(thread, recorder, 4, &[], false)?);
        request(thread, recorder, 1, &[], false)?;
        context.process.memory.write(heap, &[0xAA; 16]).unwrap();
        let reply = audio_request(
            thread,
            recorder,
            AudioRequest {
                id: 5,
                output: Some((heap, 4096)),
                ..AudioRequest::default()
            },
        )?;
        assert_eq!(data(&reply, 16), [0; 16]);
        let mut actual = [0; 16];
        context.process.memory.read(heap, &mut actual).unwrap();
        assert_eq!(actual, [0xAA; 16]);
        assert_eq!(
            wait(thread, event)?,
            u64::from(jinnxd_kernel::KernelError::TimedOut.result_code())
        );
        close(thread, recorder)?;
        assert_eq!(
            wait(thread, event)?,
            u64::from(jinnxd_kernel::KernelError::TimedOut.result_code())
        );
        close(thread, event)?;
        close(thread, root)?;
        Ok(())
    });
    owner.shutdown().unwrap();
}
#[derive(Default)]
struct AudioRequest<'a> {
    id: u32,
    data: &'a [u8],
    process: bool,
    pid: bool,
    input: Option<(u64, u64)>,
    output: Option<(u64, u64)>,
}
fn audio_request(
    thread: &mut HostedThread,
    handle: u32,
    call: AudioRequest<'_>,
) -> Result<Vec<u8>, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(
        &(4 | (u32::from(call.input.is_some()) << 20) | (u32::from(call.output.is_some()) << 24))
            .to_le_bytes(),
    );
    bytes[4..8].copy_from_slice(
        &(((32 + call.data.len()).div_ceil(4) as u32)
            | (u32::from(call.process || call.pid) << 31))
            .to_le_bytes(),
    );
    let mut position = 8;
    if call.process || call.pid {
        bytes[position..position + 4]
            .copy_from_slice(&(u32::from(call.pid) | (u32::from(call.process) << 1)).to_le_bytes());
        position += 4;
        if call.pid {
            position += 8;
        }
        if call.process {
            bytes[position..position + 4]
                .copy_from_slice(&jinnxd_kernel::SELF_PROCESS_HANDLE.to_le_bytes());
            position += 4;
        }
    }
    for (address, size) in call.input.into_iter().chain(call.output) {
        for word in [
            size as u32,
            address as u32,
            (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
        ] {
            bytes[position..position + 4].copy_from_slice(&word.to_le_bytes());
            position += 4;
        }
    }
    let cmif = position.next_multiple_of(16);
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&call.id.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + call.data.len()].copy_from_slice(call.data);
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    Ok(bytes)
}
fn data(bytes: &[u8], size: usize) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()[16..16 + size]
        .to_vec()
}
fn result(bytes: &[u8]) -> u32 {
    let message = Message::decode(bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    u32::from_le_bytes(raw[8..12].try_into().unwrap())
}
fn copied(bytes: &[u8]) -> u32 {
    Message::decode(bytes)
        .unwrap()
        .copy_handles()
        .next()
        .unwrap()
}
fn moved(bytes: &[u8]) -> u32 {
    Message::decode(bytes)
        .unwrap()
        .move_handles()
        .next()
        .unwrap()
}
fn wait(thread: &mut HostedThread, handle: u32) -> Result<u64, HostedRunError> {
    let context = thread.ipc_context().clone();
    let scratch = context.tls_address + 0x180;
    context
        .process
        .memory
        .write(scratch, &handle.to_le_bytes())
        .unwrap();
    Ok(thread
        .call(SvcCall::WaitSynchronization {
            handles_ptr: scratch,
            handles_count: 1,
            timeout: 0,
        })?
        .result)
}
#[test]
fn failed_sdk_setup_retires_retained_workers_and_events() {
    let mut guest = GuestRuntime::new();
    let direct = DirectAudioRuntime::new(
        &guest
            .processes
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .wake_handle(),
    );
    let receiving = Arc::new(std::sync::Mutex::new(None));
    let captured = receiving.clone();
    let failed = start_audio_user(
        &guest.processes,
        direct.clone(),
        jinnxd_content::GuestTarget::Nx1,
        move |host| {
            *captured.lock().unwrap() = host.downgrade().upgrade();
            Err(jinnxd_ipc::ServiceFault::Native(Box::new(
                std::io::Error::other("injected audio root setup failure"),
            )))
        },
    );
    assert!(failed.is_err());
    let host = receiving.lock().unwrap().take().unwrap();
    assert!(
        direct.attach_host(&host).is_err(),
        "failed setup must retire externally retained audio runtime"
    );
    guest.expect_consumed_callback_failure(host.process_id());
}
#[test]
fn renderer_teardown_error_survives_direct_worker_retirement() {
    let mut guest = GuestRuntime::new();
    let direct = DirectAudioRuntime::new(
        &guest
            .processes
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .wake_handle(),
    );
    let runtime = direct.clone();
    let receiving = Arc::new(std::sync::Mutex::new(None));
    let captured = receiving.clone();
    let owner = start_audio_user(
        &guest.processes,
        direct.clone(),
        jinnxd_content::GuestTarget::Nx1,
        move |host| {
            *captured.lock().unwrap() = host.downgrade().upgrade();
            Ok(AudioUserRoots {
                renderer: Arc::new(RendererPort),
                output: DirectAudioManager::native_output(runtime.clone()),
                input: DirectAudioManager::input(runtime),
                recorder: Arc::new(RecorderManager),
                snoop: Arc::new(AudioSnoopManager::new(20)),
                switch2: None,
                renderer_shutdown: Arc::new(|| {
                    Err(jinnxd_ipc::ServiceFault::Native(Box::new(
                        std::io::Error::other("injected renderer shutdown failure"),
                    )))
                }),
            })
        },
    )
    .unwrap();
    assert!(owner.shutdown().is_err());
    let host = receiving.lock().unwrap().take().unwrap();
    assert!(direct.attach_host(&host).is_err());
    guest.expect_consumed_callback_failure(host.process_id());
}
