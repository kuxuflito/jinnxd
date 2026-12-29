use super::*;
use jinnxd_audio::renderer::RendererConfiguration;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, HostedThreadError, PreparationOptions, ProcessMemoryInput, SELF_PROCESS_HANDLE,
    SvcCall, service_host::SmClient,
};

const OPEN_AUDIO_RENDERER_FOR_MANUAL_EXECUTION: u32 = 3;
const START: u32 = 5;
const QUERY_SYSTEM_EVENT: u32 = 7;

/// A 48 kHz stereo renderer configuration at revision 5.
fn configuration() -> [u8; 52] {
    let mut bytes = [0; 52];
    for (offset, value) in [(0, 48_000u32), (4, 240), (8, 2), (16, 1), (20, 1)] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[48..].copy_from_slice(b"REV5");
    bytes
}

/// Sends one CMIF request, optionally with the caller's pid and a copy of
/// its own process handle, and returns the reply message.
fn request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    with_process: bool,
) -> Vec<u8> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    let raw_words = (32 + data.len()).div_ceil(4) as u32;
    bytes[4..8].copy_from_slice(&(raw_words | (u32::from(with_process) << 31)).to_le_bytes());
    let mut position: usize = 8;
    if with_process {
        // The pid and one copy handle.
        bytes[8..12].copy_from_slice(&(1u32 | (1 << 1)).to_le_bytes());
        bytes[20..24].copy_from_slice(&SELF_PROCESS_HANDLE.to_le_bytes());
        position = 24;
    }
    let cmif = position.next_multiple_of(16);
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&command.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    let sent = thread
        .call(SvcCall::SendSyncRequest {
            handle: handle as i32,
        })
        .unwrap();
    assert_eq!(sent.result, 0);
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(&raw[8..12], &0u32.to_le_bytes(), "command {command} failed");
    bytes
}

fn wait(
    thread: &mut HostedThread,
    handle: u32,
    timeout: i64,
) -> std::result::Result<u64, HostedThreadError> {
    let context = thread.ipc_context().clone();
    let scratch = context.tls_address + 0x180;
    context
        .process
        .memory
        .write(scratch, &handle.to_le_bytes())
        .unwrap();
    thread
        .call(SvcCall::WaitSynchronization {
            handles_ptr: scratch,
            handles_count: 1,
            timeout,
        })
        .map(|reply| reply.result)
}

/// A guest client renders through `audren:u` and the session pauses.
/// Shutdown terminates the client, and closing its paused renderer waits on
/// the pause event, which the processor takes before each message; shutdown
/// sets the event before it tears down the processes and services.
#[test]
fn shutdown_stops_a_paused_audio_renderer() {
    let app = Application::new(&[0x14000000]);
    let mut session = app.prepare();
    let control = session.control();
    let processes = control.process_registry().unwrap();
    let input =
        ProcessMemoryInput::hosted_service(b"Audio client", PreparationOptions::default()).unwrap();
    let client = processes.lock().unwrap().create_hosted(input).unwrap();
    drop(processes);
    client.start_hosted().unwrap();
    let main_thread = client.main_thread_id();
    let mut thread = HostedThread::attach(client, main_thread).unwrap();
    let (rendering_send, rendering) = std::sync::mpsc::channel();
    let client_worker = std::thread::spawn(move || {
        let _callback = thread.enter_callback();
        let mut sm = SmClient::new();
        sm.initialize(&mut thread).unwrap();
        let root = sm
            .get_service(&mut thread, ServiceName(*b"audren:u"))
            .unwrap();
        let config = configuration();
        let mut arguments = [0; 80];
        arguments[..52].copy_from_slice(&config);
        let size = RendererConfiguration::parse(&config)
            .unwrap()
            .work_buffer_size();
        arguments[64..72].copy_from_slice(&size.to_le_bytes());
        let opened = request(
            &mut thread,
            root,
            OPEN_AUDIO_RENDERER_FOR_MANUAL_EXECUTION,
            &arguments,
            true,
        );
        let renderer = Message::decode(&opened)
            .unwrap()
            .move_handles()
            .next()
            .unwrap();
        let queried = request(&mut thread, renderer, QUERY_SYSTEM_EVENT, &[], false);
        let event = Message::decode(&queried)
            .unwrap()
            .copy_handles()
            .next()
            .unwrap();
        request(&mut thread, renderer, START, &[], false);
        assert_eq!(wait(&mut thread, event, 2_000_000_000).unwrap(), 0);
        rendering_send.send(()).unwrap();
        // The renderer stays open until shutdown terminates this process.
        while matches!(wait(&mut thread, event, -1), Ok(0)) {
            let reset = thread.call(SvcCall::ResetSignal {
                handle: event as i32,
            });
            assert_eq!(reset.unwrap().result, 0);
        }
        thread.finish().unwrap();
    });
    rendering.recv_timeout(Duration::from_secs(5)).unwrap();
    bounded(&control, "pause", || control.pause()).unwrap();
    let (shut_down_send, shut_down) = std::sync::mpsc::channel();
    let shutdown = std::thread::spawn(move || {
        let result = session.shutdown();
        shut_down_send.send(()).unwrap();
        result
    });
    shut_down
        .recv_timeout(Duration::from_secs(10))
        .expect("shutdown waits for the paused audio renderer");
    shutdown.join().unwrap().unwrap();
    client_worker.join().unwrap();
}
