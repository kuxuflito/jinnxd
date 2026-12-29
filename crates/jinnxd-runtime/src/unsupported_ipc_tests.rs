use super::*;
use jinnxd_ipc::{
    CmifAlignment, CommandSpec, Message, Protocol, RequestContext, Service, ServiceReply,
};
use jinnxd_kernel::{
    HostedThread, PreparationOptions, ProcessMemoryInput, SvcCall,
    ipc::port_pair,
    service_host::{HostedOptions, ServiceStorage, start_hle},
};

struct UnsupportedRoot {
    child: Arc<UnsupportedChild>,
}
struct UnsupportedChild {
    calls: AtomicUsize,
}
impl Service for UnsupportedRoot {
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 0).then_some(CommandSpec {
            input_size: Some(0),
            output_objects: 1,
            ..Default::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            objects: vec![Some(self.child.clone())],
            ..Default::default()
        }
    }
}
impl Service for UnsupportedChild {
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 1).then_some(CommandSpec {
            input_size: Some(0),
            ..Default::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        self.calls.fetch_add(1, Ordering::Relaxed);
        ServiceReply {
            data: 0x12345678u32.to_le_bytes().to_vec(),
            ..Default::default()
        }
    }
}

fn request(domain: Option<u32>, command: u32, marker: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 256];
    let kind: u32 = if domain.is_some() { 4 } else { 5 };
    // The missing command includes a zero-sized pointer with a visible index.
    // Kernel transport need not read any payload at the descriptor's address.
    let pointer = !marker.is_empty();
    bytes[..4].copy_from_slice(&(kind | (u32::from(pointer) << 16)).to_le_bytes());
    bytes[4..8].copy_from_slice(&16u32.to_le_bytes());
    if pointer {
        bytes[8..12].copy_from_slice(&5u32.to_le_bytes());
    }
    let cmif = if let Some(object) = domain {
        bytes[16] = 1;
        bytes[18..20].copy_from_slice(&((16 + marker.len()) as u16).to_le_bytes());
        bytes[20..24].copy_from_slice(&object.to_le_bytes());
        32
    } else {
        16
    };
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&command.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + marker.len()].copy_from_slice(marker);
    bytes
}

fn reply(thread: &mut HostedThread, handle: i32, bytes: &[u8]) -> Vec<u8> {
    let context = thread.ipc_context().clone();
    context
        .process
        .memory
        .write(context.tls_address, bytes)
        .unwrap();
    let reply = thread.call(SvcCall::SendSyncRequest { handle }).unwrap();
    assert_eq!(reply.result, 0, "handled IPC must reply");
    let mut output = [0; 256];
    context
        .process
        .memory
        .read(context.tls_address, &mut output)
        .unwrap();
    Message::decode(&output)
        .unwrap()
        .cmif_data(CmifAlignment::AbsoluteAddress(context.tls_address))
        .unwrap()
        .to_vec()
}

#[test]
fn unsupported_child_request_reaches_session_failure() {
    let app = Application::new(&[0xd40000e1]);
    let (events_tx, events_rx) = std::sync::mpsc::channel();
    let providers = RuntimeProviders {
        event_sink: Some(Arc::new(move |event| {
            assert!(events_tx.send(event).is_ok())
        })),
        ..Default::default()
    };
    let mut session =
        Session::prepare(app.options(), LaunchRequest::new(&app.path), providers).unwrap();
    let processes = session.control().process_registry().unwrap();
    let owner = start_hle(
        &processes,
        b"Unsupported IPC",
        HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 8,
            max_domains: 2,
            ignore_missing: false,
        },
        None,
    )
    .unwrap();
    let server = owner.wait_ready().unwrap();
    let server_pid = owner.process().unwrap().identity().id;
    let input =
        ProcessMemoryInput::hosted_service(b"Unsupported client", PreparationOptions::default())
            .unwrap();
    let client_process = processes.lock().unwrap().create_hosted(input).unwrap();
    client_process.start_hosted().unwrap();
    let client_pid = client_process.identity().id;
    let thread_id = client_process.main_thread_id();
    let mut thread = HostedThread::attach(client_process, thread_id).unwrap();
    let callback = thread.enter_callback();
    let context = thread.ipc_context().clone();
    let child = Arc::new(UnsupportedChild {
        calls: AtomicUsize::new(0),
    });
    let root = Arc::new(UnsupportedRoot {
        child: child.clone(),
    });
    let kernel = processes.lock().unwrap().kernel.clone();
    let wake = kernel.scheduler.wake_handle();
    let (endpoint, remote) = port_pair(&wake, 2, false).unwrap();
    server
        .add_port(endpoint, Arc::new(move || root.clone()))
        .unwrap();
    kernel.named_ports.register("ipc-test", remote).unwrap();
    wake.signal(&server.wake_source());
    context
        .process
        .memory
        .write(context.tls_address, b"ipc-test\0")
        .unwrap();
    let connected = thread
        .call(SvcCall::ConnectToNamedPort {
            name_ptr: context.tls_address,
        })
        .unwrap();
    assert_eq!(connected.result, 0);
    let handle = connected.outputs[0] as i32;

    let converted = reply(&mut thread, handle, &request(None, 0, &[]));
    assert_eq!(&converted[..4], b"SFCO");
    let root_id = u32::from_le_bytes(converted[16..20].try_into().unwrap());
    let created = reply(&mut thread, handle, &request(Some(root_id), 0, &[]));
    assert_eq!(u32::from_le_bytes(created[..4].try_into().unwrap()), 1);
    assert_eq!(&created[16..20], b"SFCO");
    let child_id = u32::from_le_bytes(created[32..36].try_into().unwrap());
    let handled = reply(&mut thread, handle, &request(Some(child_id), 1, &[]));
    assert_eq!(&handled[32..36], &0x12345678u32.to_le_bytes());
    assert_eq!(child.calls.load(Ordering::Relaxed), 1);

    let mut missing = request(Some(child_id), 99, b"SA62RAW!");
    context
        .process
        .memory
        .write(context.tls_address, &missing)
        .unwrap();
    drop(callback);
    let (completed_send, completed_receive) = std::sync::mpsc::channel();
    let client_worker = std::thread::spawn(move || {
        let _callback = thread.enter_callback();
        let reply = thread.call(SvcCall::SendSyncRequest { handle });
        completed_send.send(()).unwrap();
        let reply = reply.unwrap();
        assert_ne!(
            reply.result, 0,
            "unsupported request has no successful reply"
        );
        thread.finish().unwrap();
    });
    let returned = || {
        processes
            .lock()
            .unwrap()
            .hosted_callback_has_returned(server_pid)
    };
    let deadline = Instant::now() + Duration::from_secs(3);
    while !returned() && Instant::now() < deadline {
        std::thread::yield_now();
    }
    let completed = returned();
    if !completed {
        let kernel = processes.lock().unwrap().kernel.clone();
        kernel.request_termination(server_pid).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !returned() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(returned(), "IPC callback did not return after termination");
    }
    jinnxd_kernel::join_hosted_callback(&processes, server_pid).unwrap();
    // Joining preserves the callback result for Session::poll. The receiving
    // stack snapshot is gone, and the original request is changed before format.
    missing.fill(0xa5);
    context
        .process
        .memory
        .write(context.tls_address, &missing)
        .unwrap();
    drop(missing);
    let failure = GuestLifecycle::update(&mut session)
        .unwrap_err()
        .to_string();
    let state = session.control.state();
    let event_failure = events_rx
        .try_iter()
        .find_map(|event| match event {
            SessionEvent::Failed(error) => Some(error),
            _ => None,
        })
        .expect("the failed session must publish its error");
    eprintln!("actual unsupported IPC failure: {failure}");
    eprintln!("actual unsupported IPC Failed event: {event_failure}");

    assert!(
        completed_receive.try_recv().is_err(),
        "the missing request remains blocked until cleanup"
    );
    kernel.request_termination(client_pid).unwrap();
    completed_receive
        .recv_timeout(Duration::from_secs(3))
        .unwrap();
    client_worker.join().unwrap();
    kernel.named_ports.remove("ipc-test").unwrap();
    drop((context, server, owner));
    let shutdown = session.shutdown();
    assert!(completed, "missing command did not terminate its callback");
    assert!(
        matches!(shutdown, Err(error) if error.message.contains("CallbackResultTaken")),
        "the existing consumed callback failure remains terminal at shutdown"
    );
    assert_eq!(state, SessionState::Failed);
    for (route, text) in [
        ("runtime error", failure.as_str()),
        ("Failed event", event_failure.message.as_str()),
    ] {
        for expected in [
            "UnsupportedChild",
            "Cmif",
            "command_id: 99",
            "00010004",
            "Pointer",
            "53 41 36 32 52 41 57 21",
        ] {
            assert!(
                text.contains(expected),
                "{route} missing {expected}: {text}"
            );
        }
        assert!(
            text.len() <= 16_640,
            "{route} exceeded its diagnostic bound"
        );
    }
}
