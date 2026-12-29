use super::*;
use crate::ipc::{ClientSession, RequestTicket};
use crate::{HostedThread, PreparationOptions, ProcessMemoryInput, ProcessRegistry};
use jinnxd_ipc::{CommandSpec, RequestContext, Service, ServiceReply};

struct NativeHost {
    registry: Arc<Mutex<ProcessRegistry>>,
    host: Arc<HostedServer>,
    worker: HostedThread,
    calls: Arc<Mutex<Vec<(&'static str, &'static str)>>>,
    clients: Mutex<Vec<Arc<Mutex<HostedThread>>>>,
}

struct NativeClient {
    thread: Arc<Mutex<HostedThread>>,
    endpoint: Arc<ClientSession>,
}

fn create_process(
    registry: &Arc<Mutex<ProcessRegistry>>,
    name: &[u8],
) -> (Arc<Process>, HostedThread) {
    let input = ProcessMemoryInput::hosted_service(name, PreparationOptions::default()).unwrap();
    let process = registry.lock().unwrap().create_hosted(input).unwrap();
    process.start_hosted().unwrap();
    let id = process.main_thread_id();
    let thread = HostedThread::attach(process.clone(), id).unwrap();
    (process, thread)
}

impl NativeHost {
    fn new() -> Self {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x2000000).unwrap(),
        ));
        let (process, mut worker) = create_process(&registry, b"HLE order server");
        let host = HostedServer::new(
            &process,
            ThreadId(worker.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 8,
                max_domains: 2,
                ignore_missing: false,
            },
        )
        .unwrap();
        let _callback = worker.enter_callback();
        host.startup_hle(&mut worker).unwrap();
        Self {
            registry,
            host,
            worker,
            calls: Arc::new(Mutex::new(Vec::new())),
            clients: Mutex::new(Vec::new()),
        }
    }

    fn add(&self, label: &'static str) -> (u32, NativeClient) {
        let registry = self.registry.clone();
        let host = self.host.clone();
        let calls = self.calls.clone();
        let (handle, thread, endpoint) = std::thread::spawn(move || {
            let (process, mut thread) = create_process(&registry, label.as_bytes());
            let callback = thread.enter_callback();
            let created = thread
                .call(crate::SvcCall::CreateSession {
                    is_light: false,
                    name_ptr: 0,
                })
                .unwrap();
            assert_eq!(created.result, 0);
            let handles = process.handles.clone();
            let server = handles
                .lock()
                .unwrap()
                .get_typed::<ServerSession>(created.outputs[0] as u32)
                .unwrap();
            let endpoint = handles
                .lock()
                .unwrap()
                .get_typed::<ClientSession>(created.outputs[1] as u32)
                .unwrap();
            let object = Arc::new(RecordingService {
                label,
                calls: calls.clone(),
            });
            let handle = host.add_session(server, host.new_session(object)).unwrap();
            let closed = thread
                .call(crate::SvcCall::CloseHandle {
                    handle: created.outputs[0] as i32,
                })
                .unwrap();
            assert_eq!(closed.result, 0);
            host.process_wake().unwrap();
            drop(callback);
            (handle, thread, endpoint)
        })
        .join()
        .unwrap();
        let thread = Arc::new(Mutex::new(thread));
        self.clients.lock().unwrap().push(thread.clone());
        (handle, NativeClient { thread, endpoint })
    }

    fn finish(&mut self) {
        let clients = std::mem::take(&mut *self.clients.lock().unwrap());
        for client in clients {
            let mut client = client.lock().unwrap();
            let _callback = client.enter_callback();
            client.finish().unwrap();
        }
        let _callback = self.worker.enter_callback();
        self.worker.finish().unwrap();
    }

    fn send(&self, client: &NativeClient, kind: u16, command: u32) -> RequestTicket {
        let mut bytes = [0u8; 44];
        bytes[..4].copy_from_slice(&u32::from(kind).to_le_bytes());
        bytes[4..8].copy_from_slice(&9u32.to_le_bytes());
        bytes[16..20].copy_from_slice(b"SFCI");
        bytes[24..28].copy_from_slice(&command.to_le_bytes());
        let context = client.thread.lock().unwrap().ipc_context().clone();
        context
            .process
            .memory
            .ipc_write(context.tls_address, &bytes)
            .unwrap();
        let kernel = self.registry.lock().unwrap().kernel.scheduler.clone();
        let mut scheduler = kernel.lock().unwrap();
        crate::ipc::test_support::submit_sync(
            &mut scheduler,
            &client.endpoint,
            &context,
            CommandBuffer::tls(context.tls_address),
            crate::Scheduler::elapsed_ns,
        )
    }

    fn close(&self, handle: u32, endpoint: &NativeClient) {
        let _ticket = self.send(endpoint, 2, 0);
        assert!(matches!(
            self.host.process_ready(handle).unwrap(),
            HostedOutcome::Closed
        ));
    }

    fn clone_without_session_resource(&self, handle: u32, endpoint: &NativeClient) {
        let _ticket = self.send(endpoint, 5, 2);
        let receiver = self
            .host
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerSession>(handle)
            .unwrap();
        self.host
            .finish_transport(receiver.receive(
                &self.host.thread,
                CommandBuffer::tls(self.host.thread.tls_address),
            ))
            .unwrap();
        assert!(matches!(
            self.host.process_received_hle(handle).unwrap(),
            HostedOutcome::ReplyPrepared
        ));
    }
}

struct RecordingService {
    label: &'static str,
    calls: Arc<Mutex<Vec<(&'static str, &'static str)>>>,
}
impl Service for RecordingService {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        Some(CommandSpec::default())
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        self.calls.lock().unwrap().push((self.label, "dispatch"));
        ServiceReply::default()
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.calls.lock().unwrap().push((self.label, "close"));
        Ok(())
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.calls.lock().unwrap().push((self.label, "exit"));
        Ok(())
    }
}

#[test]
fn hle_receive_prefers_reused_position_over_older_ready_session() {
    let mut native = NativeHost::new();
    let _caller = native.worker.enter_callback();
    let (a, client_a) = native.add("A");
    let (b, client_b) = native.add("B");
    let (c, client_c) = native.add("C");
    native.close(a, &client_a);
    native.close(c, &client_c);
    let (d, client_d) = native.add("D");
    let (e, client_e) = native.add("E");
    let tickets = [
        native.send(&client_b, 4, 0),
        native.send(&client_d, 4, 0),
        native.send(&client_e, 4, 0),
    ];
    native.calls.lock().unwrap().clear();
    let mut reply_target = 0;
    for expected in [e, b, d] {
        if reply_target == 0 {
            let handles: Vec<_> = native
                .host
                .wait_handles()
                .unwrap()
                .into_iter()
                .map(|(handle, _)| handle)
                .collect();
            let ready = native.worker.wait_handles(&handles, 0).unwrap();
            assert_eq!(ready.result, 0);
            assert_eq!(handles[ready.outputs[0] as usize], expected);
        }
        let (handles, _) = native.host.hle_wait_handles().unwrap();
        let received = native
            .worker
            .reply_and_receive_handles(&handles, reply_target, 0)
            .unwrap();
        assert_eq!(received.result, 0);
        let selected = handles[received.outputs[0] as usize];
        assert_eq!(selected, expected);
        assert!(matches!(
            native.host.process_received_hle(selected).unwrap(),
            HostedOutcome::ReplyPrepared
        ));
        reply_target = selected as i32;
    }
    let reply = native
        .worker
        .reply_and_receive_handles(&[], reply_target, 0)
        .unwrap();
    assert_eq!(reply.result as u32, KernelError::TimedOut.result_code());
    assert!(tickets.iter().all(|ticket| ticket.result() == Some(Ok(()))));
    assert_eq!(
        *native.calls.lock().unwrap(),
        [("E", "dispatch"), ("B", "dispatch"), ("D", "dispatch")]
    );
    native.host.shutdown_hle().unwrap();
    drop(_caller);
    native.finish();
}

#[test]
fn hle_shutdown_disposes_sessions_in_reused_position_order() {
    let mut native = NativeHost::new();
    let _caller = native.worker.enter_callback();
    let (a, client_a) = native.add("A");
    native.add("B");
    let (c, client_c) = native.add("C");
    native.close(a, &client_a);
    native.close(c, &client_c);
    native.add("D");
    native.add("E");
    native.calls.lock().unwrap().clear();
    native.host.shutdown_hle().unwrap();
    assert_eq!(
        *native.calls.lock().unwrap(),
        [
            ("E", "close"),
            ("E", "exit"),
            ("B", "close"),
            ("B", "exit"),
            ("D", "close"),
            ("D", "exit"),
        ]
    );
    drop(_caller);
    native.finish();
}

#[test]
fn hle_clone_keeps_reused_position_on_zero_handle_replacement() {
    let mut native = NativeHost::new();
    let _caller = native.worker.enter_callback();
    let (a, client_a) = native.add("A");
    let (b, client_b) = native.add("B");
    let (c, client_c) = native.add("C");
    native.close(a, &client_a);
    native
        .host
        .resources
        .set_limit(
            Resource::Session,
            native.host.resources.values(Resource::Session).current,
        )
        .unwrap();
    native.clone_without_session_resource(b, &client_b);
    native.clone_without_session_resource(c, &client_c);
    native.calls.lock().unwrap().clear();
    native.host.shutdown_hle().unwrap();
    assert_eq!(
        *native.calls.lock().unwrap(),
        [
            ("C", "close"),
            ("C", "exit"),
            ("B", "close"),
            ("B", "exit"),
            ("C", "close"),
            ("C", "exit"),
        ]
    );
    drop(_caller);
    native.finish();
}

/// Records each run with whether the server cleared the event before it.
struct RecordingHandler {
    event: ReadableEvent,
    calls: Arc<Mutex<Vec<(&'static str, &'static str)>>>,
}
impl HostedEventHandler for RecordingHandler {
    fn signalled(&self) -> Result<(), ServiceFault> {
        let state = if self.event.is_signaled() {
            "signalled"
        } else {
            "cleared"
        };
        self.calls.lock().unwrap().push(("event", state));
        Ok(())
    }
}

// A service that registers an event relies on the worker clearing it before
// the handler runs, serving it before pending requests, and never running the
// handler after it is unregistered. The test replaces run_hle's blocking
// ReplyAndReceive with polling, so the loop ends when nothing is ready; the
// routing of each selected handle is run_hle's own `serve_selected`.
#[test]
fn hle_event_handler_runs_cleared_before_requests() {
    let mut native = NativeHost::new();
    let _caller = native.worker.enter_callback();
    let (_, client) = native.add("A");
    let (event, signal) = event_pair(&native.host.scheduler_wake());
    let handler = Arc::new(RecordingHandler {
        event: event.clone(),
        calls: native.calls.clone(),
    });
    let registered = native.host.register_event(&event, handler).unwrap();
    let ticket = native.send(&client, 4, 0);
    signal.signal();
    native.calls.lock().unwrap().clear();
    let mut reply_target = 0;
    loop {
        let (handles, last_before_sessions) = native.host.hle_wait_handles().unwrap();
        let received = native
            .worker
            .reply_and_receive_handles(&handles, reply_target, 0)
            .unwrap();
        reply_target = 0;
        if received.result != 0 {
            assert_eq!(received.result as u32, KernelError::TimedOut.result_code());
            break;
        }
        let index = received.outputs[0] as usize;
        let selected = handles[index];
        let outcome = native
            .host
            .serve_selected(selected, index, last_before_sessions)
            .unwrap();
        if let HostedOutcome::ReplyPrepared = outcome {
            reply_target = selected as i32;
        }
    }
    assert_eq!(ticket.result(), Some(Ok(())));
    assert_eq!(
        *native.calls.lock().unwrap(),
        [("event", "cleared"), ("A", "dispatch")]
    );
    native.host.unregister_event(registered).unwrap();
    let (handles, _) = native.host.hle_wait_handles().unwrap();
    assert!(!handles.contains(&registered));
    native.host.shutdown_hle().unwrap();
    drop(_caller);
    native.finish();
}
