use super::*;
use crate::{
    ProcessConfig,
    ipc::{ClientSession, RequestTicket},
};
use jinnxd_ipc::{CommandSpec, ReceivePlacement, RequestContext, Service, ServiceReply};
use std::sync::atomic::AtomicUsize;

fn retire(action: OwnedObject) {
    assert!(matches!(
        action.release(&RetirementContext::native()).unwrap(),
        ()
    ));
}

mod executable {
    use crate as jinnxd_kernel;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/executable.rs"
    ));
}

fn hle_owner(server: Arc<HostedServer>) -> Arc<HleServerOwner> {
    Arc::new(HleServerOwner {
        startup: server.hle_startup.as_ref().unwrap().clone(),
        process: None,
        server: Some(server),
        registry: std::sync::Weak::new(),
    })
}

fn hle_options(sm_server: bool) -> HostedOptions {
    HostedOptions {
        storage: ServiceStorage::Hle { sm_server },
        domain_entries: 8,
        max_domains: 2,
        ignore_missing: false,
    }
}

#[test]
fn hle_ignored_initialize_failure_retains_an_unreadied_shell() {
    let registry = Arc::new(Mutex::new(crate::test_support::registry(0x60000).unwrap()));
    let owner = start_hle(&registry, b"Common", hle_options(false), None).unwrap();
    assert!(owner.process().is_none());
    assert!(owner.server().is_none());
    assert!(registry.lock().unwrap().kernel.process_ids().is_empty());
    owner.shutdown_hle().unwrap();
    assert!(!owner.startup.callback_started.load(Ordering::Acquire));
}

#[test]
fn hle_ignored_start_failure_retains_published_created_owner() {
    let registry = Arc::new(Mutex::new(crate::test_support::registry(0x61000).unwrap()));
    let owner = start_hle(&registry, b"Common", hle_options(false), None).unwrap();
    assert!(owner.server().is_none());
    let process = owner.process().unwrap();
    let process = process;
    assert_eq!(process.status(), crate::ProcessStatus::Created);
    assert!(process.handles.lock().unwrap().is_empty());
    assert!(Arc::ptr_eq(
        &process.identity,
        &registry
            .lock()
            .unwrap()
            .kernel
            .process(process.identity.id)
            .unwrap(),
    ));
    assert!(
        registry
            .lock()
            .unwrap()
            .take_hosted_callback_result(process.identity.id)
            .is_none()
    );
    drop(process);
    drop(owner);
    assert!(registry.lock().unwrap().hosted_process(0x51).is_some());
}

#[test]
fn hle_disposal_joins_live_callback_before_wake_handle_close() {
    let registry = Arc::new(Mutex::new(
        crate::test_support::registry(0x1000000).unwrap(),
    ));
    let owner = start_hle(&registry, b"Common", hle_options(false), None).unwrap();
    let server = owner.wait_ready().unwrap();
    let process = owner.process().unwrap();
    let pid = process.identity.id;
    let wake = server.wake_handle.lock().unwrap().unwrap();
    let limit = process.resources.resource_limit.clone();
    let before = limit.values(Resource::Thread);
    let (entered, start) = std::sync::mpsc::channel();
    let (finished, completion) = std::sync::mpsc::channel();
    let disposer = std::thread::spawn(move || {
        entered.send(()).unwrap();
        finished.send(owner.shutdown_hle()).unwrap();
    });
    start.recv().unwrap();
    let early = completion.recv_timeout(std::time::Duration::from_millis(20));
    let prematurely_finished = early.is_ok();
    let wake_retained = process.handles.lock().unwrap().get(wake).is_some();
    let kernel = registry.lock().unwrap().kernel.clone();
    kernel.request_termination(pid).unwrap();
    crate::join_hosted_callback(&registry, pid).unwrap();
    match early {
        Ok(result) => result.unwrap(),
        Err(_) => completion
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
            .unwrap(),
    }
    disposer.join().unwrap();
    assert!(!prematurely_finished);
    assert!(wake_retained);
    assert!(process.handles.lock().unwrap().get(wake).is_none());
    assert!(matches!(
        registry.lock().unwrap().take_hosted_callback_result(pid),
        Some(Ok(Ok(())))
    ));
    assert_eq!(
        limit.values(Resource::Thread).available_current,
        before.available_current - 3
    );
}

struct Actor {
    process: crate::ProcessExecutionOwner,
    host: Arc<HostedServer>,
    heap: u64,
}

#[test]
fn cross_caller_close_waits_for_bulk_handle_destruction() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(0x915, true, false);
    // The live main thread keeps its running kernel reference while the table
    // contains only the event exported below.
    let initial = actor.process.handles.lock().unwrap().drain();
    for owner in initial {
        retire(owner);
    }
    let (readable, _) = event_pair(&actor.host.scheduler_wake());
    let handle = actor.host.export_readable_event(&readable).unwrap();
    let monitor = actor.process.handles.enter_monitor();
    let host = actor.host.clone();
    let (started, entered) = std::sync::mpsc::channel();
    let (finished, completion) = std::sync::mpsc::channel();
    let close = std::thread::spawn(move || {
        started.send(()).unwrap();
        finished.send(host.close_handle(handle)).unwrap();
    });
    entered.recv().unwrap();
    let early = completion.recv_timeout(std::time::Duration::from_millis(20));
    let blocked = matches!(early, Err(std::sync::mpsc::RecvTimeoutError::Timeout));
    let finalized = actor.process.handles.destroy(&RetirementContext::native());
    let empty = actor.process.handles.lock().unwrap().is_empty();
    drop(monitor);
    let result = match early {
        Ok(result) => result,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => completion
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("close resumes after kernel table destruction"),
        Err(error) => panic!("close callback failed: {error}"),
    };
    close.join().unwrap();
    result.unwrap();
    assert!(
        finalized.is_ok(),
        "bulk entry was cleared by concurrent CloseHandle"
    );
    assert!(
        empty,
        "bulk destruction left an entry visible after success"
    );
    assert!(
        blocked,
        "cross-caller CloseHandle bypassed the Destroy monitor"
    );
}

impl Actor {
    fn new(pid: u64, horizon: bool, sm_server: bool) -> Self {
        Self::with_startup(pid, horizon, sm_server, true)
    }
    fn with_startup(pid: u64, horizon: bool, sm_server: bool, ready: bool) -> Self {
        Self::with_ignore_missing(pid, horizon, sm_server, ready, false)
    }
    fn with_ignore_missing(
        pid: u64,
        horizon: bool,
        sm_server: bool,
        ready: bool,
        ignore_missing: bool,
    ) -> Self {
        Self::construct(None, pid, horizon, sm_server, ready, ignore_missing)
    }
    fn with_kernel(
        kernel: Arc<crate::KernelRegistry>,
        pid: u64,
        horizon: bool,
        sm_server: bool,
    ) -> Self {
        Self::construct(Some(kernel), pid, horizon, sm_server, true, false)
    }
    fn construct(
        kernel: Option<Arc<crate::KernelRegistry>>,
        pid: u64,
        horizon: bool,
        sm_server: bool,
        ready: bool,
        ignore_missing: bool,
    ) -> Self {
        let memory = executable::input(&[executable::image(false, &[0xd503201f])]);
        let config = ProcessConfig {
            process_id: pid,
            main_thread_id: pid << 32,
            memory_limit: 0x1000000,
            thread_limit: 2,
            tls_page_limit: 2,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        };
        let process = if let Some(kernel) = kernel {
            let limit = Arc::new(crate::ResourceLimit::new(kernel.scheduler.wake()));
            for (resource, amount) in [
                (Resource::Memory, 0x1000000),
                (Resource::Thread, 2),
                (Resource::Event, 700),
                (Resource::TransferMemory, 200),
                (Resource::Session, 900),
            ] {
                limit.set_limit(resource, amount).unwrap();
            }
            crate::test_support::process_in_kernel(
                memory,
                config,
                limit,
                kernel,
                Arc::new(AtomicU64::new(config.main_thread_id)),
            )
        } else {
            crate::test_support::process(memory, config)
        }
        .unwrap();
        process.start_hosted().unwrap();
        let heap = process.resources.memory.set_heap_size(0x40000).unwrap();
        let storage = if horizon {
            ServiceStorage::Horizon {
                pointer_address: heap,
                pointer_size: 0x100,
                max_sessions: 4,
            }
        } else {
            ServiceStorage::Hle { sm_server }
        };
        let host = HostedServer::new(
            &process,
            process.main_thread_id(),
            HostedOptions {
                storage,
                domain_entries: 8,
                max_domains: 2,
                ignore_missing,
            },
        )
        .unwrap();
        if !horizon && !sm_server && ready {
            host.initialize_hle_wake();
            host.mark_hle_ready();
            host.initialize_hle_heap(heap).unwrap();
        }
        Self {
            process,
            host,
            heap,
        }
    }
    fn send(&self, client: &ClientSession, bytes: &[u8]) -> RequestTicket {
        let thread = &self.host.thread;
        thread
            .process
            .memory
            .ipc_write(thread.tls_address, bytes)
            .unwrap();
        let mut scheduler = self.process.scheduler.lock().unwrap();
        crate::ipc::test_support::submit_sync(
            &mut scheduler,
            client,
            thread,
            CommandBuffer::tls(thread.tls_address),
            crate::Scheduler::elapsed_ns,
        )
    }
    fn initialize_hle(&self) {
        self.host.initialize_hle_wake();
        self.host.mark_hle_ready();
        self.host.initialize_hle_heap(self.heap).unwrap();
    }
    fn read_tls(&self) -> Vec<u8> {
        let mut bytes = vec![0; 0x100];
        self.host
            .thread
            .process
            .memory
            .ipc_read(self.host.thread.tls_address, &mut bytes)
            .unwrap();
        bytes
    }
    fn session(&self, client_actor: &Actor, object: ServiceObject) -> (u32, Arc<ClientSession>) {
        let (server, client) = session_pair(&self.host.scheduler_wake(), None);
        let server_initial = KernelReference::initial(server.clone());
        let client_initial = KernelReference::initial(client.clone());
        client_actor
            .process
            .handles
            .lock()
            .unwrap()
            .insert(client.clone())
            .unwrap();
        let handle = self
            .host
            .add_session(server, self.host.new_session(object))
            .unwrap();
        retire(server_initial.into_owned());
        retire(client_initial.into_owned());
        self.host.process_wake().unwrap();
        (handle, client)
    }
}

#[test]
fn hle_initialization_gate_allows_publication_before_heap_setup() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::with_startup(0x51, false, false, false);
    let (server, client) = session_pair(&actor.host.scheduler_wake(), None);
    let server_initial = KernelReference::initial(server.clone());
    let client_initial = KernelReference::initial(client);
    let (object, _) = probe(false, false);
    let host = actor.host.clone();
    let (started, entered) = std::sync::mpsc::channel();
    let (completed, done) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        started.send(()).unwrap();
        completed
            .send(host.add_hle_session(server, host.new_session(object)))
            .unwrap();
    });
    entered.recv().unwrap();
    assert!(
        done.recv_timeout(std::time::Duration::from_millis(20))
            .is_err()
    );
    assert!(actor.host.session_handles().is_empty());
    actor.host.initialize_hle_wake();
    actor.host.mark_hle_ready();
    let handle = done
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap()
        .unwrap();
    worker.join().unwrap();
    assert_eq!(actor.host.session_handles(), [handle]);
    assert_eq!(actor.host.pointer(0).address, 0);
    assert!(actor.host.wake_source().is_signaled());
    actor.host.initialize_hle_heap(actor.heap).unwrap();
    let bytes = actor.read_tls();
    let message = Message::decode(&bytes).unwrap();
    assert_eq!(
        message
            .receive_list(ReceivePlacement::AfterRawData)
            .unwrap()
            .next()
            .unwrap()
            .address,
        actor.heap
    );
    retire(server_initial.into_owned());
    retire(client_initial.into_owned());
}

#[test]
fn hle_dispatch_defers_reply_and_keeps_the_request_pending() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (object, _) = probe(false, false);
    let (handle, endpoint) = server.session(&client, object);
    let ticket = client.send(&endpoint, &request(4, 0, &[]));
    let receiver = server
        .process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ServerSession>(handle)
        .unwrap();
    let command = CommandBuffer::tls(server.host.thread.tls_address);
    server
        .host
        .finish_transport(receiver.receive(&server.host.thread, command))
        .unwrap();
    assert!(matches!(
        server.host.process_received_hle(handle).unwrap(),
        HostedOutcome::ReplyPrepared
    ));
    assert!(ticket.result().is_none());
    let bytes = server.read_tls();
    let message = Message::decode(&bytes).unwrap();
    assert!(
        message
            .cmif_data(CmifAlignment::MessageStart)
            .unwrap()
            .starts_with(b"SFCO")
    );
    server
        .host
        .finish_transport(receiver.reply(&server.host.thread, command))
        .unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
}
fn request(kind: u16, id: u32, data: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 8 + (32 + data.len()).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&u32::from(kind).to_le_bytes());
    let words = (bytes.len() as u32 - 8) / 4;
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    bytes[16..20].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&id.to_le_bytes());
    bytes[32..32 + data.len()].copy_from_slice(data);
    bytes
}

#[test]
fn native_receiver_exports_live_kernel_objects_to_the_guest() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct Objects {
        event: ReadableEvent,
        process: Arc<ProcessIdentity>,
        exports: Arc<Mutex<Vec<u32>>>,
    }
    impl Service for Objects {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            Some(CommandSpec::default())
        }
        fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
            let host = context
                .host
                .native_host()
                .unwrap()
                .downcast_ref::<HostedServer>()
                .unwrap();
            let event = host.export_readable_event(&self.event).unwrap();
            let memory = host
                .export_shared_memory(host.boot_memory().time.clone())
                .unwrap();
            let process = host.export_process(self.process.clone()).unwrap();
            *self.exports.lock().unwrap() = vec![event, memory, process];
            ServiceReply {
                data: host.process_id().to_le_bytes().to_vec(),
                copy_handles: vec![event, memory, process],
                ..ServiceReply::default()
            }
        }
    }
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (read, write) = event_pair(&server.host.scheduler_wake());
    let exports = Arc::new(Mutex::new(Vec::new()));
    let identity = server.process.identity();
    let (handle, endpoint) = server.session(
        &client,
        Arc::new(Objects {
            event: read,
            process: identity.clone(),
            exports: exports.clone(),
        }),
    );
    let ticket = client.send(&endpoint, &request(4, 0, &[]));
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    let bytes = client.read_tls();
    let reply = Message::decode(&bytes).unwrap();
    let raw = reply.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(u64::from_le_bytes(raw[16..24].try_into().unwrap()), 0x51);
    let copies: Vec<_> = reply.copy_handles().collect();
    assert_eq!(copies.len(), 3);
    for export in exports.lock().unwrap().iter().copied() {
        server.host.close_handle(export).unwrap();
    }
    let event = client
        .process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ReadableEvent>(copies[0])
        .unwrap();
    write.signal();
    assert!(event.is_signaled());
    let memory = client
        .process
        .handles
        .lock()
        .unwrap()
        .get_typed::<crate::SharedMemory>(copies[1])
        .unwrap();
    assert!(Arc::ptr_eq(&memory, &server.host.boot_memory().time));
    assert!(Arc::ptr_eq(
        &client.host.process_from_handle(copies[2]).unwrap(),
        &identity
    ));
    assert!(client.host.process_from_handle(copies[0]).is_none());
    memory.pages().write(0, &42u64.to_le_bytes()).unwrap();
    let mut time = [0; 8];
    server
        .host
        .boot_memory()
        .time
        .pages()
        .read(0, &mut time)
        .unwrap();
    assert_eq!(u64::from_le_bytes(time), 42);
    client.host.close_handle(copies[0]).unwrap();
    assert!(event.is_signaled());
    assert!(
        client
            .process
            .handles
            .lock()
            .unwrap()
            .get(copies[0])
            .is_none()
    );
}

#[test]
fn hle_handler_pointer_size_override_controls_the_guest_copy() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct ProfileData;
    impl Service for ProfileData {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            Some(CommandSpec::default())
        }
        fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
            context
                .host
                .write(context.output_buffer(0).address, &[0x52; 0x80])
                .unwrap();
            ServiceReply {
                pointer_sizes: vec![(0, 0x80)],
                ..ServiceReply::default()
            }
        }
    }
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (handle, endpoint) = server.session(&client, Arc::new(ProfileData));
    client
        .host
        .thread
        .process
        .memory
        .ipc_write(client.heap, &[0xe1; 0x100])
        .unwrap();
    let mut wire = request(4, 0, &[]);
    wire[4..8].copy_from_slice(&(8u32 | (3 << 10)).to_le_bytes());
    wire.resize(56, 0);
    wire[36..38].copy_from_slice(&0x100u16.to_le_bytes());
    wire[40..48].copy_from_slice(&(client.heap | (0x100 << 48)).to_le_bytes());
    let ticket = client.send(&endpoint, &wire);
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    let bytes = client.read_tls();
    let reply = Message::decode(&bytes).unwrap();
    assert_eq!(reply.pointers().next().unwrap().size, 0x80);
    let mut data = [0; 0x100];
    client
        .host
        .thread
        .process
        .memory
        .ipc_read(client.heap, &mut data)
        .unwrap();
    assert_eq!(&data[..0x80], &[0x52; 0x80]);
    assert_eq!(&data[0x80..], &[0xe1; 0x80]);
}
struct Probe {
    closes: Arc<AtomicUsize>,
    fault: bool,
    context_changed: bool,
}
impl Service for Probe {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        Some(CommandSpec::default())
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            fault: self.fault.then_some(ServiceFault::Host(91)),
            result: if self.context_changed {
                jinnxd_ipc::result::sf::REQUEST_DEFERRED
            } else {
                0
            },
            ..ServiceReply::default()
        }
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}
fn probe(fault: bool, context_changed: bool) -> (ServiceObject, Arc<AtomicUsize>) {
    let closes = Arc::new(AtomicUsize::new(0));
    (
        Arc::new(Probe {
            closes: closes.clone(),
            fault,
            context_changed,
        }),
        closes,
    )
}

#[test]
fn horizon_rejection_closes_and_fault_keeps_unlinked_session() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for fault in [false, true] {
        let server = Actor::new(0x51, true, false);
        let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
        let (object, closes) = probe(fault, false);
        let (handle, endpoint) = server.session(&client, object);
        let mut wire = request(4, 0, &[]);
        if !fault {
            wire[16] = 0;
        }
        let _ticket = client.send(&endpoint, &wire);
        let outcome = server.host.process_ready(handle).unwrap();
        if fault {
            assert!(matches!(
                outcome,
                HostedOutcome::Fault(HostedFault::Service(ServiceFault::Host(91)))
            ));
            assert_eq!(server.host.session_handles(), [handle]);
            assert!(server.host.wait_handles().unwrap().is_empty());
            assert_eq!(closes.load(Ordering::SeqCst), 0);
        } else {
            assert!(matches!(
                outcome,
                HostedOutcome::Rejected(jinnxd_ipc::result::sf::INVALID_IN_HEADER)
            ));
            assert!(server.host.session_handles().is_empty());
            assert_eq!(closes.load(Ordering::SeqCst), 1);
        }
    }
}

#[test]
fn horizon_context_changed_keeps_session_outside_wait_set() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, true, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (object, closes) = probe(false, true);
    let (handle, endpoint) = server.session(&client, object);
    let _ticket = client.send(&endpoint, &request(4, 0, &[]));
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Fault(HostedFault::Service(ServiceFault::Host(
            jinnxd_ipc::result::sf::REQUEST_DEFERRED
        )))
    ));
    assert_eq!(server.host.session_handles(), [handle]);
    assert!(server.host.wait_handles().unwrap().is_empty());
    assert_eq!(closes.load(Ordering::SeqCst), 0);
}

#[test]
fn horizon_other_context_changed_returns_without_relink() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct Changed;
    impl Service for Changed {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            Some(CommandSpec::default())
        }
        fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
            ServiceReply {
                result: 10 | (800 << 9),
                ..ServiceReply::default()
            }
        }
    }
    let server = Actor::new(0x51, true, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (handle, endpoint) = server.session(&client, Arc::new(Changed));
    let ticket = client.send(&endpoint, &request(4, 0, &[]));
    assert!(matches!(
    server.host.process_ready(handle).unwrap(),
    HostedOutcome::ContextChanged(result) if result == (10 | (800 << 9))
    ));
    assert_eq!(server.host.session_handles(), [handle]);
    assert!(server.host.wait_handles().unwrap().is_empty());
    assert!(ticket.result().is_none());
}

#[test]
fn hle_shutdown_callback_can_reenter_the_once_guard() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct Reentrant {
        host: std::sync::Weak<HostedServer>,
        closes: Arc<AtomicUsize>,
    }
    impl Service for Reentrant {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            None
        }
        fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
            unreachable!()
        }
        fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            self.host.upgrade().unwrap().shutdown_hle().unwrap();
            Ok(())
        }
    }
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let closes = Arc::new(AtomicUsize::new(0));
    server.session(
        &client,
        Arc::new(Reentrant {
            host: Arc::downgrade(&server.host),
            closes: closes.clone(),
        }),
    );
    let host = server.host.clone();
    let (done, completion) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        done.send(host.shutdown_hle()).unwrap();
    });
    completion
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap()
        .unwrap();
    worker.join().unwrap();
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    assert!(server.host.session_handles().is_empty());
}

#[test]
fn hle_close_prepares_list_then_restores_automatic_receive() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (object, closes) = probe(false, false);
    let (handle, endpoint) = server.session(&client, object);
    let _ticket = client.send(&endpoint, &request(2, 0, &[]));
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Closed
    ));
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    let bytes = server.read_tls();
    let message = Message::decode(&bytes).unwrap();
    assert_eq!(message.command_type(), 0);
    let receive: Vec<_> = message
        .receive_list(ReceivePlacement::AfterRawData)
        .unwrap()
        .collect();
    assert_eq!(
        receive,
        [ReceiveEntry {
            address: server.heap,
            size: 0x8000
        }]
    );
    assert!(
        !message
            .cmif_data(CmifAlignment::MessageStart)
            .unwrap()
            .starts_with(b"SFCO")
    );
}

#[test]
fn hle_create_session_failure_publishes_zero_with_collision() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(0x51, false, false);
    actor
        .process
        .resources
        .resource_limit
        .set_limit(Resource::Session, 0)
        .unwrap();
    let (object, _) = probe(false, false);
    assert!(matches!(
        actor
            .host
            .export(actor.host.new_session(object.clone()), SessionExport::Clone),
        Ok(0)
    ));
    assert!(matches!(
        actor
            .host
            .export(actor.host.new_session(object.clone()), SessionExport::Clone),
        Ok(0)
    ));
    assert_eq!(actor.host.session_handles(), [0]);
    assert!(matches!(
        actor.host.wait_handles(),
        Err(KernelError::InvalidHandle)
    ));
    assert!(matches!(
    actor
                .host
                .export(actor.host.new_session(object), SessionExport::Object),
    Err(ServiceFault::Host(code)) if code == KernelError::InvalidState.result_code()
    ));
    assert_eq!(
        actor
            .process
            .resources
            .resource_limit
            .values(Resource::Session)
            .current,
        0
    );
}

#[test]
fn hle_pointer_reply_uses_prepared_range_and_transferred_pid() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct Pointer;
    impl Service for Pointer {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            Some(CommandSpec::default())
        }
        fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
            let range = context.output_buffer(0);
            assert_eq!(range.size, 4);
            context.host.write(range.address, b"PING").unwrap();
            ServiceReply {
                data: context.message.pid().unwrap().to_le_bytes().to_vec(),
                ..ServiceReply::default()
            }
        }
    }
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (handle, endpoint) = server.session(&client, Arc::new(Pointer));
    let mut wire = vec![0; 64];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    wire[4..8].copy_from_slice(&(9u32 | (3 << 10) | (1 << 31)).to_le_bytes());
    wire[8..12].copy_from_slice(&1u32.to_le_bytes());
    wire[12..20].copy_from_slice(&0xbadu64.to_le_bytes());
    wire[32..36].copy_from_slice(b"SFCI");
    wire[52..54].copy_from_slice(&4u16.to_le_bytes());
    wire[56..64].copy_from_slice(&(client.heap | (4 << 48)).to_le_bytes());
    let ticket = client.send(&endpoint, &wire);
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    let mut output = [0; 4];
    client
        .host
        .thread
        .process
        .memory
        .ipc_read(client.heap, &mut output)
        .unwrap();
    assert_eq!(&output, b"PING");
    let reply = client.read_tls();
    let message = Message::decode(&reply).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(u64::from_le_bytes(raw[16..24].try_into().unwrap()), 0x52);
}

/// The HLE server receives into the buffer it replied from: a TIPC reply
/// keeps the receive list, so the next request's pointer descriptor lands.
#[test]
fn hle_tipc_reply_keeps_the_receive_list() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (object, _) = probe(false, false);
    let (handle, endpoint) = server.session(&client, object);
    let mut tipc = vec![0; 8];
    tipc[..4].copy_from_slice(&16u32.to_le_bytes());
    let ticket = client.send(&endpoint, &tipc);
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    let bytes = server.read_tls();
    assert!(
        Message::decode(&bytes)
            .unwrap()
            .receive_list(ReceivePlacement::AfterRawData)
            .unwrap()
            .next()
            .is_some()
    );
    let mut wire = vec![0; 48];
    wire[..4].copy_from_slice(&(4u32 | (1 << 16)).to_le_bytes());
    wire[4..8].copy_from_slice(&8u32.to_le_bytes());
    let pointer_word =
        4u32 << 16 | ((client.heap >> 20) as u32 & 0xf000) | ((client.heap >> 30) as u32 & 0xffc0);
    wire[8..12].copy_from_slice(&pointer_word.to_le_bytes());
    wire[12..16].copy_from_slice(&(client.heap as u32).to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    let ticket = client.send(&endpoint, &wire);
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
}

fn moved(actor: &Actor) -> u32 {
    let bytes = actor.read_tls();
    Message::decode(&bytes)
        .unwrap()
        .move_handles()
        .next()
        .unwrap()
}

#[test]
fn named_sm_registers_ports_and_lookup_bypasses_client_capacity() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, false, true);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let common = Actor::with_kernel(server.process.kernel.clone(), 0x53, false, false);
    let registry = Arc::new(KernelSmRegistry::new());
    let common_host = common.host.clone();
    let named = server.process.kernel.named_ports.clone();
    let port_handle = SmKernelBackend::install_named_sm(
        &server.host,
        &named,
        registry.clone(),
        Arc::new(move || Ok(hle_owner(common_host.clone()))),
    )
    .unwrap();
    server.initialize_hle();
    let startup_handles = server.process.handles.lock().unwrap();
    let wake_handle = server.host.wake_handle.lock().unwrap().unwrap();
    assert!(startup_handles.get(port_handle).is_some());
    assert!(startup_handles.get(wake_handle).is_some());
    assert_ne!(port_handle, wake_handle);
    drop(startup_handles);
    let endpoint = named.lookup("sm:").unwrap().connect(None).unwrap();
    let initial = KernelReference::initial(endpoint.clone());
    client
        .process
        .handles
        .lock()
        .unwrap()
        .insert(endpoint.clone())
        .unwrap();
    retire(initial.into_owned());
    let handle = match server.host.process_ready(port_handle).unwrap() {
        HostedOutcome::Accepted(handle) => handle,
        other => panic!("{other:?}"),
    };
    let ticket = client.send(&endpoint, &request(4, 0, &[]));
    assert!(matches!(
        server.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    for (name, light) in [(b"rawzero\0", false), (b"rawlight", true)] {
        let mut data = name.to_vec();
        data.extend(u32::from(light).to_le_bytes());
        data.extend(0i32.to_le_bytes());
        let ticket = client.send(&endpoint, &request(4, 2, &data));
        assert!(matches!(
            server.host.process_ready(handle).unwrap(),
            HostedOutcome::Replied
        ));
        assert_eq!(ticket.result(), Some(Ok(())));
        let moved_handle = moved(&client);
        let registered = client
            .process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerPort>(moved_handle)
            .unwrap();
        assert!(registry.is_registered(jinnxd_ipc::sm::ServiceName::decode(name).unwrap()));
        for _ in 0..2 {
            let ticket = client.send(&endpoint, &request(4, 1, name));
            assert!(matches!(
                server.host.process_ready(handle).unwrap(),
                HostedOutcome::Replied
            ));
            assert_eq!(ticket.result(), Some(Ok(())));
            let moved_handle = moved(&client);
            let fetched = client
                .process
                .handles
                .lock()
                .unwrap()
                .get_typed::<ClientSession>(moved_handle)
                .unwrap();
            if light {
                assert!(!registered.readiness().is_signaled());
                assert!(matches!(
                    registered.accept_light(),
                    Err(KernelError::NotFound)
                ));
            } else {
                let accepted = registered.accept().unwrap();
                client
                    .process
                    .handles
                    .lock()
                    .unwrap()
                    .insert(accepted.backing())
                    .unwrap();
                retire(accepted);
            }
            assert!(!fetched.readiness().is_signaled());
        }
    }
}

#[test]
fn horizon_unmanaged_port_keeps_callers_handle_at_shutdown() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(0x51, true, false);
    let (port, _) = crate::ipc::port_pair(&actor.host.scheduler_wake(), 1, false).unwrap();
    let handle = actor
        .process
        .handles
        .lock()
        .unwrap()
        .insert(port.clone())
        .unwrap();
    let factory: SessionFactory = Arc::new(|| probe(false, false).0);
    actor.host.register_port(handle, factory).unwrap();
    assert_eq!(actor.host.wait_handles().unwrap().len(), 1);
    assert!(Arc::ptr_eq(
        &actor
            .process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerPort>(handle)
            .unwrap(),
        &port,
    ));
    actor.host.shutdown().unwrap();
    assert!(actor.host.wait_handles().unwrap().is_empty());
    assert!(actor.process.handles.lock().unwrap().get(handle).is_some());
}

#[test]
fn ignored_sm_failure_keeps_closed_port_and_invalid_wait_handle() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let first = Actor::new(0x51, false, true);
    let second = Actor::with_kernel(first.process.kernel.clone(), 0x52, false, true);
    let registry = Arc::new(KernelSmRegistry::new());
    let named = first.process.kernel.named_ports.clone();
    let create_common: CommonServerFactory = Arc::new(|| Err(KernelError::InvalidState.into()));
    SmKernelBackend::install_named_sm(&first.host, &named, registry.clone(), create_common.clone())
        .unwrap();
    first.initialize_hle();
    let handle =
        SmKernelBackend::install_named_sm(&second.host, &named, registry, create_common).unwrap();
    second.initialize_hle();
    assert_ne!(handle, 0);
    assert!(second.process.handles.lock().unwrap().get(handle).is_none());
    assert_eq!(
        second.host.wait_handles().err(),
        Some(KernelError::InvalidHandle)
    );
    assert!(
        second
            .host
            .state
            .lock()
            .unwrap()
            .ports
            .contains_key(&handle)
    );
}

#[test]
fn horizon_exported_session_owns_pointer_slot_and_reservation() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct Child;
    impl Service for Child {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            Some(CommandSpec {
                input_size: Some(0),
                buffers: vec![jinnxd_ipc::BufferArgument {
                    input: false,
                    transport: jinnxd_ipc::BufferTransport::Pointer {
                        fixed_size: Some(4),
                    },
                }],
                ..CommandSpec::default()
            })
        }
        fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
            let slot = context.buffers[0].subrange(0, 4).unwrap();
            context.host.write(slot, b"SLOT").unwrap();
            ServiceReply::default()
        }
    }
    struct Root;
    impl Service for Root {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            Some(CommandSpec {
                input_size: Some(0),
                output_objects: 1,
                ..CommandSpec::default()
            })
        }
        fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
            ServiceReply {
                objects: vec![Some(Arc::new(Child))],
                ..ServiceReply::default()
            }
        }
    }
    let server = Actor::new(0x51, true, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let (root_handle, root) = server.session(&client, Arc::new(Root));
    let ticket = client.send(&root, &request(4, 0, &[]));
    assert!(matches!(
        server.host.process_ready(root_handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    let handle = moved(&client);
    let child = client
        .process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ClientSession>(handle)
        .unwrap();
    let child_handle = *server
        .host
        .session_handles()
        .iter()
        .find(|handle| **handle != root_handle)
        .unwrap();
    let pointer = server
        .host
        .state
        .lock()
        .unwrap()
        .sessions
        .get(&child_handle)
        .unwrap()
        .service
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .pointer_buffer;
    assert_eq!(
        pointer,
        BufferRange {
            address: server.heap + 0x100,
            size: 0x100
        }
    );
    assert_eq!(
        server
            .process
            .resources
            .resource_limit
            .values(Resource::Session)
            .current,
        1
    );
    let mut wire = request(4, 0, &[]);
    let words = (wire.len() as u32 - 8) / 4;
    wire[4..8].copy_from_slice(&(words | (3 << 10)).to_le_bytes());
    wire.extend((client.heap | (4 << 48)).to_le_bytes());
    let ticket = client.send(&child, &wire);
    assert!(matches!(
        server.host.process_ready(child_handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    let mut bytes = [0; 4];
    server
        .host
        .thread
        .process
        .memory
        .ipc_read(server.heap + 0x1f0, &mut bytes)
        .unwrap();
    assert_eq!(&bytes, b"SLOT");
    client
        .host
        .thread
        .process
        .memory
        .ipc_read(client.heap, &mut bytes)
        .unwrap();
    assert_eq!(&bytes, b"SLOT");
}

#[test]
fn horizon_session_storage_failure_follows_handle_publication() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(0x51, true, false);
    let (object, _) = probe(false, false);
    for _ in 0..4 {
        assert!(
            actor
                .host
                .export(actor.host.new_session(object.clone()), SessionExport::Clone)
                .is_ok()
        );
    }
    assert!(matches!(
        actor
            .host
            .export(actor.host.new_session(object), SessionExport::Clone),
        Err(ServiceFault::Host(
            jinnxd_ipc::result::hipc::OUT_OF_SESSION_MEMORY
        ))
    ));
    assert_eq!(actor.host.session_handles().len(), 4);
    // CreateSession has already published both handles before session registration
    // aborts. Its resource charge therefore remains live on the failed export.
    assert_eq!(
        actor
            .process
            .resources
            .resource_limit
            .values(Resource::Session)
            .current,
        5
    );
}

#[test]
fn sm_bound_service_creates_common_and_raw_debits_sm_creator() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let receiver = Actor::new(0x51, false, true);
    receiver.initialize_hle();
    let client = Actor::with_kernel(receiver.process.kernel.clone(), 0x52, false, false);
    let common = Arc::new(Mutex::new(crate::test_support::registry(0x60000).unwrap()));
    let bound = Actor::with_kernel(receiver.process.kernel.clone(), 0x54, false, false);
    let registry = Arc::new(KernelSmRegistry::new());
    let (object, closes) = probe(false, false);
    let bound_host = bound.host.clone();
    registry
        .register_factory(
            jinnxd_ipc::sm::ServiceName(*b"bound\0\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: object.clone(),
                    server: Some(bound_host.clone()),
                })
            }),
        )
        .unwrap();
    let creates = Arc::new(AtomicUsize::new(0));
    let factory_creates = creates.clone();
    let common_registry = common.clone();
    let backend = SmKernelBackend::new(
        registry,
        &receiver.host,
        Arc::new(move || {
            factory_creates.fetch_add(1, Ordering::SeqCst);
            start_hle(&common_registry, b"Common", hle_options(false), None)
        }),
    );
    let (handle, sm) = receiver.session(
        &client,
        Arc::new(jinnxd_ipc::sm::SmUserService::new(Arc::new(Mutex::new(
            backend,
        )))),
    );
    let _ticket = client.send(&sm, &request(4, 0, &[]));
    assert!(matches!(
        receiver.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    let ticket = client.send(&sm, &request(4, 1, b"bound\0\0\0"));
    assert!(matches!(
        receiver.host.process_ready(handle).unwrap(),
        HostedOutcome::Replied
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    assert_eq!(creates.load(Ordering::SeqCst), 1);
    assert!(common.lock().unwrap().kernel.process_ids().is_empty());
    let child_handle = moved(&client);
    let child = client
        .process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ClientSession>(child_handle)
        .unwrap();
    let hosted_handle = bound.host.session_handles()[0];
    assert_eq!(
        receiver
            .process
            .resources
            .resource_limit
            .values(Resource::Session)
            .current,
        0
    );
    let _ticket = client.send(&child, &request(2, 0, &[]));
    assert!(matches!(
        bound.host.process_ready(hosted_handle).unwrap(),
        HostedOutcome::Closed
    ));
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    let owner = client
        .process
        .handles
        .lock()
        .unwrap()
        .remove(child_handle)
        .unwrap();
    retire(owner);
    assert_eq!(
        receiver
            .process
            .resources
            .resource_limit
            .values(Resource::Session)
            .current,
        -1
    );
    assert_eq!(
        client
            .process
            .resources
            .resource_limit
            .values(Resource::Session)
            .current,
        0
    );
}

struct HleWorkerCleanup {
    registry: Arc<Mutex<crate::ProcessRegistry>>,
    pid: u64,
    release: Option<std::sync::mpsc::Sender<()>>,
    workers: Vec<std::thread::JoinHandle<()>>,
}
impl HleWorkerCleanup {
    fn callback_returned(&self) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !self
            .registry
            .lock()
            .unwrap()
            .hosted_callback_returned(self.pid)
            && std::time::Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        self.registry
            .lock()
            .unwrap()
            .hosted_callback_returned(self.pid)
    }
}
impl Drop for HleWorkerCleanup {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            let _ = release.send(());
        }
        let kernel = self.registry.lock().unwrap().kernel.clone();
        if !self
            .registry
            .lock()
            .unwrap()
            .hosted_callback_returned(self.pid)
        {
            let _ = kernel.request_termination(self.pid);
        }
        kernel
            .scheduler
            .lock()
            .unwrap()
            .wake_handle()
            .notify_process(self.pid);
        let _ = crate::join_hosted_callback(&self.registry, self.pid);
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[test]
fn hle_callback_fault_stops_shutdown_before_constructor_release() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::CountedObject;
    let registry = Arc::new(Mutex::new(
        crate::test_support::registry(0x1000000).unwrap(),
    ));
    let owner = start_hle(&registry, b"Common", hle_options(false), None).unwrap();
    let process = owner.process().unwrap();
    let server = owner.server().unwrap();
    let client = Actor::with_kernel(process.kernel.clone(), 0x71, false, false);
    let (object, closes) = probe(true, false);
    let limit = process.resources.resource_limit.clone();
    let resource = SessionResource::reserved(
        server.creator.clone(),
        limit.reserve(Resource::Session, 1).unwrap(),
        server.retirement_owner.clone(),
    );
    let (endpoint, remote) = session_pair(process.scheduler.wake(), Some(resource));
    let server_initial = KernelReference::initial(endpoint.clone());
    let client_initial = KernelReference::initial(remote.clone());
    client
        .process
        .handles
        .lock()
        .unwrap()
        .insert(remote.clone())
        .unwrap();
    let handle = server
        .add_hle_session(endpoint, server.new_session(object))
        .unwrap();
    retire(server_initial.into_owned());
    retire(client_initial.into_owned());
    let ticket = client.send(&remote, &request(4, 0, &[]));
    let pid = process.identity.id;
    let cleanup = HleWorkerCleanup {
        registry: registry.clone(),
        pid,
        release: None,
        workers: Vec::new(),
    };
    let callback_returned = cleanup.callback_returned();
    if callback_returned {
        crate::join_hosted_callback(&registry, pid).unwrap();
    }
    assert!(
        callback_returned,
        "actual handler fault did not end the callback"
    );
    let identity = process.identity.clone();
    let before = identity.references().count();
    let wake = server.wake_handle.lock().unwrap().unwrap();
    let threads = limit.values(Resource::Thread);
    assert!(process.halt().is_none());
    assert_eq!(process.status(), crate::ProcessStatus::Started);
    let error = crate::shutdown_hosted(&registry).unwrap_err();
    match error {
        HostedShutdownError::Callback { process_id, result } => {
            assert_eq!(process_id, pid);
            assert!(matches!(
                *result,
                Ok(Err(HostedRunError::Dispatch(HostedFault::Service(
                    ServiceFault::Host(91)
                ))))
            ));
        }
        error => panic!("lost callback failure: {error:?}"),
    }
    assert_eq!(identity.references().count(), before);
    assert_eq!(process.status(), crate::ProcessStatus::Started);
    assert_eq!(limit.values(Resource::Thread), threads);
    assert_eq!(limit.values(Resource::Session).current, 1);
    assert!(process.handles.lock().unwrap().get(wake).is_some());
    assert!(process.handles.lock().unwrap().get(handle).is_some());
    assert_eq!(server.session_handles(), vec![handle]);
    assert_eq!(closes.load(Ordering::SeqCst), 0);
    assert!(ticket.result().is_none());
    assert!(registry.lock().unwrap().hosted_process(pid).is_some());
    assert!(
        registry
            .lock()
            .unwrap()
            .take_hosted_callback_result(pid)
            .is_none()
    );
    let healthy_owner = start_hle(&registry, b"Other", hle_options(false), None).unwrap();
    let healthy_process = healthy_owner.process().unwrap();
    let healthy_pid = healthy_process.identity.id;
    assert!(matches!(crate::shutdown_hosted(&registry),
        Err(HostedShutdownError::CallbackResultTaken { process_id }) if process_id == pid));
    assert_eq!(healthy_process.status(), crate::ProcessStatus::Exited);
    assert!(
        registry
            .lock()
            .unwrap()
            .hosted_process(healthy_pid)
            .is_none()
    );
    assert!(matches!(
        registry
            .lock()
            .unwrap()
            .take_hosted_callback_result(healthy_pid),
        Some(Ok(Ok(())))
    ));
}

struct BlockingFault {
    entered: std::sync::mpsc::Sender<()>,
    release: Mutex<std::sync::mpsc::Receiver<()>>,
    closes: Arc<AtomicUsize>,
}
impl Service for BlockingFault {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        Some(CommandSpec::default())
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        self.entered.send(()).unwrap();
        self.release.lock().unwrap().recv().unwrap();
        ServiceReply {
            fault: Some(ServiceFault::Host(91)),
            ..ServiceReply::default()
        }
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

/// A request that sleeps on its receiving thread until termination stops
/// that thread, as Bsd's Poll without descriptors does, then replies normally.
struct SleepsUntilStopped {
    entered: std::sync::mpsc::Sender<()>,
}
impl Service for SleepsUntilStopped {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        Some(CommandSpec::default())
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let host = context
            .host
            .native_host()
            .and_then(|host| host.downcast_ref::<HostedServer>())
            .unwrap();
        self.entered.send(()).unwrap();
        let started = std::time::Instant::now();
        host.sleep_current_thread(60_000_000_000).unwrap();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "termination did not end the sleep"
        );
        ServiceReply::default()
    }
}

/// What a hosted shutdown that began while an HLE request was being served
/// left behind.
struct ShutdownWhileServing {
    registry: Arc<Mutex<crate::ProcessRegistry>>,
    process: Arc<Process>,
    pid: u64,
    handle: u32,
    ticket: RequestTicket,
    termination_waiting: bool,
    result: Result<Result<(), HostedShutdownError>, std::sync::mpsc::RecvTimeoutError>,
}

/// Sends one request to `object`, starts a hosted shutdown once its handler
/// has entered, and then sends `release` to the handler if given.
fn shutdown_while_serving(
    object: impl FnOnce(std::sync::mpsc::Sender<()>) -> ServiceObject,
    release: Option<std::sync::mpsc::Sender<()>>,
) -> ShutdownWhileServing {
    let registry = Arc::new(Mutex::new(
        crate::test_support::registry(0x1000000).unwrap(),
    ));
    let owner = start_hle(&registry, b"Common", hle_options(false), None).unwrap();
    let server = owner.server().unwrap();
    let process = owner.process().unwrap();
    let pid = process.identity.id;
    let client = Actor::with_kernel(process.kernel.clone(), 0x71, false, false);
    let (entered, entry) = std::sync::mpsc::channel();
    let mut cleanup = HleWorkerCleanup {
        registry: registry.clone(),
        pid,
        release,
        workers: Vec::new(),
    };
    let (endpoint, remote) = session_pair(process.scheduler.wake(), None);
    let server_initial = KernelReference::initial(endpoint.clone());
    let client_initial = KernelReference::initial(remote.clone());
    client
        .process
        .handles
        .lock()
        .unwrap()
        .insert(remote.clone())
        .unwrap();
    let handle = server
        .add_hle_session(endpoint, server.new_session(object(entered)))
        .unwrap();
    retire(server_initial.into_owned());
    retire(client_initial.into_owned());
    let ticket = client.send(&remote, &request(4, 0, &[]));
    entry
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap();
    let shutdown_registry = registry.clone();
    let (completed, completion) = std::sync::mpsc::channel();
    cleanup.workers.push(std::thread::spawn(move || {
        completed
            .send(crate::shutdown_hosted(&shutdown_registry))
            .unwrap();
    }));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while process.status() != crate::ProcessStatus::Exiting && std::time::Instant::now() < deadline
    {
        std::thread::yield_now();
    }
    let termination_waiting = process.status() == crate::ProcessStatus::Exiting;
    if let Some(release) = cleanup.release.take() {
        release.send(()).unwrap();
    }
    let result = completion.recv_timeout(std::time::Duration::from_secs(2));
    drop(cleanup);
    ShutdownWhileServing {
        registry,
        process,
        pid,
        handle,
        ticket,
        termination_waiting,
        result,
    }
}

#[test]
fn callback_failure_wakes_termination_waiting_for_worker() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let closes = Arc::new(AtomicUsize::new(0));
    let (release, released) = std::sync::mpsc::channel();
    let service_closes = closes.clone();
    let ShutdownWhileServing {
        registry,
        process,
        pid,
        handle,
        ticket,
        termination_waiting,
        result,
    } = shutdown_while_serving(
        move |entered| {
            Arc::new(BlockingFault {
                entered,
                release: Mutex::new(released),
                closes: service_closes,
            })
        },
        Some(release),
    );
    assert!(
        termination_waiting,
        "native termination did not wait for the actual callback"
    );
    let result = result.expect("callback return did not wake native termination");
    assert!(
        matches!(result, Err(HostedShutdownError::Callback { process_id, result })
        if process_id == pid && matches!(*result, Ok(Err(HostedRunError::Dispatch(
            HostedFault::Service(ServiceFault::Host(91)))))))
    );
    assert!(process.halt().is_none());
    assert_eq!(process.status(), crate::ProcessStatus::Exiting);
    assert!(process.handles.lock().unwrap().get(handle).is_some());
    assert_eq!(closes.load(Ordering::SeqCst), 0);
    assert!(ticket.result().is_none());
    assert!(registry.lock().unwrap().hosted_process(pid).is_some());
}

/// Termination can stop an HLE thread inside a request, as it stops Bsd's
/// Poll when Ocarina of Time shuts down. The loop's next wait is then refused
/// as terminated, which ends the callback cleanly rather than failing it.
#[test]
fn termination_inside_a_request_ends_the_callback_cleanly() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let ShutdownWhileServing {
        registry,
        process,
        pid,
        result,
        ..
    } = shutdown_while_serving(|entered| Arc::new(SleepsUntilStopped { entered }), None);
    result
        .expect("callback return did not wake native termination")
        .unwrap();
    assert_eq!(process.status(), crate::ProcessStatus::Exited);
    assert!(matches!(
        registry.lock().unwrap().take_hosted_callback_result(pid),
        Some(Ok(Ok(())))
    ));
}

struct NativeCloseFault {
    closes: AtomicUsize,
    destroys: AtomicUsize,
    fail: bool,
}
impl NativeCloseFault {
    fn new(fail: bool) -> Arc<Self> {
        Arc::new(Self {
            closes: AtomicUsize::new(0),
            destroys: AtomicUsize::new(0),
            fail,
        })
    }
}
impl Service for NativeCloseFault {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!()
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            Err(ServiceFault::Native(Box::new(std::io::Error::other(
                "native close failed",
            ))))
        } else {
            Ok(())
        }
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.destroys.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}
fn expect_native_close_fault(result: Result<(), ServiceFault>) {
    let ServiceFault::Native(cause) = result.unwrap_err() else {
        panic!("close must return its Native fault")
    };
    assert_eq!(cause.to_string(), "native close failed");
}
#[test]
fn hle_close_fault_detaches_endpoint_without_poisoning_host() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let object = NativeCloseFault::new(true);
    let (handle, _) = server.session(&client, object.clone());
    expect_native_close_fault(server.host.close_session(handle));
    assert!(server.host.session_handles().is_empty());
    assert!(server.process.handles.lock().unwrap().get(handle).is_none());
    assert_eq!(object.closes.load(Ordering::SeqCst), 1);
    assert_eq!(object.destroys.load(Ordering::SeqCst), 0);
    server.host.close_session(handle).unwrap();
    assert_eq!(object.closes.load(Ordering::SeqCst), 1);
    let next = NativeCloseFault::new(false);
    let (handle, _) = server.session(&client, next.clone());
    server.host.close_session(handle).unwrap();
    assert_eq!(next.closes.load(Ordering::SeqCst), 1);
}
#[test]
fn hle_shutdown_closes_every_session_after_a_close_fault() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let server = Actor::new(0x51, false, false);
    let client = Actor::with_kernel(server.process.kernel.clone(), 0x52, false, false);
    let object = NativeCloseFault::new(true);
    let later = NativeCloseFault::new(false);
    server.session(&client, object.clone());
    server.session(&client, later.clone());
    let wake = server.host.wake_handle.lock().unwrap().unwrap();
    expect_native_close_fault(server.host.shutdown_hle());
    assert!(server.process.handles.lock().unwrap().get(wake).is_none());
    assert!(server.host.session_handles().is_empty());
    server.host.shutdown_hle().unwrap();
    for session in [object, later] {
        assert_eq!(session.closes.load(Ordering::SeqCst), 1);
        assert_eq!(session.destroys.load(Ordering::SeqCst), 1);
    }
}

#[path = "log_events.rs"]
mod log_events;
