use super::*;
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, ServiceFault, ServiceHost,
    ServiceProfile, ServiceSession, SessionExport,
};
use jinnxd_kernel::{
    HostedThread, MemoryPages, Permission, PreparationOptions, ProcessMemoryInput, ProcessRegistry,
    RetainedProcessMemory, SharedMemory, ThreadId,
    service_host::{HostedOptions, HostedServer, ServiceStorage},
};
use jinnxd_memory::GuestMemory;

struct Host {
    memory: RetainedProcessMemory,
    server: Arc<HostedServer>,
}
impl ServiceHost for Host {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(self.server.as_ref())
    }
    fn read(&mut self, address: u64, bytes: &mut [u8]) -> Result<(), u32> {
        self.memory.read(address, bytes).map_err(|_| 1)
    }
    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), u32> {
        self.memory.write(address, bytes).map_err(|_| 1)
    }
    fn export_session(&mut self, _: ServiceSession, _: SessionExport) -> Result<u32, ServiceFault> {
        panic!("logger has no child sessions")
    }
}
struct Fixture {
    host: Host,
    thread: HostedThread,
    _registry: ProcessRegistry,
    base: u64,
    old: Arc<SharedMemory>,
    staged: bool,
}
fn shared(size: u64) -> Arc<SharedMemory> {
    Arc::new(SharedMemory::new(
        MemoryPages::new(size).unwrap(),
        0,
        Permission::ReadWrite,
        Permission::ReadWrite,
    ))
}
impl Fixture {
    fn new(staged: bool) -> Self {
        let mut registry = crate::tests::registry(0x4000000).unwrap();
        let process = registry
            .create_hosted(
                ProcessMemoryInput::hosted_service(b"LM receiver", PreparationOptions::default())
                    .unwrap(),
            )
            .unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id();
        let thread = HostedThread::attach(process.clone(), id).unwrap();
        let memory = thread.ipc_context().process.memory.clone();
        let base = memory.layout().code.start + 0x100000;
        let old = shared(if staged { 0x1000 } else { 0x10000 });
        old.map(&memory, base, old.pages().size(), 0, Permission::ReadWrite)
            .unwrap();
        if staged {
            old.map(&memory, base + 0x1000, 0x1000, 0, Permission::ReadWrite)
                .unwrap();
        }
        let server = HostedServer::new(
            &process,
            ThreadId(thread.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        Self {
            host: Host { memory, server },
            thread,
            _registry: registry,
            base,
            old,
            staged,
        }
    }
    fn call(&mut self, sink: LogSink, native_fault: bool) -> DispatchOutcome {
        let _callback = self.thread.enter_callback();
        let mut packet = vec![0; 0x900];
        packet[16] = 3;
        packet[20..24].copy_from_slice(&0x8e8u32.to_le_bytes());
        // Start skips the remaining payload; an excessive length faults after PID mutation.
        packet[24..27].copy_from_slice(if native_fault {
            &[0, 0xff, 0x7f]
        } else {
            &[0, 0xe5, 0x11]
        });
        self.host.memory.write(self.base + 0x800, &packet).unwrap();
        let mut bytes = vec![0; 64];
        bytes[..4].copy_from_slice(&(4u32 | 1 << 16 | 1 << 20).to_le_bytes());
        bytes[4..8].copy_from_slice(&9u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&0x900u32.to_le_bytes());
        let address = self.base + 0x800;
        bytes[20..24].copy_from_slice(&(address as u32).to_le_bytes());
        bytes[24..28].copy_from_slice(
            &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
                .to_le_bytes(),
        );
        bytes[32..36].copy_from_slice(b"SFCI");
        let message = Message::decode(&bytes).unwrap();
        let service = Arc::new(LoggerService {
            pid: 0x52,
            state: Arc::new(LogState {
                destination: Mutex::new(1),
                sink,
            }),
            packet: Mutex::new(GuestLog::default()),
        });
        let mut session = ServiceSession::new(
            service,
            ServiceProfile::Horizon,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(8, 2),
        );
        session.dispatch(&message, CmifAlignment::MessageStart, &mut self.host)
    }
    fn remapping_sink(&self, hole: bool) -> (LogSink, Arc<Mutex<Vec<u64>>>, Arc<SharedMemory>) {
        let memory = self.host.memory.clone();
        let base = self.base;
        let old = self.old.clone();
        let staged = self.staged;
        let replacement = shared(if hole { 0x1000 } else { 0x10000 });
        replacement
            .pages()
            .write(0, &vec![0xcc; if hole { 0x1000 } else { 0x2000 }])
            .unwrap();
        let new = replacement.clone();
        let observed = Arc::new(Mutex::new(vec![]));
        let output = observed.clone();
        (
            Arc::new(move |_| {
                let mut pid = [0; 8];
                memory.read(base + 0x800, &mut pid).unwrap();
                output.lock().unwrap().push(u64::from_le_bytes(pid));
                old.unmap(&memory, base, if staged { 0x1000 } else { 0x10000 })
                    .unwrap();
                if staged {
                    old.unmap(&memory, base + 0x1000, 0x1000).unwrap();
                }
                new.map(
                    &memory,
                    base,
                    if hole { 0x1000 } else { 0x10000 },
                    0,
                    Permission::ReadWrite,
                )
                .unwrap();
            }),
            observed,
            replacement,
        )
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _callback = self.thread.enter_callback();
        self.thread.finish().unwrap();
    }
}
fn pid(memory: &Arc<SharedMemory>) -> u64 {
    let mut bytes = [0; 8];
    memory.pages().read(0x800, &mut bytes).unwrap();
    u64::from_le_bytes(bytes)
}
#[test]
fn direct_log_pid_is_visible_before_sink_and_keeps_old_mapping() {
    let mut fixture = Fixture::new(false);
    let (sink, observed, new) = fixture.remapping_sink(false);
    assert!(matches!(fixture.call(sink,false),DispatchOutcome::Reply(r) if r.reply.result==0));
    assert_eq!(*observed.lock().unwrap(), [0x52]);
    assert_eq!(pid(&fixture.old), 0x52);
    assert_eq!(pid(&new), 0xcccccccccccccccc);
}
#[test]
fn staged_log_pid_waits_for_disposal_and_uses_current_mapping() {
    let mut fixture = Fixture::new(true);
    let (sink, observed, new) = fixture.remapping_sink(false);
    assert!(matches!(fixture.call(sink,false),DispatchOutcome::Reply(r) if r.reply.result==0));
    assert_eq!(*observed.lock().unwrap(), [0]);
    assert_eq!(pid(&fixture.old), 0);
    assert_eq!(pid(&new), 0x52);
}
#[test]
fn staged_disposal_keeps_written_prefix_before_later_hole_fault() {
    let mut fixture = Fixture::new(true);
    let (sink, observed, new) = fixture.remapping_sink(true);
    assert!(matches!(
        fixture.call(sink, false),
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    assert_eq!(*observed.lock().unwrap(), [0]);
    assert_eq!(pid(&new), 0x52);
}
#[test]
fn staged_native_chunk_fault_still_commits_pid_without_emitting() {
    let mut fixture = Fixture::new(true);
    let emitted = Arc::new(Mutex::new(0));
    let output = emitted.clone();
    assert!(matches!(
        fixture.call(Arc::new(move |_| *output.lock().unwrap() += 1), true),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(*emitted.lock().unwrap(), 0);
    assert_eq!(pid(&fixture.old), 0x52);
}
#[test]
fn staged_log_sink_unwind_commits_pid_before_rethrow() {
    let mut fixture = Fixture::new(true);
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fixture.call(Arc::new(|_| std::panic::panic_any(73u32)), false)
    }))
    .err()
    .expect("sink must resume its original failure");
    assert_eq!(*failure.downcast::<u32>().unwrap(), 73);
    assert_eq!(pid(&fixture.old), 0x52);
}
#[test]
fn staged_log_disposal_fault_overrides_sink_unwind() {
    let mut fixture = Fixture::new(true);
    let (remap, observed, new) = fixture.remapping_sink(true);
    let outcome = fixture.call(
        Arc::new(move |packet| {
            remap(packet);
            std::panic::panic_any(73u32);
        }),
        false,
    );
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    assert_eq!(*observed.lock().unwrap(), [0]);
    assert_eq!(pid(&new), 0x52);
}
fn dispatch(session: &mut ServiceSession, host: &mut Host, wire: &[u8]) -> DispatchOutcome {
    session.dispatch(
        &Message::decode(wire).unwrap(),
        CmifAlignment::MessageStart,
        host,
    )
}
fn response(outcome: DispatchOutcome) -> jinnxd_ipc::ServiceResponse {
    match outcome {
        DispatchOutcome::Reply(reply) => reply,
        _ => panic!("expected LM reply"),
    }
}
fn convert(session: &mut ServiceSession, host: &mut Host) -> u32 {
    let mut wire = vec![0; 40];
    wire[..4].copy_from_slice(&5u32.to_le_bytes());
    wire[4..8].copy_from_slice(&8u32.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    let reply = response(dispatch(session, host, &wire));
    u32::from_le_bytes(reply.reply.data[..4].try_into().unwrap())
}
fn domain_wire(
    object: u32,
    command: u32,
    pid: Option<u64>,
    data: &[u8],
    range: Option<(u64, u32)>,
) -> Vec<u8> {
    let special = if pid.is_some() { 12 } else { 0 };
    let descriptors = if range.is_some() { 20 } else { 0 };
    let end_desc: usize = 8 + special + descriptors;
    let raw = end_desc.next_multiple_of(16);
    let end = (raw + 32 + data.len() + 16).next_multiple_of(4);
    let mut wire = vec![0; end];
    wire[..4].copy_from_slice(
        &(4u32
            | if range.is_some() {
                1 << 16 | 1 << 20
            } else {
                0
            })
        .to_le_bytes(),
    );
    wire[4..8].copy_from_slice(
        &((((end - end_desc) / 4) as u32) | if pid.is_some() { 1 << 31 } else { 0 }).to_le_bytes(),
    );
    if let Some(pid) = pid {
        wire[8..12].copy_from_slice(&1u32.to_le_bytes());
        wire[12..20].copy_from_slice(&pid.to_le_bytes());
    }
    if let Some((address, size)) = range {
        let at = 8 + special + 8;
        wire[at..at + 4].copy_from_slice(&size.to_le_bytes());
        wire[at + 4..at + 8].copy_from_slice(&(address as u32).to_le_bytes());
        wire[at + 8..at + 12].copy_from_slice(
            &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
                .to_le_bytes(),
        );
    }
    wire[raw] = 1;
    wire[raw + 2..raw + 4].copy_from_slice(&((16 + data.len()) as u16).to_le_bytes());
    wire[raw + 4..raw + 8].copy_from_slice(&object.to_le_bytes());
    wire[raw + 16..raw + 20].copy_from_slice(b"SFCI");
    wire[raw + 24..raw + 28].copy_from_slice(&command.to_le_bytes());
    wire[raw + 32..raw + 32 + data.len()].copy_from_slice(data);
    wire
}
fn log_wire(fixture: &mut Fixture, object: u32, flags: u8, text: &str) -> Vec<u8> {
    let mut bytes = vec![0; 24];
    bytes[16] = flags;
    bytes[20..24].copy_from_slice(&((text.len() + 2) as u32).to_le_bytes());
    bytes.extend([2, text.len() as u8]);
    bytes.extend(text.as_bytes());
    fixture.host.memory.write(fixture.base, &bytes).unwrap();
    domain_wire(
        object,
        0,
        None,
        &[],
        Some((fixture.base, bytes.len() as u32)),
    )
}
#[test]
fn log_roots_create_independent_pid_loggers_sharing_destination() {
    let mut fixture = Fixture::new(false);
    let output = Arc::new(Mutex::new(vec![]));
    let observed = output.clone();
    let root = Arc::new(LogService::new(Arc::new(move |packet| {
        observed.lock().unwrap().push(packet)
    })));
    let mut session = ServiceSession::new(
        root.clone(),
        ServiceProfile::Horizon,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(61, 31),
    );
    let id = convert(&mut session, &mut fixture.host);
    let a = response(dispatch(
        &mut session,
        &mut fixture.host,
        &domain_wire(id, 0, Some(0x52), &[], None),
    ))
    .domain_objects
    .unwrap()[0];
    let b = response(dispatch(
        &mut session,
        &mut fixture.host,
        &domain_wire(id, 0, Some(0x69), &[], None),
    ))
    .domain_objects
    .unwrap()[0];
    assert_ne!(a, b);
    assert_eq!(*root.state.destination.lock().unwrap(), 1);
    for (child, flags, text, pid) in [
        (a, 1, "prefix", 0x52),
        (b, 3, "other", 0x69),
        (a, 2, "suffix", 0x52),
    ] {
        let wire = log_wire(&mut fixture, child, flags, text);
        assert_eq!(
            response(dispatch(&mut session, &mut fixture.host, &wire))
                .reply
                .result,
            0
        );
        let mut bytes = [0; 8];
        fixture.host.memory.read(fixture.base, &mut bytes).unwrap();
        assert_eq!(u64::from_le_bytes(bytes), pid);
    }
    assert_eq!(
        output
            .lock()
            .unwrap()
            .iter()
            .map(|p| p.message.clone())
            .collect::<Vec<_>>(),
        ["other", "prefixsuffix"]
    );
    assert_eq!(
        response(dispatch(
            &mut session,
            &mut fixture.host,
            &domain_wire(b, 1, None, &0x80000004u32.to_le_bytes(), None)
        ))
        .reply
        .result,
        0
    );
    assert_eq!(*root.state.destination.lock().unwrap(), 0x80000004);
    assert!(matches!(
        dispatch(
            &mut session,
            &mut fixture.host,
            &domain_wire(id, 0, None, &[], None)
        ),
        DispatchOutcome::Rejected(_)
    ));
}
#[test]
fn lm_port_preserves_options_and_retained_root_across_sessions() {
    let (options, ports) = super::super::registrations::lm_registrations(0x8000, Arc::new(|_| {}));
    assert!(matches!(
        options.storage,
        ServiceStorage::Horizon {
            pointer_address: 0x8000,
            pointer_size: 0x400,
            max_sessions: 42
        }
    ));
    assert_eq!((options.domain_entries, options.max_domains), (61, 31));
    assert!(!options.ignore_missing);
    assert_eq!(ports.len(), 1);
    let (name, maximum, factory) = &ports[0];
    assert_eq!(*name, jinnxd_ipc::sm::ServiceName::decode(b"lm").unwrap());
    assert_eq!(*maximum, 42);
    let a = factory();
    let b = factory();
    assert!(Arc::ptr_eq(&a, &b));
    assert!(a.command(Protocol::Cmif, 0).unwrap().send_pid);
    assert!(a.command(Protocol::Tipc, 0).is_none());
    assert!(a.command(Protocol::Cmif, 1).is_none());
}
