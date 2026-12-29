use super::*;
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, Protocol, Service,
    ServiceHost, ServiceProfile, ServiceReply, ServiceSession, SessionExport,
};
use jinnxd_kernel::{
    HostedThread, MemoryPages, Permission, PreparationOptions, ProcessMemoryInput, ProcessRegistry,
    RetainedProcessMemory, SharedMemory, ThreadId,
    service_host::{HostedOptions, HostedServer, ServiceStorage},
};
use jinnxd_memory::GuestMemory;

struct NativeHost {
    owner: RetainedProcessMemory,
    server: Arc<HostedServer>,
}
impl ServiceHost for NativeHost {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(self.server.as_ref())
    }
    fn read(&mut self, address: u64, bytes: &mut [u8]) -> Result<(), u32> {
        self.owner.read(address, bytes).map_err(|_| 1)
    }
    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), u32> {
        self.owner.write(address, bytes).map_err(|_| 1)
    }
    fn export_session(&mut self, _: ServiceSession, _: SessionExport) -> Result<u32, ServiceFault> {
        panic!("rule edit has no child sessions")
    }
}
struct Fixture {
    host: NativeHost,
    thread: HostedThread,
    _registry: ProcessRegistry,
    address: u64,
    shared: Arc<SharedMemory>,
}
impl Fixture {
    fn new(fragmented: bool) -> Self {
        let mut registry = crate::tests::registry(0x4000000).unwrap();
        let input = ProcessMemoryInput::hosted_service(
            b"Time-zone rule receiver",
            PreparationOptions::default(),
        )
        .unwrap();
        let process = registry.create_hosted(input).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id();
        let thread = HostedThread::attach(process.clone(), id).unwrap();
        let owner = thread.ipc_context().process.memory.clone();
        let address = owner.layout().code.start + 0x100000;
        let shared = Arc::new(SharedMemory::new(
            MemoryPages::new(if fragmented { 0x1000 } else { 0x10000 }).unwrap(),
            0,
            Permission::ReadWrite,
            Permission::ReadWrite,
        ));
        shared
            .map(
                &owner,
                address,
                shared.pages().size(),
                thread.ipc_context().process.process_id,
                Permission::ReadWrite,
            )
            .unwrap();
        if fragmented {
            for offset in [0x1000, 0x2000, 0x3000] {
                // Repeated physical page at adjacent VAs deliberately requires staging.
                shared
                    .map(
                        &owner,
                        address + offset,
                        0x1000,
                        thread.ipc_context().process.process_id,
                        Permission::ReadWrite,
                    )
                    .unwrap();
            }
        }
        owner
            .write(
                address,
                &vec![0xa5; if fragmented { 0x4000 } else { 0x10000 }],
            )
            .unwrap();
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
            host: NativeHost { owner, server },
            thread,
            _registry: registry,
            address,
            shared,
        }
    }
    fn call(
        &mut self,
        service: Arc<dyn Service>,
        command: u32,
        data: &[u8],
        send: &[(u32, u32)],
        receive: &[(u32, u32)],
    ) -> DispatchOutcome {
        let _callback = self.thread.enter_callback();
        let descriptor_end = 8 + (send.len() + receive.len()) * 12;
        let raw = descriptor_end.next_multiple_of(16);
        let end = (raw + 32 + data.len()).next_multiple_of(4);
        let mut bytes = vec![0; end];
        bytes[..4].copy_from_slice(
            &(4 | (send.len() as u32) << 20 | (receive.len() as u32) << 24).to_le_bytes(),
        );
        bytes[4..8].copy_from_slice(&(((end - descriptor_end) / 4) as u32).to_le_bytes());
        for (i, &(offset, size)) in send.iter().chain(receive).enumerate() {
            let address = self.address + u64::from(offset);
            let at = 8 + i * 12;
            bytes[at..at + 4].copy_from_slice(&size.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&(address as u32).to_le_bytes());
            bytes[at + 8..at + 12].copy_from_slice(
                &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
                    .to_le_bytes(),
            );
        }
        bytes[raw..raw + 4].copy_from_slice(b"SFCI");
        bytes[raw + 8..raw + 12].copy_from_slice(&command.to_le_bytes());
        bytes[raw + 16..raw + 16 + data.len()].copy_from_slice(data);
        let message = Message::decode(&bytes).unwrap();
        let mut session = ServiceSession::new(
            service,
            ServiceProfile::Hle,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(8, 2),
        );
        session.dispatch(&message, CmifAlignment::MessageStart, &mut self.host)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _callback = self.thread.enter_callback();
        self.thread.finish().unwrap();
    }
}
pub(super) struct OffsetMemory {
    owner: RetainedProcessMemory,
    address: u64,
}
impl OffsetMemory {
    pub(super) fn read(
        &self,
        offset: u64,
        bytes: &mut [u8],
    ) -> Result<(), jinnxd_memory::GuestMemoryError> {
        self.owner.read(self.address + offset, bytes)
    }
}
pub(super) struct NativeMemory {
    pub(super) view: OffsetMemory,
    _fixture: Fixture,
}
pub(super) fn native_descriptor_call(
    service: Arc<dyn Service>,
    command: u32,
    data: &[u8],
    pointers: &[(u32, u16)],
    send: &[(u32, u32)],
    receive: &[(u32, u32)],
    contents: &[(u64, &[u8])],
) -> (DispatchOutcome, NativeMemory) {
    assert!(pointers.is_empty());
    let mut fixture = Fixture::new(false);
    for &(offset, bytes) in contents {
        fixture
            .host
            .owner
            .write(fixture.address + offset, bytes)
            .unwrap();
    }
    let outcome = fixture.call(service, command, data, send, receive);
    let view = OffsetMemory {
        owner: fixture.host.owner.clone(),
        address: fixture.address,
    };
    (
        outcome,
        NativeMemory {
            view,
            _fixture: fixture,
        },
    )
}

struct EditAtRemap {
    address: u64,
    owner: RetainedProcessMemory,
    old: Arc<SharedMemory>,
    replacement: Arc<SharedMemory>,
    staged: bool,
}
impl Service for EditAtRemap {
    fn command(&self, p: Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(Default::default)
    }
    fn dispatch(&self, c: &mut jinnxd_ipc::RequestContext<'_>) -> ServiceReply {
        let result = edit_rule(
            c,
            BufferRange {
                address: self.address,
                size: 0x4000,
            },
            |rule| {
                if self.staged {
                    self.old
                        .unmap(&self.owner, self.address + 0x3000, 0x1000)
                        .unwrap();
                } else {
                    self.old.unmap(&self.owner, self.address, 0x10000).unwrap();
                    self.replacement
                        .map(&self.owner, self.address, 0x10000, 0, Permission::ReadWrite)
                        .unwrap();
                }
                let mut invalid = [0; 44];
                invalid[36..40].copy_from_slice(&128i32.to_be_bytes());
                rule.parse_into(&invalid).map_err(Into::into)
            },
        );
        match result {
            Ok(()) => ServiceReply::default(),
            Err(TimeZoneFailure::Result(result)) => ServiceReply::error(result),
            Err(TimeZoneFailure::Fault(fault)) => ServiceReply {
                fault: Some(fault),
                ..Default::default()
            },
        }
    }
}
#[test]
fn direct_rule_parse_fault_keeps_old_backing_after_remap() {
    let mut fixture = Fixture::new(false);
    let replacement = Arc::new(SharedMemory::new(
        MemoryPages::new(0x10000).unwrap(),
        0,
        Permission::ReadWrite,
        Permission::ReadWrite,
    ));
    replacement.pages().write(0, &[0xcc; 0x4000]).unwrap();
    let outcome = fixture.call(
        Arc::new(EditAtRemap {
            address: fixture.address,
            owner: fixture.host.owner.clone(),
            old: fixture.shared.clone(),
            replacement: replacement.clone(),
            staged: false,
        }),
        0,
        &[],
        &[],
        &[],
    );
    assert!(matches!(outcome,DispatchOutcome::Reply(r) if r.reply.result==(903<<9)|116));
    let mut bytes = [0; 0x4000];
    fixture.shared.pages().read(0, &mut bytes).unwrap();
    assert!(bytes.iter().all(|b| *b == 0));
    replacement.pages().read(0, &mut bytes).unwrap();
    assert!(bytes.iter().all(|b| *b == 0xcc));
}
#[test]
fn staged_rule_parse_commits_and_disposal_overrides_result() {
    let mut fixture = Fixture::new(true);
    let outcome = fixture.call(
        Arc::new(EditAtRemap {
            address: fixture.address,
            owner: fixture.host.owner.clone(),
            old: fixture.shared.clone(),
            replacement: fixture.shared.clone(),
            staged: true,
        }),
        0,
        &[],
        &[],
        &[],
    );
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    let mut bytes = [0; 0x1000];
    fixture.shared.pages().read(0, &mut bytes).unwrap();
    assert!(bytes.iter().all(|b| *b == 0));
}
