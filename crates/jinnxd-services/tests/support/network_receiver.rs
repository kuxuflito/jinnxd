use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, ServiceFault, ServiceHost,
    ServiceProfile, ServiceReply, ServiceSession, SessionExport,
};
use jinnxd_kernel::{
    HostedThread, PageState, PreparationOptions, ProcessMemoryInput, ProcessRegistry,
    RetainedProcessMemory, SvcCall, ThreadId,
    service_host::{HostedOptions, HostedServer, ServiceStorage},
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::bsd_service::{BsdRuntime, BsdService};
use std::sync::{Arc, Mutex};
pub struct Receiver {
    registry: Arc<Mutex<ProcessRegistry>>,
    pub thread: HostedThread,
    pub server: Arc<HostedServer>,
    pub memory: RetainedProcessMemory,
    pub heap: u64,
}
impl Receiver {
    pub fn new() -> Self {
        let registry = Arc::new(Mutex::new(crate::registry::create(0x4000000).unwrap()));
        let input =
            ProcessMemoryInput::hosted_service(b"SSL receiver", PreparationOptions::default())
                .unwrap();
        let process = registry.lock().unwrap().create_hosted(input).unwrap();
        process.start_hosted().unwrap();
        let thread_id = process.main_thread_id();
        let mut thread = HostedThread::attach(process.clone(), thread_id).unwrap();
        let _callback = thread.enter_callback();
        let reply = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })
            .unwrap();
        assert_eq!(reply.result, 0);
        let memory = thread.ipc_context().process.memory.clone();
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
            registry,
            thread,
            server,
            memory,
            heap: reply.outputs[0],
        }
    }
    pub fn call(
        &mut self,
        session: &mut ServiceSession,
        id: u32,
        data: &[u8],
        copies: &[u32],
        send: &[(u64, u64)],
        receive: &[(u64, u64)],
    ) -> ServiceReply {
        let reply = match self.dispatch(session, id, data, copies, send, receive) {
            DispatchOutcome::Reply(reply) => reply,
            DispatchOutcome::Fault(fault) => panic!("network CMIF fault: {fault:?}"),
            _ => panic!("network CMIF must reply"),
        };
        assert!(reply.reply.fault.is_none(), "{:?}", reply.reply.fault);
        reply.reply
    }
    pub fn dispatch(
        &mut self,
        session: &mut ServiceSession,
        id: u32,
        data: &[u8],
        copies: &[u32],
        send: &[(u64, u64)],
        receive: &[(u64, u64)],
    ) -> DispatchOutcome {
        let _callback = self.thread.enter_callback();
        let mut bytes = vec![0; 0x100];
        bytes[..4].copy_from_slice(
            &(4 | ((send.len() as u32) << 20) | ((receive.len() as u32) << 24)).to_le_bytes(),
        );
        bytes[4..8].copy_from_slice(
            &(((32 + data.len()).div_ceil(4) as u32) | (u32::from(!copies.is_empty()) << 31))
                .to_le_bytes(),
        );
        let mut position = 8;
        if !copies.is_empty() {
            bytes[position..position + 4]
                .copy_from_slice(&(1 | (copies.len() as u32) << 1).to_le_bytes());
            position += 4;
            bytes[position..position + 8]
                .copy_from_slice(&self.thread.ipc_context().process.process_id.to_le_bytes());
            position += 8;
            for handle in copies {
                bytes[position..position + 4].copy_from_slice(&handle.to_le_bytes());
                position += 4;
            }
        }
        for &(address, size) in send.iter().chain(receive) {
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
        bytes[cmif + 8..cmif + 12].copy_from_slice(&id.to_le_bytes());
        bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
        let message = Message::decode(&bytes).unwrap();
        session.dispatch(&message, CmifAlignment::MessageStart, self)
    }
    pub fn initialize_bsd(
        &mut self,
        runtime: Arc<BsdRuntime>,
    ) -> Arc<jinnxd_services::network::sockets::BsdContext> {
        let handle = {
            let _callback = self.thread.enter_callback();
            self.thread.call(SvcCall::CreateTransferMemory {
                address: self.heap,
                size: 0x1000,
                permission: 0,
            })
        }
        .unwrap()
        .outputs[0] as u32;
        let mut bsd = session(Arc::new(BsdService::new(runtime.clone(), false)));
        assert_eq!(
            self.call(&mut bsd, 0, &[0; 48], &[handle], &[], &[]).result,
            0
        );
        runtime
            .context(self.thread.ipc_context().process.process_id)
            .unwrap()
    }
    pub fn output(&mut self, staged: bool) -> u64 {
        if !staged {
            return self.heap + 0x2ffc;
        }
        let alias = self.memory.layout().stack.start + 0x1000000;
        // The staged output stays mapped once a call has mapped it.
        if self.memory.query_memory(alias).unwrap().state != PageState::Unmapped {
            return alias + 0xffc;
        }
        let _callback = self.thread.enter_callback();
        for (offset, src) in [(0, self.heap + 0x3000), (0x1000, self.heap + 0x6000)] {
            assert_eq!(
                self.thread
                    .call(SvcCall::MapMemory {
                        dst: alias + offset,
                        src,
                        size: 0x1000
                    })
                    .unwrap()
                    .result,
                0
            );
        }
        alias + 0xffc
    }
}
impl ServiceHost for Receiver {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(&*self.server)
    }
    fn read(&mut self, address: u64, bytes: &mut [u8]) -> Result<(), u32> {
        self.memory.read(address, bytes).map_err(|_| 1)
    }
    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), u32> {
        self.memory.write(address, bytes).map_err(|_| 1)
    }
    fn export_session(&mut self, _: ServiceSession, _: SessionExport) -> Result<u32, ServiceFault> {
        panic!("connection exports no children");
    }
}
impl Drop for Receiver {
    fn drop(&mut self) {
        let finish = {
            let _callback = self.thread.enter_callback();
            self.thread.finish()
        };
        if !std::thread::panicking() {
            finish.unwrap();
        }
        let close = jinnxd_kernel::shutdown_hosted(&self.registry);
        if !std::thread::panicking() {
            close.unwrap();
        }
    }
}
pub fn session(object: jinnxd_ipc::ServiceObject) -> ServiceSession {
    ServiceSession::new(
        object,
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(0, 0),
    )
}
