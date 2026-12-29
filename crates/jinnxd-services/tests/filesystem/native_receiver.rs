use super::*;
use std::sync::Mutex;

pub(super) struct NativeReceiver {
    registry: Arc<Mutex<jinnxd_kernel::ProcessRegistry>>,
    pub(super) thread: jinnxd_kernel::HostedThread,
    pub(super) server: Arc<jinnxd_kernel::service_host::HostedServer>,
    pub(super) memory: jinnxd_kernel::RetainedProcessMemory,
    pub(super) heap: u64,
    sessions: Vec<ServiceSession>,
}
impl NativeReceiver {
    pub(super) fn new() -> Self {
        use jinnxd_kernel::service_host::{HostedOptions, HostedServer, ServiceStorage};
        use jinnxd_kernel::{
            HostedThread, PreparationOptions, ProcessMemoryInput, SvcCall, ThreadId,
        };
        let registry = Arc::new(Mutex::new(crate::registry::create(0x4000000).unwrap()));
        let input =
            ProcessMemoryInput::hosted_service(b"Save reader guest", PreparationOptions::default())
                .unwrap();
        let process = registry.lock().unwrap().create_hosted(input).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id();
        let mut thread = HostedThread::attach(process.clone(), id).unwrap();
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
                domain_entries: 128,
                max_domains: 16,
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
            sessions: Vec::new(),
        }
    }
    pub(super) fn request(&self, address: u64, size: u32) -> Vec<u8> {
        let mut bytes = request(0, &[], &[], &[], &[(address as u32, size)]);
        let high = ((address >> 4) & 0xf0000000) | ((address >> 34) & 0x1c);
        bytes[16..20].copy_from_slice(&(high as u32).to_le_bytes());
        bytes
    }
    pub(super) fn fragment_memory(&mut self) {
        let _callback = self.thread.enter_callback();
        let alias = self.memory.layout().stack.start + 0x1000000;
        for offset in (0..0x4000).step_by(0x1000) {
            let reply = self
                .thread
                .call(jinnxd_kernel::SvcCall::MapMemory {
                    dst: alias + offset,
                    src: self.heap + offset * 3,
                    size: 0x1000,
                })
                .unwrap();
            assert_eq!(reply.result, 0);
        }
        self.heap = alias;
    }
    pub(super) fn dispatch(
        &mut self,
        reader: &mut ServiceSession,
        guest: &mut Guest,
        bytes: &[u8],
    ) -> DispatchOutcome {
        let _callback = self.thread.enter_callback();
        use jinnxd_memory::GuestMemory;
        let source = Message::decode(bytes).unwrap();
        let descriptor = source.buffers(BufferKind::Receive).next().unwrap();
        self.memory.write(self.heap, &guest.memory).unwrap();
        let mut bytes = bytes.to_vec();
        let address = self.heap + descriptor.address;
        bytes[12..16].copy_from_slice(&(address as u32).to_le_bytes());
        let high = ((address >> 4) & 0xf0000000) | ((address >> 34) & 0x1c);
        bytes[16..20].copy_from_slice(&(high as u32).to_le_bytes());
        let message = Message::decode(&bytes).unwrap();
        let outcome = reader.dispatch(&message, CmifAlignment::MessageStart, self);
        self.memory.read(self.heap, &mut guest.memory).unwrap();
        outcome
    }
}
impl ServiceHost for NativeReceiver {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(&*self.server)
    }
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        use jinnxd_memory::GuestMemory;
        self.memory.read(address, output).map_err(|_| 1)
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        use jinnxd_memory::GuestMemory;
        self.memory.write(address, input).map_err(|_| 1)
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        _: SessionExport,
    ) -> Result<u32, ServiceFault> {
        self.sessions.push(session);
        Ok(self.sessions.len() as u32)
    }
}
impl Drop for NativeReceiver {
    fn drop(&mut self) {
        let result = {
            let _callback = self.thread.enter_callback();
            self.thread.finish()
        };
        if !std::thread::panicking() {
            result.unwrap();
        }
        let result = jinnxd_kernel::shutdown_hosted(&self.registry);
        if !std::thread::panicking() {
            result.unwrap();
        }
    }
}
