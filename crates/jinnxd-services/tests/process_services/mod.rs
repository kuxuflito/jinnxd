use jinnxd_content::GuestTarget;
use jinnxd_ipc::*;
use jinnxd_kernel::{
    ProcessConfig, ProcessRegistry,
    service_host::{HostedOptions, HostedServer, ServiceStorage},
};
use jinnxd_services::filesystem::process_services::ProcessServices;
use std::sync::Arc;
#[expect(
    dead_code,
    reason = "process service tests use the shared executable image encoder but construct their own process memory input"
)]
#[path = "../../../jinnxd-kernel/tests/support/executable.rs"]
mod executable;
mod pm;
mod ro;

struct NativeHost(Arc<HostedServer>);
impl ServiceHost for NativeHost {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(self.0.as_ref())
    }
    fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), u32> {
        unreachable!()
    }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<(), u32> {
        unreachable!()
    }
    fn export_session(&mut self, _: ServiceSession, _: SessionExport) -> Result<u32, ServiceFault> {
        unreachable!()
    }
}
struct Fixture {
    registry: ProcessRegistry,
    pid: u64,
    host: NativeHost,
    services: ProcessServices,
}
impl Fixture {
    fn new() -> Self {
        Self::with_registry(
            crate::registry::create(0x4000000).unwrap(),
            GuestTarget::Nx1,
            &jinnxd_content::npdm::homebrew_default(),
        )
    }
    /// A 39-bit process in a kernel with the Switch 2 memory configuration,
    /// which gives the process a remote region.
    fn switch2() -> Self {
        /// The creation flags of a 64-bit process with a 39-bit address space.
        const BIT39_FLAGS: u8 = 0x7;
        let registry = ProcessRegistry::configured(
            jinnxd_kernel::KernelMemoryConfiguration::default().for_target(GuestTarget::Nx2),
            jinnxd_kernel::GuestPlatform::for_target(GuestTarget::Nx2),
        )
        .unwrap();
        let mut metadata =
            include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
        metadata[0xc] = BIT39_FLAGS;
        let metadata = jinnxd_content::npdm::parse_npdm(&metadata).unwrap();
        Self::with_registry(registry, GuestTarget::Nx2, &metadata)
    }
    fn with_registry(
        mut registry: ProcessRegistry,
        target: GuestTarget,
        metadata: &jinnxd_content::npdm::Npdm,
    ) -> Self {
        let pid = registry
            .create_application(
                jinnxd_kernel::ProcessMemoryInput::application(
                    &[executable::image(false, &[0xd503201f])],
                    metadata,
                    b"execution",
                    0x0100000000009876,
                    jinnxd_kernel::PreparationLimits {
                        max_modules: 2,
                        max_code_bytes: 0x20000,
                        max_metadata_bytes: 0x40000,
                    },
                    jinnxd_kernel::PreparationOptions::default(),
                )
                .unwrap(),
                ProcessConfig {
                    process_id: 0x91,
                    main_thread_id: 1,
                    memory_limit: 0x1000000,
                    thread_limit: 8,
                    tls_page_limit: 8,
                    check_kernel_version: false,
                    allow_code_memory_for_jit: false,
                },
            )
            .unwrap();
        let process = registry.process(pid).unwrap();
        process.set_execution_paused(true).unwrap();
        process.start().unwrap();
        let heap = process
            .identity()
            .resources
            .memory
            .set_heap_size(0x20000)
            .unwrap();
        let server = HostedServer::new(
            &process,
            process.main_thread_id(),
            HostedOptions {
                storage: ServiceStorage::Horizon {
                    pointer_address: heap,
                    pointer_size: 0x1000,
                    max_sessions: 16,
                },
                domain_entries: 16,
                max_domains: 4,
                ignore_missing: false,
            },
        )
        .unwrap();
        let services = ProcessServices::new(registry.kernel.clone(), target);
        Self {
            registry,
            pid,
            host: NativeHost(server),
            services,
        }
    }
    fn session(&self, name: &str) -> ServiceSession {
        ServiceSession::new(
            self.services.service(name).unwrap(),
            ServiceProfile::Hle,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(16, 4),
        )
    }
    fn dispatch(
        &mut self,
        session: &mut ServiceSession,
        id: u32,
        data: &[u64],
        handles: &[u32],
    ) -> DispatchOutcome {
        let bytes = request(id, data, handles);
        let message = Message::decode(&bytes).unwrap();
        session.dispatch(&message, CmifAlignment::MessageStart, &mut self.host)
    }
    fn call(
        &mut self,
        session: &mut ServiceSession,
        id: u32,
        data: &[u64],
        handles: &[u32],
    ) -> ServiceReply {
        match self.dispatch(session, id, data, handles) {
            DispatchOutcome::Reply(response) => response.reply,
            DispatchOutcome::Unsupported { command_id, .. } => {
                panic!("unsupported command {command_id}")
            }
            DispatchOutcome::Fault(fault) => panic!("native fault {fault:?}"),
            _ => panic!("expected reply"),
        }
    }
}
fn request(id: u32, data: &[u64], handles: &[u32]) -> Vec<u8> {
    let descriptor_end = 8 + if handles.is_empty() {
        0
    } else {
        4 + handles.len() * 4
    };
    let raw_start = descriptor_end.next_multiple_of(16);
    let end = raw_start + 32 + data.len() * 8;
    let mut bytes = vec![0; end];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    let header = ((end - descriptor_end) / 4) as u32 | if handles.is_empty() { 0 } else { 1 << 31 };
    bytes[4..8].copy_from_slice(&header.to_le_bytes());
    if !handles.is_empty() {
        bytes[8..12].copy_from_slice(&((handles.len() as u32) << 1).to_le_bytes());
        for (i, handle) in handles.iter().enumerate() {
            bytes[12 + i * 4..16 + i * 4].copy_from_slice(&handle.to_le_bytes());
        }
    }
    bytes[raw_start..raw_start + 4].copy_from_slice(b"SFCI");
    bytes[raw_start + 8..raw_start + 12].copy_from_slice(&id.to_le_bytes());
    for (i, value) in data.iter().enumerate() {
        bytes[raw_start + 16 + i * 8..raw_start + 24 + i * 8].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}
