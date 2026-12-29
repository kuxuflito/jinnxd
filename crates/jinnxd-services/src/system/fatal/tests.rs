use super::*;
use jinnxd_catalog::{LaunchContent, ProgramMetadata};
use jinnxd_content::nacp::Nacp;
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, ServiceFault, ServiceHost,
    ServiceProfile, ServiceSession, SessionExport,
};
use jinnxd_kernel::{
    HostedThread, HostedThreadError, MemoryPages, Permission, PreparationOptions, Process,
    ProcessHalt, ProcessMemoryInput, ProcessRegistry, RetainedProcessMemory, SharedMemory,
    SvcFault, ThreadId,
    service_host::{HostedOptions, HostedServer, ServiceStorage},
};
use jinnxd_memory::GuestMemory;
use std::sync::Mutex;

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
        panic!("Fatal has no children")
    }
}
struct Fixture {
    registry: Arc<Mutex<ProcessRegistry>>,
    receiver: Arc<Process>,
    client: Arc<Process>,
    thread: Option<HostedThread>,
    server: Arc<HostedServer>,
    programs: Arc<LoadedPrograms>,
    logs: Arc<Mutex<Vec<String>>>,
    address: u64,
    _shared: Arc<SharedMemory>,
}
impl Fixture {
    fn new(is64: bool, metadata: bool) -> Self {
        let registry = Arc::new(Mutex::new(crate::tests::registry(0x4000000).unwrap()));
        let create = |name: &[u8], start: bool| {
            let input =
                ProcessMemoryInput::hosted_service(name, PreparationOptions::default()).unwrap();
            let process = registry.lock().unwrap().create_hosted(input).unwrap();
            if start {
                process.start_hosted().unwrap();
            }
            process
        };
        let receiver = create(b"Fatal receiver", true);
        // Metadata is produced for a real created process; it has no running guest main to schedule.
        let client = create(b"Fatal sender", false);
        let id = receiver.main_thread_id();
        let thread = HostedThread::attach(receiver.clone(), id).unwrap();
        let server = HostedServer::new(
            &receiver,
            ThreadId(thread.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        let address = thread.ipc_context().process.memory.layout().code.start + 0x100000;
        let shared = Arc::new(SharedMemory::new(
            MemoryPages::new(0x1000).unwrap(),
            0,
            Permission::ReadWrite,
            Permission::ReadWrite,
        ));
        shared
            .map(
                &thread.ipc_context().process.memory,
                address,
                0x1000,
                server.process_id(),
                Permission::ReadWrite,
            )
            .unwrap();
        let programs = Arc::new(LoadedPrograms::new(registry.lock().unwrap().kernel.clone()));
        if metadata {
            programs.register(client.identity().id, launch(is64), true);
        }
        Self {
            registry,
            receiver,
            client,
            thread: Some(thread),
            server,
            programs,
            logs: Arc::default(),
            address,
            _shared: shared,
        }
    }
    fn call(
        &mut self,
        command: u32,
        data: &[u8],
        buffer: Option<(u64, u64)>,
        context: &[u8],
    ) -> DispatchOutcome {
        self.call_with_special(command, data, buffer, context, Some(1))
    }
    fn call_with_special(
        &mut self,
        command: u32,
        data: &[u8],
        buffer: Option<(u64, u64)>,
        context: &[u8],
        special: Option<u32>,
    ) -> DispatchOutcome {
        let mut thread = self.thread.take().unwrap();
        thread
            .ipc_context()
            .process
            .memory
            .write(self.address, context)
            .unwrap();
        let pid = self.client.identity().id;
        let mut bytes = vec![0; 0x100];
        bytes[..4]
            .copy_from_slice(&(4u32 | if buffer.is_some() { 1 << 20 } else { 0 }).to_le_bytes());
        let mut offset = 8;
        if let Some(flags) = special {
            bytes[8..12].copy_from_slice(&flags.to_le_bytes());
            offset = 12;
            if flags & 1 != 0 {
                bytes[offset..offset + 8].copy_from_slice(&pid.to_le_bytes());
                offset += 8;
            }
            if flags & 2 != 0 {
                let (readable, _writable) =
                    jinnxd_kernel::event_pair(&self.server.scheduler_wake());
                let handle = self.server.export_readable_event(&readable).unwrap();
                bytes[offset..offset + 4].copy_from_slice(&handle.to_le_bytes());
                offset += 4;
            }
        }
        let descriptor_end = if let Some((address, size)) = buffer {
            bytes[offset..offset + 4].copy_from_slice(&(size as u32).to_le_bytes());
            bytes[offset + 4..offset + 8].copy_from_slice(&(address as u32).to_le_bytes());
            let high = ((address >> 32) as u32 & 15) << 28
                | ((address >> 36) as u32 & 7) << 2
                | ((size >> 32) as u32 & 15) << 24;
            bytes[offset + 8..offset + 12].copy_from_slice(&high.to_le_bytes());
            offset + 12
        } else {
            offset
        };
        let raw = descriptor_end.next_multiple_of(16);
        bytes[4..8].copy_from_slice(
            &(((raw + 32 - descriptor_end) / 4) as u32 | (u32::from(special.is_some()) << 31))
                .to_le_bytes(),
        );
        bytes[raw..raw + 4].copy_from_slice(b"SFCI");
        bytes[raw + 8..raw + 12].copy_from_slice(&command.to_le_bytes());
        bytes[raw + 16..raw + 16 + data.len()].copy_from_slice(data);
        let programs = self.programs.clone();
        let logs = self.logs.clone();
        let server = self.server.clone();
        let (send, receive) = std::sync::mpsc::channel();
        jinnxd_kernel::spawn_hosted_callback(
            &self.registry,
            self.server.process_id(),
            "Fatal receiver".into(),
            move || {
                let _caller = thread.enter_callback();
                let mut host = NativeHost {
                    owner: thread.ipc_context().process.memory.clone(),
                    server,
                };
                let service = Arc::new(FatalService::new(
                    programs,
                    Arc::new(move |text| {
                        if cfg!(windows) {
                            assert_eq!(text.matches("\r\n").count(), text.matches('\n').count());
                        } else {
                            assert!(!text.contains('\r'));
                        }
                        logs.lock().unwrap().push(text.replace("\r\n", "\n"));
                    }),
                ));
                let mut session = ServiceSession::new(
                    service,
                    ServiceProfile::Hle,
                    BufferRange {
                        address: 0,
                        size: 0,
                    },
                    DomainPool::new(1, 1),
                );
                let outcome = session.dispatch(
                    &Message::decode(&bytes).unwrap(),
                    CmifAlignment::MessageStart,
                    &mut host,
                );
                let finish = thread.finish();
                assert!(finish.is_ok() || matches!(finish, Err(HostedThreadError::Halted(_))));
                send.send(outcome).unwrap();
                Ok(())
            },
        )
        .unwrap();
        let outcome = receive
            .recv_timeout(std::time::Duration::from_secs(3))
            .unwrap();
        jinnxd_kernel::join_hosted_callback(&self.registry, self.server.process_id()).unwrap();
        self.registry
            .lock()
            .unwrap()
            .take_hosted_callback_result(self.server.process_id())
            .unwrap()
            .unwrap()
            .unwrap();
        outcome
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(mut thread) = self.thread.take() {
            let _callback = thread.enter_callback();
            thread.finish().unwrap();
        }
        match jinnxd_kernel::shutdown_hosted(&self.registry) {
            Ok(()) => {}
            Err(jinnxd_kernel::service_host::HostedShutdownError::Thread(
                HostedThreadError::Halted(owner),
            )) if matches!(
                self.receiver.halt().as_deref(),
                Some(ProcessHalt::Svc(SvcFault::GuestBreak { .. }))
            ) =>
            {
                assert!(Arc::ptr_eq(&owner, &self.receiver));
            }
            Err(jinnxd_kernel::service_host::HostedShutdownError::Thread(
                HostedThreadError::Process(jinnxd_kernel::ProcessError::Termination(halt)),
            )) => {
                let expected = self
                    .receiver
                    .halt()
                    .expect("receiver retains the Fatal halt");
                assert!(Arc::ptr_eq(&halt, &expected));
                assert!(matches!(
                    &*halt,
                    ProcessHalt::Svc(SvcFault::GuestBreak { reason: 3 })
                ));
            }
            Err(error) => panic!("unexpected Fatal fixture shutdown failure: {error:?}"),
        }
    }
}
fn launch(is64: bool) -> Arc<LaunchContent> {
    let mut bytes = include_bytes!("../../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    bytes[0xc] = (bytes[0xc] & !1) | u8::from(is64);
    Arc::new(LaunchContent {
        source: "loaded.nro".into(),
        application_id: 0x010000000000abcd,
        program_id: 0x010000000000abcd,
        program_index: 0,
        metadata: ProgramMetadata::from_bytes(bytes).unwrap(),
        control: Nacp::empty(),
        modules: Vec::new(),
        exefs: None,
        romfs: None,
        content_metadata: None,
        homebrew: true,
        program_name: "fatal fixture".into(),
        display_version: String::new(),
        add_on_content: Default::default(),
    })
}
fn data(result: u64, policy: u32) -> Vec<u8> {
    let mut bytes = result.to_le_bytes().to_vec();
    bytes.extend(policy.to_le_bytes());
    bytes
}
fn assert_native(outcome: DispatchOutcome) {
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}
#[test]
fn fatal_narrows_bit31_and_uses_sender_metadata_and_policy() {
    let mut fixture = Fixture::new(true, true);
    let sender = fixture.client.identity().id;
    assert!(matches!(
        fixture.call(0, &0x180000203u64.to_le_bytes(), None, &[]),
        DispatchOutcome::Reply(_)
    ));
    assert_eq!(
        *fixture.logs.lock().unwrap(),
        vec![format!(
            "\nErrorReport log:\n\tTitleId: 010000000000abcd\n\tPid: {sender}\n\tResultCode: 2003-0001\n\tFatalPolicy: ErrorReportAndErrorScreen\n"
        )]
    );
    assert!(fixture.receiver.halt().is_none());
    assert!(fixture.client.halt().is_none());
    assert_eq!(
        fixture.client.status(),
        jinnxd_kernel::ProcessStatus::Created
    );
}
#[test]
fn fatal_break_halts_receiver_and_retires_handles() {
    let mut fixture = Fixture::new(true, true);
    let (readable, _writable) = jinnxd_kernel::event_pair(&fixture.server.scheduler_wake());
    let handle = fixture.server.export_readable_event(&readable).unwrap();
    let outcome = fixture.call(1, &data(3, 2), None, &[]);
    let DispatchOutcome::Fault(ServiceFault::Native(error)) = outcome else {
        panic!("real Break must terminate the receiver")
    };
    assert!(matches!(
        error.downcast_ref::<HostedThreadError>(),
        Some(HostedThreadError::Halted(_))
    ));
    assert!(fixture.logs.lock().unwrap()[0].ends_with("\tFatalPolicy: ErrorScreen\n"));
    assert!(matches!(
        fixture.receiver.halt().as_deref(),
        Some(ProcessHalt::Svc(SvcFault::GuestBreak { reason: 3 }))
    ));
    assert!(fixture.server.readable_event_from_handle(handle).is_none());
    assert!(fixture.client.halt().is_none());
    assert_eq!(
        fixture.client.status(),
        jinnxd_kernel::ProcessStatus::Created
    );
}
#[test]
fn fatal64_formats_packed_context_and_ignores_tail() {
    let mut fixture = Fixture::new(true, true);
    let address = fixture.address;
    let mut context = vec![0; 600];
    context[0..8].copy_from_slice(&0x1234u64.to_le_bytes());
    context[232..240].copy_from_slice(&0xf00du64.to_le_bytes());
    context[304..312].copy_from_slice(&0xabcdefu64.to_le_bytes());
    context[560..568].copy_from_slice(&0x11223344u64.to_le_bytes());
    context[568..576].copy_from_slice(&7u64.to_le_bytes());
    context[576..580].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        fixture.call(2, &data(0x80000000, 99), Some((address, 600)), &context),
        DispatchOutcome::Reply(_)
    ));
    let report = fixture.logs.lock().unwrap()[0].clone();
    assert!(report.contains("\tFatalPolicy: 99\nCPU Context:\n\tStartAddress: 0x0000000011223344\n\tRegisterSetFlags: 7\n\tStackTrace:\n\t\t0x0000000000abcdef\n"));
    assert!(report.contains("\t\tX[00]:\t0x0000000000001234\n"));
    assert!(report.contains("\t\tX[28]:\t0x0000000000000000\n"));
    assert!(report.contains("\t\tFP:\t0x000000000000f00d\n"));
}
#[test]
fn fatal32_uses_owned_npdm_width_and_preserves_formatter_quirks() {
    let mut fixture = Fixture::new(false, true);
    let address = fixture.address;
    let mut context = vec![0; 224];
    context[0..4].copy_from_slice(&0x1234u32.to_le_bytes());
    context[44..48].copy_from_slice(&1u32.to_le_bytes());
    context[48..52].copy_from_slice(&2u32.to_le_bytes());
    context[84..88].copy_from_slice(&0xabcdu32.to_le_bytes());
    context[212..216].copy_from_slice(&1u32.to_le_bytes());
    context[216..220].copy_from_slice(&0xdeadbeefu32.to_le_bytes());
    context[220..224].copy_from_slice(&8u32.to_le_bytes());
    assert!(matches!(
        fixture.call(2, &data(0x80000000, 1), Some((address, 224)), &context),
        DispatchOutcome::Reply(_)
    ));
    let report = fixture.logs.lock().unwrap()[0].clone();
    assert!(report.contains("\tStartAddress: 0x16\n\tRegisterSetFlags: 8\n"));
    assert!(report.contains("\t\t0x000000000000abcd\n"));
    assert!(report.contains("\t\tFP:\t0x0000000000000001\n\t\tFP:\t0x0000000000000002\n"));
    assert!(report.contains("\t\tX[10]:\t0x0000000000000000\n"));
    assert!(!report.contains("X[11]"));
}
#[test]
fn fatal_short_context_and_long_trace_fault_before_sink() {
    for (is64, size, count_offset) in [(true, 584, 576), (false, 224, 212)] {
        for short in [true, false] {
            let mut fixture = Fixture::new(is64, true);
            let address = fixture.address;
            let mut context = vec![0; size];
            context[count_offset..count_offset + 4].copy_from_slice(&33u32.to_le_bytes());
            assert_native(fixture.call(
                2,
                &data(3, 0),
                Some((address, if short { size as u64 - 1 } else { size as u64 })),
                &context,
            ));
            assert!(fixture.logs.lock().unwrap().is_empty());
            assert!(fixture.receiver.halt().is_none());
        }
    }
}
#[test]
fn fatal_full_span_check_precedes_metadata_and_context() {
    let mut fixture = Fixture::new(true, false);
    let address = fixture.address;
    assert!(matches!(
        fixture.call(2, &data(3, 0), Some((address, 0x1001)), &[0]),
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    assert!(fixture.logs.lock().unwrap().is_empty());
    assert!(fixture.receiver.halt().is_none());
}
#[test]
fn fatal_wrapped_empty_span_precedes_metadata_and_break() {
    let mut fixture = Fixture::new(true, true);
    assert!(matches!(
        fixture.call(
            2,
            &data(0x80000000, 0),
            Some((u64::MAX >> 25, 0x100000000)),
            &[]
        ),
        DispatchOutcome::Reply(_)
    ));
    assert!(!fixture.logs.lock().unwrap()[0].contains("CPU Context:"));
}

#[test]
fn fatal_without_pid_uses_zero_and_active_metadata() {
    for flags in [0, 2] {
        let mut fixture = Fixture::new(true, true);
        assert!(fixture.programs.try_get(0).is_none());
        assert!(matches!(
            fixture.call_with_special(0, &0x80000000u64.to_le_bytes(), None, &[], Some(flags)),
            DispatchOutcome::Reply(_)
        ));
        assert!(
            fixture.logs.lock().unwrap()[0].contains("\tTitleId: 010000000000abcd\n\tPid: 0\n")
        );
    }
}
#[test]
fn fatal_descriptor_absent_faults_before_report_and_break() {
    let mut fixture = Fixture::new(true, true);
    assert_native(fixture.call_with_special(0, &3u64.to_le_bytes(), None, &[], None));
    assert!(fixture.logs.lock().unwrap().is_empty());
    assert!(fixture.receiver.halt().is_none());
}
