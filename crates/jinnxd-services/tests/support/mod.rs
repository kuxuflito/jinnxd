#![expect(
    dead_code,
    reason = "service test binaries use different runtime, session retirement and callback failure helpers"
)]

use jinnxd_ipc::{CmifAlignment, Message};
use jinnxd_kernel::{
    HostedThread, PreparationOptions, Process, ProcessMemoryInput, ProcessRegistry, SvcCall,
    service_host::{
        HleServerOwner, HleSmStartup, HostedOptions, HostedRunError, HostedServer,
        KernelSmRegistry, ServiceStorage, SmClient, start_hle,
    },
};
use jinnxd_memory::GuestMemory;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub struct GuestRuntime {
    pub processes: Arc<Mutex<ProcessRegistry>>,
    pub services: Arc<KernelSmRegistry>,
    _sm: Arc<HleServerOwner>,
    // This fixture is compiled separately for tests that do not use Common.
    common: Arc<Mutex<Option<Arc<HleServerOwner>>>>,
    expected_consumed_failure: Option<u64>,
}
impl GuestRuntime {
    pub fn new() -> Self {
        let processes = Arc::new(Mutex::new(crate::registry::create(0x4000000).unwrap()));
        let services = Arc::new(KernelSmRegistry::new());
        let weak = Arc::downgrade(&processes);
        let common_owner = Arc::new(Mutex::new(None));
        let startup_common = common_owner.clone();
        let common = Arc::new(move || {
            let owner = start_hle(
                &weak.upgrade().unwrap(),
                b"Common",
                hle_options(false),
                None,
            )?;
            *startup_common.lock().unwrap() = Some(owner.clone());
            Ok(owner)
        });
        let sm = start_hle(
            &processes,
            b"Sm",
            hle_options(true),
            Some(HleSmStartup {
                registry: services.clone(),
                create_common: common,
            }),
        )
        .unwrap();
        sm.wait_ready().unwrap();
        Self {
            processes,
            services,
            _sm: sm,
            common: common_owner,
            expected_consumed_failure: None,
        }
    }
    /// Close wakes the guest before HostedServer removes the hosted session
    /// entry. Waits, outside the guest callback, until SERVER has retired every
    /// session and its receiver waits again; shutdown would clear the sessions
    /// whose retirement a test verifies.
    pub fn await_session_retirement(&self, server: &HostedServer) {
        let (kernel, process) = {
            let processes = self.processes.lock().unwrap();
            (
                processes.kernel.clone(),
                processes.hosted_process(server.process_id()).unwrap(),
            )
        };
        let thread = process.main_thread_id();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let receiving = kernel
                .scheduler
                .lock()
                .unwrap()
                .thread(thread)
                .unwrap()
                .status
                == jinnxd_kernel::ThreadStatus::Waiting;
            let sessions = server.session_handles();
            if sessions.is_empty() && receiving {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "receiver {} did not finish normal session retirement: {sessions:?}",
                server.process_id()
            );
            std::thread::yield_now();
        }
    }
    // For tests whose service process fails on purpose.
    pub fn expect_consumed_callback_failure(&mut self, process_id: u64) {
        self.expected_consumed_failure = Some(process_id);
    }
    pub fn common_server(&self) -> Arc<HostedServer> {
        self.common
            .lock()
            .unwrap()
            .as_ref()
            .expect("SM startup creates Common before becoming ready")
            .server()
            .expect("Common has a native receiving server")
    }
    pub fn client(&self) -> (Arc<Process>, HostedThread) {
        let input =
            ProcessMemoryInput::hosted_service(b"Service guest", PreparationOptions::default())
                .unwrap();
        let process = self.processes.lock().unwrap().create_hosted(input).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id();
        let thread = HostedThread::attach(process.clone(), id).unwrap();
        (process, thread)
    }
    pub fn execute(
        &self,
        process: &Arc<Process>,
        mut thread: HostedThread,
        body: impl FnOnce(&mut HostedThread, &mut SmClient) -> Result<(), HostedRunError>
        + Send
        + 'static,
    ) {
        let pid = process.identity().id;
        jinnxd_kernel::spawn_hosted_callback(
            &self.processes,
            pid,
            "Service guest".into(),
            move || {
                let _caller = thread.enter_callback();
                let mut sm = SmClient::new();
                sm.initialize(&mut thread)?;
                body(&mut thread, &mut sm)?;
                sm.close(&mut thread)?;
                thread.finish()?;
                Ok(())
            },
        )
        .unwrap();
        jinnxd_kernel::join_hosted_callback(&self.processes, pid).unwrap();
        let result = self
            .processes
            .lock()
            .unwrap()
            .take_hosted_callback_result(pid);
        // Report after releasing the registry guard, preserving the original
        // callback panic without poisoning unrelated fixture cleanup.
        match result.expect("joined guest callback must have a result") {
            Ok(result) => result.unwrap(),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
}
impl Drop for GuestRuntime {
    fn drop(&mut self) {
        let result = jinnxd_kernel::shutdown_hosted(&self.processes);
        if !std::thread::panicking() {
            if let Some(expected) = self.expected_consumed_failure {
                assert!(
                    matches!(result, Err(jinnxd_kernel::service_host::HostedShutdownError::CallbackResultTaken { process_id }) if process_id == expected)
                );
            } else {
                result.unwrap();
            }
        }
    }
}
fn hle_options(sm_server: bool) -> HostedOptions {
    HostedOptions {
        storage: ServiceStorage::Hle { sm_server },
        domain_entries: 0,
        max_domains: 0,
        ignore_missing: false,
    }
}
pub fn request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    send_pid: bool,
) -> Result<Vec<u8>, HostedRunError> {
    assert_eq!(send_request(thread, handle, command, data, send_pid)?, 0);
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(&raw[..4], b"SFCO");
    Ok(bytes)
}
/// Sends the request and returns the result of `SendSyncRequest`.
pub fn send_request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    send_pid: bool,
) -> Result<u64, HostedRunError> {
    let context = thread.ipc_context().clone();
    let raw_start: usize = if send_pid { 20 } else { 8 };
    let cmif_start = raw_start.next_multiple_of(16);
    let raw_words = (32 + data.len()).div_ceil(4);
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&((raw_words as u32) | (u32::from(send_pid) << 31)).to_le_bytes());
    if send_pid {
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    }
    bytes[cmif_start..cmif_start + 4].copy_from_slice(b"SFCI");
    bytes[cmif_start + 8..cmif_start + 12].copy_from_slice(&command.to_le_bytes());
    bytes[cmif_start + 16..cmif_start + 16 + data.len()].copy_from_slice(data);
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    let response = thread.call(SvcCall::SendSyncRequest {
        handle: handle as i32,
    })?;
    Ok(response.result)
}
