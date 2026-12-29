//! Native JIT service: application-supplied ARM plugins and generated CodeMemory.
mod environment;
mod memory;
mod plugin;
use jinnxd_ipc::{ServiceFault, sm::ServiceName};
use jinnxd_kernel::{
    ProcessMemoryInput, ProcessRegistry,
    service_host::{
        HostedOptions, HostedServer, HostedShutdownError, KernelSmRegistry, ServiceStorage,
        SmClient, SmClientError,
    },
};
use std::sync::{Arc, Mutex, Weak};

const NAME: ServiceName = ServiceName(*b"jit:u\0\0\0");
const STACK_SIZE: u64 = 0x4000;
const PROGRAM_ID: u64 = 0x0100_0000_0000_003b;
const CORE: u8 = 2;
const CAPABILITIES: [u32; 7] = [
    0x020263f7, 0x1fffffcf, 0x207fffef, 0x47e00e0f, 0x6000c20f, 0x0048bfff, 0x00807fff,
];
const MAX_PLUGIN_SIZE: usize = 64 << 20;
const INVALID_REQUEST: u32 = 0x4b0af;
const INVALID_STATE: u32 = 0x4b2af;
const CONTROL_FAILED: u32 = 0x4b4af;
const GENERATE_FAILED: u32 = 0x190af;
const INVALID_RX_RANGE: u32 = 0x25aaf;
const INVALID_RO_RANGE: u32 = 0x25caf;
const UNSUPPORTED_VERSION: u32 = 0x4af;
const INVALID_NRO: u32 = 2070;
const INVALID_NRR: u32 = 3094;
const SYMBOL_NOT_FOUND: u32 = 0xa16;

enum Error {
    Result(u32),
    Fault(ServiceFault),
}
impl From<ServiceFault> for Error {
    fn from(fault: ServiceFault) -> Self {
        Self::Fault(fault)
    }
}
fn native(error: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::Fault(ServiceFault::Native(Box::new(error)))
}
fn invalid() -> Error {
    Error::Result(INVALID_REQUEST)
}
fn finish(reply: Result<jinnxd_ipc::ServiceReply, Error>) -> jinnxd_ipc::ServiceReply {
    match reply {
        Ok(reply) => reply,
        Err(Error::Result(code)) => jinnxd_ipc::ServiceReply::error(code),
        Err(Error::Fault(fault)) => crate::fault_reply(fault),
    }
}
fn startup_fault() -> ServiceFault {
    ServiceFault::Host(jinnxd_kernel::KernelError::InvalidState.result_code())
}

type ConfigureProcess =
    dyn Fn(&Arc<jinnxd_kernel::Process>) -> Result<(), ServiceFault> + Send + Sync;

enum State {
    Unprepared,
    Ready(Arc<crate::sdk::SdkServerOwner>),
    Stopped,
}
/// Session ownership serializes preparation against shutdown, independently of AM objects.
pub struct JitRuntime {
    processes: Weak<Mutex<ProcessRegistry>>,
    registry: Weak<KernelSmRegistry>,
    configure: Arc<ConfigureProcess>,
    state: Mutex<State>,
}
impl JitRuntime {
    pub fn new(
        processes: &Arc<Mutex<ProcessRegistry>>,
        registry: &Arc<KernelSmRegistry>,
        configure: Arc<ConfigureProcess>,
    ) -> Self {
        Self {
            processes: Arc::downgrade(processes),
            registry: Arc::downgrade(registry),
            configure,
            state: Mutex::new(State::Unprepared),
        }
    }
    pub(crate) fn prepare(&self) -> Result<(), ServiceFault> {
        let mut state = self.state.lock().unwrap();
        let registry = self.registry.upgrade().ok_or_else(startup_fault)?;
        match &*state {
            State::Ready(_) => {
                return if registry.is_registered(NAME) {
                    Ok(())
                } else {
                    Err(startup_fault())
                };
            }
            State::Stopped => return Err(startup_fault()),
            State::Unprepared => {}
        }
        let processes = self.processes.upgrade().ok_or_else(startup_fault)?;
        let input = ProcessMemoryInput::hosted_guest_service(
            b"Jit",
            STACK_SIZE,
            PROGRAM_ID,
            CORE,
            &CAPABILITIES,
        )
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        // The registry owns the applet services, they own this runtime, and it
        // owns the server, whose port must not own the registry in turn.
        let registry = Arc::downgrade(&registry);
        let owner = crate::sdk::start_process_input(
            &processes,
            b"Jit",
            input,
            |process| (self.configure)(process).map_err(HostedShutdownError::Service),
            move |process, id, mut thread, ready| {
                let mut sm = SmClient::new();
                sm.initialize(&mut thread)?;
                let server = HostedServer::new(
                    &process,
                    id,
                    HostedOptions {
                        storage: ServiceStorage::Horizon {
                            pointer_address: 0,
                            pointer_size: 0,
                            max_sessions: 2,
                        },
                        domain_entries: 0,
                        max_domains: 0,
                        ignore_missing: false,
                    },
                )
                .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
                let root = Arc::new(environment::Root::new(
                    process.identity().resources.memory.clone(),
                ));
                let port = sm.register_service(&mut thread, NAME, 1, false)?;
                server
                    .register_managed_port(
                        port,
                        NAME,
                        Arc::new(move || root.clone()),
                        Arc::new(move |name| {
                            registry.upgrade().map_or(Ok(0), |registry| {
                                registry
                                    .unregister_native_service(name)
                                    .map(|()| 0)
                                    .map_err(SmClientError::Result)
                            })
                        }),
                    )
                    .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
                crate::sdk::publish_ready(&ready, &server)?;
                let running = server.run_horizon(&mut thread);
                let running = match running {
                    Err(jinnxd_kernel::service_host::HostedRunError::Dispatch(
                        jinnxd_kernel::service_host::HostedFault::Service(ServiceFault::Native(
                            error,
                        )),
                    )) if process.halt().is_none()
                        && matches!(
                            error.downcast_ref::<jinnxd_kernel::HostedThreadError>(),
                            Some(jinnxd_kernel::HostedThreadError::Terminated)
                        ) =>
                    {
                        Ok(())
                    }
                    result => result,
                };
                server.shutdown()?;
                server.close_handle(sm.handle())?;
                running?;
                thread.finish()?;
                Ok(())
            },
        )
        .map_err(|error| ServiceFault::Native(Box::new(JitStartupError(Mutex::new(error)))))?;
        *state = State::Ready(owner);
        Ok(())
    }
    pub fn shutdown(&self) -> Result<(), HostedShutdownError> {
        let state = std::mem::replace(&mut *self.state.lock().unwrap(), State::Stopped);
        if let State::Ready(owner) = state {
            owner.shutdown()?;
        }
        Ok(())
    }
}
#[derive(Debug)]
// The callback panic payload is Send but not Sync; error reporting serializes access.
struct JitStartupError(Mutex<HostedShutdownError>);
impl std::fmt::Display for JitStartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JIT startup failed: {:?}", *self.0.lock().unwrap())
    }
}
impl std::error::Error for JitStartupError {}
