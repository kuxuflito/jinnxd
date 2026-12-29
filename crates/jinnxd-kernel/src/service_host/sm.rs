use super::HostedServer;
use crate::{
    KernelError, KernelReference,
    ipc::{
        ClientPort, NamedPorts, ServerPort, SessionResource, port_pair, service_port_pair,
        session_pair,
    },
};
use jinnxd_ipc::{
    RequestContext, ServiceFault, ServiceObject,
    sm::{ServiceName, ServiceRegistry, SmBackend, SmBackendError, SmHostFault, SmUserService},
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, Weak},
};

pub struct HostedService {
    pub object: ServiceObject,
    /// An already assigned server takes precedence over the common host.
    pub server: Option<Arc<HostedServer>>,
}
pub type SmServiceFactory =
    Arc<dyn Fn(&RequestContext<'_>) -> Result<HostedService, SmHostFault> + Send + Sync>;
pub type CommonServerFactory =
    Arc<dyn Fn() -> Result<Arc<super::HleServerOwner>, crate::ProcessError> + Send + Sync>;

#[derive(Clone)]
struct RegisteredPort {
    server: Arc<ServerPort>,
    _client: Arc<ClientPort>,
}
struct SmState {
    registry: ServiceRegistry<RegisteredPort>,
    factories: BTreeMap<ServiceName, SmServiceFactory>,
}
pub struct KernelSmRegistry {
    state: Mutex<SmState>,
}
impl Default for KernelSmRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl KernelSmRegistry {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(SmState {
                registry: ServiceRegistry::new(),
                factories: BTreeMap::from([(
                    ServiceName(*b"sm:m\0\0\0\0"),
                    Arc::new(|_: &RequestContext<'_>| {
                        Ok(HostedService {
                            object: Arc::new(jinnxd_ipc::sm::SmManagerService),
                            server: None,
                        })
                    }) as SmServiceFactory,
                )]),
            }),
        }
    }
    pub fn register_factory(
        &self,
        name: ServiceName,
        factory: SmServiceFactory,
    ) -> Result<(), KernelError> {
        let mut state = self.state.lock().unwrap();
        if state.factories.contains_key(&name) {
            return Err(KernelError::InvalidState);
        }
        state.factories.insert(name, factory);
        Ok(())
    }
    /// Removes a managed native service's registration when its guest caller has stopped.
    pub fn unregister_native_service(&self, name: ServiceName) -> Result<(), u32> {
        self.state.lock().unwrap().registry.unregister(name)
    }
    pub fn is_registered(&self, name: ServiceName) -> bool {
        self.state.lock().unwrap().registry.get(name).is_some()
    }
}

pub struct SmKernelBackend {
    registry: Arc<KernelSmRegistry>,
    receiver: Weak<HostedServer>,
    create_common: CommonServerFactory,
    common: Option<Arc<super::HleServerOwner>>,
}
impl SmKernelBackend {
    pub fn new(
        registry: Arc<KernelSmRegistry>,
        receiver: &Arc<HostedServer>,
        create_common: CommonServerFactory,
    ) -> Self {
        Self {
            registry,
            receiver: Arc::downgrade(receiver),
            create_common,
            common: None,
        }
    }
    pub fn install_named_sm(
        receiver: &Arc<HostedServer>,
        named: &NamedPorts,
        registry: Arc<KernelSmRegistry>,
        create_common: CommonServerFactory,
    ) -> Result<u32, ServiceFault> {
        let (server, client) =
            port_pair(&receiver.scheduler_wake(), 50, false).map_err(super::kernel_fault)?;
        let weak = Arc::downgrade(receiver);
        let factory = Arc::new(move || {
            let backend = SmKernelBackend {
                registry: registry.clone(),
                receiver: weak.clone(),
                create_common: create_common.clone(),
                common: None,
            };
            Arc::new(SmUserService::new(Arc::new(Mutex::new(backend)))) as ServiceObject
        });
        let generated = receiver.handles.lock().unwrap().insert(server.clone());
        let handle = generated.unwrap_or(0);
        if generated.is_ok() && named.register("sm:", client).is_err() {
            receiver.remove_handle(handle)?;
        }
        // The SM server loop ignores ManageNamedPort's result, including the closed
        // nonzero handle left by a failed name registration and zero on table
        // exhaustion.
        {
            let mut state = receiver.state.lock().unwrap();
            state.ports.insert(
                handle,
                super::HostedPort {
                    endpoint: server,
                    factory,
                    managed: None,
                },
            );
            state.port_order.push(handle);
        }
        // The SM port handle is generated before the HLE server's wake handle.
        receiver.initialize_hle_wake();
        Ok(handle)
    }
}
fn kernel_fault(error: KernelError) -> SmBackendError {
    SmBackendError::HostFault(SmHostFault::Kernel(error.result_code()))
}
fn service_fault(fault: ServiceFault) -> SmBackendError {
    SmBackendError::HostFault(match fault {
        ServiceFault::Host(code) => SmHostFault::Kernel(code),
        ServiceFault::Sm(fault) => fault,
        ServiceFault::Native(error) => SmHostFault::Native(error),
        _ => unreachable!("kernel service host returns guest results or native errors"),
    })
}
impl SmBackend for SmKernelBackend {
    fn get_service(
        &mut self,
        name: ServiceName,
        context: &mut RequestContext<'_>,
    ) -> Result<u32, SmBackendError> {
        let receiver = self
            .receiver
            .upgrade()
            .ok_or(SmBackendError::HostFault(SmHostFault::MissingHost))?;
        let resource = SessionResource::raw(
            receiver.creator.clone(),
            receiver.resources.clone(),
            receiver.retirement_owner.clone(),
        );
        let (server, client) = session_pair(&receiver.scheduler_wake(), Some(resource));
        let client_initial = KernelReference::initial(client.clone());
        let mut server_initial = None;
        let (port, factory) = {
            let state = self.registry.state.lock().unwrap();
            (
                state.registry.get(name).cloned(),
                state.factories.get(&name).cloned(),
            )
        };
        let publication = if let Some(port) = port {
            // GetService enqueues an ordinary session without client capacity
            // admission. The queue adopts the initial server reference.
            match port.server.enqueue(server.clone()) {
                Ok(()) => Ok(()),
                Err(error) => {
                    server_initial = Some(KernelReference::initial(server.clone()));
                    Err(kernel_fault(error))
                }
            }
        } else {
            server_initial = Some(KernelReference::initial(server.clone()));
            if let Some(factory) = factory {
                (|| {
                    let service = factory(context).map_err(SmBackendError::HostFault)?;
                    // Common is created even when an already assigned service
                    // server is kept.
                    if self.common.is_none() {
                        self.common = Some((self.create_common)().map_err(|error| {
                            SmBackendError::HostFault(SmHostFault::Native(Box::new(error)))
                        })?);
                    }
                    let host = service
                        .server
                        .unwrap_or_else(|| self.common.as_ref().unwrap().wait_server());
                    host.add_hle_session(server.clone(), host.new_session(service.object))
                        .map_err(service_fault)?;
                    Ok(())
                })()
            } else if receiver.options.ignore_missing {
                if log::log_enabled!(target: "Service", log::Level::Warn) {
                    let end = name
                        .0
                        .iter()
                        .position(|&byte| byte == 0)
                        .unwrap_or(name.0.len());
                    log::warn!(target: "Service", "GetService: Missing service {} ignored", String::from_utf8_lossy(&name.0[..end]));
                }
                Ok(())
            } else {
                Err(SmBackendError::HostFault(SmHostFault::MissingService(name)))
            }
        };
        if let Err(error) = publication {
            if let Some(initial) = server_initial {
                initial.abandon();
            }
            client_initial.abandon();
            return Err(error);
        }
        let inserted = receiver.handles.lock().unwrap().insert(client.clone());
        let handle = match inserted {
            Ok(handle) => handle,
            Err(error) => {
                if let Some(initial) = server_initial {
                    initial.abandon();
                }
                client_initial.abandon();
                return Err(kernel_fault(error));
            }
        };
        if let Some(initial) = server_initial
            && let Err(fault) = receiver.retirement(initial.into_owned())
        {
            client_initial.abandon();
            return Err(service_fault(fault));
        }
        receiver
            .retirement(client_initial.into_owned())
            .map_err(service_fault)?;
        Ok(handle)
    }
    fn register_service(
        &mut self,
        name: ServiceName,
        max_sessions: i32,
        is_light: bool,
    ) -> Result<u32, SmBackendError> {
        let receiver = self
            .receiver
            .upgrade()
            .ok_or(SmBackendError::HostFault(SmHostFault::MissingHost))?;
        if log::log_enabled!(target: "ServiceSm", log::Level::Debug) {
            let end = name
                .0
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(name.0.len());
            log::debug!(target: "ServiceSm", "RegisterService: Register \"{}\".", String::from_utf8_lossy(&name.0[..end]));
        }
        let (server, client) =
            service_port_pair(&receiver.scheduler_wake(), max_sessions, is_light);
        let port = RegisteredPort {
            server: server.clone(),
            _client: client,
        };
        {
            let mut state = self.registry.state.lock().unwrap();
            state
                .registry
                .register(name, || Ok(port))
                .map_err(SmBackendError::Result)?;
        }
        receiver
            .handles
            .lock()
            .unwrap()
            .insert(server)
            .map_err(kernel_fault)
    }
    fn unregister_service(&mut self, name: ServiceName) -> Result<(), SmBackendError> {
        self.registry
            .state
            .lock()
            .unwrap()
            .registry
            .unregister(name)
            .map_err(SmBackendError::Result)
    }
    fn destroy_at_exit(&mut self) -> Result<(), ServiceFault> {
        if let Some(common) = &self.common {
            common.shutdown_hle()?;
        }
        Ok(())
    }
}
