//! Local wireless creators and process-owned communication services.
mod client;
mod commands;
mod lan_transport;
pub mod proxy;
mod ryu_external;
mod ryu_hosted;
mod ryu_master;
mod ryu_nat;
mod ryu_protocol;
mod ryu_stream;
#[cfg(test)]
pub(crate) mod test_peer;
mod upnp_xml;
mod wire;
use crate::filesystem::LoadedPrograms;
use client::{Client, Role};
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply, sm::ServiceName,
};
use jinnxd_kernel::{
    ReadableEvent, WritableEvent, event_pair,
    service_host::{HostedServer, HostedService, SmServiceFactory},
};
use std::sync::{Arc, Mutex, RwLock};

fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}
/// The socket error name used in network callback logs.
fn socket_error_name(error: &std::io::Error) -> &'static str {
    use std::io::ErrorKind;
    match error.kind() {
        ErrorKind::ConnectionReset => "ConnectionReset",
        ErrorKind::ConnectionAborted => "ConnectionAborted",
        ErrorKind::ConnectionRefused => "ConnectionRefused",
        ErrorKind::NotConnected => "NotConnected",
        ErrorKind::BrokenPipe => "Shutdown",
        ErrorKind::AddrInUse => "AddressAlreadyInUse",
        ErrorKind::AddrNotAvailable => "AddressNotAvailable",
        ErrorKind::TimedOut => "TimedOut",
        ErrorKind::HostUnreachable => "HostUnreachable",
        ErrorKind::NetworkUnreachable => "NetworkUnreachable",
        ErrorKind::NetworkDown => "NetworkDown",
        ErrorKind::PermissionDenied => "AccessDenied",
        ErrorKind::InvalidInput => "InvalidArgument",
        _ => "SocketError",
    }
}
fn result(description: u32) -> u32 {
    203 | (description << 9)
}
fn read_u32(context: &RequestContext<'_>) -> Result<u32, ServiceFault> {
    let bytes = context
        .data
        .get(..4)
        .ok_or_else(|| native("truncated LDN request"))?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MultiplayerMode {
    #[default]
    Disabled,
    LdnRyu,
    LdnMitm,
}

pub struct LocalWirelessConfig {
    pub mode: MultiplayerMode,
    pub interface_id: String,
    pub server: Option<String>,
    pub passphrase: Option<String>,
    pub disable_p2p: bool,
}
impl Default for LocalWirelessConfig {
    fn default() -> Self {
        Self {
            mode: MultiplayerMode::Disabled,
            interface_id: "0".into(),
            server: None,
            passphrase: None,
            disable_p2p: false,
        }
    }
}

pub struct LdnRuntime {
    config: Arc<RwLock<LocalWirelessConfig>>,
    programs: Arc<LoadedPrograms>,
    host_fault: Arc<HostFaultSlot>,
    active_proxy: Arc<proxy::ActiveProxy>,
    ryu_initial: Arc<Mutex<[u8; 22]>>,
}
impl LdnRuntime {
    pub fn new(config: Arc<RwLock<LocalWirelessConfig>>, programs: Arc<LoadedPrograms>) -> Self {
        Self {
            config,
            programs,
            host_fault: Arc::new(HostFaultSlot::default()),
            active_proxy: Arc::new(proxy::ActiveProxy::default()),
            ryu_initial: Arc::new(Mutex::new([0; 22])),
        }
    }
    /// Drains the first terminal transport callback failure for host diagnostics.
    pub fn take_host_fault(&self) -> Option<Arc<ServiceFault>> {
        self.host_fault.take()
    }
    /// The same active proxy is consumed by LDN sessions and BSD socket creation.
    pub fn active_proxy(&self) -> Arc<proxy::ActiveProxy> {
        self.active_proxy.clone()
    }
}

#[derive(Default)]
pub(crate) struct HostFaultSlot(Mutex<Option<Arc<ServiceFault>>>);
impl HostFaultSlot {
    pub(crate) fn record(&self, fault: Arc<ServiceFault>) {
        let mut current = self.0.lock().unwrap();
        if current.is_none() {
            *current = Some(fault);
        }
    }
    fn take(&self) -> Option<Arc<ServiceFault>> {
        self.0.lock().unwrap().take()
    }
}

pub fn hle_factories(
    runtime: Arc<LdnRuntime>,
    ldn_server: Arc<HostedServer>,
) -> Vec<(ServiceName, SmServiceFactory)> {
    let user: SmServiceFactory = Arc::new(move |_| {
        Ok(HostedService {
            object: Arc::new(UserCreator {
                runtime: runtime.clone(),
            }),
            server: Some(ldn_server.clone()),
        })
    });
    let mut factories = vec![(ServiceName(*b"ldn:u\0\0\0"), user)];
    for name in ["ldn:s", "ldn:m"] {
        let factory: SmServiceFactory = Arc::new(|_| {
            Ok(HostedService {
                object: Arc::new(EmptyCreator),
                server: None,
            })
        });
        factories.push((ServiceName::decode(name.as_bytes()).unwrap(), factory));
    }
    factories
}

struct EmptyCreator;
impl Service for EmptyCreator {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!()
    }
}
struct UserCreator {
    runtime: Arc<LdnRuntime>,
}
impl Service for UserCreator {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 1)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let object: jinnxd_ipc::ServiceObject = match context.command_id {
            0 => {
                let host = match crate::receiving_host(context.host) {
                    Ok(host) => host,
                    Err(fault) => return crate::fault_reply(fault),
                };
                Arc::new(UserService::new(
                    self.runtime.clone(),
                    &host.scheduler_wake(),
                ))
            }
            1 => Arc::new(ProcessMonitor),
            _ => unreachable!(),
        };
        ServiceReply {
            objects: vec![Some(object)],
            ..Default::default()
        }
    }
}
struct ProcessMonitor;
impl Service for ProcessMonitor {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        crate::stub!(class "ServiceLdn", "RegisterClient");
        ServiceReply::default()
    }
}
struct UserService {
    runtime: Arc<LdnRuntime>,
    shared: Arc<Shared>,
    event: ReadableEvent,
}
struct Shared {
    state: Mutex<State>,
    writable: WritableEvent,
}
struct State {
    network_state: i32,
    disconnect_reason: i16,
    nifm_result: u32,
    event_handle: u32,
    client: Option<Arc<Client>>,
    access_point: Option<Arc<Role>>,
    station: Option<Arc<Role>>,
}
impl Shared {
    fn set_state(&self, value: i32) {
        self.state.lock().unwrap().network_state = value;
        self.writable.signal();
    }
    fn disconnect_reason(&self, value: i16) {
        let mut state = self.state.lock().unwrap();
        if state.network_state != 1 {
            state.disconnect_reason = value;
            state.network_state = 1;
            self.writable.signal();
        }
    }
}
impl UserService {
    fn new(runtime: Arc<LdnRuntime>, wake: &jinnxd_kernel::SchedulerWake) -> Self {
        let (event, writable) = event_pair(wake);
        Self {
            runtime,
            event,
            shared: Arc::new(Shared {
                writable,
                state: Mutex::new(State {
                    network_state: 0,
                    disconnect_reason: 0,
                    nifm_result: 0,
                    event_handle: 0,
                    client: None,
                    access_point: None,
                    station: None,
                }),
            }),
        }
    }
    fn client(&self) -> Result<Arc<Client>, ServiceFault> {
        self.shared
            .state
            .lock()
            .unwrap()
            .client
            .clone()
            .ok_or_else(|| native("LDN network client is null"))
    }
    fn role(&self, station: bool) -> Result<Arc<Role>, ServiceFault> {
        let state = self.shared.state.lock().unwrap();
        (if station {
            &state.station
        } else {
            &state.access_point
        })
        .clone()
        .ok_or_else(|| native("LDN communication role is null"))
    }
    fn close_role(&self, station: bool) -> Result<(), ServiceFault> {
        let (role, client) = {
            let state = self.shared.state.lock().unwrap();
            (
                (if station {
                    &state.station
                } else {
                    &state.access_point
                })
                .clone(),
                state.client.clone(),
            )
        };
        if let Some(role) = role {
            if let Some(client) = client {
                client.disconnect()?;
                client.unsubscribe(&role);
            }
            let mut state = self.shared.state.lock().unwrap();
            *(if station {
                &mut state.station
            } else {
                &mut state.access_point
            }) = None;
        }
        Ok(())
    }
}
impl Service for UserService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif
            && matches!(id,0..=5|100..=104|106|200..=209|300..=304|400..=402))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        self.run(context).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.close_role(true)?;
        self.close_role(false)?;
        let client = self.shared.state.lock().unwrap().client.clone();
        if let Some(client) = client {
            client.stop()?;
            self.shared.state.lock().unwrap().client = None;
        }
        Ok(())
    }
}
