use mdns_sd::{
    IfKind, Receiver, ScopedIp, ServiceDaemon, ServiceEvent, ServiceInfo, instance_name_unescaped,
};
use std::{
    net::{SocketAddr, SocketAddrV6},
    time::Duration,
};

const SERVICE_TYPE: &str = "_jinnxd._tcp.local.";
const PROTOCOL_VERSION: &str = "1";
const WITHDRAWAL_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, thiserror::Error)]
pub enum DiscoveryError {
    #[error("advertising requires a LAN address, a port and a .local hostname")]
    Address,
    #[error("LAN discovery: {0}")]
    Service(#[from] mdns_sd::Error),
    #[error("LAN discovery shutdown: {0}")]
    Shutdown(#[from] mdns_sd::RecvTimeoutError),
}

/// Owns a server announcement until the listener stops accepting connections.
pub struct Advertisement(Option<ServiceDaemon>);

impl Advertisement {
    pub fn start(
        name: &str,
        hostname: &str,
        address: SocketAddr,
        fingerprint: &ObjectId,
    ) -> Result<Self, DiscoveryError> {
        let hostname = hostname.trim_end_matches('.');
        if address.ip().is_loopback()
            || address.port() == 0
            || !hostname.ends_with(".local")
            || !hostname
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b".-".contains(&byte))
        {
            return Err(DiscoveryError::Address);
        }
        let fingerprint = fingerprint.to_string();
        let mut service = ServiceInfo::new(
            SERVICE_TYPE,
            name,
            &format!("{hostname}."),
            if address.ip().is_unspecified() {
                None
            } else {
                Some(address.ip())
            }
            .as_slice(),
            address.port(),
            [
                ("version", PROTOCOL_VERSION),
                ("fingerprint", fingerprint.as_str()),
            ]
            .as_slice(),
        )?;
        if address.ip().is_unspecified() {
            service = service.enable_addr_auto();
            service.set_interfaces(vec![if address.is_ipv4() {
                IfKind::IPv4
            } else {
                IfKind::IPv6
            }]);
        } else {
            service.set_interfaces(vec![IfKind::Addr(address.ip())]);
        }
        let daemon = ServiceDaemon::new()?;
        let started = daemon
            .disable_interface(vec![IfKind::LoopbackV4, IfKind::LoopbackV6])
            .and_then(|()| daemon.register(service));
        let advertisement = Self(Some(daemon));
        started?;
        Ok(advertisement)
    }

    /// Waits for the daemon to withdraw the announcement and stop.
    ///
    /// # Errors
    ///
    /// Returns an error if shutdown cannot start or the daemon does not acknowledge it.
    pub fn withdraw(mut self) -> Result<(), DiscoveryError> {
        if let Some(daemon) = self.0.as_ref() {
            let status = daemon.shutdown()?;
            self.0 = None;
            status.recv_timeout(WITHDRAWAL_TIMEOUT)?;
        }
        Ok(())
    }
}

impl Drop for Advertisement {
    fn drop(&mut self) {
        if let Some(daemon) = self.0.as_ref() {
            drop(daemon.shutdown());
        }
    }
}

/// An unverified address hint from DNS-SD. Pairing authenticates the endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerLocation {
    pub instance: String,
    pub name: String,
    pub endpoint: String,
    pub addresses: Vec<SocketAddr>,
    pub fingerprint: ObjectId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiscoveryEvent {
    Available(ServerLocation),
    Removed(String),
}

/// Browses for announcements using its own mDNS thread.
pub struct Discovery {
    daemon: ServiceDaemon,
    events: Receiver<ServiceEvent>,
}

impl Discovery {
    pub fn start() -> Result<Self, DiscoveryError> {
        let daemon = ServiceDaemon::new()?;
        let events = match daemon.browse(SERVICE_TYPE) {
            Ok(events) => events,
            Err(error) => {
                drop(daemon.shutdown());
                return Err(error.into());
            }
        };
        Ok(Self { daemon, events })
    }

    /// Waits for one relevant event. A zero timeout polls without waiting.
    pub fn receive(&self, timeout: Duration) -> Option<DiscoveryEvent> {
        let started = std::time::Instant::now();
        while let Ok(event) = self
            .events
            .recv_timeout(timeout.saturating_sub(started.elapsed()))
        {
            match event {
                ServiceEvent::ServiceResolved(service)
                    if service.is_valid()
                        && service.get_port() != 0
                        && service.get_property_val_str("version") == Some(PROTOCOL_VERSION) =>
                {
                    let host = service.get_hostname().trim_end_matches('.');
                    if host.ends_with(".local")
                        && host
                            .bytes()
                            .all(|byte| byte.is_ascii_alphanumeric() || b".-".contains(&byte))
                    {
                        let Some(fingerprint) = service
                            .get_property_val_str("fingerprint")
                            .and_then(|value| value.parse().ok())
                        else {
                            continue;
                        };
                        let port = service.get_port();
                        let mut addresses = service
                            .get_addresses()
                            .iter()
                            .filter(|address| !address.is_loopback())
                            .filter_map(|address| match address {
                                ScopedIp::V4(v4) => Some(SocketAddr::from((*v4.addr(), port))),
                                ScopedIp::V6(v6) => Some(SocketAddr::V6(SocketAddrV6::new(
                                    *v6.addr(),
                                    port,
                                    0,
                                    v6.scope_id().index,
                                ))),
                                _ => None,
                            })
                            .collect::<Vec<_>>();
                        addresses.sort_unstable();
                        return Some(DiscoveryEvent::Available(ServerLocation {
                            instance: service.get_fullname().to_owned(),
                            name: instance_name_unescaped(service.get_fullname())
                                .chars()
                                .filter(|character| !character.is_control())
                                .collect(),
                            endpoint: format!("https://{host}:{port}"),
                            addresses,
                            fingerprint,
                        }));
                    }
                }
                ServiceEvent::ServiceRemoved(_, name) => {
                    return Some(DiscoveryEvent::Removed(name));
                }
                _ => {}
            }
        }
        None
    }
}

impl Drop for Discovery {
    fn drop(&mut self) {
        drop(self.daemon.shutdown());
    }
}
use crate::ObjectId;
