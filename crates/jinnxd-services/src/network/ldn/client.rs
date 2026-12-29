//! Concrete wireless backends and their subscribed access-point/station owners.
use super::{
    HostFaultSlot, LdnRuntime, Shared,
    lan_transport::LanClient,
    native,
    ryu_master::MasterClient,
    wire::{NetworkChange, NetworkInfo},
};
use jinnxd_ipc::ServiceFault;
use std::sync::{Arc, Mutex, Weak};

enum Backend {
    Disabled,
    Lan(Arc<LanClient>),
    Ryu(Arc<MasterClient>),
}
pub(super) struct Client {
    backend: Backend,
    roles: Arc<Mutex<Vec<Arc<Role>>>>,
}
impl Client {
    pub(super) fn ryu(runtime: &LdnRuntime, address: std::net::SocketAddr) -> Arc<Self> {
        let roles: Arc<Mutex<Vec<Arc<Role>>>> = Arc::default();
        let subscribers = roles.clone();
        let callback: NetworkChange = Arc::new(move |info, connected, reason| {
            let roles = subscribers.lock().unwrap().clone();
            for role in roles {
                role.changed(info.clone(), connected, reason);
            }
        });
        let backend = Backend::Ryu(MasterClient::new(
            address,
            runtime.config.clone(),
            runtime.ryu_initial.clone(),
            Arc::downgrade(&runtime.active_proxy),
            runtime.host_fault.clone(),
            callback,
        ));
        Arc::new(Self { backend, roles })
    }
    pub(super) fn version(&self, version: &[u8; 16]) {
        match &self.backend {
            Backend::Ryu(master) => master.version(version),
            Backend::Lan(_) => mitm_stub("SetGameVersion"),
            Backend::Disabled => {}
        }
    }
    pub(super) fn proxy_config(&self) -> [u8; 8] {
        match &self.backend {
            Backend::Ryu(master) => master.proxy_config(),
            _ => [0; 8],
        }
    }
    pub(super) fn reject(&self, node: u32) -> u32 {
        match &self.backend {
            Backend::Ryu(master) => master.reject(node),
            Backend::Lan(_) => {
                mitm_stub("Reject");
                0
            }
            Backend::Disabled => 0,
        }
    }
    pub(super) fn policy(&self, value: u8) {
        match &self.backend {
            Backend::Ryu(master) => master.policy(value),
            Backend::Lan(_) => mitm_stub("SetStationAcceptPolicy"),
            Backend::Disabled => {}
        }
    }
    pub(super) fn disabled() -> Arc<Self> {
        Arc::new(Self {
            backend: Backend::Disabled,
            roles: Arc::default(),
        })
    }
    pub(super) fn lan(
        ip: std::net::Ipv4Addr,
        mask: std::net::Ipv4Addr,
        faults: Arc<HostFaultSlot>,
    ) -> Result<Arc<Self>, ServiceFault> {
        let roles: Arc<Mutex<Vec<Arc<Role>>>> = Arc::default();
        let subscribers = roles.clone();
        let callback: NetworkChange = Arc::new(move |info, connected, reason| {
            let roles = subscribers.lock().unwrap().clone();
            for role in roles {
                role.changed(info.clone(), connected, reason);
            }
        });
        let backend = Backend::Lan(LanClient::new(ip, mask, callback, faults)?);
        Ok(Arc::new(Self { backend, roles }))
    }
    pub(super) fn needs_real_id(&self) -> bool {
        !matches!(self.backend, Backend::Lan(_))
    }
    pub(super) fn subscribe(&self, role: Arc<Role>) {
        self.roles.lock().unwrap().push(role);
    }
    pub(super) fn unsubscribe(&self, role: &Arc<Role>) {
        self.roles
            .lock()
            .unwrap()
            .retain(|current| !Arc::ptr_eq(current, role));
    }
    fn disabled_change(&self) {
        let roles = self.roles.lock().unwrap().clone();
        for role in roles {
            role.changed(NetworkInfo::default(), false, 0);
        }
    }
    pub(super) fn create(
        &self,
        security: &[u8; 68],
        user: &[u8; 48],
        config: &[u8; 32],
        private: bool,
        request: Vec<u8>,
        advertise: Option<&[u8]>,
    ) -> Result<bool, ServiceFault> {
        match &self.backend {
            Backend::Disabled => {
                disabled_warning("create a network");
                self.disabled_change();
                Ok(true)
            }
            Backend::Lan(lan) if !private => lan.create_network(security, user, config),
            Backend::Lan(_) => {
                // Private LAN creation reports success without creating a network.
                mitm_stub("CreateNetworkPrivate");
                Ok(true)
            }
            Backend::Ryu(master) => master.create(request, private, advertise),
        }
    }
    pub(super) fn connect(
        &self,
        info: &NetworkInfo,
        user: &[u8; 48],
        version: u32,
        private: bool,
        request: &[u8],
    ) -> Result<i32, ServiceFault> {
        match &self.backend {
            Backend::Disabled => {
                disabled_warning("connect to a network");
                self.disabled_change();
                Ok(0)
            }
            Backend::Lan(lan) if !private => lan.connect(info, user, version),
            Backend::Lan(_) => {
                mitm_stub("ConnectPrivate");
                Ok(0)
            }
            Backend::Ryu(master) => Ok(master.connect(request, private)),
        }
    }
    pub(super) fn scan(
        &self,
        channel: u16,
        filter: &[u8; 96],
    ) -> Result<Vec<NetworkInfo>, ServiceFault> {
        match &self.backend {
            Backend::Disabled => {
                disabled_warning("scan for networks");
                Ok(Vec::new())
            }
            Backend::Lan(lan) => lan.scan(channel, filter),
            Backend::Ryu(master) => Ok(master.scan(filter)),
        }
    }
    pub(super) fn advertise(&self, bytes: &[u8]) -> Result<(), ServiceFault> {
        match &self.backend {
            Backend::Disabled => Ok(()),
            Backend::Lan(lan) => lan.set_advertise(bytes),
            Backend::Ryu(master) => {
                master.advertise(bytes);
                Ok(())
            }
        }
    }
    pub(super) fn disconnect(&self) -> Result<(), ServiceFault> {
        match &self.backend {
            Backend::Disabled => Ok(()),
            Backend::Lan(lan) => lan.destroy_network(),
            Backend::Ryu(master) => {
                master.disconnect();
                Ok(())
            }
        }
    }
    pub(super) fn stop(&self) -> Result<(), ServiceFault> {
        match &self.backend {
            Backend::Disabled => Ok(()),
            Backend::Lan(lan) => lan.disconnect_and_stop(),
            Backend::Ryu(master) => {
                master.stop();
                Ok(())
            }
        }
    }
    pub(super) fn dispose(&self) -> Result<(), ServiceFault> {
        match &self.backend {
            Backend::Disabled => Ok(()),
            Backend::Lan(lan) => lan.dispose(),
            Backend::Ryu(master) => {
                master.dispose();
                Ok(())
            }
        }
    }
}

pub(super) struct Role {
    parent: Weak<Shared>,
    pub(super) station: bool,
    data: Mutex<RoleData>,
}
#[derive(Default)]
struct RoleData {
    info: NetworkInfo,
    connected: bool,
    latest: [u8; 8],
    advertise: Option<Vec<u8>>,
}
impl Role {
    pub(super) fn advertise_data(&self) -> Option<Vec<u8>> {
        self.data.lock().unwrap().advertise.clone()
    }
    pub(super) fn new(parent: &Arc<Shared>, station: bool) -> Arc<Self> {
        Arc::new(Self {
            parent: Arc::downgrade(parent),
            station,
            data: Mutex::default(),
        })
    }
    fn changed(&self, info: NetworkInfo, connected: bool, reason: u32) {
        let station_trace = |message: &str| {
            if self.station {
                // Station network changes are logged at info level.
                log::info!(target: "NetLog::Msg::ServiceLdn", "NetworkChanged: {message}");
            }
        };
        let changed = {
            let mut data = self.data.lock().unwrap();
            for index in 0..8 {
                match (data.info.node(index)[11] != 0, info.node(index)[11] != 0) {
                    (false, true) => data.latest[index] |= 1,
                    (true, false) => data.latest[index] |= 2,
                    _ => {}
                }
            }
            data.info = info;
            let changed = data.connected != connected;
            data.connected = connected;
            changed
        };
        if let Some(parent) = self.parent.upgrade() {
            if changed && connected {
                parent.set_state(if self.station { 5 } else { 3 });
                station_trace("connected");
            } else if changed {
                parent.disconnect_reason(if reason == 0 {
                    if self.station { 3 } else { 4 }
                } else {
                    reason
                } as i16);
                station_trace("Disconnected (DestroyedByUser)");
            } else {
                parent.writable.signal();
            }
        }
    }
    pub(super) fn info(&self) -> NetworkInfo {
        self.data.lock().unwrap().info.clone()
    }
    pub(super) fn latest(&self, count: i32) -> Result<Vec<[u8; 8]>, ServiceFault> {
        let count =
            usize::try_from(count).map_err(|_| native("negative LDN latest-update count"))?;
        let mut result = vec![[0; 8]; count];
        let mut data = self.data.lock().unwrap();
        for (index, row) in result.iter_mut().take(8).enumerate() {
            row[0] = std::mem::take(&mut data.latest[index]);
        }
        Ok(result)
    }
    pub(super) fn advertise(&self, bytes: Vec<u8>) {
        self.data.lock().unwrap().advertise = Some(bytes);
    }
}
/// Warn when a request needs multiplayer while it is disabled.
fn disabled_warning(action: &str) {
    log::warn!(
        target: "Msg::ServiceLdn",
        "Attempted to {action}, but Multiplayer is disabled!"
    );
}
/// Log requests that the LAN backend leaves unimplemented.
fn mitm_stub(method: &str) {
    log::warn!(target: "Stub::Msg::ServiceLdn", "LAN backend: {method}");
}
