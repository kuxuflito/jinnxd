//! Master-session commands, protocol events and their retained proxy owners.
use super::{
    HostFaultSlot, LocalWirelessConfig,
    proxy::{ActiveProxy, Proxy},
    result,
    ryu_external::ExternalClient,
    ryu_hosted::HostedProxy,
    ryu_protocol::{encode, fixed},
    ryu_stream::{LinkKind, TcpLink},
    wire::{NetworkChange, NetworkInfo},
};
use jinnxd_ipc::ServiceFault;
use parking_lot::ReentrantMutex;
use std::{
    cell::RefCell,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{Arc, Condvar, Mutex, RwLock, Weak},
    thread,
    time::{Duration, Instant},
};

type IdleToken = Arc<(Mutex<bool>, Condvar)>;

pub(super) struct MasterClient {
    link: Arc<TcpLink>,
    config: Arc<RwLock<LocalWirelessConfig>>,
    initial: Arc<Mutex<[u8; 22]>>,
    /// Weak for the same reason as `ExternalClient::active`: a registered master
    /// proxy's send path owns this client.
    active: Weak<ActiveProxy>,
    faults: Arc<HostFaultSlot>,
    change: NetworkChange,
    state: Mutex<State>,
    changed: Condvar,
    idle: ReentrantMutex<RefCell<Option<IdleToken>>>,
}

#[cfg(test)]
#[path = "ryu_master_tests.rs"]
mod tests;
struct State {
    connected: bool,
    error: bool,
    scan_done: bool,
    rejected: bool,
    ap_connected: bool,
    network_connected: bool,
    reason: u32,
    last_error: i32,
    passphrase: Option<String>,
    game_version: [u8; 16],
    available: Vec<NetworkInfo>,
    proxy_config: [u8; 8],
    proxy: Weak<Proxy>,
    external: Option<Arc<ExternalClient>>,
    use_p2p: bool,
    hosted: Option<Arc<HostedProxy>>,
    hosted_subscribers: Vec<Arc<HostedProxy>>,
}
impl MasterClient {
    pub(super) fn new(
        target: SocketAddr,
        config: Arc<RwLock<LocalWirelessConfig>>,
        initial: Arc<Mutex<[u8; 22]>>,
        active: Weak<ActiveProxy>,
        faults: Arc<HostFaultSlot>,
        change: NetworkChange,
    ) -> Arc<Self> {
        Arc::new_cyclic(|weak: &Weak<Self>| {
            let packets = weak.clone();
            let connected = weak.clone();
            let disconnected = weak.clone();
            let error = weak.clone();
            let link = TcpLink::new(
                target,
                LinkKind::Master,
                Arc::new(move |kind, bytes| {
                    packets
                        .upgrade()
                        .map_or(Ok(()), |owner| owner.packet(kind, bytes))
                }),
                Arc::new(move || {
                    if let Some(owner) = connected.upgrade() {
                        owner.passphrase();
                        owner.state.lock().unwrap().connected = true;
                        owner.changed.notify_all();
                    }
                }),
                Arc::new(move || {
                    if let Some(owner) = disconnected.upgrade() {
                        {
                            let mut state = owner.state.lock().unwrap();
                            state.passphrase = None;
                            state.connected = false;
                        }
                        owner.disconnect_internal();
                    }
                }),
                Arc::new(move || {
                    if let Some(owner) = error.upgrade() {
                        owner.state.lock().unwrap().error = true;
                        owner.changed.notify_all();
                    }
                }),
                faults.clone(),
            );
            let use_p2p = !config.read().unwrap().disable_p2p;
            Self {
                link,
                config,
                initial,
                active,
                faults,
                change,
                state: Mutex::new(State {
                    connected: false,
                    error: false,
                    scan_done: false,
                    rejected: false,
                    ap_connected: false,
                    network_connected: false,
                    reason: 0,
                    last_error: 0,
                    passphrase: None,
                    game_version: [0; 16],
                    available: Vec::new(),
                    proxy_config: [0; 8],
                    proxy: Weak::new(),
                    external: None,
                    use_p2p,
                    hosted: None,
                    hosted_subscribers: Vec::new(),
                }),
                changed: Condvar::new(),
                idle: ReentrantMutex::new(RefCell::new(None)),
            }
        })
    }
    fn passphrase(&self) {
        let phrase = self
            .config
            .read()
            .unwrap()
            .passphrase
            .clone()
            .unwrap_or_default();
        let mut state = self.state.lock().unwrap();
        if state.passphrase.as_ref() != Some(&phrase) {
            let mut bytes = [0; 128];
            let count = phrase.len().min(bytes.len() - 1);
            bytes[..count].copy_from_slice(&phrase.as_bytes()[..count]);
            state.passphrase = Some(phrase);
            self.link.send(encode(1, &bytes));
        }
    }
    fn ensure(self: &Arc<Self>) -> bool {
        if self.link.is_connected() {
            return true;
        }
        self.state.lock().unwrap().error = false;
        self.link.connect();
        let state = self.state.lock().unwrap();
        let (state, _) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(4), |state| {
                !state.connected && !state.error
            })
            .unwrap();
        let success = state.connected && self.link.is_connected();
        drop(state);
        if self.link.is_connected() {
            self.link.send(encode(0, &*self.initial.lock().unwrap()));
        }
        success
    }
    fn cancel_idle(&self) {
        let current = self.idle.lock();
        if let Some(token) = current.borrow_mut().take() {
            *token.0.lock().unwrap() = true;
            token.1.notify_all();
        }
    }
    fn refresh_idle(self: &Arc<Self>) {
        let current = self.idle.lock();
        self.cancel_idle();
        let token = Arc::new((Mutex::new(false), Condvar::new()));
        *current.borrow_mut() = Some(token.clone());
        let owner = Arc::downgrade(self);
        thread::spawn(move || {
            let cancelled = token.0.lock().unwrap();
            let (cancelled, _) = token
                .1
                .wait_timeout_while(cancelled, Duration::from_secs(6), |value| !*value)
                .unwrap();
            let expired = !*cancelled;
            drop(cancelled);
            if expired && let Some(owner) = owner.upgrade() {
                // Hold the reentrant timer lock across the timeout callback.
                let current = owner.idle.lock();
                let active = current
                    .borrow()
                    .as_ref()
                    .is_some_and(|current| Arc::ptr_eq(current, &token));
                if active {
                    owner.state.lock().unwrap().connected = false;
                    owner.link.disconnect();
                }
            }
        });
    }
    fn packet(self: &Arc<Self>, kind: u8, bytes: &[u8]) -> Result<(), ServiceFault> {
        match kind {
            5 | 6 => {
                let subscribers = self.state.lock().unwrap().hosted_subscribers.clone();
                if !subscribers.is_empty() {
                    if kind == 5 {
                        let token = fixed::<40>(bytes)?;
                        for subscriber in subscribers {
                            subscriber.token(token);
                        }
                    } else {
                        let state = fixed::<8>(bytes)?;
                        let ip = u32::from_le_bytes(state[..4].try_into().unwrap());
                        for subscriber in subscribers {
                            subscriber.connection_state(ip, state[4] != 0);
                        }
                    }
                }
            }
            0 => *self.initial.lock().unwrap() = fixed::<22>(bytes)?,
            7 | 15 => {
                let info = NetworkInfo(fixed::<0x480>(bytes)?);
                if kind == 15 {
                    let mut state = self.state.lock().unwrap();
                    state.network_connected = true;
                    state.reason = 0;
                    state.ap_connected = true;
                    self.changed.notify_all();
                }
                (self.change)(info, true, 0);
            }
            8 => {
                let bytes = fixed::<8>(bytes)?;
                self.state.lock().unwrap().reason =
                    u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            }
            9 => {
                self.state.lock().unwrap().rejected = true;
                self.changed.notify_all();
            }
            11 => self
                .state
                .lock()
                .unwrap()
                .available
                .push(NetworkInfo(fixed::<0x480>(bytes)?)),
            12 => {
                self.state.lock().unwrap().scan_done = true;
                self.changed.notify_all();
            }
            16 => {
                fixed::<4>(bytes)?;
                self.disconnect_internal();
            }
            17 => {
                let config = fixed::<8>(bytes)?;
                let parent = self.clone();
                let proxy = Proxy::new(
                    u32::from_le_bytes(config[..4].try_into().unwrap()),
                    u32::from_le_bytes(config[4..].try_into().unwrap()),
                    Arc::new(move |packet| parent.link.send(packet)),
                );
                if let Some(active) = self.active.upgrade() {
                    active.register(proxy.clone());
                }
                let mut state = self.state.lock().unwrap();
                state.proxy_config = config;
                state.proxy = Arc::downgrade(&proxy);
            }
            18..=21 => {
                let proxy = self.state.lock().unwrap().proxy.upgrade();
                if let Some(proxy) = proxy {
                    proxy.handle(kind, bytes)?;
                }
            }
            4 => {
                let config = fixed::<38>(bytes)?;
                let family = i32::from_le_bytes(config[16..20].try_into().unwrap());
                let ip = match family {
                    2 => IpAddr::V4(Ipv4Addr::from(<[u8; 4]>::try_from(&config[..4]).unwrap())),
                    23 => IpAddr::V6(Ipv6Addr::from(<[u8; 16]>::try_from(&config[..16]).unwrap())),
                    _ => return Ok(()),
                };
                let port = u16::from_le_bytes(config[20..22].try_into().unwrap());
                let external = ExternalClient::new(
                    (ip, port).into(),
                    self.active.clone(),
                    self.faults.clone(),
                );
                self.state.lock().unwrap().external = Some(external.clone());
                if !external.authenticate(&config) {
                    self.disconnect_internal();
                }
            }
            254 => {
                let ping = fixed::<2>(bytes)?;
                if ping[0] == 0 {
                    self.link.send(encode(254, &ping));
                }
            }
            255 => {
                let error = i32::from_le_bytes(fixed::<4>(bytes)?);
                let mut state = self.state.lock().unwrap();
                if error == 1 {
                    state.use_p2p = false;
                } else {
                    state.last_error = error;
                }
            }
            _ => {}
        }
        Ok(())
    }
    fn disconnect_internal(self: &Arc<Self>) {
        let (external, hosted, reason) = {
            let mut state = self.state.lock().unwrap();
            if !state.network_connected {
                return;
            }
            state.network_connected = false;
            state.ap_connected = false;
            (state.external.take(), state.hosted.take(), state.reason)
        };
        if let Some(hosted) = hosted {
            hosted.dispose();
        }
        if let Some(external) = external {
            external.dispose();
        }
        (self.change)(NetworkInfo::default(), false, reason);
        if self.link.is_connected() {
            self.refresh_idle();
        }
    }
    pub(super) fn disconnect(self: &Arc<Self>) {
        if self.state.lock().unwrap().network_connected {
            self.link.send(encode(16, &[0; 4]));
            self.disconnect_internal();
        }
    }
    pub(super) fn scan(self: &Arc<Self>, filter: &[u8; 96]) -> Vec<NetworkInfo> {
        if !self.state.lock().unwrap().network_connected {
            self.refresh_idle();
        }
        self.state.lock().unwrap().available.clear();
        if !self.ensure() {
            return Vec::new();
        }
        self.passphrase();
        self.state.lock().unwrap().scan_done = false;
        self.link.send(encode(10, filter));
        let state = self.state.lock().unwrap();
        let (state, _) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(1), |state| {
                !state.scan_done && !state.error
            })
            .unwrap();
        if state.scan_done {
            state.available.clone()
        } else {
            Vec::new()
        }
    }
    fn dispose_hosted(&self) {
        let hosted = self.state.lock().unwrap().hosted.take();
        if let Some(hosted) = hosted {
            hosted.dispose();
        }
    }
    fn configure_access_point(self: &Arc<Self>, config: &mut [u8]) -> Result<(), ServiceFault> {
        let (version, use_p2p) = {
            let state = self.state.lock().unwrap();
            (state.game_version, state.use_p2p)
        };
        config[..16].copy_from_slice(&version);
        if !use_p2p {
            return Ok(());
        }
        let mut started = None;
        for port in 39990..40000 {
            let master = Arc::downgrade(self);
            let hosted = HostedProxy::new(
                port,
                Arc::new(move |bytes| {
                    master
                        .upgrade()
                        .is_some_and(|master| master.link.send(bytes))
                }),
            );
            {
                let mut state = self.state.lock().unwrap();
                state.hosted = Some(hosted.clone());
                // Closing the client leaves these protocol handlers subscribed.
                state.hosted_subscribers.push(hosted.clone());
            }
            match hosted.start() {
                Ok(()) => {
                    started = Some(hosted);
                    break;
                }
                Err(error) => {
                    self.dispose_hosted();
                    if error.kind() != std::io::ErrorKind::AddrInUse {
                        break;
                    }
                }
            }
        }
        let Some(hosted) = started else {
            log::warn!(
                target: "ServiceLdn",
                "ConfigureAccessPoint: Cannot create a P2P server. Proxying through the master server instead. Expect higher latency."
            );
            return Ok(());
        };
        let port = hosted.nat_punch().unwrap_or(0);
        config[36..38].copy_from_slice(&port.to_le_bytes());
        if port == 0 {
            log::warn!(
                target: "ServiceLdn",
                "ConfigureAccessPoint: Failed to open a port with UPnP for P2P connection. Proxying through the master server instead. Expect higher latency."
            );
            hosted.dispose();
        } else {
            log::info!(
                target: "NetLog::ServiceLdn",
                "ConfigureAccessPoint: Created a wireless P2P network on port {port}."
            );
            hosted
                .start()
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            let interface = crate::network::interfaces::get_local_interface("0")?
                .ok_or_else(|| super::native("Ryu P2P local interface is null"))?;
            config[16..20].copy_from_slice(&interface.ipv4_address.octets());
            config[32..36].copy_from_slice(&2i32.to_le_bytes());
            config[38..40].copy_from_slice(&hosted.private_port.to_le_bytes());
        }
        Ok(())
    }
    pub(super) fn create(
        self: &Arc<Self>,
        mut request: Vec<u8>,
        private: bool,
        advertise: Option<&[u8]>,
    ) -> Result<bool, ServiceFault> {
        self.cancel_idle();
        let ryu_offset = if private { 276 } else { 148 };
        self.configure_access_point(&mut request[ryu_offset..ryu_offset + 40])?;
        if !self.ensure() {
            self.dispose_hosted();
            return Ok(false);
        }
        self.passphrase();
        let user_offset = if private { 100 } else { 68 };
        let advertise = if private {
            advertise.ok_or_else(|| super::native("private Ryu advertise data is null"))?
        } else {
            advertise.unwrap_or(&[])
        };
        let config_offset = if private { 148 } else { 116 };
        let user: [u8; 48] = request[user_offset..user_offset + 48].try_into().unwrap();
        let config: [u8; 32] = request[config_offset..config_offset + 32]
            .try_into()
            .unwrap();
        let security = u16::from_le_bytes(request[..2].try_into().unwrap());
        request.extend_from_slice(advertise);
        self.link
            .send(encode(if private { 3 } else { 2 }, &request));
        if !private {
            let mut info = NetworkInfo::default();
            let mac = self.initial.lock().unwrap()[16..22].to_vec();
            info.0[0x20..0x26].copy_from_slice(&mac);
            info.0[0x26] = 32;
            info.0[0x27..0x47].copy_from_slice(b"12345678123456781234567812345678");
            info.0[0x48..0x4a].copy_from_slice(&config[16..18]);
            info.0[0x4a] = 3;
            info.0[0x4b] = 2;
            info.0[0x60..0x62].copy_from_slice(&security.to_le_bytes());
            info.0[0x66] = config[18];
            info.0[0x67] = 1;
            info.0[0x26a..0x26c].copy_from_slice(&(advertise.len() as u16).to_le_bytes());
            let node = info.node_mut(0);
            node[..4].copy_from_slice(&175243265u32.to_le_bytes());
            node[4..10].copy_from_slice(&mac);
            node[11] = 1;
            node[12..45].copy_from_slice(&user[..33]);
            node[46..48].copy_from_slice(&config[20..22]);
            (self.change)(info, true, 0);
        }
        let signalled = self.wait_network(false) == 0;
        let (use_p2p, has_external) = {
            let state = self.state.lock().unwrap();
            (state.use_p2p, state.external.is_some())
        };
        if !use_p2p || !signalled || !has_external {
            self.dispose_hosted();
        }
        Ok(signalled)
    }
    pub(super) fn connect(self: &Arc<Self>, request: &[u8], private: bool) -> i32 {
        self.cancel_idle();
        if !self.ensure() {
            return -1;
        }
        self.link
            .send(encode(if private { 14 } else { 13 }, request));
        if !private {
            let mut info = NetworkInfo::default();
            info.0[32..].copy_from_slice(&request[128 + 32..128 + 0x480]);
            (self.change)(info, true, 0);
        }
        self.wait_network(true)
    }
    fn wait_network(&self, consume_error: bool) -> i32 {
        let deadline = Instant::now() + Duration::from_secs(4);
        let mut state = self.state.lock().unwrap();
        while !state.ap_connected {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (current, timeout) = self.changed.wait_timeout(state, remaining).unwrap();
            state = current;
            if timeout.timed_out() {
                break;
            }
        }
        let signalled = state.ap_connected;
        if signalled {
            state.ap_connected = false;
        }
        let error = if consume_error {
            std::mem::take(&mut state.last_error)
        } else {
            0
        };
        let external = state.external.clone();
        let use_p2p = state.use_p2p;
        let hosted = state.hosted.is_some();
        drop(state);
        if !consume_error && !use_p2p {
            if hosted {
                log::warn!(
                    target: "ServiceLdn",
                    "CreateNetworkCommon: Locally hosted proxy server was not externally reachable. Proxying through the master server instead. Expect higher latency."
                );
            }
            self.dispose_hosted();
        }
        if error != 0 {
            return error;
        }
        if signalled {
            if let Some(external) = external {
                external.ready();
                self.state.lock().unwrap().proxy_config = external.config();
            }
            0
        } else {
            7
        }
    }
    pub(super) fn reject(&self, node: u32) -> u32 {
        if !self.state.lock().unwrap().network_connected {
            return result(32);
        }
        self.state.lock().unwrap().rejected = false;
        let mut request = [0; 8];
        request[..4].copy_from_slice(&node.to_le_bytes());
        request[4..6].copy_from_slice(&5u16.to_le_bytes());
        self.link.send(encode(8, &request));
        let state = self.state.lock().unwrap();
        let (mut state, _) = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(6), |state| {
                !state.rejected && !state.error
            })
            .unwrap();
        if state.rejected && std::mem::take(&mut state.last_error) == 0 {
            0
        } else {
            result(32)
        }
    }
    pub(super) fn advertise(&self, data: &[u8]) {
        if self.state.lock().unwrap().network_connected {
            self.link.send(encode(23, data));
        }
    }
    pub(super) fn policy(&self, policy: u8) {
        if self.state.lock().unwrap().network_connected {
            self.link.send(encode(22, &[policy]));
        }
    }
    pub(super) fn version(&self, version: &[u8; 16]) {
        self.state.lock().unwrap().game_version = *version;
    }
    pub(super) fn proxy_config(&self) -> [u8; 8] {
        self.state.lock().unwrap().proxy_config
    }
    pub(super) fn stop(&self) {
        self.cancel_idle();
        self.link.dispose();
    }
    pub(super) fn dispose(&self) {
        self.link.dispose();
    }
}
