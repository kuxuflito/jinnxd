//! LAN MitM discovery and retained TCP station connections.
use super::wire::{NetworkChange, NetworkInfo};
use super::{HostFaultSlot, socket_error_name};
use crate::network::lan::{Decoder, Packet, encode};
use jinnxd_ipc::ServiceFault;
use parking_lot::ReentrantMutex;
use polling::{Event, Events, Poller};
use socket2::{Domain, Protocol, Socket, Type};
use std::{
    io::{self, Read, Write},
    net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket},
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const PORT: u16 = 11452;
const POLL: Duration = Duration::from_millis(20);
const SCAN_WAIT: Duration = Duration::from_millis(1000);
const CONNECT_WAIT: Duration = Duration::from_millis(4000);
const MAC: usize = 0x20;
const SSID: usize = 0x26;
const CHANNEL: usize = 0x48;
const SECURITY_MODE: usize = 0x60;
const NODE_MAX: usize = 0x66;
const ADVERTISE_SIZE: usize = 0x26a;
const ADVERTISE: usize = 0x26c;

pub(crate) struct LanClient {
    local: Ipv4Addr,
    broadcast: Ipv4Addr,
    port: u16,
    ssid: [u8; 33],
    callback: NetworkChange,
    host_fault: Arc<HostFaultSlot>,
    state: Mutex<State>,
    publication: ReentrantMutex<()>,
    synced: Condvar,
    scanned: Condvar,
}
struct State {
    info: NetworkInfo,
    initialized: bool,
    subscribed: bool,
    udp: Option<Arc<UdpEndpoint>>,
    broadcast_udp: Option<Arc<UdpEndpoint>>,
    tcp: Option<TcpOwner>,
    stations: Vec<Arc<TcpPeer>>,
    station_generation: u32,
    sync_signal: bool,
    scan_signal: bool,
    last_scan: Option<Instant>,
    current_scan: Vec<NetworkInfo>,
    previous_scan: Vec<NetworkInfo>,
}
#[derive(Clone)]
enum TcpOwner {
    Server(Arc<TcpServer>),
    Client(Arc<Mutex<ClientConnection>>),
}
#[derive(Default)]
struct ClientConnection {
    peer: Option<Arc<TcpPeer>>,
    socket: Option<Socket>,
    poller: Option<Arc<Poller>>,
    stopped: bool,
}
impl TcpOwner {
    fn stop(&self) -> Result<(), ServiceFault> {
        match self {
            Self::Server(server) => server.stop(),
            Self::Client(owner) => {
                let (peer, poller) = {
                    let mut connection = owner.lock().unwrap();
                    connection.stopped = true;
                    if let Some(socket) = connection.socket.take()
                        && let Some(poller) = &connection.poller
                    {
                        poller.delete(&socket).map_err(native)?;
                    }
                    (connection.peer.clone(), connection.poller.take())
                };
                if let Some(poller) = poller {
                    poller.notify().map_err(native)?;
                }
                if let Some(peer) = peer {
                    peer.stop()?;
                }
                Ok(())
            }
        }
    }
}
impl LanClient {
    pub(crate) fn new(
        ipv4: Ipv4Addr,
        mask: Ipv4Addr,
        callback: NetworkChange,
        host_fault: Arc<HostFaultSlot>,
    ) -> Result<Arc<Self>, ServiceFault> {
        Self::bind(ipv4, mask, PORT, callback, host_fault)
    }
    fn bind(
        local: Ipv4Addr,
        mask: Ipv4Addr,
        port: u16,
        callback: NetworkChange,
        host_fault: Arc<HostFaultSlot>,
    ) -> Result<Arc<Self>, ServiceFault> {
        crate::msg!(
            log::Level::Info,
            "ServiceLdn",
            "Initialize LanDiscovery using IP: {local}"
        );
        let broadcast = Ipv4Addr::from(u32::from(local) | !u32::from(mask));
        let mut ssid = [0; 33];
        getrandom::getrandom(&mut ssid[..32])
            .map_err(|error| native(io::Error::other(error.to_string())))?;
        let mut info = NetworkInfo::default();
        info.0[NODE_MAX] = 8;
        let client = Arc::new(Self {
            local,
            broadcast,
            port,
            ssid,
            callback,
            host_fault,
            state: Mutex::new(State {
                info,
                initialized: false,
                subscribed: true,
                udp: None,
                broadcast_udp: None,
                tcp: None,
                stations: Vec::new(),
                station_generation: 0,
                sync_signal: false,
                scan_signal: false,
                last_scan: None,
                current_scan: Vec::new(),
                previous_scan: Vec::new(),
            }),
            publication: ReentrantMutex::new(()),
            synced: Condvar::new(),
            scanned: Condvar::new(),
        });
        // A failed UDP construction retains any earlier broadcast owner.
        if cfg!(target_os = "linux") {
            let endpoint = match UdpEndpoint::bind(&client, broadcast, port) {
                Ok(endpoint) => endpoint,
                Err(error) => {
                    log_udp_failure(&error);
                    return Ok(client);
                }
            };
            client.state.lock().unwrap().broadcast_udp = Some(endpoint);
        }
        let endpoint = match UdpEndpoint::bind(&client, local, port) {
            Ok(endpoint) => endpoint,
            Err(error) => {
                log_udp_failure(&error);
                return Ok(client);
            }
        };
        let mut state = client.state.lock().unwrap();
        state.udp = Some(endpoint);
        state.initialized = true;
        drop(state);
        Ok(client)
    }
    pub(crate) fn create_network(
        self: &Arc<Self>,
        security: &[u8; 68],
        user: &[u8; 48],
        config: &[u8; 32],
    ) -> Result<bool, ServiceFault> {
        // The initialization log omits the default local address.
        crate::msg!(
            log::Level::Debug,
            "ServiceLdn",
            "LanDiscovery InitTcp: IP: , listening: True"
        );
        self.stop_tcp()?;
        // Propagate listener-bind failures to the caller.
        let server = TcpServer::bind(self, self.local, self.port).map_err(native)?;
        self.state.lock().unwrap().tcp = Some(TcpOwner::Server(server));
        let info = {
            let mut state = self.state.lock().unwrap();
            let info = &mut state.info;
            info.0[MAC..MAC + 6].copy_from_slice(&fake_mac(self.local));
            info.0[SSID] = 32;
            info.0[SSID + 1..SSID + 34].copy_from_slice(&self.ssid);
            let channel = u16::from_le_bytes(config[16..18].try_into().unwrap());
            info.0[CHANNEL..CHANNEL + 2]
                .copy_from_slice(&(if channel == 0 { 6 } else { channel }).to_le_bytes());
            info.0[0x4a] = 3;
            info.0[0x4b] = 2;
            for index in 0..8 {
                *info.node_mut(index) = [0; 64];
                info.node_mut(index)[10] = index as u8;
            }
            info.0[NODE_MAX] = config[18];
            info.0[SECURITY_MODE..SECURITY_MODE + 2].copy_from_slice(&security[..2]);
            getrandom::getrandom(&mut info.0[16..32])
                .map_err(|error| native(io::Error::other(error.to_string())))?;
            info.0[..16].copy_from_slice(&config[..16]);
            let version = u16::from_le_bytes(config[20..22].try_into().unwrap());
            *info.node_mut(0) = node(self.local, user, version);
            // Reinitialization clears nodes but does not reset the retained count.
            info.set_node_count(info.node_count().wrapping_add(1));
            info.clone()
        };
        (self.callback)(info, true, 0);
        Ok(true)
    }
    pub(crate) fn connect(
        self: &Arc<Self>,
        info: &NetworkInfo,
        user: &[u8; 48],
        version: u32,
    ) -> Result<i32, ServiceFault> {
        self.state.lock().unwrap().sync_signal = false;
        if info.node_count() == 0 {
            return Ok(-1);
        }
        let address = Ipv4Addr::from(u32::from_le_bytes(info.node(0)[..4].try_into().unwrap()));
        crate::msg!(
            log::Level::Info,
            "ServiceLdn",
            "Connecting to host: {address}"
        );
        crate::msg!(
            log::Level::Debug,
            "ServiceLdn",
            "LanDiscovery InitTcp: IP: {address}, listening: False"
        );
        let result = self.connect_to(address, user, version);
        if matches!(result, Ok(5)) {
            crate::msg!(log::Level::Error, "ServiceLdn", "Failed to connect.");
        }
        result
    }
    fn connect_to(
        self: &Arc<Self>,
        address: Ipv4Addr,
        user: &[u8; 48],
        version: u32,
    ) -> Result<i32, ServiceFault> {
        self.stop_tcp()?;
        let owner = Arc::new(Mutex::new(ClientConnection::default()));
        self.state.lock().unwrap().tcp = Some(TcpOwner::Client(owner.clone()));
        let poller = Arc::new(Poller::new().map_err(native)?);
        let immediate = {
            let mut connection = owner.lock().unwrap();
            if connection.stopped {
                return Ok(5);
            }
            let socket =
                Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).map_err(native)?;
            socket.set_nonblocking(true).map_err(native)?;
            // The owner removes this registration before releasing the actual pending socket.
            unsafe {
                poller.add(&socket, Event::writable(0)).map_err(native)?;
            }
            let connected = match socket.connect(&SocketAddr::from((address, self.port)).into()) {
                Ok(()) => true,
                Err(error) if connect_pending(&error) => false,
                Err(_) => {
                    poller.delete(&socket).map_err(native)?;
                    connection.socket = Some(socket);
                    return Ok(5);
                }
            };
            connection.socket = Some(socket);
            connection.poller = Some(poller.clone());
            connected
        };
        let mut ready = immediate;
        let mut events = Events::new();
        let peer = loop {
            if !ready {
                events.clear();
                poller.wait(&mut events, None).map_err(native)?;
            }
            let mut connection = owner.lock().unwrap();
            if connection.stopped {
                return Ok(5);
            }
            let socket = connection.socket.as_ref().unwrap();
            if socket.take_error().map_err(native)?.is_some() {
                poller.delete(socket).map_err(native)?;
                connection.poller = None;
                return Ok(5);
            }
            if ready || socket.peer_addr().is_ok() {
                poller.delete(socket).map_err(native)?;
                connection.poller = None;
                let socket = connection.socket.take().unwrap();
                socket.set_nonblocking(false).map_err(native)?;
                let peer = TcpPeer::new(self, socket.into(), None);
                connection.peer = Some(peer.clone());
                peer.start().map_err(native)?;
                crate::msg!(log::Level::Info, "ServiceLdn", "TCP client connected!");
                break peer;
            }
            poller.modify(socket, Event::writable(0)).map_err(native)?;
            ready = false;
        };
        if !peer.send(encode(2, &node(self.local, user, version as u16)))? {
            return Ok(-1);
        }
        let state = self.state.lock().unwrap();
        let (mut state, _) = self
            .synced
            .wait_timeout_while(state, CONNECT_WAIT, |state| !state.sync_signal)
            .unwrap();
        if state.sync_signal {
            state.sync_signal = false;
            Ok(0)
        } else {
            Ok(7)
        }
    }
    pub(crate) fn scan(
        &self,
        _channel: u16,
        filter: &[u8; 96],
    ) -> Result<Vec<NetworkInfo>, ServiceFault> {
        let (udp, last) = {
            let state = self.state.lock().unwrap();
            (
                state
                    .udp
                    .clone()
                    .ok_or_else(|| failure("LAN UDP owner is null"))?,
                state.last_scan,
            )
        };
        let now = Instant::now();
        if let Some(last) = last {
            thread::sleep(SCAN_WAIT.saturating_sub(now.duration_since(last)));
        }
        {
            let mut state = self.state.lock().unwrap();
            state.last_scan = Some(now);
            state.previous_scan = std::mem::take(&mut state.current_scan);
            state.scan_signal = false;
        }
        if !udp.send(&encode(0, &[]), (self.broadcast, self.port).into()) {
            return Ok(Vec::new());
        }
        let state = self.state.lock().unwrap();
        let (mut state, _) = self
            .scanned
            .wait_timeout_while(state, SCAN_WAIT, |state| !state.scan_signal)
            .unwrap();
        let response = state.scan_signal;
        if response {
            state.scan_signal = false;
        }
        drop(state);
        if response {
            thread::sleep(Duration::from_millis(33));
        }
        let state = self.state.lock().unwrap();
        let mut results = state.previous_scan.clone();
        for info in &state.current_scan {
            put_scan(&mut results, info.clone());
        }
        results
            .into_iter()
            .filter_map(|info| match matches_filter(&info, filter) {
                Ok(true) if info.node(0)[12] != 0 => Some(Ok(info)),
                Ok(true) => {
                    crate::msg!(log::Level::Warn, "ServiceLdn", "LanDiscovery Scan: Got empty Username. There might be a timing issue somewhere...");
                    None
                }
                Ok(false) => None,
                Err(error) => Some(Err(error)),
            })
            .collect()
    }
    pub(crate) fn set_advertise(&self, bytes: &[u8]) -> Result<(), ServiceFault> {
        if bytes.len() > 384 {
            crate::msg!(
                log::Level::Error,
                "ServiceLdn",
                "AdvertiseData exceeds size limit."
            );
            return Ok(());
        }
        let _publication = self.publication.lock();
        let update = {
            let mut state = self.state.lock().unwrap();
            state.info.0[ADVERTISE..ADVERTISE + bytes.len()].copy_from_slice(bytes);
            state.info.0[ADVERTISE_SIZE..ADVERTISE_SIZE + 2]
                .copy_from_slice(&(bytes.len() as u16).to_le_bytes());
            (state.info.node(0)[11] == 1).then(|| update_nodes(&mut state, true))
        };
        if let Some(update) = update {
            self.publish_nodes(update)?;
        }
        Ok(())
    }
    pub(crate) fn destroy_network(&self) -> Result<(), ServiceFault> {
        self.release_tcp()?;
        self.reset_stations()
    }
    pub(crate) fn disconnect_and_stop(&self) -> Result<(), ServiceFault> {
        let udp = self.state.lock().unwrap().udp.take();
        if let Some(udp) = udp {
            udp.stop();
        }
        let udp = self.state.lock().unwrap().broadcast_udp.take();
        if let Some(udp) = udp {
            udp.stop();
        }
        self.release_tcp()
    }
    pub(crate) fn dispose(&self) -> Result<(), ServiceFault> {
        if self.state.lock().unwrap().initialized {
            self.disconnect_and_stop()?;
            self.reset_stations()?;
            self.state.lock().unwrap().initialized = false;
        }
        self.state.lock().unwrap().subscribed = false;
        Ok(())
    }
    fn stop_tcp(&self) -> Result<(), ServiceFault> {
        let tcp = self.state.lock().unwrap().tcp.clone();
        if let Some(tcp) = tcp {
            tcp.stop()?;
            self.state.lock().unwrap().tcp = None;
        }
        Ok(())
    }
    fn release_tcp(&self) -> Result<(), ServiceFault> {
        let tcp = self.state.lock().unwrap().tcp.clone();
        if let Some(tcp) = tcp {
            let stopped = tcp.stop();
            // Destroy/Disconnect dispose in finally; a disposal failure overrides Stop.
            tcp.stop()?;
            self.state.lock().unwrap().tcp = None;
            stopped?;
        }
        Ok(())
    }
    fn reset_stations(&self) -> Result<(), ServiceFault> {
        let _publication = self.publication.lock();
        let (stations, generation) = {
            let state = self.state.lock().unwrap();
            (state.stations.clone(), state.station_generation)
        };
        for station in stations {
            station.stop()?;
            if self.state.lock().unwrap().station_generation != generation {
                return Err(failure("LAN station list changed during reset"));
            }
        }
        let mut state = self.state.lock().unwrap();
        state.stations.clear();
        state.station_generation = state.station_generation.wrapping_add(1);
        Ok(())
    }
    fn packet(
        &self,
        packet: Packet,
        peer: Option<&Arc<TcpPeer>>,
        endpoint: Option<SocketAddr>,
    ) -> Result<(), ServiceFault> {
        match packet.kind {
            0 => {
                let (host, info, sockets) = {
                    let state = self.state.lock().unwrap();
                    (
                        matches!(state.tcp.as_ref(), Some(TcpOwner::Server(_))),
                        state.info.clone(),
                        [state.udp.clone(), state.broadcast_udp.clone()],
                    )
                };
                if host && let Some(endpoint) = endpoint {
                    for socket in sockets.into_iter().flatten() {
                        socket.send(&encode(1, &info.0), endpoint);
                    }
                }
            }
            1 => {
                let bytes = packet
                    .data
                    .get(..0x480)
                    .ok_or_else(|| failure("truncated LAN NetworkInfo"))?;
                let mut state = self.state.lock().unwrap();
                put_scan(
                    &mut state.current_scan,
                    NetworkInfo(bytes.try_into().unwrap()),
                );
                state.scan_signal = true;
                self.scanned.notify_one();
            }
            2 => {
                // Connect is a shared protocol event. Every live session checks its endpoint,
                // including events decoded by the UDP owner.
                let sessions = match self.state.lock().unwrap().tcp.as_ref() {
                    Some(TcpOwner::Server(server)) => server.sessions.lock().unwrap().clone(),
                    _ => peer
                        .filter(|peer| peer.server.is_some())
                        .cloned()
                        .into_iter()
                        .collect(),
                };
                if !sessions.is_empty() {
                    let bytes = packet
                        .data
                        .get(..64)
                        .ok_or_else(|| failure("truncated LAN NodeInfo"))?;
                    let endpoint =
                        endpoint.ok_or_else(|| failure("LAN Connect endpoint is null"))?;
                    for session in sessions {
                        let socket = session.socket.lock().unwrap().clone();
                        let Some(socket) = socket else {
                            // A disposed session has no socket from which to read its peer address.
                            let ip = u32::from_le_bytes(
                                session.info.lock().unwrap()[..4].try_into().unwrap(),
                            );
                            crate::msg!(
                                log::Level::Error,
                                "ServiceLdn",
                                "TCP session was disposed. [IP: {ip}]"
                            );
                            continue;
                        };
                        let remote = socket.peer_addr().ok();
                        if remote == Some(endpoint) {
                            let _publication = self.publication.lock();
                            *session.info.lock().unwrap() = bytes.try_into().unwrap();
                            let update = {
                                let mut state = self.state.lock().unwrap();
                                if !state.subscribed {
                                    continue;
                                }
                                let id = (1..8).find(|&index| state.info.node(index)[11] == 0);
                                if state.stations.len() > 7 || id.is_none() {
                                    drop(state);
                                    session.stop()?;
                                    continue;
                                }
                                session.node_id.store(id.unwrap(), Ordering::Relaxed);
                                state.stations.push(session.clone());
                                state.station_generation = state.station_generation.wrapping_add(1);
                                update_nodes(&mut state, false)
                            };
                            self.publish_nodes(update)?;
                        }
                    }
                }
            }
            3 => {
                let bytes = packet
                    .data
                    .get(..0x480)
                    .ok_or_else(|| failure("truncated LAN NetworkInfo"))?;
                let info = NetworkInfo(bytes.try_into().unwrap());
                let changed = {
                    let _publication = self.publication.lock();
                    let mut state = self.state.lock().unwrap();
                    if !state.subscribed {
                        return Ok(());
                    }
                    let changed = state.info != info;
                    state.info = info.clone();
                    changed
                };
                if changed {
                    let host =
                        Ipv4Addr::from(u32::from_le_bytes(info.node(0)[..4].try_into().unwrap()));
                    crate::msg!(log::Level::Debug, "ServiceLdn", "Host IP: {host}");
                }
                if changed {
                    (self.callback)(info, true, 0);
                }
                self.state.lock().unwrap().sync_signal = true;
                self.synced.notify_one();
            }
            kind => crate::msg!(
                log::Level::Error,
                "ServiceLdn",
                "Decode error: Unhandled type {kind}"
            ),
        }
        Ok(())
    }
    fn station_disconnected(&self, peer: &Arc<TcpPeer>) -> Result<(), ServiceFault> {
        let _publication = self.publication.lock();
        let update = {
            let mut state = self.state.lock().unwrap();
            if !state.subscribed {
                return Ok(());
            }
            let Some(index) = state
                .stations
                .iter()
                .position(|station| Arc::ptr_eq(station, peer))
            else {
                return Ok(());
            };
            state.stations.remove(index);
            state.station_generation = state.station_generation.wrapping_add(1);
            *state.info.node_mut(peer.node_id.load(Ordering::Relaxed)) = [0; 64];
            update_nodes(&mut state, false)
        };
        self.publish_nodes(update)
    }
    fn publish_nodes(&self, update: NodeUpdate) -> Result<(), ServiceFault> {
        let wire = encode(3, &update.info.0);
        for station in update.stations {
            if !station.send(wire.clone())? {
                crate::msg!(
                    log::Level::Error,
                    "ServiceLdn",
                    "Failed to send SyncNetwork to station {}",
                    station.node_id.load(Ordering::Relaxed)
                );
            }
            // A send error can synchronously dispose a session and publish its removal.
            // Stop this update if that changes the station list.
            if self.state.lock().unwrap().station_generation != update.generation {
                return Err(failure("LAN station list changed during update"));
            }
        }
        if update.changed {
            (self.callback)(update.info, true, 0);
        }
        Ok(())
    }
}
struct NodeUpdate {
    info: NetworkInfo,
    changed: bool,
    stations: Vec<Arc<TcpPeer>>,
    generation: u32,
}
fn update_nodes(state: &mut State, force: bool) -> NodeUpdate {
    let mut count = 1u8;
    let mut active = Vec::new();
    for station in &state.stations {
        if station.connected.load(Ordering::Acquire) {
            count = count.wrapping_add(1);
            let mut node = *station.info.lock().unwrap();
            let id = station.node_id.load(Ordering::Relaxed);
            node[10] = id as u8;
            node[11] = 1;
            *state.info.node_mut(id) = node;
            active.push(station.clone());
        }
    }
    let changed = force || state.info.node_count() != count;
    state.info.set_node_count(count);
    NodeUpdate {
        info: state.info.clone(),
        changed,
        stations: active,
        generation: state.station_generation,
    }
}
fn node(ip: Ipv4Addr, user: &[u8; 48], version: u16) -> [u8; 64] {
    let mut node = [0; 64];
    node[..4].copy_from_slice(&u32::from(ip).to_le_bytes());
    node[4..10].copy_from_slice(&fake_mac(ip));
    node[11] = 1;
    node[12..45].copy_from_slice(&user[..33]);
    node[46..48].copy_from_slice(&version.to_le_bytes());
    node
}
fn fake_mac(ip: Ipv4Addr) -> [u8; 6] {
    let ip = ip.octets();
    [2, 0, ip[0], ip[1], ip[2], ip[3]]
}
fn put_scan(results: &mut Vec<NetworkInfo>, info: NetworkInfo) {
    if let Some(previous) = results
        .iter_mut()
        .find(|previous| previous.0[MAC..MAC + 6] == info.0[MAC..MAC + 6])
    {
        *previous = info;
    } else {
        results.push(info);
    }
}
fn matches_filter(info: &NetworkInfo, filter: &[u8; 96]) -> Result<bool, ServiceFault> {
    let flags = filter[0x5c];
    let mut matches = true;
    if flags & 1 != 0 {
        matches &= info.0[..8] == filter[..8];
    }
    if flags & 2 != 0 {
        matches &= info.0[16..32] == filter[16..32];
    }
    if flags & 4 != 0 {
        matches &=
            u32::from(info.0[0x4b]) == u32::from_le_bytes(filter[32..36].try_into().unwrap());
    }
    if flags & 16 != 0 {
        let network = info.0[SSID + 1..SSID + 34]
            .get(usize::from(info.0[SSID])..)
            .ok_or_else(|| failure("LAN network SSID length is out of range"))?;
        let requested = filter[43..76]
            .get(usize::from(filter[42])..)
            .ok_or_else(|| failure("LAN scan SSID length is out of range"))?;
        matches &= network == requested;
    }
    if flags & 32 != 0 {
        matches &= info.0[10..12] == filter[10..12];
    }
    Ok(matches)
}

#[derive(Default)]
struct ReceiveState {
    decoder: Decoder,
    compression_failed: bool,
}
impl ReceiveState {
    fn read(&mut self, bytes: &[u8], endpoint: Option<SocketAddr>) -> Vec<Packet> {
        if self.compression_failed {
            return Vec::new();
        }
        match self.decoder.read_from(bytes, endpoint) {
            Ok(packets) => packets,
            Err(error) => {
                self.compression_failed = error.error == "compression";
                error.packets
            }
        }
    }
}
#[derive(Default)]
struct Tasks(Mutex<Vec<JoinHandle<()>>>);
impl Tasks {
    fn stop(&self) {
        let tasks = std::mem::take(&mut *self.0.lock().unwrap());
        for task in tasks {
            if task.thread().id() != thread::current().id() {
                let _ = task.join();
            }
        }
    }
}
struct DatagramSend {
    bytes: Vec<u8>,
    sending: bool,
}
struct UdpEndpoint {
    socket: UdpSocket,
    send_state: Mutex<DatagramSend>,
    send: mpsc::Sender<SocketAddr>,
    terminal: Mutex<Option<Result<(), Arc<ServiceFault>>>>,
    stopped: AtomicBool,
    tasks: Tasks,
}
impl UdpEndpoint {
    fn bind(client: &Arc<LanClient>, address: Ipv4Addr, port: u16) -> io::Result<Arc<Self>> {
        let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        socket.set_reuse_address(true)?;
        socket.set_broadcast(true)?;
        socket.bind(&SocketAddr::from((address, port)).into())?;
        socket.set_nonblocking(true)?;
        let (send, receive) = mpsc::channel();
        let endpoint = Arc::new(Self {
            socket: socket.into(),
            send_state: Mutex::new(DatagramSend {
                bytes: Vec::with_capacity(8192),
                sending: false,
            }),
            send,
            terminal: Mutex::new(None),
            stopped: AtomicBool::new(false),
            tasks: Tasks::default(),
        });
        let owner = endpoint.clone();
        let client = Arc::downgrade(client);
        let task = thread::Builder::new()
            .name("LDN UDP".into())
            .spawn(move || {
                let result = (|| -> Result<(), ServiceFault> {
                    let mut decoder = ReceiveState::default();
                    let mut bytes = vec![0; 8192];
                    let mut armed: Option<Vec<u8>> = None;
                    let mut grow = false;
                    while !owner.stopped.load(Ordering::Acquire) {
                        let result = owner.socket.recv_from(armed.as_mut().unwrap_or(&mut bytes));
                        if let Err(error) = &result
                            && transient(error)
                        {
                            // Grow after a pending receive; immediate completions keep the buffer size.
                            if grow && error.kind() != io::ErrorKind::Interrupted {
                                let capacity = bytes.len() * 2;
                                // There are no retained bytes to copy into the larger receive buffer.
                                armed = Some(std::mem::replace(&mut bytes, vec![0; capacity]));
                                grow = false;
                            }
                            thread::sleep(POLL);
                            continue;
                        }
                        armed = None;
                        let Some(client) = client.upgrade() else {
                            break;
                        };
                        grow |= owner.received(&client, &mut decoder, &bytes, result)?;
                    }
                    Ok(())
                })()
                .map_err(Arc::new);
                if let Err(fault) = &result
                    && let Some(client) = client.upgrade()
                {
                    client.host_fault.record(fault.clone());
                }
                *owner.terminal.lock().unwrap() = Some(result);
            })?;
        endpoint.tasks.0.lock().unwrap().push(task);
        let owner = endpoint.clone();
        let task = thread::Builder::new()
            .name("LDN datagram send".into())
            .spawn(move || {
                while !owner.stopped.load(Ordering::Acquire) {
                    let peer = match receive.recv_timeout(POLL) {
                        Ok(peer) => peer,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(_) => break,
                    };
                    let bytes = owner.send_state.lock().unwrap().bytes.clone();
                    let result = loop {
                        if owner.stopped.load(Ordering::Acquire) {
                            break Ok(0);
                        }
                        match owner.socket.send_to(&bytes, peer) {
                            Err(error) if transient(&error) => thread::sleep(POLL),
                            result => break result,
                        }
                    };
                    let mut state = owner.send_state.lock().unwrap();
                    state.sending = false;
                    // Failed or empty sends leave the buffer for the next append.
                    if result.is_ok_and(|count| count > 0) {
                        state.bytes.clear();
                    }
                }
            })?;
        endpoint.tasks.0.lock().unwrap().push(task);
        Ok(endpoint)
    }
    fn received(
        &self,
        client: &LanClient,
        decoder: &mut ReceiveState,
        bytes: &[u8],
        result: io::Result<(usize, SocketAddr)>,
    ) -> Result<bool, ServiceFault> {
        match &result {
            Ok((count, address)) => {
                let (count, address) = (*count, *address);
                if address.ip() != client.local {
                    for packet in decoder.read(&bytes[..count], Some(address)) {
                        client.packet(packet, None, Some(address))?;
                    }
                }
                return Ok(count == bytes.len());
            }
            Err(error) => crate::msg!(
                log::Level::Error,
                "ServiceLdn",
                "UdpEndpoint caught an error with code {}",
                socket_error_name(error)
            ),
        }
        // Log receive errors and rearm without requesting buffer growth.
        Ok(false)
    }
    fn send(&self, bytes: &[u8], peer: SocketAddr) -> bool {
        let mut state = self.send_state.lock().unwrap();
        if state.sending || self.stopped.load(Ordering::Acquire) {
            return false;
        }
        if bytes.is_empty() {
            return true;
        }
        state.bytes.extend_from_slice(bytes);
        state.sending = true;
        if self.send.send(peer).is_err() {
            state.sending = false;
            return false;
        }
        true
    }
    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.tasks.stop();
    }
}
struct TcpServer {
    listener: Mutex<Option<Arc<TcpListener>>>,
    terminal: Mutex<Option<Result<(), Arc<ServiceFault>>>>,
    stopped: AtomicBool,
    sessions: Mutex<Vec<Arc<TcpPeer>>>,
    tasks: Tasks,
}
impl TcpServer {
    fn bind(client: &Arc<LanClient>, local: Ipv4Addr, port: u16) -> io::Result<Arc<Self>> {
        crate::msg!(
            log::Level::Info,
            "ServiceLdn",
            "TcpServer: attempting to create a server at {local}:{port}"
        );
        let socket = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP))?;
        socket.set_reuse_address(true)?;
        socket.bind(&SocketAddr::from((local, port)).into())?;
        socket.listen(1024)?;
        socket.set_nonblocking(true)?;
        let listener = Arc::new(TcpListener::from(socket));
        let server = Arc::new(Self {
            listener: Mutex::new(Some(listener.clone())),
            terminal: Mutex::new(None),
            stopped: AtomicBool::new(false),
            sessions: Mutex::new(Vec::new()),
            tasks: Tasks::default(),
        });
        let owner = server.clone();
        let client = Arc::downgrade(client);
        let task = thread::Builder::new()
            .name("LDN accept".into())
            .spawn(move || {
                let result = (|| -> Result<(), ServiceFault> {
                    while !owner.stopped.load(Ordering::Acquire) {
                        match listener.accept() {
                            Ok((socket, _)) => {
                                let Some(client) = client.upgrade() else {
                                    break;
                                };
                                let peer =
                                    TcpPeer::new(&client, socket, Some(Arc::downgrade(&owner)));
                                peer.start().map_err(native)?;
                                crate::msg!(
                                    log::Level::Info,
                                    "ServiceLdn",
                                    "TCP session connected!"
                                );
                            }
                            Err(error) => {
                                if !transient(&error) {
                                    crate::msg!(
                                        log::Level::Error,
                                        "ServiceLdn",
                                        "TcpServer caught an error with code {}",
                                        socket_error_name(&error)
                                    );
                                }
                                thread::sleep(Duration::from_millis(1))
                            }
                        }
                    }
                    Ok(())
                })()
                .map_err(Arc::new);
                if let Err(fault) = &result
                    && let Some(client) = client.upgrade()
                {
                    client.host_fault.record(fault.clone());
                }
                *owner.terminal.lock().unwrap() = Some(result);
            })?;
        server.tasks.0.lock().unwrap().push(task);
        Ok(server)
    }
    fn stop(&self) -> Result<(), ServiceFault> {
        self.stopped.store(true, Ordering::Release);
        self.tasks.stop();
        self.listener.lock().unwrap().take();
        let sessions = self.sessions.lock().unwrap().clone();
        for peer in sessions {
            peer.stop()?;
        }
        Ok(())
    }
}
struct TcpPeer {
    socket: Mutex<Option<Arc<TcpStream>>>,
    client: Weak<LanClient>,
    server: Option<Weak<TcpServer>>,
    terminal: Mutex<Option<Result<(), Arc<ServiceFault>>>>,
    connected: AtomicBool,
    node_id: AtomicUsize,
    info: Mutex<[u8; 64]>,
    send: mpsc::Sender<Vec<u8>>,
    receive: Mutex<Option<mpsc::Receiver<Vec<u8>>>>,
    write_terminal: Mutex<Option<Result<(), Arc<ServiceFault>>>>,
    pending: AtomicUsize,
    tasks: Tasks,
}
impl TcpPeer {
    fn new(
        client: &Arc<LanClient>,
        socket: TcpStream,
        server: Option<Weak<TcpServer>>,
    ) -> Arc<Self> {
        let (send, receive) = mpsc::channel();
        let socket = Arc::new(socket);
        let peer = Arc::new(Self {
            socket: Mutex::new(Some(socket.clone())),
            client: Arc::downgrade(client),
            server,
            terminal: Mutex::new(None),
            connected: AtomicBool::new(false),
            node_id: AtomicUsize::new(0),
            info: Mutex::new([0; 64]),
            send,
            receive: Mutex::new(Some(receive)),
            write_terminal: Mutex::new(None),
            pending: AtomicUsize::new(0),
            tasks: Tasks::default(),
        });
        if let Some(server) = peer.server.as_ref().and_then(Weak::upgrade) {
            server.sessions.lock().unwrap().push(peer.clone());
        }
        peer
    }
    fn start(self: &Arc<Self>) -> io::Result<()> {
        let peer = self;
        let socket = self.socket.lock().unwrap().as_ref().unwrap().clone();
        socket.set_read_timeout(Some(POLL))?;
        socket.set_write_timeout(Some(POLL))?;
        self.connected.store(true, Ordering::Release);
        let receive = self.receive.lock().unwrap().take().unwrap();
        let owner = peer.clone();
        let reader = socket.clone();
        let read = thread::Builder::new()
            .name("LDN receive".into())
            .spawn(move || {
                let result = (|| -> Result<(), ServiceFault> {
                    let mut decoder = ReceiveState::default();
                    let mut bytes = vec![0; 0x1000];
                    while owner.connected.load(Ordering::Acquire) {
                        match (&*reader).read(&mut bytes) {
                            Ok(0) => break,
                            Ok(count) => {
                                let Some(client) = owner.client.upgrade() else {
                                    break;
                                };
                                let endpoint = if owner.server.is_some() {
                                    reader.peer_addr().ok()
                                } else {
                                    None
                                };
                                if endpoint.is_none_or(|endpoint| endpoint.ip() != client.local) {
                                    for packet in decoder.read(&bytes[..count], endpoint) {
                                        client.packet(packet, Some(&owner), endpoint)?;
                                    }
                                }
                                if count == bytes.len() {
                                    if count * 2 > 8192 {
                                        break;
                                    }
                                    bytes.resize(count * 2, 0);
                                }
                            }
                            Err(error) if transient(&error) => {}
                            Err(error) => {
                                owner.log_error(&error);
                                break;
                            }
                        }
                    }
                    owner.stop()
                })()
                .map_err(Arc::new);
                if let Err(fault) = &result
                    && let Some(client) = owner.client.upgrade()
                {
                    client.host_fault.record(fault.clone());
                }
                *owner.terminal.lock().unwrap() = Some(result);
            })?;
        peer.tasks.0.lock().unwrap().push(read);
        let owner = peer.clone();
        let write = thread::Builder::new()
            .name("LDN send".into())
            .spawn(move || {
                let result = (|| -> Result<(), ServiceFault> {
                    while owner.connected.load(Ordering::Acquire) {
                        match receive.recv_timeout(POLL) {
                            Ok(bytes) => {
                                owner.pending.fetch_sub(bytes.len(), Ordering::Relaxed);
                                let mut offset = 0;
                                while offset < bytes.len()
                                    && owner.connected.load(Ordering::Acquire)
                                {
                                    match (&*socket).write(&bytes[offset..]) {
                                        Ok(0) => {
                                            owner.stop()?;
                                            break;
                                        }
                                        Ok(count) => offset += count,
                                        Err(error) if transient(&error) => {}
                                        Err(error) => {
                                            owner.log_error(&error);
                                            owner.stop()?;
                                            break;
                                        }
                                    }
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(_) => break,
                        }
                    }
                    Ok(())
                })()
                .map_err(Arc::new);
                if let Err(fault) = &result
                    && let Some(client) = owner.client.upgrade()
                {
                    client.host_fault.record(fault.clone());
                }
                *owner.write_terminal.lock().unwrap() = Some(result);
            })?;
        peer.tasks.0.lock().unwrap().push(write);
        Ok(())
    }
    fn send(self: &Arc<Self>, bytes: Vec<u8>) -> Result<bool, ServiceFault> {
        if !self.connected.load(Ordering::Acquire) {
            return Ok(false);
        }
        if self
            .pending
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |pending| {
                pending
                    .checked_add(bytes.len())
                    .filter(|total| *total <= 8192)
            })
            .is_err()
        {
            if self.server.is_some() {
                self.stop()?;
            }
            return Ok(false);
        }
        let size = bytes.len();
        if self.send.send(bytes).is_err() {
            self.pending.fetch_sub(size, Ordering::Relaxed);
            return Ok(false);
        }
        Ok(true)
    }
    /// Log a session or client socket error.
    fn log_error(&self, error: &io::Error) {
        crate::msg!(
            log::Level::Error,
            "ServiceLdn",
            "{} caught an error with code {}",
            if self.server.is_some() {
                "TCP session"
            } else {
                "TCP client"
            },
            socket_error_name(error)
        );
    }
    fn stop(self: &Arc<Self>) -> Result<(), ServiceFault> {
        let connected = self.connected.swap(false, Ordering::AcqRel);
        if let Some(socket) = self.socket.lock().unwrap().take() {
            let _ = socket.shutdown(Shutdown::Both);
        }
        if connected && self.server.is_some() {
            crate::msg!(log::Level::Info, "ServiceLdn", "TCP session disconnected!");
        }
        if connected && let Some(server) = self.server.as_ref().and_then(Weak::upgrade) {
            if let Some(client) = self.client.upgrade() {
                client.station_disconnected(self)?;
            }
            server
                .sessions
                .lock()
                .unwrap()
                .retain(|peer| !Arc::ptr_eq(peer, self));
        }
        // Native callbacks may be waiting for the publication lock; closing the
        // socket does not wait for them.
        Ok(())
    }
}
fn log_udp_failure(error: &io::Error) {
    crate::msg!(
        log::Level::Error,
        "ServiceLdn",
        "Failed to create UdpEndpoint: {error}"
    );
    crate::msg!(
        log::Level::Error,
        "ServiceLdn",
        "LanDiscovery Initialize: InitUdp failed."
    );
}
fn connect_pending(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::WouldBlock
        || if cfg!(windows) {
            error.raw_os_error() == Some(10035)
        } else {
            error.raw_os_error() == Some(115)
        }
}
fn transient(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
    )
}
fn native(error: impl std::error::Error + Send + Sync + 'static) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
fn failure(message: &'static str) -> ServiceFault {
    native(io::Error::other(message))
}

#[cfg(test)]
#[path = "lan_transport_tests.rs"]
mod tests;
