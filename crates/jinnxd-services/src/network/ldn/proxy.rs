//! Active LDN packet routing and retained virtual socket owners.
use super::{
    native,
    ryu_protocol::{encode, fixed},
};
use crate::network::{
    descriptor_wait::Waiters,
    error::{BsdError, BsdResult},
};
use jinnxd_ipc::ServiceFault;
use polling::Poller;
use std::{
    collections::{BTreeMap, VecDeque},
    net::{Ipv4Addr, Shutdown, SocketAddr},
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

type SendPacket = Arc<dyn Fn(Vec<u8>) -> bool + Send + Sync>;
#[derive(Default)]
pub struct ActiveProxy(Mutex<Option<Arc<Proxy>>>);
impl ActiveProxy {
    pub(super) fn register(&self, proxy: Arc<Proxy>) {
        let old = self.0.lock().unwrap().replace(proxy);
        if let Some(old) = old {
            old.dispose();
        }
    }
    pub(super) fn unregister(&self) {
        if let Some(old) = self.0.lock().unwrap().take() {
            old.dispose();
        }
    }
    pub fn is_active(&self) -> bool {
        self.0.lock().unwrap().is_some()
    }
    pub fn socket(&self, family: i32, kind: i32, protocol: i32) -> Option<Arc<ProxySocket>> {
        if protocol == 6 && self.is_active() {
            log::error!(
                target: "Msg::ServiceLdn",
                "Tcp proxy networking is untested. Please report this game so that it can be tested."
            );
        }
        // Proxy support depends on family and protocol, ignoring socket type.
        if family != 2 || !matches!(protocol, 6 | 17) {
            return None;
        }
        self.0
            .lock()
            .unwrap()
            .as_ref()
            .map(|proxy| proxy.socket(kind, protocol))
    }
}
pub struct Proxy {
    ip: u32,
    mask: u32,
    send: SendPacket,
    active: AtomicBool,
    sockets: Mutex<Vec<Weak<ProxySocket>>>,
    ports: Mutex<[Vec<u16>; 2]>,
}
#[derive(Clone, Copy)]
pub(super) struct Routing {
    pub source: u32,
    pub source_port: u16,
    pub destination: u32,
    pub destination_port: u16,
    pub protocol: i32,
}
impl Routing {
    fn parse(bytes: &[u8]) -> Result<Self, ServiceFault> {
        let bytes = fixed::<16>(bytes)?;
        Ok(Self {
            source: u32::from_le_bytes(bytes[..4].try_into().unwrap()),
            source_port: u16::from_le_bytes(bytes[4..6].try_into().unwrap()),
            destination: u32::from_le_bytes(bytes[6..10].try_into().unwrap()),
            destination_port: u16::from_le_bytes(bytes[10..12].try_into().unwrap()),
            protocol: i32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        })
    }
    pub(super) fn write(&self, bytes: &mut [u8]) {
        bytes[..4].copy_from_slice(&self.source.to_le_bytes());
        bytes[4..6].copy_from_slice(&self.source_port.to_le_bytes());
        bytes[6..10].copy_from_slice(&self.destination.to_le_bytes());
        bytes[10..12].copy_from_slice(&self.destination_port.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.protocol.to_le_bytes());
    }
    fn source_endpoint(&self) -> SocketAddr {
        (Ipv4Addr::from(self.source), self.source_port).into()
    }
    fn destination_endpoint(&self) -> SocketAddr {
        (Ipv4Addr::from(self.destination), self.destination_port).into()
    }
}
impl Proxy {
    pub(super) fn new(ip: u32, mask: u32, send: SendPacket) -> Arc<Self> {
        Arc::new(Self {
            ip,
            mask,
            send,
            active: AtomicBool::new(true),
            sockets: Mutex::default(),
            ports: Mutex::new([Vec::new(), Vec::new()]),
        })
    }
    pub(super) fn handle(&self, kind: u8, bytes: &[u8]) -> Result<(), ServiceFault> {
        if !self.active.load(Ordering::SeqCst) {
            return Ok(());
        }
        let required = match kind {
            18 | 19 => 16,
            20 | 21 => 20,
            _ => return Ok(()),
        };
        bytes
            .get(..required)
            .ok_or_else(|| native("truncated Ryu proxy payload"))?;
        let routing = Routing::parse(bytes)?;
        let sockets = {
            let mut sockets = self.sockets.lock().unwrap();
            sockets.retain(|socket| socket.strong_count() != 0);
            sockets.iter().filter_map(Weak::upgrade).collect::<Vec<_>>()
        };
        for socket in sockets {
            let route = {
                let state = socket.state.lock().unwrap();
                socket.protocol == routing.protocol
                    && state
                        .local
                        .is_some_and(|local| local.port() == routing.destination_port)
            };
            if !route {
                continue;
            }
            match kind {
                18 => socket.incoming_connect(routing),
                19 => socket.incoming_response(),
                20 => socket.incoming_data(routing, &bytes[20..]), // The declared data length is ignored.
                21 => socket
                    .disconnect()
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?,
                _ => unreachable!(),
            }
        }
        Ok(())
    }
    fn socket(self: &Arc<Self>, kind: i32, protocol: i32) -> Arc<ProxySocket> {
        let socket = Arc::new(ProxySocket {
            proxy: self.clone(),
            kind,
            protocol,
            state: Mutex::new(SocketState::new(kind)),
            connect_event: Condvar::new(),
            accept_event: Condvar::new(),
            receive_event: Condvar::new(),
            blocking_warned: AtomicBool::new(false),
        });
        self.sockets.lock().unwrap().push(Arc::downgrade(&socket));
        socket
    }
    fn port(&self, protocol: i32) -> u16 {
        let mut ports = self.ports.lock().unwrap();
        let ports = &mut ports[usize::from(protocol == 17)];
        let mut port = 49152u16;
        for index in 0..ports.len() {
            if ports[index] > port {
                ports.insert(index, port);
                return port;
            }
            port = port.wrapping_add(1);
        }
        if port != 0 {
            ports.push(port);
        }
        port
    }
    fn return_port(&self, protocol: i32, port: u16) {
        self.ports.lock().unwrap()[usize::from(protocol == 17)].retain(|current| *current != port);
    }
    fn send_packet(
        &self,
        kind: u8,
        local: SocketAddr,
        remote: SocketAddr,
        protocol: i32,
        data: &[u8],
    ) -> BsdResult<()> {
        let (SocketAddr::V4(local), SocketAddr::V4(remote)) = (local, remote) else {
            return Err(BsdError::Unsupported("LDN proxy IPv6 endpoint"));
        };
        let routing = Routing {
            source: u32::from(*local.ip()),
            source_port: local.port(),
            destination: u32::from(*remote.ip()),
            destination_port: remote.port(),
            protocol,
        };
        let mut payload = vec![0; if matches!(kind, 20 | 21) { 20 } else { 16 }];
        routing.write(&mut payload);
        if kind == 20 {
            payload[16..20].copy_from_slice(&(data.len() as u32).to_le_bytes());
            payload.extend_from_slice(data);
        }
        let _ = (self.send)(encode(kind, &payload));
        Ok(())
    }
    fn dispose(&self) {
        self.active.store(false, Ordering::SeqCst);
    }
}
struct Received {
    routing: Routing,
    bytes: Vec<u8>,
}
struct SocketState {
    local: Option<SocketAddr>,
    remote: Option<SocketAddr>,
    bound: bool,
    connected: bool,
    connecting: bool,
    listening: bool,
    blocking: bool,
    closed: bool,
    broadcast: bool,
    read_shutdown: bool,
    receive_timeout: i32,
    connect_signal: bool,
    requests: VecDeque<Routing>,
    errors: VecDeque<i32>,
    received: VecDeque<Received>,
    children: Vec<Arc<ProxySocket>>,
    options: BTreeMap<i32, i32>,
    waiters: Waiters,
}
impl SocketState {
    fn new(kind: i32) -> Self {
        Self {
            local: None,
            remote: None,
            bound: false,
            connected: false,
            connecting: false,
            listening: false,
            blocking: false,
            closed: false,
            broadcast: false,
            read_shutdown: false,
            receive_timeout: -1,
            connect_signal: false,
            requests: VecDeque::new(),
            errors: VecDeque::new(),
            received: VecDeque::new(),
            children: Vec::new(),
            options: BTreeMap::from([
                (1, 0),
                (4, 0),
                (8, 0),
                (0x20, 0),
                (0x100, 0),
                (0x800, 0),
                (0x1001, 131072),
                (0x1002, 131072),
                (0x1005, -1),
                (0x1006, -1),
                (0x1007, 0),
                (0x1008, kind),
            ]),
            waiters: Waiters::default(),
        }
    }
}
pub struct ProxySocket {
    proxy: Arc<Proxy>,
    kind: i32,
    protocol: i32,
    state: Mutex<SocketState>,
    connect_event: Condvar,
    accept_event: Condvar,
    receive_event: Condvar,
    blocking_warned: AtomicBool,
}
impl ProxySocket {
    pub fn protocol(&self) -> i32 {
        self.protocol
    }
    /// True only for the first blocking-receive warning on this socket.
    pub fn take_blocking_warning(&self) -> bool {
        !self.blocking_warned.swap(true, Ordering::Relaxed)
    }
    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }
    pub fn is_bound(&self) -> bool {
        self.state.lock().unwrap().bound
    }
    pub fn blocking(&self) -> BsdResult<bool> {
        Ok(self.state.lock().unwrap().blocking)
    }
    pub fn set_blocking(&self, value: bool) -> BsdResult<()> {
        self.state.lock().unwrap().blocking = value;
        Ok(())
    }
    pub(crate) fn local_endpoint(&self) -> Option<SocketAddr> {
        self.state.lock().unwrap().local
    }
    pub(crate) fn remote_endpoint(&self) -> Option<SocketAddr> {
        self.state.lock().unwrap().remote
    }
    pub(crate) fn local_addr(&self) -> BsdResult<SocketAddr> {
        self.state
            .lock()
            .unwrap()
            .local
            .ok_or(BsdError::Unsupported("LDN local endpoint is null"))
    }
    pub fn peer_addr(&self) -> BsdResult<SocketAddr> {
        self.state
            .lock()
            .unwrap()
            .remote
            .ok_or(BsdError::Unsupported("LDN remote endpoint is null"))
    }
    fn local(&self, state: &mut SocketState, replace: bool) -> SocketAddr {
        if let Some(local) = state.local {
            if !replace {
                return local;
            }
            self.proxy.return_port(self.protocol, local.port());
        }
        let local = (
            Ipv4Addr::from(self.proxy.ip),
            self.proxy.port(self.protocol),
        )
            .into();
        state.local = Some(local);
        local
    }
    pub fn bind(&self, mut address: SocketAddr) -> BsdResult<()> {
        let mut state = self.state.lock().unwrap();
        if let Some(local) = state.local {
            self.proxy.return_port(self.protocol, local.port());
        }
        if address.port() == 0 {
            address.set_port(self.proxy.port(self.protocol));
        }
        state.local = Some(address);
        state.bound = true;
        Ok(())
    }
    pub fn connect(&self, remote: SocketAddr) -> BsdResult<()> {
        let mut state = self.state.lock().unwrap();
        if state.listening || !state.bound {
            return Err(BsdError::Unsupported(
                "LDN connect requires bound non-listening socket",
            ));
        }
        let local = self.local(&mut state, true);
        state.connecting = true;
        self.proxy
            .send_packet(18, local, remote, self.protocol, &[])?;
        if !state.blocking && self.protocol == 6 {
            return Err(115.into());
        }
        state = self
            .connect_event
            .wait_while(state, |state| !state.connect_signal && !state.closed)
            .unwrap();
        if state.closed {
            return Err(103.into());
        }
        state.connect_signal = false;
        // A response wakes the waiter without publishing a peer address,
        // so the connection attempt returns connection refused.
        Err(111.into())
    }
    pub fn listen(&self, _backlog: i32) -> BsdResult<()> {
        let mut state = self.state.lock().unwrap();
        if !state.bound {
            return Err(crate::network::sockets::errno(std::io::Error::last_os_error()).into());
        }
        state.listening = true;
        Ok(())
    }
    pub fn accept(&self) -> BsdResult<(Arc<Self>, SocketAddr)> {
        let mut state = self.state.lock().unwrap();
        if !state.listening {
            return Err(BsdError::Unsupported("LDN accept requires listener"));
        }
        if !state.blocking && state.requests.is_empty() {
            return Err(11.into());
        }
        loop {
            state = self
                .accept_event
                .wait_while(state, |state| state.requests.is_empty() && !state.closed)
                .unwrap();
            if state.closed {
                return Err(103.into());
            }
            while let Some(request) = state.requests.pop_front() {
                if Some(request.destination_endpoint()) == state.local {
                    let socket = self.proxy.socket(self.kind, self.protocol);
                    let remote = request.source_endpoint();
                    {
                        let mut child = socket.state.lock().unwrap();
                        child.connected = true;
                        child.remote = Some(remote);
                        let local = socket.local(&mut child, true);
                        self.proxy
                            .send_packet(19, local, remote, self.protocol, &[])?;
                    }
                    state.children.push(socket.clone());
                    return Ok((socket, remote));
                }
            }
        }
    }
    fn incoming_connect(&self, routing: Routing) {
        let mut state = self.state.lock().unwrap();
        state.requests.push_back(routing);
        state.connect_signal = true;
        self.connect_event.notify_one();
        self.accept_event.notify_one();
        state.waiters.notify();
    }
    fn incoming_response(&self) {
        let mut state = self.state.lock().unwrap();
        if state.connecting {
            state.connecting = false;
            state.errors.push_back(111);
        }
    }
    fn incoming_data(&self, routing: Routing, bytes: &[u8]) {
        let mut state = self.state.lock().unwrap();
        if !state.closed
            && (state.broadcast || routing.destination != (self.proxy.ip | !self.proxy.mask))
        {
            state.received.push_back(Received {
                routing,
                bytes: bytes.to_vec(),
            });
            self.receive_event.notify_one();
            state.waiters.notify();
        }
    }
    pub fn receive_from(
        &self,
        buffer: &mut [u8],
        flags: i32,
        remote: &mut SocketAddr,
    ) -> BsdResult<usize> {
        let mut state = self.state.lock().unwrap();
        if !state.connected && self.protocol == 6 {
            return Err(104.into());
        }
        if state.received.is_empty() {
            if state.read_shutdown {
                return Ok(0);
            }
            if !state.blocking {
                return Err(11.into());
            }
            let timeout = state.receive_timeout;
            if timeout < -1 {
                return Err(BsdError::Unsupported("LDN negative receive wait timeout"));
            }
            let idle = |state: &mut SocketState| {
                state.received.is_empty() && !state.read_shutdown && !state.closed
            };
            if timeout <= 0 {
                state = self.receive_event.wait_while(state, idle).unwrap();
            } else {
                state = self
                    .receive_event
                    .wait_timeout_while(state, Duration::from_millis(timeout as u64), idle)
                    .unwrap()
                    .0;
            }
            if state.closed {
                return Err(103.into());
            }
            if !state.connected && self.protocol == 6 {
                return Err(104.into());
            }
            if state.received.is_empty() {
                return if state.read_shutdown {
                    Ok(0)
                } else {
                    Err(110.into())
                };
            }
        }
        let packet = state.received.front_mut().unwrap();
        *remote = packet.routing.source_endpoint();
        let count = buffer.len().min(packet.bytes.len());
        buffer[..count].copy_from_slice(&packet.bytes[..count]);
        if packet.bytes.len() > buffer.len() {
            if self.protocol == 17 {
                if flags & 2 == 0 {
                    state.received.pop_front();
                }
                return Err(90.into());
            }
            packet.bytes = packet.bytes[count..].to_vec(); // TCP partial reads consume even with Peek.
        } else if flags & 2 == 0 {
            state.received.pop_front();
        }
        Ok(count)
    }
    pub fn receive(&self, buffer: &mut [u8], flags: i32) -> BsdResult<usize> {
        self.receive_from(buffer, flags, &mut (Ipv4Addr::UNSPECIFIED, 0).into())
    }
    pub fn send(&self, buffer: &[u8], flags: i32) -> BsdResult<usize> {
        let remote = {
            let state = self.state.lock().unwrap();
            if !state.connected {
                return Err(crate::network::sockets::errno(std::io::Error::last_os_error()).into());
            }
            state
                .remote
                .ok_or(BsdError::Unsupported("LDN remote endpoint is null"))?
        };
        self.send_to(buffer, flags, remote)
    }
    pub fn send_to(&self, buffer: &[u8], _flags: i32, remote: SocketAddr) -> BsdResult<usize> {
        let mut state = self.state.lock().unwrap();
        if !state.connected && self.protocol == 6 {
            return Err(104.into());
        }
        let local = self.local(&mut state, false);
        self.proxy
            .send_packet(20, local, remote, self.protocol, buffer)?;
        Ok(buffer.len())
    }
    pub fn available(&self) -> BsdResult<i32> {
        Ok(self
            .state
            .lock()
            .unwrap()
            .received
            .iter()
            .fold(0i32, |total, packet| {
                total.wrapping_add(packet.bytes.len() as i32)
            }))
    }
    pub fn readable(&self) -> bool {
        let state = self.state.lock().unwrap();
        if state.listening {
            !state.requests.is_empty()
        } else {
            state.read_shutdown || !state.received.is_empty()
        }
    }
    pub fn writable(&self) -> bool {
        self.state.lock().unwrap().connected || self.protocol == 17
    }
    /// Notifies `poller` when this socket's readiness may have changed or it closes.
    pub(in crate::network) fn add_waiter(&self, poller: &Arc<Poller>) {
        self.state.lock().unwrap().waiters.add(poller);
    }
    pub fn get_option(&self, level: i32, option: i32, buffer: &mut [u8]) -> BsdResult<()> {
        if level != 65535 {
            return Err(BsdError::Unsupported("LDN non-socket option level"));
        }
        let option = if option == 0x200 { 4 } else { option };
        let state = self.state.lock().unwrap();
        let value = state.options.get(&option).ok_or(BsdError::Unsupported(
            "LDN socket option is not implemented",
        ))?;
        let count = buffer.len().min(4);
        buffer[..count].copy_from_slice(&value.to_le_bytes()[..count]);
        Ok(())
    }
    pub fn set_option(&self, level: i32, option: i32, buffer: &[u8]) -> BsdResult<()> {
        if option == 0x80 {
            return Ok(());
        } // Proxy sockets ignore the linger option.
        if level != 65535 {
            return Err(BsdError::Unsupported("LDN non-socket option level"));
        }
        let value = i32::from_le_bytes(
            buffer
                .get(..4)
                .ok_or(BsdError::Unsupported("truncated LDN socket option"))?
                .try_into()
                .unwrap(),
        );
        let option = if option == 0x200 { 4 } else { option };
        let mut state = self.state.lock().unwrap();
        if option == 0x1006 {
            state.receive_timeout = value;
        } else if option == 0x20 {
            state.broadcast = value != 0;
        }
        state.options.insert(option, value);
        Ok(())
    }
    pub fn shutdown(&self, how: Shutdown) -> BsdResult<()> {
        if matches!(how, Shutdown::Read | Shutdown::Both) {
            let mut state = self.state.lock().unwrap();
            state.read_shutdown = true;
            self.receive_event.notify_one();
            state.waiters.notify();
        }
        Ok(())
    }
    pub fn disconnect(&self) -> BsdResult<()> {
        let mut state = self.state.lock().unwrap();
        if state.connected {
            state.remote = None;
            state.connected = false;
            return Err(BsdError::Unsupported(
                "LDN EndConnection dereferences the cleared remote endpoint",
            ));
        }
        Ok(())
    }
    pub fn close(&self) -> BsdResult<()> {
        {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            state.connected = false;
            state.remote = None;
            self.connect_event.notify_one();
            self.accept_event.notify_one();
            self.receive_event.notify_one();
            state.waiters.notify();
        }
        self.proxy
            .sockets
            .lock()
            .unwrap()
            .retain(|socket| !std::ptr::eq(socket.as_ptr(), self));
        let children = self.state.lock().unwrap().children.clone();
        for child in children {
            child.close()?;
        }
        self.state.lock().unwrap().listening = false;
        Ok(())
    }
}
