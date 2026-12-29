//! Locally hosted Ryu proxy authentication, routing and port-map lifetime.
use super::{
    native,
    ryu_nat::{self, NatDevice, NatError, PortMapping},
    ryu_protocol::{Decoder, encode, fixed},
    ryu_stream::{IO_BUDGET, SocketReady},
};
use jinnxd_ipc::ServiceFault;
use polling::Event;
use std::{
    io::{self, Read, Write},
    net::{IpAddr, Ipv4Addr, Shutdown, TcpListener, TcpStream},
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

type MasterSend = Arc<dyn Fn(Vec<u8>) -> bool + Send + Sync>;
pub(super) struct HostedProxy {
    pub(super) private_port: u16,
    master: MasterSend,
    state: Mutex<State>,
    token_changed: Condvar,
    disposed: AtomicBool,
    lease: Arc<(Mutex<bool>, Condvar)>,
    mapping: Mutex<Option<(Arc<NatDevice>, PortMapping)>>,
}

#[cfg(test)]
#[path = "ryu_hosted_tests.rs"]
mod tests;
struct State {
    listener: Option<Arc<TcpListener>>,
    sessions: Vec<Arc<Peer>>,
    players: Vec<Arc<Peer>>,
    tokens: Vec<[u8; 40]>,
    token_signal: bool,
    broadcast: u32,
    public_port: u16,
}
struct Peer {
    parent: Weak<HostedProxy>,
    remote: IpAddr,
    socket: Mutex<Option<Arc<TcpStream>>>,
    virtual_ip: AtomicU32,
    master_closed: AtomicBool,
    queued: Mutex<std::collections::VecDeque<Vec<u8>>>,
    send_ready: Condvar,
}
impl HostedProxy {
    pub(super) fn new(private_port: u16, master: MasterSend) -> Arc<Self> {
        Arc::new(Self {
            private_port,
            master,
            state: Mutex::new(State {
                listener: None,
                sessions: Vec::new(),
                players: Vec::new(),
                tokens: Vec::new(),
                token_signal: false,
                broadcast: 0,
                public_port: 0,
            }),
            token_changed: Condvar::new(),
            disposed: AtomicBool::new(false),
            lease: Arc::new((Mutex::new(false), Condvar::new())),
            mapping: Mutex::new(None),
        })
    }
    pub(super) fn start(self: &Arc<Self>) -> io::Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.listener.is_some() {
            return Ok(());
        }
        let socket = socket2::Socket::new(
            socket2::Domain::IPV4,
            socket2::Type::STREAM,
            Some(socket2::Protocol::TCP),
        )?;
        socket
            .bind(&std::net::SocketAddr::from((Ipv4Addr::UNSPECIFIED, self.private_port)).into())?;
        socket.listen(1024)?;
        socket.set_nonblocking(true)?;
        state.listener = Some(Arc::new(socket.into()));
        drop(state);
        let parent = Arc::downgrade(self);
        thread::spawn(move || {
            loop {
                let Some(parent) = parent.upgrade() else {
                    return;
                };
                let listener = parent.state.lock().unwrap().listener.clone();
                let Some(listener) = listener else {
                    return;
                };
                match listener.accept() {
                    Ok((socket, remote)) => {
                        let _ = socket.set_nodelay(true);
                        if socket.set_nonblocking(true).is_ok() {
                            let peer = Arc::new(Peer {
                                parent: Arc::downgrade(&parent),
                                remote: remote.ip(),
                                socket: Mutex::new(Some(Arc::new(socket))),
                                virtual_ip: AtomicU32::new(0),
                                master_closed: AtomicBool::new(false),
                                queued: Mutex::default(),
                                send_ready: Condvar::new(),
                            });
                            parent.state.lock().unwrap().sessions.push(peer.clone());
                            peer.start();
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                    Err(error) => {
                        // These transient socket errors do not reach the error callback.
                        if !matches!(error.raw_os_error(), Some(995 | 10058 | 125))
                            && !matches!(
                                error.kind(),
                                io::ErrorKind::ConnectionAborted
                                    | io::ErrorKind::ConnectionRefused
                                    | io::ErrorKind::ConnectionReset
                                    | io::ErrorKind::BrokenPipe
                            )
                        {
                            log::info!(
                                target: "Msg::ServiceLdn",
                                "Proxy TCP server caught an error with code {}",
                                super::socket_error_name(&error)
                            );
                        }
                        return;
                    }
                }
                drop(listener);
                drop(parent);
                thread::sleep(Duration::from_millis(10));
            }
        });
        Ok(())
    }
    pub(super) fn token(&self, token: [u8; 40]) {
        let mut state = self.state.lock().unwrap();
        state.tokens.push(token);
        state.token_signal = true;
        self.token_changed.notify_one();
    }
    pub(super) fn connection_state(&self, ip: u32, connected: bool) {
        if connected {
            return;
        }
        let peers = {
            let mut state = self.state.lock().unwrap();
            state
                .tokens
                .retain(|token| u32::from_le_bytes(token[..4].try_into().unwrap()) != ip);
            let peers = state
                .players
                .iter()
                .filter(|peer| peer.virtual_ip.load(Ordering::SeqCst) == ip)
                .cloned()
                .collect::<Vec<_>>();
            state
                .players
                .retain(|peer| peer.virtual_ip.load(Ordering::SeqCst) != ip);
            peers
        };
        for peer in peers {
            peer.master_closed.store(true, Ordering::SeqCst);
            peer.close();
        }
    }
    fn authenticate(&self, peer: &Arc<Peer>, config: &[u8; 38]) -> bool {
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut address = [0; 16];
        let family = match peer.remote {
            IpAddr::V4(ip) => {
                address[..4].copy_from_slice(&ip.octets());
                2
            }
            IpAddr::V6(ip) => {
                address.copy_from_slice(&ip.octets());
                23
            }
        };
        let mut state = self.state.lock().unwrap();
        loop {
            let token = state.tokens.iter().position(|token| {
                let token_family = i32::from_le_bytes(token[36..40].try_into().unwrap());
                (token[20..36] == [0; 16] || (token_family == family && token[20..36] == address))
                    && token[4..20] == config[22..38]
            });
            if let Some(index) = token {
                let token = state.tokens.remove(index);
                let ip = u32::from_le_bytes(token[..4].try_into().unwrap());
                peer.virtual_ip.store(ip, Ordering::SeqCst);
                if state.players.is_empty() {
                    state.broadcast = ip | !0xffff0000u32;
                }
                state.players.push(peer.clone());
                let mut bytes = [0; 8];
                bytes[..4].copy_from_slice(&ip.to_le_bytes());
                bytes[4..].copy_from_slice(&0xffff0000u32.to_le_bytes());
                peer.send(encode(17, &bytes));
                return true;
            }
            let wait_started = Instant::now();
            let remaining = deadline.saturating_duration_since(wait_started);
            if !state.token_signal {
                state = self
                    .token_changed
                    .wait_timeout_while(state, remaining, |state| !state.token_signal)
                    .unwrap()
                    .0;
            }
            state.token_signal = false;
            if wait_started >= deadline {
                return false;
            }
        }
    }
    fn packet(&self, peer: &Arc<Peer>, kind: u8, bytes: &[u8]) -> Result<(), ServiceFault> {
        if kind == 4 {
            if !self.authenticate(peer, &fixed::<38>(bytes)?) {
                peer.close();
            }
            return Ok(());
        }
        let required = match kind {
            18 | 19 => 16,
            20 | 21 => 20,
            _ => return Ok(()),
        };
        bytes
            .get(..required)
            .ok_or_else(|| native("truncated hosted proxy packet"))?;
        let ip = peer.virtual_ip.load(Ordering::SeqCst);
        let source = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        if source != 0 && source != ip {
            return Ok(());
        }
        let mut payload = bytes[..if kind == 20 { bytes.len() } else { required }].to_vec();
        if source == 0 {
            payload[..4].copy_from_slice(&ip.to_le_bytes());
        }
        let destination = u32::from_le_bytes(bytes[6..10].try_into().unwrap());
        let state = self.state.lock().unwrap();
        let destination = if destination == 0xc0a800ff {
            state.broadcast
        } else {
            destination
        };
        let packet = encode(kind, &payload);
        if destination == state.broadcast {
            for player in &state.players {
                player.send(packet.clone());
            }
        } else if let Some(player) = state
            .players
            .iter()
            .find(|player| player.virtual_ip.load(Ordering::SeqCst) == destination)
        {
            player.send(packet);
        }
        Ok(())
    }
    fn disconnected(&self, peer: &Peer) {
        let mut state = self.state.lock().unwrap();
        state
            .sessions
            .retain(|session| !std::ptr::eq(&**session, peer));
        if !peer.master_closed.load(Ordering::SeqCst)
            && let Some(index) = state
                .players
                .iter()
                .position(|player| std::ptr::eq(&**player, peer))
        {
            state.players.remove(index);
            let mut bytes = [0; 8];
            bytes[..4].copy_from_slice(&peer.virtual_ip.load(Ordering::SeqCst).to_le_bytes());
            (self.master)(encode(6, &bytes));
        }
    }
    pub(super) fn nat_punch(self: &Arc<Self>) -> Result<u16, NatError> {
        let Some(device) = ryu_nat::discover()? else {
            return Ok(0);
        };
        let mut port = 39990;
        let mut mapping = PortMapping {
            private_port: self.private_port,
            public_port: port,
            lifetime: 60,
        };
        for index in 0..10 {
            mapping = PortMapping {
                private_port: self.private_port,
                public_port: port,
                lifetime: 60,
            };
            match device.add_mapping(&mut mapping) {
                Ok(()) => break,
                Err(NatError::Mapping(_)) => port += 1,
                Err(_) => return Ok(0),
            }
            if index == 9 {
                port = 0;
            }
        }
        self.state.lock().unwrap().public_port = port;
        *self.mapping.lock().unwrap() = Some((device, mapping));
        if port != 0 {
            let parent = Arc::downgrade(self);
            let cancel = self.lease.clone();
            thread::spawn(move || {
                let mut delay = Duration::from_secs(50);
                loop {
                    let stopped = cancel.0.lock().unwrap();
                    let (stopped, _) = cancel
                        .1
                        .wait_timeout_while(stopped, delay, |stopped| !*stopped)
                        .unwrap();
                    if *stopped {
                        return;
                    }
                    drop(stopped);
                    let Some(parent) = parent.upgrade() else {
                        return;
                    };
                    if parent.disposed.load(Ordering::SeqCst) {
                        return;
                    }
                    if let Some((device, mapping)) = &mut *parent.mapping.lock().unwrap() {
                        let _ = device.add_mapping(mapping);
                    }
                    drop(parent);
                    // The first renewal waits 50 seconds; subsequent renewals wait 50 milliseconds.
                    delay = Duration::from_millis(50);
                }
            });
        }
        Ok(port)
    }
    pub(super) fn dispose(&self) {
        let sessions = {
            let mut state = self.state.lock().unwrap();
            state.listener.take();
            state.sessions.clone()
        };
        for session in sessions {
            session.close();
        }
        self.disposed.store(true, Ordering::SeqCst);
        *self.lease.0.lock().unwrap() = true;
        self.lease.1.notify_all();
        let public_port = self.state.lock().unwrap().public_port;
        let device = self
            .mapping
            .lock()
            .unwrap()
            .as_ref()
            .map(|(device, _)| device.clone());
        if let Some(device) = device {
            let mapping = PortMapping {
                private_port: self.private_port,
                public_port,
                lifetime: 60,
            };
            thread::spawn(move || {
                let _ = device.delete_mapping(&mapping);
            });
        }
    }
}
impl Peer {
    fn send(&self, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        let mut queued = self.queued.lock().unwrap();
        if self.socket.lock().unwrap().is_some() {
            queued.push_back(bytes);
            self.send_ready.notify_one();
        }
    }
    fn start(self: &Arc<Self>) {
        let Some(socket) = self.socket.lock().unwrap().clone() else {
            return;
        };
        let (mut readiness, send_ready) = match SocketReady::new(socket.clone())
            .and_then(|receive| SocketReady::new(socket).map(|send| (receive, send)))
        {
            Ok(readiness) => readiness,
            Err(_) => {
                self.close();
                return;
            }
        };
        self.start_sender(send_ready);
        let peer_owner = Arc::downgrade(self);
        thread::spawn(move || {
            let mut decoder = Decoder::default();
            let mut bytes = [0; 8192];
            let mut productive = 0;
            loop {
                let Some(peer) = peer_owner.upgrade() else {
                    return;
                };
                let Some(socket) = peer.socket.lock().unwrap().clone() else {
                    return;
                };
                let read = (&*socket).read(&mut bytes);
                drop(socket);
                match read {
                    Ok(0) => {
                        peer.close();
                        return;
                    }
                    Ok(count) => {
                        let Some(parent) = peer.parent.upgrade() else {
                            peer.close();
                            return;
                        };
                        if decoder
                            .read(&bytes[..count], |kind, data| {
                                parent.packet(&peer, kind, data)
                            })
                            .is_err()
                        {
                            // Hosted sessions catch all protocol/callback exceptions and disconnect.
                            peer.close();
                            return;
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        drop(peer);
                        if readiness.wait(Event::readable(0)).is_err() {
                            if let Some(peer) = peer_owner.upgrade() {
                                peer.close();
                            }
                            return;
                        }
                        productive = 0;
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        peer.close();
                        return;
                    }
                }
                drop(peer);
                productive += 1;
                if productive == IO_BUDGET {
                    thread::yield_now();
                    productive = 0;
                }
            }
        });
    }
    fn start_sender(self: &Arc<Self>, mut readiness: SocketReady) {
        let owner = Arc::downgrade(self);
        thread::spawn(move || {
            let mut pending: Option<(Vec<u8>, usize)> = None;
            let mut productive = 0;
            loop {
                let Some(peer) = owner.upgrade() else {
                    return;
                };
                if pending.is_none() {
                    let mut queued = peer.queued.lock().unwrap();
                    if peer.socket.lock().unwrap().is_none() {
                        return;
                    }
                    pending = queued.pop_front().map(|bytes| (bytes, 0));
                    if pending.is_none() {
                        drop(
                            peer.send_ready
                                .wait_timeout(queued, Duration::from_millis(100))
                                .unwrap(),
                        );
                        drop(peer);
                        continue;
                    }
                }
                let Some(socket) = peer.socket.lock().unwrap().clone() else {
                    return;
                };
                let (bytes, offset) = pending.as_mut().unwrap();
                let written = (&*socket).write(&bytes[*offset..]);
                drop(socket);
                match written {
                    Ok(0) => {
                        peer.close();
                        return;
                    }
                    Ok(count) => {
                        *offset += count;
                        if *offset == bytes.len() {
                            pending = None;
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        drop(peer);
                        if readiness.wait(Event::writable(0)).is_err() {
                            if let Some(peer) = owner.upgrade() {
                                peer.close();
                            }
                            return;
                        }
                        productive = 0;
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        peer.close();
                        return;
                    }
                }
                drop(peer);
                productive += 1;
                if productive == IO_BUDGET {
                    thread::yield_now();
                    productive = 0;
                }
            }
        });
    }
    fn close(&self) {
        let socket = self.socket.lock().unwrap().take();
        self.queued.lock().unwrap().clear();
        self.send_ready.notify_all();
        if let Some(socket) = socket {
            let _ = socket.shutdown(Shutdown::Both);
            if let Some(parent) = self.parent.upgrade() {
                parent.disconnected(self);
            }
        }
    }
}
