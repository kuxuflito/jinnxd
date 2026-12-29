//! Pending master TCP connection and asynchronous send/receive ownership.
use super::{HostFaultSlot, ryu_protocol::Decoder};
use jinnxd_ipc::ServiceFault;
use polling::{Event, Events, Poller};
use socket2::{Domain, Protocol, Socket, Type};
use std::{
    collections::VecDeque,
    io::{self, Read, Write},
    net::{Shutdown, SocketAddr, TcpStream},
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

/// Retains the socket until this worker removes its readiness registration.
pub(super) struct SocketReady {
    poller: Poller,
    socket: Arc<TcpStream>,
    events: Events,
}
impl SocketReady {
    pub(super) fn new(socket: Arc<TcpStream>) -> io::Result<Self> {
        let poller = Poller::new()?;
        // The registration is removed before the retained socket is dropped.
        unsafe {
            poller.add(&*socket, Event::none(0))?;
        }
        Ok(Self {
            poller,
            socket,
            events: Events::new(),
        })
    }
    pub(super) fn wait(&mut self, event: Event) -> io::Result<()> {
        self.poller.modify(&*self.socket, event)?;
        self.events.clear();
        match self
            .poller
            .wait(&mut self.events, Some(Duration::from_millis(100)))
        {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(()),
            result => result.map(|_| ()),
        }
    }
}
impl Drop for SocketReady {
    fn drop(&mut self) {
        let _ = self.poller.delete(&*self.socket);
    }
}

// Yield periodically while I/O remains ready, without imposing a timed delay.
pub(super) const IO_BUDGET: usize = 64;

pub(super) type PacketHandler = Arc<dyn Fn(u8, &[u8]) -> Result<(), ServiceFault> + Send + Sync>;
/// Selects the text and level of connection-event logs.
#[derive(Clone, Copy)]
pub(super) enum LinkKind {
    /// Master connection (network log target).
    Master,
    /// Peer proxy connection (info level).
    Proxy,
}
pub(super) struct TcpLink {
    target: SocketAddr,
    kind: LinkKind,
    /// Random GUID used to identify this connection in logs.
    id: String,
    state: Mutex<State>,
    decoder: Mutex<Decoder>,
    packet: PacketHandler,
    connected: Arc<dyn Fn() + Send + Sync>,
    disconnected: Arc<dyn Fn() + Send + Sync>,
    error: Arc<dyn Fn() + Send + Sync>,
    cancelled: AtomicBool,
    receive_worker: Mutex<Option<JoinHandle<()>>>,
    send_worker: Mutex<Option<JoinHandle<()>>>,
    send_ready: Condvar,
    /// Receives the first terminal callback fault, which the session consumes.
    faults: Arc<HostFaultSlot>,
}

struct State {
    socket: Option<Arc<TcpStream>>,
    connecting: bool,
    connected: bool,
    send: VecDeque<Vec<u8>>,
    offset: usize,
}
impl TcpLink {
    pub(super) fn new(
        target: SocketAddr,
        kind: LinkKind,
        packet: PacketHandler,
        connected: Arc<dyn Fn() + Send + Sync>,
        disconnected: Arc<dyn Fn() + Send + Sync>,
        error: Arc<dyn Fn() + Send + Sync>,
        faults: Arc<HostFaultSlot>,
    ) -> Arc<Self> {
        Arc::new(Self {
            target,
            kind,
            id: guid(),
            packet,
            connected,
            disconnected,
            error,
            faults,
            state: Mutex::new(State {
                socket: None,
                connecting: false,
                connected: false,
                send: VecDeque::new(),
                offset: 0,
            }),
            decoder: Mutex::new(Decoder::default()),
            cancelled: AtomicBool::new(false),
            receive_worker: Mutex::new(None),
            send_worker: Mutex::new(None),
            send_ready: Condvar::new(),
        })
    }
    pub(super) fn is_connected(&self) -> bool {
        self.state.lock().unwrap().connected
    }
    pub(super) fn connect(self: &Arc<Self>) -> bool {
        {
            let state = self.state.lock().unwrap();
            if state.connected || state.connecting {
                return false;
            }
        }
        // Disconnect I/O without waiting for a packet callback.
        self.receive_worker.lock().unwrap().take();
        self.send_worker.lock().unwrap().take();
        {
            let mut state = self.state.lock().unwrap();
            if state.connected || state.connecting {
                return false;
            }
            let socket = match Socket::new(
                Domain::for_address(self.target),
                Type::STREAM,
                Some(Protocol::TCP),
            ) {
                Ok(socket) => socket,
                Err(error) => {
                    drop(state);
                    self.socket_error(&error);
                    return false;
                }
            };
            if let Err(error) = socket
                .set_nonblocking(true)
                .and_then(|()| socket.set_tcp_nodelay(true))
            {
                drop(state);
                self.socket_error(&error);
                return false;
            }
            let pending = match socket.connect(&self.target.into()) {
                Ok(()) => false,
                Err(error) if matches!(error.raw_os_error(), Some(115 | 10035)) => true,
                Err(error) => {
                    drop(state);
                    self.socket_error(&error);
                    return false;
                }
            };
            state.socket = Some(Arc::new(socket.into()));
            state.connecting = pending;
            // Publish the connected state before its callback, including immediate connects.
            state.connected = !pending;
        }
        self.cancelled.store(false, Ordering::SeqCst);
        let socket = self.state.lock().unwrap().socket.as_ref().unwrap().clone();
        let (mut receive_ready, send_ready) = match SocketReady::new(socket.clone())
            .and_then(|receive| SocketReady::new(socket.clone()).map(|send| (receive, send)))
        {
            Ok(readiness) => readiness,
            Err(error) => {
                self.socket_error(&error);
                self.disconnect();
                return false;
            }
        };
        let connection = Arc::downgrade(&socket);
        let sender_connection = connection.clone();
        let weak = Arc::downgrade(self);
        let worker = thread::spawn(move || {
            let mut notified = false;
            let mut bytes = [0; 8192];
            let mut productive = 0;
            loop {
                let Some(link) = weak.upgrade() else {
                    return;
                };
                if link.cancelled.load(Ordering::SeqCst) {
                    return;
                }
                let Some(socket) = link.state.lock().unwrap().socket.clone() else {
                    return;
                };
                if !std::ptr::eq(Arc::as_ptr(&socket), connection.as_ptr()) {
                    return;
                }
                if !link.is_connected() {
                    match socket.take_error() {
                        Ok(Some(error)) => {
                            link.socket_error(&error);
                            link.disconnect();
                            return;
                        }
                        Err(error) => {
                            link.socket_error(&error);
                            link.disconnect();
                            return;
                        }
                        Ok(None) => {}
                    }
                    if socket.peer_addr().is_err() {
                        drop(link);
                        if let Err(error) = receive_ready.wait(Event::writable(0)) {
                            if let Some(link) = weak.upgrade() {
                                link.socket_error(&error);
                                link.disconnect();
                            }
                            return;
                        }
                        continue;
                    }
                    let mut state = link.state.lock().unwrap();
                    state.connecting = false;
                    state.connected = true;
                }
                if !notified {
                    link.log(format_args!("connected a new session with Id {}", link.id));
                    (link.connected)();
                    notified = true;
                }
                let read = (&*socket).read(&mut bytes);
                drop(socket);
                match read {
                    Ok(0) => {
                        link.disconnect();
                        return;
                    }
                    Ok(count) => {
                        let outcome = link
                            .decoder
                            .lock()
                            .unwrap()
                            .read(&bytes[..count], |kind, data| (link.packet)(kind, data));
                        if let Err(fault) = outcome {
                            link.faults.record(Arc::new(fault));
                            return; // A callback fault terminates reception without a disconnect notification.
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        drop(link);
                        if let Err(error) = receive_ready.wait(Event::readable(0)) {
                            if let Some(link) = weak.upgrade() {
                                link.socket_error(&error);
                                link.disconnect();
                            }
                            return;
                        }
                        productive = 0;
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        link.socket_error(&error);
                        link.disconnect();
                        return;
                    }
                }
                drop(link);
                productive += 1;
                if productive == IO_BUDGET {
                    thread::yield_now();
                    productive = 0;
                }
            }
        });
        *self.receive_worker.lock().unwrap() = Some(worker);
        self.start_sender(sender_connection, send_ready);
        true
    }
    fn start_sender(self: &Arc<Self>, connection: Weak<TcpStream>, mut readiness: SocketReady) {
        let owner = Arc::downgrade(self);
        let worker = thread::spawn(move || {
            let mut productive = 0;
            loop {
                let Some(link) = owner.upgrade() else {
                    return;
                };
                let mut state = link.state.lock().unwrap();
                if link.cancelled.load(Ordering::SeqCst)
                    || state.socket.as_ref().is_none_or(|socket| {
                        !std::ptr::eq(Arc::as_ptr(socket), connection.as_ptr())
                    })
                {
                    return;
                }
                if !state.connected || state.send.is_empty() {
                    // Bound the retained owner while idle; sends wake this wait immediately.
                    drop(
                        link.send_ready
                            .wait_timeout(state, Duration::from_millis(100))
                            .unwrap(),
                    );
                    drop(link);
                    continue;
                }
                let socket = state.socket.as_ref().unwrap().clone();
                let packet = state.send.front().unwrap();
                let written = (&*socket).write(&packet[state.offset..]);
                drop(socket);
                let blocked = written
                    .as_ref()
                    .is_err_and(|error| error.kind() == io::ErrorKind::WouldBlock);
                let error = match written {
                    Ok(0) => {
                        drop(state);
                        link.disconnect();
                        return;
                    }
                    Ok(count) => {
                        state.offset += count;
                        if state.offset == state.send.front().unwrap().len() {
                            state.send.pop_front();
                            state.offset = 0;
                        }
                        None
                    }
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) =>
                    {
                        None
                    }
                    Err(error) => Some(error),
                };
                drop(state);
                if let Some(error) = error {
                    link.socket_error(&error);
                    link.disconnect();
                    return;
                }
                drop(link);
                if blocked {
                    if let Err(error) = readiness.wait(Event::writable(0)) {
                        if let Some(link) = owner.upgrade() {
                            link.socket_error(&error);
                            link.disconnect();
                        }
                        return;
                    }
                    productive = 0;
                } else {
                    productive += 1;
                    if productive == IO_BUDGET {
                        thread::yield_now();
                        productive = 0;
                    }
                }
            }
        });
        *self.send_worker.lock().unwrap() = Some(worker);
    }
    fn socket_error(&self, error: &io::Error) {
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
            self.log(format_args!(
                "caught an error with code {}",
                super::socket_error_name(error)
            ));
            (self.error)();
        }
    }
    /// Log connection events with the target selected by the link kind.
    fn log(&self, event: std::fmt::Arguments<'_>) {
        match self.kind {
            LinkKind::Master => {
                log::info!(target: "NetLog::Msg::ServiceLdn", "LDN TCP client {event}")
            }
            LinkKind::Proxy => {
                log::info!(target: "Msg::ServiceLdn", "Proxy TCP client {event}")
            }
        }
    }
    pub(super) fn send(&self, bytes: Vec<u8>) -> bool {
        let mut state = self.state.lock().unwrap();
        if !state.connected || bytes.is_empty() {
            return false;
        }
        state.send.push_back(bytes);
        self.send_ready.notify_one();
        true
    }
    pub(super) fn disconnect(&self) {
        let (socket, connected) = {
            let mut state = self.state.lock().unwrap();
            let socket = state.socket.take();
            let connected = state.connected || state.connecting;
            state.connected = false;
            state.connecting = false;
            state.send.clear();
            state.offset = 0;
            (socket, connected)
        };
        self.send_ready.notify_all();
        if let Some(socket) = socket {
            let _ = socket.shutdown(Shutdown::Both);
        }
        if connected {
            self.log(format_args!("disconnected a session with Id {}", self.id));
            (self.disconnected)();
        }
    }
    pub(super) fn dispose(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.disconnect();
        self.receive_worker.lock().unwrap().take();
        self.send_worker.lock().unwrap().take();
    }
}

/// A random GUID formatted as five lowercase hexadecimal groups.
fn guid() -> String {
    let mut bytes = [0u8; 16];
    // A failed draw keeps a zero GUID; it only names the connection in the log.
    let _ = getrandom::getrandom(&mut bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{net::TcpListener, sync::mpsc, time::Instant};

    #[test]
    fn stream_dispose_closes_socket_without_joining_callback() {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let (entered, received) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let blocked = Arc::new(Mutex::new(blocked));
        let peer = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .write_all(&super::super::ryu_protocol::encode(123, &[]))
                .unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut byte = [0];
            assert_eq!(socket.read(&mut byte).unwrap(), 0);
        });
        let link = TcpLink::new(
            address,
            LinkKind::Master,
            Arc::new(move |_, _| {
                entered.send(()).unwrap();
                blocked
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap();
                Ok(())
            }),
            Arc::new(|| {}),
            Arc::new(|| {}),
            Arc::new(|| {}),
            Arc::default(),
        );
        assert!(link.connect());
        received.recv_timeout(Duration::from_secs(2)).unwrap();
        let started = Instant::now();
        link.dispose();
        assert!(started.elapsed() < Duration::from_secs(1));
        peer.join().unwrap();
        release.send(()).unwrap();
    }
    #[test]
    fn stream_packets_and_large_receive_progress_in_order() {
        const PACKETS: usize = 256;
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let (connected, ready) = mpsc::channel();
        let (delivered, received) = mpsc::channel();
        let (finished, completed) = mpsc::channel();
        let peer = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let writer = socket.try_clone().unwrap();
            let writer = thread::spawn(move || -> io::Result<()> {
                let mut writer = writer;
                for index in 0..PACKETS {
                    let payload = vec![index as u8; 8192];
                    writer.write_all(&super::super::ryu_protocol::encode(123, &payload))?;
                }
                Ok(())
            });
            let mut bytes = vec![0; PACKETS * 32];
            let read = socket.read_exact(&mut bytes);
            if read.is_ok() {
                for (index, bytes) in bytes.chunks_exact(32).enumerate() {
                    assert_eq!(bytes, &[index as u8; 32]);
                }
                finished.send(()).unwrap();
            }
            (read, writer.join().unwrap())
        });
        let link = TcpLink::new(
            address,
            LinkKind::Master,
            Arc::new(move |kind, bytes| {
                assert_eq!(kind, 123);
                assert_eq!(bytes.len(), 8192);
                assert!(bytes.iter().all(|&byte| byte == bytes[0]));
                delivered.send(bytes[0]).unwrap();
                Ok(())
            }),
            Arc::new(move || {
                connected.send(()).unwrap();
            }),
            Arc::new(|| {}),
            Arc::new(|| {}),
            Arc::default(),
        );
        assert!(link.connect());
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        for index in 0..PACKETS {
            assert!(link.send(vec![index as u8; 32]));
        }
        // The old productive-I/O throttle requires at least 2.55 seconds per direction.
        let deadline = Instant::now() + Duration::from_secs(2);
        let sent = completed.recv_timeout(deadline.saturating_duration_since(Instant::now()));
        let outcome = (0..PACKETS).try_for_each(|index| {
            received
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map(|actual| assert_eq!(actual, index as u8))
        });
        link.dispose();
        let (read, written) = peer.join().unwrap();
        assert!(sent.is_ok(), "queued sends stalled: {sent:?}");
        assert!(outcome.is_ok(), "productive reads stalled: {outcome:?}");
        assert!(read.is_ok());
        assert!(written.is_ok());
    }
    #[test]
    fn idle_workers_release_socket_after_last_link_drop() {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let (connected, ready) = mpsc::channel();
        let peer = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert_eq!(socket.read(&mut [0]).unwrap(), 0);
        });
        let link = TcpLink::new(
            address,
            LinkKind::Master,
            Arc::new(|_, _| Ok(())),
            Arc::new(move || {
                connected.send(()).unwrap();
            }),
            Arc::new(|| {}),
            Arc::new(|| {}),
            Arc::default(),
        );
        assert!(link.connect());
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        drop(link);
        peer.join().unwrap();
    }

    #[test]
    fn blocked_partial_send_is_closed_by_dispose() {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let (connected, ready) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let peer = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            blocked.recv_timeout(Duration::from_secs(3)).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut received = Vec::new();
            socket.read_to_end(&mut received).unwrap();
            received
        });
        let link = TcpLink::new(
            address,
            LinkKind::Master,
            Arc::new(|_, _| Ok(())),
            Arc::new(move || {
                connected.send(()).unwrap();
            }),
            Arc::new(|| {}),
            Arc::new(|| {}),
            Arc::default(),
        );
        assert!(link.connect());
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        socket2::SockRef::from(&**link.state.lock().unwrap().socket.as_ref().unwrap())
            .set_send_buffer_size(4096)
            .unwrap();
        assert!(link.send(vec![7; 8 * 1024 * 1024]));
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let state = link.state.lock().unwrap();
            if state.offset > 0 {
                break;
            }
            drop(state);
            assert!(
                Instant::now() < deadline,
                "write did not make partial progress"
            );
            thread::yield_now();
        }
        link.dispose();
        release.send(()).unwrap();
        let received = peer.join().unwrap();
        assert!(!received.is_empty());
        assert!(received.len() < 8 * 1024 * 1024);
        assert!(received.iter().all(|&byte| byte == 7));
        assert!(!link.send(vec![8]));
    }

    fn connected_link(address: SocketAddr, packet: PacketHandler) -> Arc<TcpLink> {
        let (connected, ready) = mpsc::channel();
        let link = TcpLink::new(
            address,
            LinkKind::Master,
            packet,
            Arc::new(move || {
                let _ = connected.send(());
            }),
            Arc::new(|| {}),
            Arc::new(|| {}),
            Arc::default(),
        );
        assert!(link.connect());
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        link
    }

    #[test]
    fn partial_sends_wait_for_writable_and_keep_order() {
        const PACKETS: usize = 1024;
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        // Small buffers on both ends make the prefix block the writer about a
        // hundred times; a wait that missed its wakeup would cost 100 ms each.
        socket2::SockRef::from(&listener)
            .set_recv_buffer_size(4096)
            .unwrap();
        let address = listener.local_addr().unwrap();
        let peer = thread::spawn(move || listener.accept().unwrap().0);
        let link = connected_link(address, Arc::new(|_, _| Ok(())));
        let mut socket = peer.join().unwrap();
        socket2::SockRef::from(&**link.state.lock().unwrap().socket.as_ref().unwrap())
            .set_send_buffer_size(4096)
            .unwrap();
        let prefix: Vec<_> = (0..1024 * 1024).map(|index| (index % 251) as u8).collect();
        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(link.send(prefix.clone()));
        for index in 0..PACKETS {
            assert!(link.send(vec![index as u8; 32]));
        }
        let mut received = vec![0; prefix.len() + PACKETS * 32];
        let outcome = super::super::test_peer::read_by(&mut socket, &mut received, deadline);
        link.dispose();
        assert!(outcome.is_ok(), "blocked sends stalled: {outcome:?}");
        assert_eq!(received[..prefix.len()], prefix);
        for (index, bytes) in received[prefix.len()..].chunks_exact(32).enumerate() {
            assert_eq!(bytes, &[index as u8; 32]);
        }
    }

    #[test]
    fn idle_receive_wakes_on_readable_readiness_for_each_round_trip() {
        const ROUND_TRIPS: usize = 64;
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let peer = thread::spawn(move || -> io::Result<()> {
            let (mut socket, _) = listener.accept()?;
            socket.set_read_timeout(Some(Duration::from_secs(5)))?;
            let mut packet = [0; 13];
            for _ in 0..ROUND_TRIPS {
                socket.read_exact(&mut packet)?;
                socket.write_all(&packet)?;
            }
            Ok(())
        });
        let (delivered, received) = mpsc::channel();
        let link = connected_link(
            address,
            Arc::new(move |kind, bytes| {
                let _ = delivered.send((kind, bytes.to_vec()));
                Ok(())
            }),
        );
        // Every echo arrives after the receive worker found the socket empty and
        // began waiting, so a missed wakeup costs the 100 ms readiness timeout.
        let deadline = Instant::now() + Duration::from_secs(3);
        let outcome = (0..ROUND_TRIPS).try_for_each(|index| {
            assert!(link.send(super::super::ryu_protocol::encode(123, &[index as u8])));
            received
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map(|packet| assert_eq!(packet, (123, vec![index as u8])))
        });
        link.dispose();
        let echoed = peer.join().unwrap();
        assert!(outcome.is_ok(), "round trips stalled: {outcome:?}");
        assert!(echoed.is_ok());
    }
}
