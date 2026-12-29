use super::{DebugTarget, GdbSession, StopNotification, protocol::MAX_PACKET};
use std::{
    io::{self, Read, Write},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
/// Listener, client and protocol state have one owner and are joined at shutdown.
pub struct GdbServer {
    stop: Arc<AtomicBool>,
    socket: Arc<Mutex<Option<TcpStream>>>,
    stops: SyncSender<StopNotification>,
    worker: Option<JoinHandle<io::Result<()>>>,
}
impl GdbServer {
    pub fn bind(address: SocketAddr, target: Arc<dyn DebugTarget>) -> io::Result<Self> {
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let socket = Arc::new(Mutex::new(None));
        let (stops, receiver) = mpsc::sync_channel(8);
        let worker_stop = stop.clone();
        let worker_socket = socket.clone();
        let worker = thread::Builder::new()
            .name("GDB.Listener".into())
            .spawn(move || serve(listener, target, worker_stop, worker_socket, receiver))?;
        Ok(Self {
            stop,
            socket,
            stops,
            worker: Some(worker),
        })
    }
    pub fn notify_stop(&self, stop: StopNotification) -> io::Result<()> {
        self.stops
            .try_send(stop)
            .map_err(|error| io::Error::new(io::ErrorKind::WouldBlock, error.to_string()))
    }
    pub fn shutdown(&mut self) -> io::Result<()> {
        self.stop.store(true, Ordering::Release);
        if let Some(socket) = &*self.socket.lock().unwrap() {
            // The peer may already have closed; joining still completes teardown.
            drop(socket.shutdown(Shutdown::Both));
        }
        match self.worker.take() {
            Some(worker) => worker
                .join()
                .map_err(|_| io::Error::other("GDB listener panicked"))?,
            None => Ok(()),
        }
    }
}
impl Drop for GdbServer {
    fn drop(&mut self) {
        // Explicit shutdown returns errors; Drop remains best effort.
        drop(self.shutdown());
    }
}
fn serve(
    listener: TcpListener,
    target: Arc<dyn DebugTarget>,
    stop: Arc<AtomicBool>,
    socket: Arc<Mutex<Option<TcpStream>>>,
    receiver: Receiver<StopNotification>,
) -> io::Result<()> {
    let mut session = GdbSession::new(target.clone());
    while !stop.load(Ordering::Acquire) {
        let mut client = match listener.accept() {
            Ok((client, _)) => client,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                // A stop with no client keeps the guest stopped; the next
                // client's `?` request reports it.
                while let Ok(notification) = receiver.try_recv() {
                    session.hold_stop(notification);
                }
                thread::sleep(Duration::from_millis(10));
                continue;
            }
            Err(error) => return Err(error),
        };
        if !wait_for_guest_threads(&*target, &stop) {
            continue;
        }
        client.set_nodelay(true)?;
        client.set_read_timeout(Some(Duration::from_millis(20)))?;
        client.set_write_timeout(Some(Duration::from_secs(2)))?;
        *socket.lock().unwrap() = Some(client.try_clone()?);
        let result = connection(&mut client, &mut session, &stop, &receiver);
        *socket.lock().unwrap() = None;
        if stop.load(Ordering::Acquire) {
            break;
        }
        // Failures that end one client leave the listener accepting others.
        if let Err(error) = session.release() {
            log::warn!(target: "GdbStub", "Releasing the departed GDB client failed: {error}");
        }
        if let Err(error) = result
            && !matches!(
                error.kind(),
                io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::TimedOut
            )
        {
            log::warn!(target: "GdbStub", "GDB client ended by a request failure: {error}");
        }
    }
    session.disconnect()
}
/// Whether the guest has threads to debug, waiting up to five seconds for an
/// application that is still starting.
fn wait_for_guest_threads(target: &dyn DebugTarget, stop: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match target.threads() {
            Ok(threads) if !threads.is_empty() => return true,
            Ok(_) if Instant::now() < deadline && !stop.load(Ordering::Acquire) => {
                thread::sleep(Duration::from_millis(10));
            }
            Ok(_) => return false,
            Err(error) => {
                log::warn!(target: "GdbStub", "GDB client refused: guest threads unavailable: {error}");
                return false;
            }
        }
    }
}
fn connection(
    client: &mut TcpStream,
    session: &mut GdbSession,
    stop: &AtomicBool,
    receiver: &Receiver<StopNotification>,
) -> io::Result<()> {
    let mut parser = PacketParser::default();
    let mut bytes = [0; 4096];
    while !stop.load(Ordering::Acquire) {
        while let Ok(notification) = receiver.try_recv() {
            if let Some(reply) = session.notify_stop(notification) {
                send_packet(client, &reply)?;
            }
        }
        let count = match client.read(&mut bytes) {
            Ok(0) => return Ok(()),
            Ok(count) => count,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(error) => return Err(error),
        };
        for &byte in &bytes[..count] {
            match parser.push(byte) {
                Some(Packet::Interrupt) => send_packet(client, &session.interrupt()?)?,
                Some(Packet::Bad) => client.write_all(b"-")?,
                Some(Packet::Command(command)) => {
                    client.write_all(b"+")?;
                    let reply = session.process(&command);
                    for payload in reply.packets {
                        send_packet(client, &payload)?;
                    }
                    if reply.detach {
                        return Ok(());
                    }
                }
                None => {}
            }
        }
    }
    Ok(())
}
fn send_packet(client: &mut TcpStream, payload: &str) -> io::Result<()> {
    let mut wire = Vec::with_capacity(payload.len() + 4);
    wire.push(b'$');
    let mut checksum = 0u8;
    for character in payload.chars() {
        let byte = u8::try_from(u32::from(character))
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-byte GDB payload"))?;
        if matches!(byte, b'$' | b'#' | b'}' | b'*') {
            wire.push(b'}');
            wire.push(byte ^ 0x20);
            checksum = checksum.wrapping_add(b'}').wrapping_add(byte ^ 0x20);
        } else {
            wire.push(byte);
            checksum = checksum.wrapping_add(byte);
        }
    }
    wire.extend_from_slice(format!("#{checksum:02x}").as_bytes());
    client.write_all(&wire)
}
enum Packet {
    Command(String),
    Interrupt,
    Bad,
}
#[derive(Default)]
struct PacketParser {
    active: bool,
    data: Vec<u8>,
    checksum: u8,
    trailer: Option<Vec<u8>>,
    overflow: bool,
}
impl PacketParser {
    fn push(&mut self, byte: u8) -> Option<Packet> {
        if let Some(trailer) = &mut self.trailer {
            trailer.push(byte);
            if trailer.len() != 2 {
                return None;
            }
            let expected = std::str::from_utf8(trailer)
                .ok()
                .and_then(|s| u8::from_str_radix(s, 16).ok());
            let data = std::mem::take(&mut self.data);
            let checksum = self.checksum;
            let overflow = self.overflow;
            *self = Self::default();
            return Some(if expected != Some(checksum) || overflow {
                Packet::Bad
            } else {
                match String::from_utf8(data) {
                    Ok(command) => Packet::Command(command),
                    Err(_) => Packet::Bad,
                }
            });
        }
        if byte == b'$' {
            self.active = true;
            self.data.clear();
            self.checksum = 0;
            self.overflow = false;
            return None;
        }
        if !self.active {
            return (byte == 3).then_some(Packet::Interrupt);
        }
        if byte == b'#' {
            self.trailer = Some(Vec::with_capacity(2));
            return None;
        }
        self.checksum = self.checksum.wrapping_add(byte);
        if self.data.len() < MAX_PACKET {
            self.data.push(byte);
        } else {
            self.overflow = true;
        }
        None
    }
}
