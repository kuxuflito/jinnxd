use super::{
    descriptor_wait::{Interest, wait_until},
    error::{BsdError, BsdResult},
    event::EventDescriptor,
    native_socket::NativeSocket,
    socket_owner::SocketOwner,
    ssl_transport::TlsClient,
};
use socket2::{Domain, Protocol, Socket, Type};
use std::{
    mem::MaybeUninit,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicI32, Ordering},
    },
    time::Instant,
};

pub enum Descriptor {
    Socket(SocketOwner),
    Event(EventDescriptor),
}
impl Descriptor {
    pub fn is_closed(&self) -> bool {
        match self {
            Self::Socket(socket) => socket.is_closed(),
            Self::Event(event) => event.is_closed(),
        }
    }
    fn dispose(&self) -> BsdResult<()> {
        match self {
            Self::Socket(socket) => socket.close(),
            Self::Event(event) => {
                event.dispose();
                Ok(())
            }
        }
    }
    pub fn socket(&self) -> BsdResult<&SocketOwner> {
        match self {
            Self::Socket(socket) => Ok(socket),
            Self::Event(_) => Err(9.into()),
        }
    }
}
#[derive(Clone)]
struct DescriptorEntry {
    descriptor: Arc<Descriptor>,
    references: Arc<AtomicI32>,
}
#[derive(Default)]
pub struct BsdContext {
    descriptors: Mutex<Vec<Option<DescriptorEntry>>>,
    tls_client: TlsClient,
}
impl BsdContext {
    pub(super) fn tls_client(&self) -> &TlsClient {
        &self.tls_client
    }
    fn register_locked(
        descriptors: &mut Vec<Option<DescriptorEntry>>,
        descriptor: DescriptorEntry,
    ) -> i32 {
        if let Some(index) = descriptors.iter().position(Option::is_none) {
            descriptors[index] = Some(descriptor);
            index as i32
        } else {
            descriptors.push(Some(descriptor));
            (descriptors.len() - 1) as i32
        }
    }
    fn register(&self, descriptor: Arc<Descriptor>) -> i32 {
        let references = if matches!(descriptor.as_ref(), Descriptor::Event(_)) {
            0
        } else {
            1
        };
        Self::register_locked(
            &mut self.descriptors.lock().unwrap(),
            DescriptorEntry {
                descriptor,
                references: Arc::new(AtomicI32::new(references)),
            },
        )
    }
    pub fn descriptor(&self, fd: i32) -> BsdResult<Arc<Descriptor>> {
        let fd = usize::try_from(fd).map_err(|_| BsdError::Errno(9))?;
        self.descriptors
            .lock()
            .unwrap()
            .get(fd)
            .and_then(|entry| entry.as_ref().map(|entry| entry.descriptor.clone()))
            .ok_or(9.into())
    }
    pub(super) fn first_descriptor_fd(&self, descriptor: &Arc<Descriptor>) -> Option<usize> {
        self.descriptors.lock().unwrap().iter().position(|entry| {
            entry
                .as_ref()
                .is_some_and(|entry| Arc::ptr_eq(&entry.descriptor, descriptor))
        })
    }
    pub fn register_socket(&self, socket: Socket, blocking: bool) -> BsdResult<i32> {
        self.register_socket_descriptor(socket, blocking)
            .map(|(fd, _)| fd)
    }
    pub(super) fn register_socket_descriptor(
        &self,
        socket: Socket,
        blocking: bool,
    ) -> BsdResult<(i32, Arc<Descriptor>)> {
        let descriptor = Arc::new(Descriptor::Socket(SocketOwner::Native(
            NativeSocket::new(socket, blocking).map_err(errno)?,
        )));
        let fd = self.register(descriptor.clone());
        Ok((fd, descriptor))
    }
    pub(super) fn register_owner(&self, socket: SocketOwner) -> i32 {
        self.register(Arc::new(Descriptor::Socket(socket)))
    }
    pub fn register_event(&self, value: u64, flags: u32) -> i32 {
        self.register(Arc::new(Descriptor::Event(EventDescriptor::new(
            value, flags,
        ))))
    }
    pub fn duplicate(&self, fd: i32) -> BsdResult<i32> {
        let mut descriptors = self.descriptors.lock().unwrap();
        let descriptor = usize::try_from(fd)
            .ok()
            .and_then(|fd| descriptors.get(fd))
            .and_then(Clone::clone)
            .ok_or(BsdError::Errno(9))?;
        descriptor.references.fetch_add(1, Ordering::Relaxed);
        Ok(Self::register_locked(&mut descriptors, descriptor))
    }
    pub fn close(&self, fd: i32) -> BsdResult<()> {
        let fd = usize::try_from(fd).map_err(|_| BsdError::Errno(9))?;
        let entry = self
            .descriptors
            .lock()
            .unwrap()
            .get(fd)
            .and_then(Clone::clone)
            .ok_or(BsdError::Errno(9))?;
        // Decrement before closing; a close fault retains the entry with the decremented count.
        if entry
            .references
            .fetch_sub(1, Ordering::Relaxed)
            .wrapping_sub(1)
            <= 0
        {
            entry.descriptor.dispose()?;
        }
        self.descriptors.lock().unwrap()[fd] = None;
        Ok(())
    }
    pub fn clear(&self) -> BsdResult<()> {
        let count = self.descriptors.lock().unwrap().len();
        let mut failure = None;
        for fd in 0..count {
            match self.close(fd as i32) {
                Ok(()) | Err(BsdError::Errno(9)) => {}
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        failure.map_or(Ok(()), Err)
    }
    pub fn read(&self, fd: i32, buffer: &mut [u8]) -> BsdResult<usize> {
        match self.descriptor(fd)?.as_ref() {
            Descriptor::Socket(socket) => receive_socket(socket, buffer, 0),
            Descriptor::Event(event) => event.read(buffer),
        }
    }
    pub fn write(&self, fd: i32, buffer: &[u8]) -> BsdResult<usize> {
        match self.descriptor(fd)?.as_ref() {
            Descriptor::Socket(socket) => send_socket(socket, buffer, 0),
            Descriptor::Event(event) => event.write(buffer),
        }
    }
    pub fn socket(
        &self,
        family: i32,
        kind: i32,
        protocol: i32,
        privileged: bool,
    ) -> BsdResult<i32> {
        let (socket, blocking) = create_socket(family, kind, protocol, privileged)?;
        self.register_socket(socket, blocking)
    }
    pub fn bind(&self, fd: i32, address: SocketAddr) -> BsdResult<()> {
        self.descriptor(fd)?.socket()?.bind(address)
    }
    pub fn connect(&self, fd: i32, address: SocketAddr) -> BsdResult<()> {
        let descriptor = self.descriptor(fd)?;
        let owner = descriptor.socket()?;
        connect_socket(owner, address)
    }
    pub fn listen(&self, fd: i32, backlog: i32) -> BsdResult<()> {
        self.descriptor(fd)?.socket()?.listen(backlog)
    }
    pub fn shutdown_all(&self, how: std::net::Shutdown) -> BsdResult<()> {
        let descriptors = self.descriptors.lock().unwrap();
        for descriptor in descriptors.iter().flatten() {
            if let Descriptor::Socket(socket) = descriptor.descriptor.as_ref() {
                socket.shutdown(how)?;
            }
        }
        Ok(())
    }
    pub fn accept(&self, fd: i32) -> BsdResult<(i32, SocketAddr)> {
        let descriptor = self.descriptor(fd)?;
        let listener = descriptor.socket()?;
        let result = self.accept_from(listener);
        match &result {
            Ok((_, address)) => {
                let protocol = listener.protocol_name();
                if address.ip().to_string().starts_with("192.168.") {
                    log::info!(
                        target: "Msg::ServiceBsd",
                        "Accepted connection from {protocol}/{}:{}",
                        address.ip(),
                        address.port()
                    );
                } else {
                    log::info!(
                        target: "Msg::ServiceBsd",
                        "Accepted connection from {protocol}/***:{}",
                        address.port()
                    );
                }
            }
            Err(_) => super::error::log_socket_exception("Accept", &result),
        }
        result
    }
    fn accept_from(&self, listener: &SocketOwner) -> BsdResult<(i32, SocketAddr)> {
        match listener {
            SocketOwner::Native(listener) => {
                listener.validate_accept()?;
                let (socket, address) = listener.accept()?;
                let accepted = SocketOwner::Native(
                    NativeSocket::new_with_interface(
                        socket,
                        listener.blocking()?,
                        listener.interface_id().into(),
                        true,
                    )
                    .map_err(errno)?,
                );
                Ok((
                    self.register_owner(accepted),
                    address.as_socket().ok_or(BsdError::Errno(97))?,
                ))
            }
            SocketOwner::Ldn(listener) => {
                let (socket, address) = listener.accept()?;
                Ok((self.register_owner(SocketOwner::Ldn(socket)), address))
            }
        }
    }
    pub fn send_to(&self, fd: i32, data: &[u8], address: SocketAddr) -> BsdResult<usize> {
        send_to_socket(self.descriptor(fd)?.socket()?, data, 0, address)
    }
    pub fn receive_from(&self, fd: i32, data: &mut [u8]) -> BsdResult<(usize, SocketAddr)> {
        receive_from_socket(self.descriptor(fd)?.socket()?, data, 0)
    }
    pub fn blocking(&self, fd: i32) -> BsdResult<bool> {
        self.descriptor(fd)?.socket()?.blocking()
    }
    pub fn set_blocking(&self, fd: i32, blocking: bool) -> BsdResult<()> {
        self.descriptor(fd)?.socket()?.set_blocking(blocking)
    }
    pub fn local_address(&self, fd: i32) -> BsdResult<SocketAddr> {
        let descriptor = self.descriptor(fd)?;
        let owner = descriptor.socket()?;
        owner.local_addr()
    }
}
/// Polls until a descriptor has something to report or the deadline passes, without limit if
/// there is no deadline. Writes every event's `returned` flags and returns how many are not
/// zero, as BSD's poll does. A negative descriptor is skipped; an unknown one, which `descriptors`
/// holds as none, reports `POLL_INVALID`.
pub(super) fn poll_until(
    events: &mut [PollEvent],
    descriptors: &[Option<Arc<Descriptor>>],
    deadline: Option<Instant>,
) -> BsdResult<i32> {
    debug_assert_eq!(events.len(), descriptors.len());
    let returned = {
        let events = &*events;
        wait_until(
            deadline,
            |wait| {
                for (event, descriptor) in events.iter().zip(descriptors) {
                    let interest = Interest {
                        readable: event.requested & (POLL_IN | POLL_READ_NORMAL) != 0,
                        writable: event.requested & POLL_OUT != 0,
                        exceptional: event.requested & (POLL_URGENT | POLL_READ_BAND) != 0,
                    };
                    if let Some(descriptor) = descriptor {
                        wait.watch(descriptor, interest)?;
                    }
                }
                Ok(())
            },
            || {
                let returned = poll_now(events, descriptors)?;
                Ok((returned.iter().any(|returned| *returned != 0), returned))
            },
        )?
    };
    let mut ready = 0;
    for (event, returned) in events.iter_mut().zip(returned) {
        event.returned = returned;
        ready += i32::from(returned != 0);
    }
    Ok(ready)
}
/// The flags each event reports at this moment.
fn poll_now(events: &[PollEvent], descriptors: &[Option<Arc<Descriptor>>]) -> BsdResult<Vec<u16>> {
    let states = super::native_select::states(descriptors.iter().flatten())?;
    let mut states = states.into_iter();
    events
        .iter()
        .zip(descriptors)
        .map(|(event, descriptor)| {
            let Some(descriptor) = descriptor else {
                return Ok(if event.fd < 0 { 0 } else { POLL_INVALID });
            };
            let mut state = states.next().expect("one state for each descriptor");
            if state & POLL_IN != 0 {
                state |= POLL_READ_NORMAL;
            }
            if state & POLL_URGENT != 0 {
                state |= POLL_READ_BAND;
            }
            // BSD reports a hang-up in place of writability.
            if state & POLL_HANG_UP != 0 {
                state &= !POLL_OUT;
            }
            match descriptor.as_ref() {
                Descriptor::Event(owner) => owner.ready(event.requested),
                Descriptor::Socket(_) => Ok(state & (event.requested | POLL_ERROR | POLL_HANG_UP)),
            }
        })
        .collect()
}
/// Format a socket protocol number for logs.
pub(super) fn protocol_type_name(protocol: i32) -> String {
    match protocol {
        -1 => "Unknown",
        0 => "IP",
        1 => "Icmp",
        2 => "Igmp",
        3 => "Ggp",
        4 => "IPv4",
        6 => "Tcp",
        12 => "Pup",
        17 => "Udp",
        22 => "Idp",
        41 => "IPv6",
        43 => "IPv6RoutingHeader",
        44 => "IPv6FragmentHeader",
        50 => "IPSecEncapsulatingSecurityPayload",
        51 => "IPSecAuthenticationHeader",
        58 => "IcmpV6",
        59 => "IPv6NoNextHeader",
        60 => "IPv6DestinationOptions",
        77 => "ND",
        255 => "Raw",
        1000 => "Ipx",
        1256 => "Spx",
        1257 => "SpxII",
        other => return other.to_string(),
    }
    .to_owned()
}
/// Log flags not supported by socket operations. Single flags use names;
/// combinations print as numbers.
pub(super) fn log_unsupported_flags(flags: i32) {
    let unsupported = flags & !(0x1 | 0x2 | 0x4 | 0x80 | 0x10 | 0x20);
    if unsupported != 0 {
        let name = match unsupported {
            0x8 => "Eor".to_owned(),
            0x40 => "WaitAll".to_owned(),
            0x100 => "Eof".to_owned(),
            0x2000 => "Notification".to_owned(),
            0x4000 => "Nbio".to_owned(),
            0x8000 => "Compat".to_owned(),
            0x10000 => "SoCallbck".to_owned(),
            0x20000 => "NoSignal".to_owned(),
            0x40000 => "CMsgCloExec".to_owned(),
            other => other.to_string(),
        };
        log::warn!(
            target: "ServiceBsd",
            "ConvertBsdSocketFlags: Unsupported socket flags: {name}"
        );
    }
}
/// Warn once per socket when a receive runs in blocking mode.
fn warn_blocking_receive(owner: &SocketOwner, flags: i32) {
    // The operation itself reports a failing state query.
    if owner.blocking().unwrap_or(false) && flags & 0x80 == 0 && owner.take_blocking_warning() {
        log::warn!(
            target: "Msg::ServiceBsd",
            "Blocking socket operations are not yet working properly. Expect network errors."
        );
    }
}
pub(super) fn receive_socket(owner: &SocketOwner, data: &mut [u8], flags: i32) -> BsdResult<usize> {
    warn_blocking_receive(owner, flags);
    log_unsupported_flags(flags);
    let result = receive_socket_inner(owner, data, flags);
    super::error::log_socket_exception("Receive", &result);
    result
}
fn receive_socket_inner(owner: &SocketOwner, data: &mut [u8], flags: i32) -> BsdResult<usize> {
    match owner {
        SocketOwner::Native(socket) => receive_native(socket, data, flags),
        SocketOwner::Ldn(socket) => {
            let restore = socket.blocking()? && flags & 0x80 != 0;
            if restore {
                socket.set_blocking(false)?;
            }
            let result = socket.receive(data, flags);
            if restore && matches!(&result, Ok(_) | Err(BsdError::Errno(_))) {
                socket.set_blocking(true)?;
            }
            result
        }
    }
}
pub(super) fn receive_from_socket(
    owner: &SocketOwner,
    data: &mut [u8],
    flags: i32,
) -> BsdResult<(usize, SocketAddr)> {
    warn_blocking_receive(owner, flags);
    // An unbound socket returns EOPNOTSUPP before logging unsupported flags.
    let bound = owner.is_bound();
    if bound {
        log_unsupported_flags(flags);
    }
    let result = receive_from_socket_inner(owner, data, flags);
    if bound {
        super::error::log_socket_exception("ReceiveFrom", &result);
    }
    result
}
fn receive_from_socket_inner(
    owner: &SocketOwner,
    data: &mut [u8],
    flags: i32,
) -> BsdResult<(usize, SocketAddr)> {
    match owner {
        SocketOwner::Native(socket) => receive_from_native(socket, data, flags),
        SocketOwner::Ldn(socket) => {
            let restore = socket.blocking()? && flags & 0x80 != 0;
            if restore {
                socket.set_blocking(false)?;
            }
            if !socket.is_bound() {
                return Err(95.into());
            }
            let mut address = (std::net::Ipv4Addr::UNSPECIFIED, 0).into();
            let result = socket.receive_from(data, flags, &mut address);
            if restore && matches!(&result, Ok(_) | Err(BsdError::Errno(_))) {
                socket.set_blocking(true)?;
            }
            result.map(|count| (count, address))
        }
    }
}
pub(super) fn send_socket(owner: &SocketOwner, data: &[u8], flags: i32) -> BsdResult<usize> {
    log_unsupported_flags(flags);
    let result = send_socket_inner(owner, data, flags);
    super::error::log_socket_exception("Send", &result);
    result
}
fn send_socket_inner(owner: &SocketOwner, data: &[u8], flags: i32) -> BsdResult<usize> {
    match owner {
        SocketOwner::Native(socket) => {
            socket.ensure_interface_bound()?;
            send_native(socket, data, flags)
        }
        SocketOwner::Ldn(socket) => socket.send(data, flags),
    }
}
pub(super) fn send_to_socket(
    owner: &SocketOwner,
    data: &[u8],
    flags: i32,
    address: SocketAddr,
) -> BsdResult<usize> {
    log_unsupported_flags(flags);
    let result = send_to_socket_inner(owner, data, flags, address);
    super::error::log_socket_exception("SendTo", &result);
    result
}
fn send_to_socket_inner(
    owner: &SocketOwner,
    data: &[u8],
    flags: i32,
    address: SocketAddr,
) -> BsdResult<usize> {
    match owner {
        SocketOwner::Native(socket) => {
            socket.ensure_interface_bound()?;
            send_to_native(socket, data, flags, address)
        }
        SocketOwner::Ldn(socket) => socket.send_to(data, flags, address),
    }
}
pub(super) fn connect_socket(owner: &SocketOwner, address: SocketAddr) -> BsdResult<()> {
    let protocol = owner.protocol_name();
    if address.ip().to_string().starts_with("192.168.") {
        log::info!(
            target: "Msg::ServiceBsd",
            "Connecting to: {protocol}/{}:{}",
            address.ip(),
            address.port()
        );
    } else {
        log::info!(target: "Msg::ServiceBsd", "Connecting to: {protocol}/***:{}", address.port());
    }
    let result = connect_socket_inner(owner, address);
    // A nonblocking connect in progress does not emit a failure warning.
    if !matches!(&result, Err(BsdError::Errno(115))) {
        super::error::log_socket_exception("Connect", &result);
    }
    result
}
fn connect_socket_inner(owner: &SocketOwner, address: SocketAddr) -> BsdResult<()> {
    match owner {
        SocketOwner::Native(socket) => {
            socket.ensure_interface_bound()?;
            connect_native(socket, address)
        }
        SocketOwner::Ldn(socket) => socket.connect(address),
    }
}

pub(super) fn native_flags(flags: i32) -> i32 {
    // Only these flags are recognized; wait-all and other bits are ignored.
    (flags & 7)
        | if flags & 0x10 != 0 {
            if cfg!(windows) { 0x100 } else { 0x20 }
        } else {
            0
        }
        | if flags & 0x20 != 0 {
            if cfg!(windows) { 0x200 } else { 8 }
        } else {
            0
        }
}
#[cfg(not(windows))]
fn recv_with_flags(
    socket: &Socket,
    buffer: &mut [MaybeUninit<u8>],
    flags: i32,
) -> std::io::Result<usize> {
    socket.recv_with_flags(buffer, flags)
}
#[cfg(windows)]
fn recv_with_flags(
    socket: &Socket,
    buffer: &mut [MaybeUninit<u8>],
    flags: i32,
) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{SOCKET_ERROR, WSAGetLastError, recv};
    // The active native operation retains the socket and the writable buffer.
    // Preserve WSAESHUTDOWN as an error instead of treating shutdown as end-of-stream.
    let count = unsafe {
        recv(
            socket.as_raw_socket() as usize,
            buffer.as_mut_ptr().cast(),
            buffer.len().min(i32::MAX as usize) as i32,
            flags,
        )
    };
    if count == SOCKET_ERROR {
        Err(std::io::Error::from_raw_os_error(unsafe {
            WSAGetLastError()
        }))
    } else {
        Ok(count as usize)
    }
}
#[cfg(not(windows))]
fn recv_from_with_flags(
    socket: &Socket,
    buffer: &mut [MaybeUninit<u8>],
    flags: i32,
) -> std::io::Result<(usize, socket2::SockAddr)> {
    socket.recv_from_with_flags(buffer, flags)
}
#[cfg(windows)]
fn recv_from_with_flags(
    socket: &Socket,
    buffer: &mut [MaybeUninit<u8>],
    flags: i32,
) -> std::io::Result<(usize, socket2::SockAddr)> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{SOCKET_ERROR, WSAGetLastError, recvfrom};
    // SockAddr owns sufficiently sized address storage; recvfrom initializes it
    // only on success. The active operation retains socket and buffer throughout.
    unsafe {
        socket2::SockAddr::try_init(|storage, length| {
            let count = recvfrom(
                socket.as_raw_socket() as usize,
                buffer.as_mut_ptr().cast(),
                buffer.len().min(i32::MAX as usize) as i32,
                flags,
                storage.cast(),
                length,
            );
            if count == SOCKET_ERROR {
                Err(std::io::Error::from_raw_os_error(WSAGetLastError()))
            } else {
                Ok(count as usize)
            }
        })
    }
}
pub(super) fn receive_native(
    owner: &NativeSocket,
    data: &mut [u8],
    flags: i32,
) -> BsdResult<usize> {
    let restore = owner.blocking()? && flags & 0x80 != 0;
    if restore {
        owner.set_blocking(false)?;
    }
    if let Err(error) = owner.ensure_interface_bound() {
        if restore && matches!(&error, BsdError::Errno(_)) {
            owner.set_blocking(true)?;
        }
        return Err(error);
    }
    let empty_peek = cfg!(target_os = "linux") && data.is_empty();
    let mut buffer: Vec<_> = data.iter().copied().map(MaybeUninit::new).collect();
    if empty_peek {
        // On Unix, test availability with a one-byte peek for empty spans.
        buffer.push(MaybeUninit::new(0));
    }
    let native_flags = native_flags(flags) | if empty_peek { 2 } else { 0 };
    let result = owner.io(true, false, |socket| {
        recv_with_flags(socket, &mut buffer, native_flags)
    });
    if restore && matches!(&result, Ok(_) | Err(BsdError::Errno(_))) {
        owner.set_blocking(true)?;
    }
    let result = result.map(|count| if empty_peek { 0 } else { count });
    let written = match &result {
        Ok(count) => *count,
        // WinSock fills the span before reporting a truncated datagram.
        Err(BsdError::Errno(90)) if cfg!(windows) => data.len(),
        _ => 0,
    };
    for (destination, source) in data.iter_mut().zip(buffer).take(written) {
        // The complete destination span was initialized before the native call.
        *destination = unsafe { source.assume_init() };
    }
    result
}
fn receive_from_native(
    owner: &NativeSocket,
    data: &mut [u8],
    flags: i32,
) -> BsdResult<(usize, SocketAddr)> {
    let restore = owner.blocking()? && flags & 0x80 != 0;
    if restore {
        owner.set_blocking(false)?;
    }
    if !owner.is_bound() {
        // Return without restoring the per-call blocking-mode change.
        return Err(95.into());
    }
    if let Err(error) = owner.ensure_interface_bound() {
        if restore && matches!(&error, BsdError::Errno(_)) {
            owner.set_blocking(true)?;
        }
        return Err(error);
    }
    let empty_peek = cfg!(target_os = "linux") && data.is_empty();
    let mut buffer: Vec<_> = data.iter().copied().map(MaybeUninit::new).collect();
    if empty_peek {
        // On Unix, test availability with a one-byte peek for empty spans.
        buffer.push(MaybeUninit::new(0));
    }
    let native_flags = native_flags(flags) | if empty_peek { 2 } else { 0 };
    let result = owner.io(true, false, |socket| {
        recv_from_with_flags(socket, &mut buffer, native_flags)
    });
    if restore && matches!(&result, Ok(_) | Err(BsdError::Errno(_))) {
        owner.set_blocking(true)?;
    }
    let written = match &result {
        Ok((count, _)) if !empty_peek => *count,
        // recvfrom has the same full-span write on WSAEMSGSIZE as recv.
        Err(BsdError::Errno(90)) if cfg!(windows) => data.len(),
        _ => 0,
    };
    for (destination, source) in data.iter_mut().zip(buffer).take(written) {
        // Every byte was initialized before the native receive.
        *destination = unsafe { source.assume_init() };
    }
    let (count, address) = result?;
    let count = if empty_peek { 0 } else { count };
    Ok((count, address.as_socket().ok_or(BsdError::Errno(97))?))
}
pub(super) fn send_native(owner: &NativeSocket, data: &[u8], flags: i32) -> BsdResult<usize> {
    send_data(owner, data, flags, None)
}
fn send_to_native(
    owner: &NativeSocket,
    data: &[u8],
    flags: i32,
    address: SocketAddr,
) -> BsdResult<usize> {
    let sent = send_data(owner, data, flags, Some(address))?;
    owner.record_bound();
    Ok(sent)
}
fn send_data(
    owner: &NativeSocket,
    data: &[u8],
    flags: i32,
    address: Option<SocketAddr>,
) -> BsdResult<usize> {
    // Sending ignores the per-call nonblocking flag.
    let address = address.map(socket2::SockAddr::from);
    let send = |socket: &Socket, bytes: &[u8]| match &address {
        Some(address) => socket.send_to_with_flags(bytes, address, native_flags(flags)),
        None => socket.send_with_flags(bytes, native_flags(flags)),
    };
    #[cfg(not(target_os = "linux"))]
    return owner.io(false, false, |socket| send(socket, data));
    #[cfg(target_os = "linux")]
    {
        // On Unix, accumulate positive sends. Blocking calls wait for the
        // remaining bytes; nonblocking calls return accumulated progress at EAGAIN.
        let blocking = owner.blocking()?;
        let mut sent = 0;
        owner.io(false, false, |socket| {
            loop {
                match send(socket, &data[sent..]) {
                    Ok(count) => {
                        sent += count;
                        if count == 0 || sent == data.len() {
                            return Ok(sent);
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) if sent != 0 && !blocking => return Ok(sent),
                    Err(error) => return Err(error),
                }
            }
        })
    }
}
pub(super) fn create_socket(
    family: i32,
    kind: i32,
    protocol: i32,
    privileged: bool,
) -> BsdResult<(Socket, bool)> {
    let parameters = socket_parameters(family, kind, protocol, privileged)?;
    Ok((create_native_socket(parameters)?, parameters.blocking))
}
#[derive(Clone, Copy)]
pub(super) struct SocketParameters {
    #[cfg(target_os = "linux")]
    family: i32,
    domain: Domain,
    pub kind: i32,
    pub protocol: i32,
    pub blocking: bool,
}
pub(super) fn socket_parameters(
    family: i32,
    kind: i32,
    protocol: i32,
    privileged: bool,
) -> BsdResult<SocketParameters> {
    let blocking = (kind as u32 >> 28) & 2 == 0;
    let kind = kind & 0x0fffffff;
    if family == -1 {
        return Err(93.into());
    }
    if (kind == 3 || kind == 5) && !privileged && !(family == 2 && kind == 3 && protocol == 1) {
        return Err(2.into());
    }
    let domain = match family {
        0 => Domain::from(0),
        2 => Domain::IPV4,
        28 => Domain::IPV6,
        _ => return Err(BsdError::Unsupported("address family")),
    };
    let protocol = if protocol == 0 {
        match kind {
            1 => 6,
            2 => 17,
            _ => 0,
        }
    } else {
        protocol
    };
    Ok(SocketParameters {
        #[cfg(target_os = "linux")]
        family,
        domain,
        kind,
        protocol,
        blocking,
    })
}
pub(super) fn create_native_socket(parameters: SocketParameters) -> BsdResult<Socket> {
    let SocketParameters {
        #[cfg(target_os = "linux")]
        family,
        domain,
        kind,
        protocol,
        ..
    } = parameters;
    #[cfg(target_os = "linux")]
    let protocol = {
        // Validate the guest socket type and protocol before calling socket(2).
        if !(1..=5).contains(&kind) {
            return Err(91.into());
        }
        let valid = match family {
            2 => matches!(protocol, 0 | 1 | 2 | 6 | 17 | 255),
            28 => matches!(protocol, 0 | 1 | 2 | 6 | 17 | 43 | 44 | 58 | 59 | 60 | 255),
            _ => protocol == 0,
        };
        if !valid {
            return Err(93.into());
        }
        if family == 28 && protocol == 1 {
            58
        } else {
            protocol
        }
    };
    let socket =
        Socket::new(domain, Type::from(kind), Some(Protocol::from(protocol))).map_err(errno)?;
    #[cfg(target_os = "linux")]
    if family == 28 && kind != 3 {
        socket.set_only_v6(true).map_err(errno)?;
    }
    Ok(socket)
}
fn connect_native(owner: &NativeSocket, address: SocketAddr) -> BsdResult<()> {
    let mut started = false;
    let result = owner.io(false, false, |socket| {
        if started {
            return socket.take_error()?.map_or(Ok(()), Err);
        }
        started = true;
        match owner.start_connect(socket, &address.into()) {
            Err(error)
                if matches!(
                    errno(std::io::Error::from_raw_os_error(
                        error.raw_os_error().unwrap_or(0)
                    )),
                    11 | 115
                ) =>
            {
                if owner.blocking().unwrap_or(false) {
                    Err(std::io::ErrorKind::WouldBlock.into())
                } else {
                    Err(std::io::Error::from_raw_os_error(if cfg!(windows) {
                        10036
                    } else {
                        11
                    }))
                }
            }
            result => result,
        }
    });
    owner.record_connect(
        result.is_ok(),
        matches!(result, Err(BsdError::Errno(11 | 115))),
    );
    result
}
impl Drop for BsdContext {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}
/// The guest's poll flags.
pub(super) const POLL_IN: u16 = 1;
pub(super) const POLL_URGENT: u16 = 2;
pub(super) const POLL_OUT: u16 = 4;
pub(super) const POLL_ERROR: u16 = 8;
pub(super) const POLL_HANG_UP: u16 = 0x10;
const POLL_INVALID: u16 = 0x20;
/// BSD's second names for readable and urgent data, each reported only where it was requested.
pub(super) const POLL_READ_NORMAL: u16 = 0x40;
const POLL_READ_BAND: u16 = 0x80;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PollEvent {
    pub fd: i32,
    pub requested: u16,
    pub returned: u16,
}
pub fn errno(error: std::io::Error) -> i32 {
    #[cfg(windows)]
    if let Some(raw) = error.raw_os_error() {
        return windows_errno(raw);
    }
    #[cfg(target_os = "linux")]
    if let Some(raw) = error.raw_os_error() {
        // Collapse native errno aliases into the socket error values returned
        // by this service.
        return match raw {
            1 | 13 => 13,
            2 | 99 => 99,
            6 => -131073,
            9 | 125 => 125,
            23 | 24 => 23,
            0 | 4 | 11 | 14 | 22 | 32 | 61 | 88..=98 | 100..=108 | 110..=115 => raw,
            _ => -131074,
        };
    }
    error.raw_os_error().unwrap_or(match error.kind() {
        std::io::ErrorKind::WouldBlock => 11,
        std::io::ErrorKind::TimedOut => 110,
        std::io::ErrorKind::InvalidInput => 22,
        _ => 5,
    })
}
pub fn windows_errno(raw: i32) -> i32 {
    match raw {
        10004 => 4,
        10014 => 14,
        10022 => 22,
        10035 => 11,
        10036 => 115,
        10037 => 114,
        10038 => 88,
        10039 => 89,
        10040 => 90,
        10041 => 91,
        10042 => 92,
        10043 => 93,
        10044 => 94,
        10045 => 95,
        10046 => 96,
        10047 => 97,
        10048 => 98,
        10049 => 99,
        10050 => 100,
        10051 => 101,
        10052 => 102,
        10053 => 103,
        10054 => 104,
        10055 => 105,
        10056 => 106,
        10057 => 107,
        10058 => 108,
        10059 => 109,
        10060 => 110,
        10061 => 111,
        10062 => 40,
        10063 => 36,
        10064 => 112,
        10065 => 113,
        10066 => 39,
        10068 => 87,
        10069 => 122,
        10070 => 116,
        10071 => 66,
        _ => raw,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::{TcpListener, TcpStream},
        time::Duration,
    };
    #[cfg(target_os = "linux")]
    #[test]
    fn native_socket_errors_collapse_errno_aliases() {
        for (native, expected) in [
            (0, 0),
            (1, 13),
            (24, 23),
            (2, 99),
            (6, -131073),
            (9, 125),
            (5, -131074),
            (40, -131074),
            (4, 4),
            (11, 11),
            (14, 14),
            (22, 22),
            (32, 32),
            (92, 92),
            (95, 95),
            (97, 97),
            (98, 98),
            (104, 104),
            (110, 110),
        ] {
            assert_eq!(
                errno(std::io::Error::from_raw_os_error(native)),
                expected,
                "native errno {native}"
            );
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn blocking_send_completes_payload_across_native_partial_writes() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        let socket = Socket::from(client);
        socket.set_send_buffer_size(4096).unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let context = BsdContext::default();
        let fd = context.register_socket(socket, true).unwrap();
        let payload: Vec<_> = (0..2 * 1024 * 1024).map(|index| index as u8).collect();
        let received = std::thread::spawn(move || {
            let mut bytes = vec![];
            peer.read_to_end(&mut bytes).unwrap();
            bytes
        });
        let descriptor = context.descriptor(fd).unwrap();
        let result = send_socket(descriptor.socket().unwrap(), &payload, 0);
        context.close(fd).unwrap();
        let received = received.join().unwrap();
        assert_eq!(result, Ok(payload.len()));
        assert_eq!(received, payload);
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn blocking_write_finishes_native_partial_writes() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        let socket = Socket::from(client);
        socket.set_send_buffer_size(4096).unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let context = BsdContext::default();
        let fd = context.register_socket(socket, true).unwrap();
        let payload: Vec<_> = (0..2 * 1024 * 1024).map(|index| index as u8).collect();
        let received = std::thread::spawn(move || {
            let mut bytes = vec![];
            peer.read_to_end(&mut bytes).unwrap();
            bytes
        });
        let result = context.write(fd, &payload);
        context.close(fd).unwrap();
        let received = received.join().unwrap();
        assert_eq!(result, Ok(payload.len()));
        assert_eq!(received, payload);
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn nonblocking_send_returns_partial_progress() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        let socket = Socket::from(client);
        socket.set_send_buffer_size(4096).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let context = BsdContext::default();
        let fd = context.register_socket(socket, false).unwrap();
        let payload: Vec<_> = (0..2 * 1024 * 1024).map(|index| index as u8).collect();
        let descriptor = context.descriptor(fd).unwrap();
        let count = send_socket(descriptor.socket().unwrap(), &payload, 0).unwrap();
        assert!(count > 0 && count < payload.len());
        assert!(!context.blocking(fd).unwrap());
        let mut bytes = vec![0; count];
        peer.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes, payload[..count]);
    }
    #[test]
    fn ipv6_socket_creation_defaults_to_ipv6_only() {
        let context = BsdContext::default();
        let fd = context.socket(28, 1, 0, false).unwrap();
        let descriptor = context.descriptor(fd).unwrap();
        assert!(
            descriptor
                .socket()
                .unwrap()
                .native()
                .unwrap()
                .socket()
                .unwrap()
                .only_v6()
                .unwrap()
        );
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn nonblocking_connect_returns_would_block_errno() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let context = BsdContext::default();
        let fd = context.socket(2, 0x20000001, 0, false).unwrap();
        assert_eq!(
            context.connect(fd, listener.local_addr().unwrap()),
            Err(11.into())
        );
        // The native connection attempt continues after returning EAGAIN.
        listener.set_nonblocking(true).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        loop {
            match listener.accept() {
                Ok((_peer, _)) => break,
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::yield_now()
                }
                Err(error) => panic!("loopback connection did not complete: {error}"),
            }
        }
    }
    #[test]
    fn final_fd_close_closes_retained_socket_adapter() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(std::time::Duration::from_millis(100)))
            .unwrap();
        let context = BsdContext::default();
        let fd = context.register_socket(client.into(), true).unwrap();
        let retained = context.descriptor(fd).unwrap();
        context.close(fd).unwrap();
        let eof = peer.read(&mut [0; 1]);
        assert!(retained.is_closed());
        assert_eq!(eof.unwrap(), 0);
        assert_eq!(
            retained
                .socket()
                .unwrap()
                .native()
                .unwrap()
                .io(true, false, |socket| (&*socket).read(&mut [0; 1])),
            Err(BsdError::Disposed("socket"))
        );
    }
    #[test]
    fn event_duplicate_closes_remaining_descriptor_on_first_close() {
        let context = BsdContext::default();
        let first = context.register_event(2, 0);
        let second = context.duplicate(first).unwrap();
        let retained = context.descriptor(second).unwrap();
        context.close(first).unwrap();
        assert!(retained.is_closed());
        assert_eq!(
            context.read(second, &mut [0; 8]),
            Err(BsdError::Disposed("event descriptor"))
        );
        assert_eq!(context.read(second, &mut [0; 7]), Err(BsdError::Errno(22)));
        assert_eq!(
            context.write(second, &1u64.to_le_bytes()),
            Err(BsdError::Disposed("event descriptor"))
        );
    }
    #[test]
    fn final_close_cancels_receive_and_resets_peer() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let context = Arc::new(BsdContext::default());
        let fd = context.register_socket(client.into(), true).unwrap();
        let descriptor = context.descriptor(fd).unwrap();
        let reading = context.clone();
        let (sent, received) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            sent.send(reading.read(fd, &mut [0; 1])).unwrap();
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while !descriptor.socket().unwrap().native().unwrap().has_waiter() {
            assert!(
                std::time::Instant::now() < deadline,
                "read did not enter native wait"
            );
            std::thread::yield_now();
        }
        context.close(fd).unwrap();
        assert_eq!(
            received.recv_timeout(Duration::from_secs(1)).unwrap(),
            Err(BsdError::Errno(103))
        );
        worker.join().unwrap();
        assert_eq!(
            peer.read(&mut [0; 1]).unwrap_err().kind(),
            std::io::ErrorKind::ConnectionReset
        );
    }
    #[test]
    fn inactive_close_preserves_configured_reset_linger() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let socket: Socket = client.into();
        socket.set_linger(Some(Duration::ZERO)).unwrap();
        let context = BsdContext::default();
        let fd = context.register_socket(socket, true).unwrap();
        context.close(fd).unwrap();
        assert_eq!(
            peer.read(&mut [0; 1]).unwrap_err().kind(),
            std::io::ErrorKind::ConnectionReset
        );
    }
    #[test]
    fn winsock_translation_maps_known_and_keeps_unknown_errors() {
        for (host, guest) in [
            (10062, 40),
            (10063, 36),
            (10066, 39),
            (10068, 87),
            (10069, 122),
            (10070, 116),
            (10071, 66),
        ] {
            assert_eq!(windows_errno(host), guest);
        }
        for raw in [10009, 10013, 10024, 10067, 12345] {
            assert_eq!(windows_errno(raw), raw);
        }
    }
    #[test]
    fn tcp_socket_bind_accept_and_nonblocking_state_work() {
        let context = BsdContext::default();
        assert_eq!(context.socket(-1, 1, 0, false), Err(BsdError::Errno(93)));
        assert_eq!(context.socket(2, 5, 0, false), Err(BsdError::Errno(2)));
        let listener = context.socket(2, 1, 0, false).unwrap();
        context
            .bind(listener, "127.0.0.1:0".parse().unwrap())
            .unwrap();
        context.listen(listener, 8).unwrap();
        let client = context.socket(2, 1, 0, false).unwrap();
        context
            .connect(client, context.local_address(listener).unwrap())
            .unwrap();
        let (server, remote) = context.accept(listener).unwrap();
        assert_eq!(remote, context.local_address(client).unwrap());
        context.set_blocking(server, false).unwrap();
        assert!(!context.blocking(server).unwrap());
        let mut buffer = [0; 4];
        assert_eq!(context.read(server, &mut buffer), Err(BsdError::Errno(11)));
        let duplicate = context.duplicate(server).unwrap();
        assert!(!context.blocking(duplicate).unwrap());
        context.write(client, b"ping").unwrap();
        assert_eq!(context.read(server, &mut buffer), Ok(4));
        assert_eq!(&buffer, b"ping");
        context.clear().unwrap();
        assert_eq!(context.close(listener), Err(BsdError::Errno(9)));
    }
    #[test]
    fn udp_receive_from_reports_sender_and_unbound_socket_error() {
        let context = BsdContext::default();
        let sender = context.socket(2, 2, 0, false).unwrap();
        let receiver = context.socket(2, 2, 0, false).unwrap();
        let mut data = [0; 16];
        assert_eq!(
            context.receive_from(receiver, &mut data),
            Err(BsdError::Errno(95))
        );
        context
            .bind(receiver, "127.0.0.1:0".parse().unwrap())
            .unwrap();
        let address = context.local_address(receiver).unwrap();
        assert_eq!(context.send_to(sender, b"local", address), Ok(5));
        let (count, remote) = context.receive_from(receiver, &mut data).unwrap();
        assert_eq!(count, 5);
        assert_eq!(&data[..count], b"local");
        assert_eq!(remote.port(), context.local_address(sender).unwrap().port());
    }
    #[test]
    fn duplicate_socket_survives_until_final_close() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let context = BsdContext::default();
        let fd = context.register_socket(client.into(), true).unwrap();
        assert_eq!(fd, 0);
        let dup = context.duplicate(fd).unwrap();
        assert_eq!(dup, 1);
        context.close(fd).unwrap();
        assert_eq!(context.write(dup, b"hello"), Ok(5));
        let mut message = [0; 5];
        peer.read_exact(&mut message).unwrap();
        assert_eq!(&message, b"hello");
        peer.write_all(b"ok").unwrap();
        assert_eq!(context.read(dup, &mut message), Ok(2));
        context.close(dup).unwrap();
        assert_eq!(peer.read(&mut message).unwrap(), 0);
        assert_eq!(context.close(dup), Err(BsdError::Errno(9)));
    }
}
