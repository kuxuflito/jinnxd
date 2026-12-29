//! Packed message arrays feed one vectored host socket operation.
#[cfg(target_os = "linux")]
use super::sockets::windows_errno;
use super::{
    error::{BsdError, BsdResult},
    native_socket::NativeSocket,
    sockets::native_flags,
};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::service_host::ReceivingWritableRegion;
use socket2::{MaybeUninitSlice, Socket};
use std::{io::IoSlice, mem::MaybeUninit};

struct Message {
    name: Option<Vec<u8>>,
    vectors: Option<Vec<Option<Vec<u8>>>>,
    control: Option<Vec<u8>>,
    flags: [u8; 4],
    length: u32,
}
pub(super) struct Messages(Vec<Message>);

fn reserve<T>(values: &mut Vec<T>, count: usize) -> BsdResult<()> {
    values
        .try_reserve_exact(count)
        .map_err(|_| BsdError::Unsupported("message array allocation"))
}
pub(super) enum ParseError {
    Incomplete,
    Native(ServiceFault),
}
impl From<ServiceFault> for ParseError {
    fn from(error: ServiceFault) -> Self {
        Self::Native(error)
    }
}
struct Input<'a> {
    region: &'a ReceivingWritableRegion,
    offset: usize,
}
impl Input<'_> {
    fn field<const N: usize>(&mut self) -> Result<[u8; N], ParseError> {
        if N > self.region.size() - self.offset {
            return Err(ParseError::Incomplete);
        }
        let mut bytes = [0; N];
        self.region.read(self.offset, &mut bytes)?;
        self.offset += N;
        Ok(bytes)
    }
    fn array(&mut self, size: u64) -> Result<Option<Vec<u8>>, ParseError> {
        if size == 0 {
            return Ok(None);
        }
        if size > (self.region.size() - self.offset) as u64 {
            return Err(ParseError::Incomplete);
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size as usize)
            .map_err(|error| ParseError::Native(ServiceFault::Native(Box::new(error))))?;
        bytes.resize(size as usize, 0);
        self.region.read(self.offset, &mut bytes)?;
        self.offset += bytes.len();
        Ok(Some(bytes))
    }
}
impl Messages {
    pub(super) fn parse(region: &ReceivingWritableRegion, count: i32) -> Result<Self, ParseError> {
        let count = usize::try_from(count).map_err(|_| {
            ParseError::Native(ServiceFault::Native(Box::new(BsdError::Unsupported(
                "negative message array length",
            ))))
        })?;
        let mut messages = Vec::new();
        messages
            .try_reserve_exact(count)
            .map_err(|error| ParseError::Native(ServiceFault::Native(Box::new(error))))?;
        if region.size() == 0 {
            return Err(ParseError::Native(ServiceFault::Native(Box::new(
                BsdError::Unsupported("empty message header"),
            ))));
        }
        let mut input = Input { region, offset: 1 };
        for _ in 0..count {
            let name_size = u32::from_le_bytes(input.field()?);
            let name = input.array(u64::from(name_size))?;
            let vector_count = u32::from_le_bytes(input.field()?);
            let vectors = if vector_count == 0 {
                None
            } else {
                let mut vectors = Vec::new();
                vectors
                    .try_reserve_exact(vector_count as usize)
                    .map_err(|error| ParseError::Native(ServiceFault::Native(Box::new(error))))?;
                for _ in 0..vector_count {
                    let size = u64::from_le_bytes(input.field()?);
                    vectors.push(input.array(size)?);
                }
                Some(vectors)
            };
            let control_size = u32::from_le_bytes(input.field()?);
            let control = input.array(u64::from(control_size))?;
            let flags = input.field()?;
            let length = u32::from_le_bytes(input.field()?);
            messages.push(Message {
                name,
                vectors,
                control,
                flags,
                length,
            });
        }
        Ok(Self(messages))
    }
    pub(super) fn transfer(
        &mut self,
        socket: &super::socket_owner::SocketOwner,
        flags: i32,
        receive: bool,
    ) -> BsdResult<i32> {
        if self.0.is_empty() {
            return Ok(0);
        }
        if self
            .0
            .iter()
            .any(|message| message.name.is_some() || message.control.is_some())
        {
            log::warn!(
                target: "ServiceBsd",
                "{}: Unsupported BsdMMsgHdr",
                if receive { "RecvMMsg" } else { "SendMMsg" }
            );
            return Err(95.into());
        }
        let socket = socket.native()?;
        let mut count = 0usize;
        for message in &self.0 {
            let vectors = message
                .vectors
                .as_ref()
                .ok_or(BsdError::Unsupported("null message Iov"))?;
            count = count
                .checked_add(vectors.len())
                .ok_or(BsdError::Unsupported("message vector count overflow"))?;
        }
        for message in &mut self.0 {
            if message
                .vectors
                .as_ref()
                .unwrap()
                .iter()
                .any(Option::is_none)
            {
                // A null vector fails before validating the socket or starting I/O.
                return Err(BsdError::Unsupported("null message vector"));
            }
            message.length = 0;
        }
        // Log unsupported flags before checking socket disposal.
        super::sockets::log_unsupported_flags(flags);
        // Check socket disposal before the empty-list check and I/O preparation.
        drop(socket.socket()?);
        if count == 0 {
            return Err(BsdError::Unsupported("empty message vector list"));
        }
        let transferred = if receive {
            let mut vectors = Vec::new();
            reserve(&mut vectors, count)?;
            for message in &mut self.0 {
                for vector in message.vectors.as_mut().unwrap() {
                    let vector = vector
                        .as_mut()
                        .ok_or(BsdError::Unsupported("null message vector"))?;
                    // The Vec already contains initialized bytes; receiving writes only
                    // within its capacity and leaves unfilled bytes intact.
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            vector.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                            vector.len(),
                        )
                    };
                    vectors.push(MaybeUninitSlice::new(bytes));
                }
            }
            socket.io(true, false, |socket| {
                recv(socket, &mut vectors, native_flags(flags))
            })
        } else {
            let mut vectors = Vec::new();
            reserve(&mut vectors, count)?;
            for message in &self.0 {
                for vector in message.vectors.as_ref().unwrap() {
                    vectors.push(IoSlice::new(
                        vector
                            .as_ref()
                            .ok_or(BsdError::Unsupported("null message vector"))?,
                    ));
                }
            }
            send(socket, &mut vectors, native_flags(flags))
        };
        let transferred = match transferred {
            // These overloads replace an interrupted receive/error after disposal
            // using the cached socket type, before the BSD enum-to-errno mapping.
            Err(_) if socket.is_closed() => {
                return Err(if socket.connection_oriented() { 103 } else { 4 }.into());
            }
            Ok(0) if receive && socket.is_closed() => {
                return Err(if socket.connection_oriented() { 103 } else { 4 }.into());
            }
            result => result.map_err(enum_error)?,
        };
        if transferred == 0 {
            return Ok(0);
        }
        let mut left = transferred;
        let mut index = 0;
        while left > 0 && index < self.0.len() {
            let message = &mut self.0[index];
            let capacity =
                message
                    .vectors
                    .as_ref()
                    .unwrap()
                    .iter()
                    .try_fold(0usize, |size, vector| {
                        size.checked_add(vector.as_ref().unwrap().len())
                            .ok_or(BsdError::Unsupported("message size overflow"))
                    })?;
            let stored = left.min(capacity);
            message.length = stored as u32;
            left -= stored;
            if left > 0 {
                index += 1;
            }
        }
        Ok((index + 1) as i32)
    }
    pub(super) fn write(&self, region: &mut ReceivingWritableRegion) -> Result<(), ServiceFault> {
        let mut offset = 0;
        let mut write = |bytes: &[u8]| {
            region.write(offset, bytes)?;
            offset += bytes.len();
            Ok::<_, ServiceFault>(())
        };
        write(&[8])?;
        for message in &self.0 {
            write(&(message.name.as_ref().map_or(0, Vec::len) as u32).to_le_bytes())?;
            if let Some(name) = &message.name {
                write(name)?;
            }
            write(&(message.vectors.as_ref().map_or(0, Vec::len) as u32).to_le_bytes())?;
            if let Some(vectors) = &message.vectors {
                for vector in vectors {
                    let vector = vector.as_ref().ok_or_else(|| {
                        ServiceFault::Native(Box::new(BsdError::Unsupported(
                            "null serialized message vector",
                        )))
                    })?;
                    write(&(vector.len() as u64).to_le_bytes())?;
                    write(vector)?;
                }
            }
            write(&(message.control.as_ref().map_or(0, Vec::len) as u32).to_le_bytes())?;
            if let Some(control) = &message.control {
                write(control)?;
            }
            write(&message.flags)?;
            write(&message.length.to_le_bytes())?;
        }
        Ok(())
    }
}

fn enum_error(error: BsdError) -> BsdError {
    #[cfg(target_os = "linux")]
    if let BsdError::Errno(code) = error {
        // Map through WinSock error numbers before converting to guest errno.
        let value = match code {
            -131073 => 11001,
            -131074 => -1,
            _ => super::socket_options::socket_error_enum(code),
        };
        return BsdError::Errno(windows_errno(value));
    }
    error
}
#[cfg(not(windows))]
fn recv(
    socket: &Socket,
    vectors: &mut [MaybeUninitSlice<'_>],
    flags: i32,
) -> std::io::Result<usize> {
    #[cfg(target_os = "linux")]
    let vectors = {
        use std::os::fd::AsRawFd;
        let mut count = vectors.len();
        // For more than eight vectors, limit the receive to the prefix
        // covering currently available bytes. Zero availability keeps all vectors.
        if count > 8 {
            let mut available = 0i32;
            // The socket lease and writable integer remain live throughout ioctl.
            if unsafe { libc::ioctl(socket.as_raw_fd(), libc::FIONREAD, &mut available) } == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if available > 0 {
                let mut capacity = 0usize;
                for (index, vector) in vectors.iter().enumerate() {
                    capacity += vector.len();
                    if capacity >= available as usize {
                        count = index + 1;
                        break;
                    }
                }
            }
        }
        &mut vectors[..count]
    };
    socket
        .recv_vectored_with_flags(vectors, flags)
        .map(|(count, _)| count)
}
#[cfg(windows)]
fn recv(
    socket: &Socket,
    vectors: &mut [MaybeUninitSlice<'_>],
    flags: i32,
) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{SOCKET_ERROR, WSAGetLastError, WSARecv};
    let mut count = 0;
    let mut flags = flags as u32;
    // MaybeUninitSlice has the platform WSABUF layout. The synchronous call holds
    // the native operation lease and every initialized vector until it returns.
    let result = unsafe {
        WSARecv(
            socket.as_raw_socket() as usize,
            vectors.as_mut_ptr().cast(),
            vectors.len() as u32,
            &mut count,
            &mut flags,
            std::ptr::null_mut(),
            None,
        )
    };
    if result == SOCKET_ERROR {
        Err(std::io::Error::from_raw_os_error(unsafe {
            WSAGetLastError()
        }))
    } else {
        Ok(count as usize)
    }
}
fn send(owner: &NativeSocket, vectors: &mut [IoSlice<'_>], flags: i32) -> BsdResult<usize> {
    #[cfg(not(target_os = "linux"))]
    return owner.io(false, false, |socket| {
        socket.send_vectored_with_flags(vectors, flags)
    });
    #[cfg(target_os = "linux")]
    {
        let blocking = owner.blocking()?;
        let mut sent = 0;
        let mut remaining = vectors;
        owner.io(false, false, |socket| {
            loop {
                match socket.send_vectored_with_flags(remaining, flags) {
                    Ok(count) => {
                        sent += count;
                        IoSlice::advance_slices(&mut remaining, count);
                        if count == 0 || remaining.is_empty() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        net::{TcpListener, TcpStream, UdpSocket},
        sync::Arc,
        time::{Duration, Instant},
    };

    #[test]
    fn proxy_mmsg_checks_count_and_fields_before_socket_cast() {
        let (guard, active, peer, finish) = super::super::bsd_service::tests::proxy_peer();
        let socket = super::super::socket_owner::SocketOwner::Ldn(active.socket(2, 2, 17).unwrap());
        for receive in [true, false] {
            assert_eq!(Messages(Vec::new()).transfer(&socket, 0, receive), Ok(0));
            let mut unsupported = Messages(vec![Message {
                name: Some(vec![]),
                vectors: None,
                control: None,
                flags: [0; 4],
                length: 123,
            }]);
            assert_eq!(
                unsupported.transfer(&socket, 0, receive),
                Err(BsdError::Errno(95))
            );
            unsupported.0[0].name = None;
            assert_eq!(
                unsupported.transfer(&socket, 0, receive),
                Err(BsdError::Unsupported("LDN socket is not DefaultSocket"))
            );
            assert_eq!(
                unsupported.0[0].length, 123,
                "the cast precedes conversion and length clearing"
            );
        }
        socket.close().unwrap();
        finish.send(()).unwrap();
        drop(guard);
        peer.join().unwrap();
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn mmsg_base_socket_io_skips_interface_binding() {
        let socket = super::super::socket_owner::SocketOwner::Native(
            NativeSocket::new_with_interface(
                Socket::new(socket2::Domain::IPV4, socket2::Type::DGRAM, None).unwrap(),
                false,
                "lo".into(),
                false,
            )
            .unwrap(),
        );
        let mut messages = Messages(vec![Message {
            name: None,
            vectors: Some(vec![Some(vec![1])]),
            control: None,
            flags: [0; 4],
            length: 123,
        }]);
        assert_eq!(
            messages.transfer(&socket, 0, false),
            Err(BsdError::Errno(89))
        );
        assert!(!socket.is_bound());
        assert_eq!(
            messages.transfer(&socket, 0, true),
            Err(BsdError::Errno(11))
        );
        assert!(!socket.is_bound());
        socket.close().unwrap();
    }
    #[test]
    fn vectored_receive_close_keeps_stream_and_datagram_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_peer, _) = listener.accept().unwrap();
        for (socket, expected) in [
            (Socket::from(stream), 103),
            (Socket::from(UdpSocket::bind("127.0.0.1:0").unwrap()), 4),
        ] {
            let socket = Arc::new(super::super::socket_owner::SocketOwner::Native(
                NativeSocket::new(socket, true).unwrap(),
            ));
            let reader = socket.clone();
            let receive = std::thread::spawn(move || {
                let mut messages = Messages(vec![Message {
                    name: None,
                    vectors: Some(vec![Some(vec![0xa5; 8])]),
                    control: None,
                    flags: [0; 4],
                    length: 123,
                }]);
                messages.transfer(&reader, 0, true)
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while !socket.native().unwrap().has_waiter() {
                assert!(
                    Instant::now() < deadline,
                    "receive must enter native readiness wait"
                );
                std::thread::yield_now();
            }
            socket.close().unwrap();
            assert_eq!(receive.join().unwrap(), Err(BsdError::Errno(expected)));
        }
    }
}
