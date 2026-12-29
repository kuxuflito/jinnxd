//! Cancellable host I/O. Guest blocking mode does not block a native syscall.
use super::{
    descriptor_wait::Waiters,
    error::{BsdError, BsdResult},
    sockets::errno,
};
use polling::{Event, Events, Poller};
use socket2::Socket;
use std::{
    io,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

struct State {
    socket: Option<Arc<Socket>>,
    blocking: bool,
    listening: bool,
    has_endpoint: bool,
    connected: bool,
    connect_pending: bool,
    #[cfg(target_os = "linux")]
    handle_disconnected: bool,
    #[cfg(target_os = "linux")]
    read_timeout_millis: Option<i32>,
    #[cfg(target_os = "linux")]
    write_timeout_millis: Option<i32>,
    active: usize,
    active_io: usize,
    waiters: Waiters,
}
enum IoTimeout {
    Receive,
    Send,
    Infinite,
}
pub struct NativeSocket {
    state: Mutex<State>,
    finished: Condvar,
    connection_oriented: bool,
    interface_id: String,
    protocol: i32,
    blocking_warned: std::sync::atomic::AtomicBool,
}
impl NativeSocket {
    pub fn new(socket: Socket, blocking: bool) -> io::Result<Self> {
        let bound = socket
            .local_addr()?
            .as_socket()
            .is_some_and(|address| address.port() != 0);
        Self::new_with_interface(socket, blocking, "0".into(), bound)
    }
    pub(super) fn new_with_interface(
        socket: Socket,
        blocking: bool,
        interface_id: String,
        bound: bool,
    ) -> io::Result<Self> {
        let kind = socket.r#type()?;
        let connection_oriented = kind == socket2::Type::STREAM;
        // Infer protocol labels for logs from the socket type.
        let protocol = if connection_oriented {
            6
        } else if kind == socket2::Type::DGRAM {
            17
        } else {
            1
        };
        socket.set_nonblocking(true)?;
        let connected = socket.peer_addr().is_ok();
        Ok(Self {
            state: Mutex::new(State {
                socket: Some(Arc::new(socket)),
                blocking,
                listening: false,
                has_endpoint: bound,
                connected,
                connect_pending: false,
                #[cfg(target_os = "linux")]
                handle_disconnected: false,
                #[cfg(target_os = "linux")]
                read_timeout_millis: None,
                #[cfg(target_os = "linux")]
                write_timeout_millis: None,
                active: 0,
                active_io: 0,
                waiters: Waiters::default(),
            }),
            finished: Condvar::new(),
            connection_oriented,
            interface_id,
            protocol,
            blocking_warned: std::sync::atomic::AtomicBool::new(false),
        })
    }
    pub(super) fn protocol(&self) -> i32 {
        self.protocol
    }
    pub(super) fn take_blocking_warning(&self) -> bool {
        !self
            .blocking_warned
            .swap(true, std::sync::atomic::Ordering::Relaxed)
    }
    pub(super) fn interface_id(&self) -> &str {
        &self.interface_id
    }
    pub(super) fn ensure_interface_bound(&self) -> BsdResult<()> {
        if self.interface_id != "0" && !self.is_bound() {
            let selected = super::interfaces::get_local_interface(&self.interface_id)
                .map_err(|error| match error {
                    jinnxd_ipc::ServiceFault::Native(error) => BsdError::Native(Arc::from(error)),
                    _ => BsdError::Unsupported("network interface selection failed"),
                })?
                .ok_or(BsdError::Unsupported(
                    "selected network interface is absent",
                ))?;
            self.bind((selected.ipv4_address, 0).into())?;
        }
        Ok(())
    }
    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap().socket.is_none()
    }
    pub(super) fn connection_oriented(&self) -> bool {
        self.connection_oriented
    }
    #[cfg(test)]
    pub(super) fn has_waiter(&self) -> bool {
        self.state.lock().unwrap().waiters.is_waiting()
    }
    pub fn blocking(&self) -> BsdResult<bool> {
        let state = self.state.lock().unwrap();
        state.socket.as_ref().ok_or(BsdError::Disposed("socket"))?;
        Ok(state.blocking)
    }
    pub fn set_blocking(&self, blocking: bool) -> BsdResult<()> {
        let mut state = self.state.lock().unwrap();
        state.socket.as_ref().ok_or(BsdError::Disposed("socket"))?;
        state.blocking = blocking;
        Ok(())
    }
    pub(super) fn socket(&self) -> BsdResult<SocketLease<'_>> {
        let mut state = self.state.lock().unwrap();
        let socket = state.socket.clone().ok_or(BsdError::Disposed("socket"))?;
        state.active += 1;
        Ok(SocketLease {
            owner: self,
            socket: Some(socket),
            io: false,
        })
    }
    pub(super) fn io_error(&self, error: io::Error) -> BsdError {
        self.socket_error(errno(error).into(), false)
    }
    pub(super) fn option_error(&self, error: BsdError) -> BsdError {
        self.socket_error(error, true)
    }
    fn socket_error(&self, error: BsdError, option: bool) -> BsdError {
        if let BsdError::Errno(code) = error {
            // Transient errors preserve the connected state.
            let transient = matches!(code, 11 | 105 | 110)
                || if cfg!(windows) {
                    matches!(code, 995 | 997) // Cancellation and pending I/O retain native Windows codes.
                } else {
                    code == 125 // Unix cancellation.
                };
            if !(transient || option && matches!(code, 92 | 95)) {
                self.state.lock().unwrap().connected = false;
            }
        }
        error
    }
    pub(super) fn bind(&self, address: std::net::SocketAddr) -> BsdResult<()> {
        self.socket()?
            .bind(&address.into())
            .map_err(|error| self.io_error(error))?;
        self.state.lock().unwrap().has_endpoint = true;
        Ok(())
    }
    pub(super) fn listen(&self, backlog: i32) -> BsdResult<()> {
        self.socket()?
            .listen(backlog)
            .map_err(|error| self.io_error(error))?;
        self.state.lock().unwrap().listening = true;
        Ok(())
    }
    pub(super) fn validate_accept(&self) -> BsdResult<()> {
        let state = self.state.lock().unwrap();
        state.socket.as_ref().ok_or(BsdError::Disposed("socket"))?;
        if !state.has_endpoint {
            return Err(BsdError::Unsupported("accept requires bound socket"));
        }
        if !state.listening {
            return Err(BsdError::Unsupported("accept requires listening socket"));
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    pub(super) fn record_timeout(&self, readable: bool, millis: i32) {
        let mut state = self.state.lock().unwrap();
        if readable {
            state.read_timeout_millis = Some(millis);
        } else {
            state.write_timeout_millis = Some(millis);
        }
    }
    pub(super) fn ready(&self, readable: bool) -> BsdResult<bool> {
        let lease = self.socket()?;
        socket_ready(&lease, readable).map_err(|error| self.socket_error(error, false))
    }
    pub(super) fn connected(&self) -> BsdResult<bool> {
        let lease = self.socket()?;
        let pending = self.state.lock().unwrap().connect_pending;
        if let Some(connected) = if pending {
            connect_completed(&lease)?
        } else {
            None
        } {
            let mut state = self.state.lock().unwrap();
            state.connected = connected;
            state.has_endpoint |= connected;
            state.connect_pending = false;
        }
        Ok(self.state.lock().unwrap().connected)
    }
    pub(super) fn record_connect(&self, connected: bool, pending: bool) {
        let mut state = self.state.lock().unwrap();
        state.connected = connected;
        state.has_endpoint |= connected;
        state.connect_pending = pending;
    }
    pub(super) fn record_bound(&self) {
        self.state.lock().unwrap().has_endpoint = true;
    }
    pub(super) fn is_bound(&self) -> bool {
        self.state.lock().unwrap().has_endpoint
    }
    pub(super) fn start_connect(
        &self,
        socket: &Socket,
        address: &socket2::SockAddr,
    ) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if self.state.lock().unwrap().handle_disconnected {
            // Reject a handle marked disconnected, even if the preceding native
            // shutdown failed with ENOTCONN.
            return Err(io::Error::from_raw_os_error(106));
        }
        socket.connect(address)
    }
    pub(super) fn disconnect_fresh(&self) -> BsdResult<()> {
        let socket = self.socket()?;
        #[cfg(target_os = "linux")]
        {
            self.state.lock().unwrap().handle_disconnected = true;
            // The socket-exemption command passes a fresh socket; native shutdown
            // fails before a connected socket would need replacement.
            socket
                .shutdown(std::net::Shutdown::Both)
                .map_err(|error| self.io_error(error))
        }
        #[cfg(windows)]
        {
            disconnect_reusable(&socket).map_err(|error| self.socket_error(error, false))?;
            self.state.lock().unwrap().connected = false;
            Ok(())
        }
    }
    pub(super) fn shutdown(&self, how: std::net::Shutdown) -> BsdResult<()> {
        self.socket()?
            .shutdown(how)
            .map_err(|error| self.io_error(error))?;
        self.state.lock().unwrap().connected = false;
        Ok(())
    }
    pub(super) fn read_timeout(&self) -> BsdResult<Option<Duration>> {
        let socket = self.socket()?;
        #[cfg(target_os = "linux")]
        if let Some(millis) = self.state.lock().unwrap().read_timeout_millis {
            // Return the requested timeout rather than the value rounded by the kernel.
            return Ok(if millis > 0 {
                Some(Duration::from_millis(millis as u64))
            } else {
                None
            });
        }
        socket
            .read_timeout()
            .map_err(|error| self.option_error(errno(error).into()))
    }
    pub(super) fn set_read_timeout(&self, timeout: Option<Duration>) -> BsdResult<()> {
        let socket = self.socket()?;
        #[cfg(target_os = "linux")]
        self.record_timeout(
            true,
            timeout.map_or(0, |timeout| timeout.as_millis() as i32),
        );
        socket
            .set_read_timeout(timeout)
            .map_err(|error| self.option_error(errno(error).into()))
    }
    pub fn close(&self) {
        let mut state = self.state.lock().unwrap();
        let Some(socket) = state.socket.take() else {
            return;
        };
        if state.active_io != 0 {
            // Abort the connection when closing cancels an active operation.
            let _ = socket.set_linger(Some(Duration::ZERO));
        }
        state.waiters.notify();
        drop(socket);
        while state.active != 0 {
            state = self.finished.wait(state).unwrap();
        }
    }
    /// Reports this socket's readiness, and its close, to `poller` until the registration drops.
    pub(super) fn register(
        &self,
        poller: &Arc<Poller>,
        interest: Event,
    ) -> BsdResult<Registration<'_>> {
        let socket = match self.socket() {
            Err(BsdError::Disposed(_)) => return Err(103.into()),
            socket => socket?,
        };
        // SAFETY: `Registration` removes the entry before it drops the lease that keeps the
        // socket open.
        unsafe {
            poller.add(&*socket, interest).map_err(errno)?;
        }
        let registration = Registration {
            poller: poller.clone(),
            socket,
        };
        let mut state = self.state.lock().unwrap();
        if state.socket.is_none() {
            drop(state);
            return Err(103.into());
        }
        state.waiters.add(poller);
        drop(state);
        Ok(registration)
    }
    /// Notifies `poller` when this socket closes.
    pub(super) fn add_waiter(&self, poller: &Arc<Poller>) {
        self.state.lock().unwrap().waiters.add(poller);
    }
    pub fn io<T>(
        &self,
        readable: bool,
        dont_wait: bool,
        action: impl FnMut(&Socket) -> io::Result<T>,
    ) -> BsdResult<T> {
        self.io_with_timeout(
            readable,
            dont_wait,
            if readable {
                IoTimeout::Receive
            } else {
                IoTimeout::Send
            },
            action,
        )
    }
    pub(super) fn accept(&self) -> BsdResult<(Socket, socket2::SockAddr)> {
        // Blocking accept waits indefinitely, independently of the receive timeout.
        self.io_with_timeout(true, false, IoTimeout::Infinite, Socket::accept)
    }
    fn io_with_timeout<T>(
        &self,
        readable: bool,
        dont_wait: bool,
        timeout_mode: IoTimeout,
        mut action: impl FnMut(&Socket) -> io::Result<T>,
    ) -> BsdResult<T> {
        let (socket, blocking) = {
            let mut state = self.state.lock().unwrap();
            let socket = state.socket.clone().ok_or(BsdError::Disposed("socket"))?;
            state.active += 1;
            state.active_io += 1;
            (socket, state.blocking && !dont_wait)
        };
        let operation = SocketLease {
            owner: self,
            socket: Some(socket),
            io: true,
        };
        let socket = operation.socket.as_ref().unwrap();
        let timeout = match timeout_mode {
            IoTimeout::Receive => socket.read_timeout(),
            IoTimeout::Send => socket.write_timeout(),
            IoTimeout::Infinite => Ok(None),
        }
        .map_err(errno)?;
        #[cfg(target_os = "linux")]
        let recorded_timeout = {
            let state = self.state.lock().unwrap();
            match timeout_mode {
                IoTimeout::Receive => state.read_timeout_millis,
                IoTimeout::Send => state.write_timeout_millis,
                IoTimeout::Infinite => None,
            }
        };
        #[cfg(target_os = "linux")]
        let timeout = {
            match recorded_timeout {
                Some(millis) if millis > 0 => Some(Duration::from_millis(millis as u64)),
                Some(_) => None,
                None => timeout,
            }
        };
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        loop {
            if self.is_closed() {
                return Err(103.into());
            }
            match action(socket) {
                Ok(value) => return Ok(value),
                // Retry interrupted native operations on Linux.
                Err(error)
                    if cfg!(target_os = "linux") && error.kind() == io::ErrorKind::Interrupted =>
                {
                    continue;
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock && blocking => {}
                Err(error) => return Err(self.io_error(error)),
            }
            #[cfg(target_os = "linux")]
            if recorded_timeout.is_some_and(|timeout| timeout < -1) {
                // A failed native option write preserves the unchecked logical timeout.
                // Attempt immediate I/O before validating the timeout for a readiness wait.
                return Err(BsdError::Unsupported("negative socket timeout"));
            }
            let poller = Arc::new(Poller::new().map_err(errno)?);
            let interest = if readable {
                Event::readable(0)
            } else {
                Event::writable(0)
            };
            let registration = self.register(&poller, interest)?;
            let remaining =
                deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            let mut events = Events::new();
            let count = poller.wait(&mut events, remaining).map_err(errno)?;
            drop(registration);
            if self.is_closed() {
                return Err(103.into());
            }
            if count == 0 && deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return Err(110.into());
            }
        }
    }
}

#[cfg(windows)]
fn disconnect_reusable(socket: &Socket) -> BsdResult<()> {
    use std::{mem::size_of, os::windows::io::AsRawSocket, ptr};
    use windows_sys::Win32::Networking::WinSock::{
        LPFN_DISCONNECTEX, SIO_GET_EXTENSION_FUNCTION_POINTER, TF_REUSE_SOCKET, WSAGetLastError,
        WSAID_DISCONNECTEX, WSAIoctl,
    };
    let handle = socket.as_raw_socket() as usize;
    let mut disconnect: LPFN_DISCONNECTEX = None;
    let mut returned = 0;
    // The caller retains the socket lease. The GUID and function-pointer output
    // remain live for this synchronous lookup; no OVERLAPPED is supplied.
    let result = unsafe {
        WSAIoctl(
            handle,
            SIO_GET_EXTENSION_FUNCTION_POINTER,
            (&WSAID_DISCONNECTEX as *const windows_sys::core::GUID).cast(),
            size_of::<windows_sys::core::GUID>() as u32,
            (&mut disconnect as *mut LPFN_DISCONNECTEX).cast(),
            size_of::<LPFN_DISCONNECTEX>() as u32,
            &mut returned,
            ptr::null_mut(),
            None,
        )
    };
    if result == -1 {
        return Err(errno(io::Error::from_raw_os_error(unsafe { WSAGetLastError() })).into());
    }
    let disconnect = disconnect.ok_or(BsdError::Unsupported("DisconnectEx function pointer"))?;
    // Disconnect synchronously with TF_REUSE_SOCKET and reserved zero,
    // independently of the guest blocking mode.
    if unsafe { disconnect(handle, ptr::null_mut(), TF_REUSE_SOCKET, 0) } == 0 {
        return Err(errno(io::Error::from_raw_os_error(unsafe { WSAGetLastError() })).into());
    }
    Ok(())
}
pub(super) struct SocketLease<'a> {
    owner: &'a NativeSocket,
    socket: Option<Arc<Socket>>,
    io: bool,
}
impl std::ops::Deref for SocketLease<'_> {
    type Target = Socket;
    fn deref(&self) -> &Socket {
        self.socket.as_ref().unwrap()
    }
}
impl Drop for SocketLease<'_> {
    fn drop(&mut self) {
        // Release the final native handle before close observes the completed I/O.
        self.socket.take();
        let mut state = self.owner.state.lock().unwrap();
        state.active -= 1;
        if self.io {
            state.active_io -= 1;
        }
        self.owner.finished.notify_all();
    }
}
/// A socket's entry in a poller.
pub(super) struct Registration<'a> {
    poller: Arc<Poller>,
    socket: SocketLease<'a>,
}
impl Registration<'_> {
    /// Reports the socket's readiness once more.
    pub(super) fn rearm(&self, interest: Event) -> BsdResult<()> {
        Ok(self.poller.modify(&*self.socket, interest).map_err(errno)?)
    }
}
impl Drop for Registration<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.poller.delete(&*self.socket) {
            log::error!(target: "ServiceBsd", "Removing a socket from a wait failed: {error}");
        }
    }
}

// Poll(0) retains the original socket handle for one stack-only native query.
#[cfg(target_os = "linux")]
fn socket_ready(socket: &Socket, readable: bool) -> BsdResult<bool> {
    use std::os::fd::AsRawFd;
    let interest = if readable {
        libc::POLLIN
    } else {
        libc::POLLOUT
    };
    let mut fd = libc::pollfd {
        fd: socket.as_raw_fd(),
        events: interest,
        revents: 0,
    };
    // The lease keeps this fd valid; poll writes only this initialized stack record.
    let result = unsafe { libc::poll(&mut fd, 1, 0) };
    if result < 0 {
        return Err(errno(io::Error::last_os_error()).into());
    }
    let mask = if readable {
        libc::POLLIN | libc::POLLHUP
    } else {
        libc::POLLOUT
    };
    Ok(fd.revents & mask != 0)
}
#[cfg(windows)]
fn socket_ready(socket: &Socket, readable: bool) -> BsdResult<bool> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{FD_SET, TIMEVAL, WSAGetLastError, select};
    let mut set = FD_SET {
        fd_count: 1,
        fd_array: [0; 64],
    };
    set.fd_array[0] = socket.as_raw_socket() as usize;
    let timeout = TIMEVAL {
        tv_sec: 0,
        tv_usec: 0,
    };
    let none = std::ptr::null_mut();
    // Select mutates one stack fd set, with its original handle retained by the lease.
    let result = unsafe {
        select(
            0,
            if readable { &mut set } else { none },
            if readable { none } else { &mut set },
            none,
            &timeout,
        )
    };
    if result == -1 {
        return Err(errno(io::Error::from_raw_os_error(unsafe { WSAGetLastError() })).into());
    }
    Ok(set.fd_count != 0)
}

#[cfg(target_os = "linux")]
fn connect_completed(socket: &Socket) -> BsdResult<Option<bool>> {
    if socket_ready(socket, false)? {
        Ok(Some(socket.take_error().map_err(errno)?.is_none()))
    } else {
        Ok(None)
    }
}
#[cfg(windows)]
fn connect_completed(socket: &Socket) -> BsdResult<Option<bool>> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{FD_SET, TIMEVAL, WSAGetLastError, select};
    let mut write = FD_SET {
        fd_count: 1,
        fd_array: [0; 64],
    };
    write.fd_array[0] = socket.as_raw_socket() as usize;
    let mut exception = write;
    let timeout = TIMEVAL {
        tv_sec: 0,
        tv_usec: 0,
    };
    // Check exceptional readiness first without consuming SO_ERROR on Windows.
    let result = unsafe {
        select(
            0,
            std::ptr::null_mut(),
            &mut write,
            &mut exception,
            &timeout,
        )
    };
    if result == -1 {
        return Err(errno(io::Error::from_raw_os_error(unsafe { WSAGetLastError() })).into());
    }
    Ok(if exception.fd_count != 0 {
        Some(false)
    } else if write.fd_count != 0 {
        Some(true)
    } else {
        None
    })
}
