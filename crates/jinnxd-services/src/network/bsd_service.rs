//! BSD clients share guest descriptors by the PID carried by kernel IPC.
use super::sockets::BsdContext;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

/// Creates BSD client sessions on the dedicated BSD receiving host.
pub fn hle_factories(
    runtime: Arc<BsdRuntime>,
    server: Arc<jinnxd_kernel::service_host::HostedServer>,
) -> Vec<(
    jinnxd_ipc::sm::ServiceName,
    jinnxd_kernel::service_host::SmServiceFactory,
)> {
    use jinnxd_ipc::sm::ServiceName;
    use jinnxd_kernel::service_host::{HostedService, SmServiceFactory};
    [("bsd:u", false), ("bsd:s", true)]
        .into_iter()
        .map(|(name, privileged)| {
            let runtime = runtime.clone();
            let server = server.clone();
            let factory: SmServiceFactory = Arc::new(move |_| {
                Ok(HostedService {
                    object: Arc::new(BsdService::new(runtime.clone(), privileged)),
                    server: Some(server.clone()),
                })
            });
            (ServiceName::decode(name.as_bytes()).unwrap(), factory)
        })
        .collect()
}

#[derive(Default)]
pub struct BsdRuntime {
    contexts: Mutex<HashMap<u64, Arc<BsdContext>>>,
    config: Arc<RwLock<super::ldn::LocalWirelessConfig>>,
    active_proxy: Arc<super::ldn::proxy::ActiveProxy>,
}
impl BsdRuntime {
    pub fn new(
        config: Arc<RwLock<super::ldn::LocalWirelessConfig>>,
        active_proxy: Arc<super::ldn::proxy::ActiveProxy>,
    ) -> Self {
        Self {
            contexts: Mutex::new(HashMap::new()),
            config,
            active_proxy,
        }
    }
    fn create_socket(
        &self,
        family: i32,
        kind: i32,
        protocol: i32,
        privileged: bool,
    ) -> super::error::BsdResult<super::socket_owner::SocketOwner> {
        let parameters = super::sockets::socket_parameters(family, kind, protocol, privileged)?;
        if let Some(socket) = self
            .active_proxy
            .socket(family, parameters.kind, parameters.protocol)
        {
            log::info!(target: "Msg::ServiceBsd", "Socket is using LDN proxy");
            socket.set_blocking(parameters.blocking)?;
            return Ok(super::socket_owner::SocketOwner::Ldn(socket));
        }
        if self.active_proxy.is_active() {
            log::warn!(
                target: "Msg::ServiceBsd",
                "LDN proxy does not support socket {}, {}, {}",
                match family {
                    0 => "Unspecified".to_owned(),
                    2 => "InterNetwork".to_owned(),
                    28 => "InterNetworkV6".to_owned(),
                    other => other.to_string(),
                },
                match parameters.kind {
                    1 => "Stream".to_owned(),
                    2 => "Dgram".to_owned(),
                    3 => "Raw".to_owned(),
                    4 => "Rdm".to_owned(),
                    5 => "Seqpacket".to_owned(),
                    other => other.to_string(),
                },
                super::sockets::protocol_type_name(parameters.protocol)
            );
        } else {
            log::info!(target: "Msg::ServiceBsd", "Opening socket using host networking stack");
        }
        let interface_id = self.config.read().unwrap().interface_id.clone();
        let socket = super::sockets::create_native_socket(parameters)?;
        Ok(super::socket_owner::SocketOwner::Native(
            super::native_socket::NativeSocket::new_with_interface(
                socket,
                parameters.blocking,
                interface_id,
                false,
            )
            .map_err(super::sockets::errno)?,
        ))
    }
    pub fn context(&self, pid: u64) -> Option<Arc<BsdContext>> {
        self.contexts.lock().unwrap().get(&pid).cloned()
    }
    fn register(&self, pid: u64) -> Arc<BsdContext> {
        self.contexts
            .lock()
            .unwrap()
            .entry(pid)
            .or_default()
            .clone()
    }
    /// Closes every client's descriptors, which ends the socket calls that wait on them.
    pub fn close_all(&self) {
        let contexts = std::mem::take(&mut *self.contexts.lock().unwrap());
        for context in contexts.into_values() {
            if let Err(error) = context.clear() {
                log::warn!(target: "ServiceBsd", "Closing a descriptor at shutdown failed: {error}");
            }
        }
    }
}
pub struct BsdService {
    runtime: Arc<BsdRuntime>,
    privileged: bool,
    context: Mutex<Option<Arc<BsdContext>>>,
}
impl BsdService {
    pub fn new(runtime: Arc<BsdRuntime>, privileged: bool) -> Self {
        Self {
            runtime,
            privileged,
            context: Mutex::new(None),
        }
    }
    /// Binds the session to the client process the request's PID names.
    fn register_client(&self, request: &RequestContext<'_>) -> Result<(), ServiceFault> {
        let pid = request
            .message
            .pid()
            .ok_or_else(|| native("missing BSD PID"))?;
        *self.context.lock().unwrap() = Some(self.runtime.register(pid));
        Ok(())
    }
    fn execute(&self, request: &mut RequestContext<'_>) -> Result<Vec<u8>, ServiceFault> {
        // Switch 2 programs register with 36: 16 bytes of configuration and
        // the PID, with no transfer memory; the reply is a bsd errno.
        if request.command_id == 36 {
            scalar::<16>(request.data, 0)?;
            self.register_client(request)?;
            crate::stub!(class "ServiceBsd", "RegisterClient");
            return Ok(0i32.to_le_bytes().to_vec());
        }
        if request.command_id == 0 {
            self.register_client(request)?;
            crate::stub!(class "ServiceBsd", "RegisterClient");
            let copied = request
                .message
                .copy_handles()
                .next()
                .ok_or_else(|| native("missing transfer memory"))?;
            crate::receiving_host(request.host)?.close_handle(copied)?;
            return Ok(0i32.to_le_bytes().to_vec());
        }
        if request.command_id == 1 {
            let unknown = u64::from_le_bytes(scalar(request.data, 0)?);
            crate::stub!(class "ServiceBsd", "StartMonitoring", "unknown0" = unknown);
            return Ok(vec![]);
        }
        if matches!(request.command_id, 2 | 3) {
            let family = i32::from_le_bytes(scalar(request.data, 0)?);
            let kind = i32::from_le_bytes(scalar(request.data, 4)?);
            let protocol = i32::from_le_bytes(scalar(request.data, 8)?);
            log::info!(
                target: "Msg::ServiceBsd",
                "Creating socket with domain={}, type={}, protocol={}",
                match family as u32 {
                    0 => "Unspecified".to_owned(),
                    2 => "InterNetwork".to_owned(),
                    28 => "InterNetworkV6".to_owned(),
                    u32::MAX => "Unknown".to_owned(),
                    other => other.to_string(),
                },
                match kind {
                    1 => "Stream".to_owned(),
                    2 => "Dgram".to_owned(),
                    3 => "Raw".to_owned(),
                    4 => "Rdm".to_owned(),
                    5 => "Seqpacket".to_owned(),
                    0x0fffffff => "TypeMask".to_owned(),
                    other => other.to_string(),
                },
                super::sockets::protocol_type_name(protocol)
            );
            // Validate and create the host socket before accessing the client's
            // nullable BSD context to register its descriptor.
            let created = self
                .runtime
                .create_socket(family, kind, protocol, self.privileged);
            let socket = match created {
                Ok(created) => created,
                Err(super::error::BsdError::Errno(errno)) => return Ok(bsd_values(-1, errno)),
                Err(error) => return Err(ServiceFault::Native(Box::new(error))),
            };
            let owner = self
                .context
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| native("BSD context is null"))?;
            let fd = owner.register_owner(socket);
            let descriptor = owner.descriptor(fd).unwrap();
            if request.command_id == 3 {
                log::info!(target: "ServiceBsd", "SocketInternal: Disconnecting exempt socket.");
                // Disconnect faults retain the newly registered descriptor.
                descriptor
                    .socket()
                    .and_then(|socket| socket.disconnect_fresh())
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            }
            return Ok(bsd_values(fd, 0));
        }
        if request.command_id == 4 {
            let flags = i32::from_le_bytes(scalar(request.data, 0)?);
            let range = request.input_buffer(0);
            let length = usize::try_from(range.size)
                .ok()
                .filter(|length| *length <= i32::MAX as usize)
                .ok_or_else(|| native("byte array length overflow"))?;
            let mut bytes = vec![0; length];
            request
                .host
                .read(range.address, &mut bytes)
                .map_err(ServiceFault::Host)?;
            let result = bsd_values(-1, 95);
            crate::stub!(
                class "ServiceBsd",
                "Open",
                "path" = crate::text::ascii(&bytes),
                "flags" = flags
            );
            return Ok(result);
        }
        if request.command_id == 5 {
            return self.select(request);
        }
        if request.command_id == 6 {
            return self.poll(request);
        }
        if request.command_id == 7 {
            let result = bsd_values(-1, 95);
            crate::stub!(class "ServiceBsd", "Sysctl");
            return Ok(result);
        }
        if request.command_id == 23 {
            let how = i32::from_le_bytes(scalar(request.data, 0)?);
            if !(0..=2).contains(&how) {
                return Ok(bsd_values(-1, 22));
            }
        }
        if request.command_id == 27 {
            scalar::<4>(request.data, 0)?;
            scalar::<8>(request.data, 4)?;
            if !self.privileged {
                return Ok(bsd_values(-1, 2));
            }
        }
        if request.command_id == 17 {
            let fd = i32::from_le_bytes(scalar(request.data, 0)?);
            let level = i32::from_le_bytes(scalar(request.data, 4)?);
            let option = i32::from_le_bytes(scalar(request.data, 8)?);
            let range = request.output_buffer(0);
            let length = narrowed_length(range.size)?;
            let mut region = crate::receiving_host(request.host)?
                .acquire_writable_region(range.address, length)?;
            let owner = self
                .context
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| native("BSD context is null"))?;
            let result = match owner.descriptor(fd) {
                Err(error) => Err(error),
                Ok(descriptor) => match descriptor.socket() {
                    Err(error) => Err(error),
                    Ok(_) if super::socket_options::clears_on_unsupported_get(level, option) => {
                        super::socket_options::log_rejected("Unsupported", false, level, option);
                        // Direct views mutate the acquired backing immediately; staged
                        // views discard the clear because the error path skips writeback.
                        region.clear()?;
                        Err(95.into())
                    }
                    Ok(socket) => match super::socket_options::validate(level, option, false) {
                        Err(error) => {
                            super::socket_options::log_rejected("Invalid", false, level, option);
                            Err(error)
                        }
                        Ok(()) => {
                            let mut bytes = Vec::new();
                            bytes
                                .try_reserve_exact(region.size())
                                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                            bytes.resize(region.size(), 0);
                            super::socket_options::get(socket, level, option, &mut bytes)
                                .map(|()| bytes)
                        }
                    },
                },
            };
            return match result {
                Ok(bytes) => {
                    region.write(0, &bytes)?;
                    region.commit()?;
                    Ok(bsd_values(0, 0))
                }
                Err(super::error::BsdError::Errno(errno)) => Ok(bsd_values(-1, errno)),
                Err(error) => Err(ServiceFault::Native(Box::new(error))),
            };
        }
        if matches!(request.command_id, 8 | 9 | 25) {
            return self.receive(request);
        }
        if matches!(request.command_id, 29 | 30) {
            return self.mmsg(request);
        }
        // Acquire the buffer region before looking up the descriptor.
        let prepared = if matches!(request.command_id, 10 | 11 | 21 | 24) {
            let fd = i32::from_le_bytes(scalar(request.data, 0)?);
            if matches!(request.command_id, 10 | 11) {
                scalar::<4>(request.data, 4)?;
            }
            if request.command_id == 21 {
                scalar::<4>(request.data, 4)?;
                scalar::<4>(request.data, 8)?;
            }
            let range = request.input_buffer(0);
            let mut bytes = vec![0; narrowed_length(range.size)?];
            if !bytes.is_empty() {
                request
                    .host
                    .read(range.address, &mut bytes)
                    .map_err(ServiceFault::Host)?;
            }
            Some((fd, range, bytes))
        } else {
            None
        };
        let owner = self
            .context
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("BSD context is null"))?;
        let mut suffix = vec![];
        let operation: super::error::BsdResult<i32> = match request.command_id {
            13 | 14 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                match owner.descriptor(fd) {
                    Err(error) => Err(error),
                    Ok(descriptor) => match descriptor.socket() {
                        Err(error) => Err(error),
                        Ok(socket) => {
                            let mut bytes = [0; 16];
                            request
                                .host
                                .read(request.input_buffer(0).address, &mut bytes)
                                .map_err(ServiceFault::Host)?;
                            let address = std::net::SocketAddr::from((
                                std::net::Ipv4Addr::new(bytes[4], bytes[5], bytes[6], bytes[7]),
                                u16::from_be_bytes([bytes[2], bytes[3]]),
                            ));
                            if request.command_id == 13 {
                                socket.bind(address).map(|_| 0)
                            } else {
                                super::sockets::connect_socket(socket, address).map(|_| 0)
                            }
                        }
                    },
                }
            }
            15 | 16 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                match owner.descriptor(fd) {
                    Err(error) => Err(error),
                    Ok(descriptor) => match descriptor.socket() {
                        Err(error) => Err(error),
                        Ok(socket) => {
                            let address = if request.command_id == 15 {
                                socket.remote_endpoint()
                            } else {
                                socket.local_endpoint()
                            };
                            match address {
                                Err(error) => Err(error),
                                Ok(None) if request.command_id == 15 => Err(107.into()),
                                Ok(address) => {
                                    let mut bytes = [0; 16];
                                    if let Some(address) =
                                        address.filter(|address| address.port() != 0)
                                    {
                                        let std::net::IpAddr::V4(ip) = address.ip() else {
                                            return Err(native(
                                                "IPv6 socket address cannot be encoded in an IPv4 reply",
                                            ));
                                        };
                                        bytes[1] = 2;
                                        bytes[2..4].copy_from_slice(&address.port().to_be_bytes());
                                        bytes[4..8].copy_from_slice(&ip.octets());
                                    }
                                    request
                                        .host
                                        .write(request.output_buffer(0).address, &bytes)
                                        .map_err(ServiceFault::Host)?;
                                    suffix = bsd_values(0, 0);
                                    suffix.extend_from_slice(&16u32.to_le_bytes());
                                    Ok(0)
                                }
                            }
                        }
                    },
                }
            }
            12 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                match owner.accept(fd) {
                    Err(error) => Err(error),
                    Ok((fd, address)) => {
                        let bytes = sockaddr(address)?;
                        request
                            .host
                            .write(request.output_buffer(0).address, &bytes)
                            .map_err(ServiceFault::Host)?;
                        let mut response = bsd_values(fd, 0);
                        response.extend_from_slice(&16u32.to_le_bytes());
                        return Ok(response);
                    }
                }
            }
            21 => {
                let (fd, _range, bytes) = prepared.unwrap();
                let level = i32::from_le_bytes(scalar(request.data, 4)?);
                let option = i32::from_le_bytes(scalar(request.data, 8)?);
                owner.descriptor(fd).and_then(|descriptor| {
                    super::socket_options::set(descriptor.socket()?, level, option, &bytes)
                        .map(|_| 0)
                })
            }
            18 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                let backlog = i32::from_le_bytes(scalar(request.data, 4)?);
                if owner
                    .descriptor(fd)
                    .and_then(|descriptor| descriptor.socket().map(|_| ()))
                    .is_err()
                {
                    log::warn!(target: "Msg::ServiceBsd", "Invalid socket fd '{fd}'.");
                }
                owner.listen(fd, backlog).map(|_| 0)
            }
            19 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                let command = i32::from_le_bytes(scalar(request.data, 4)?);
                scalar::<4>(request.data, 8)?;
                match owner
                    .descriptor(fd)
                    .and_then(|descriptor| descriptor.socket().map(|_| ()))
                {
                    Err(error) => Err(error),
                    Ok(()) if command == 0x40047307 => {
                        request
                            .host
                            .write(request.output_buffer(0).address, &0i32.to_le_bytes())
                            .map_err(ServiceFault::Host)?;
                        Ok(0)
                    }
                    Ok(()) => {
                        log::warn!(target: "ServiceBsd", "Ioctl: Unsupported Ioctl Cmd: {command}");
                        Err(95.into())
                    }
                }
            }
            22 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                let how = i32::from_le_bytes(scalar(request.data, 4)?);
                match owner.descriptor(fd) {
                    Err(error) => Err(error),
                    Ok(descriptor) => shutdown_captured(&descriptor, how).map(|_| 0),
                }
            }
            23 => owner
                .shutdown_all(
                    shutdown_direction(i32::from_le_bytes(scalar(request.data, 0)?)).unwrap(),
                )
                .map(|_| 0),
            20 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                let command = i32::from_le_bytes(scalar(request.data, 4)?);
                let argument = i32::from_le_bytes(scalar(request.data, 8)?);
                match command {
                    3 => owner
                        .blocking(fd)
                        .map(|blocking| if blocking { 0 } else { 0x800 }),
                    4 => owner.set_blocking(fd, argument & 0x800 == 0).map(|_| 0),
                    _ => match owner
                        .descriptor(fd)
                        .and_then(|descriptor| descriptor.socket().map(|_| ()))
                    {
                        Ok(()) => Err(95.into()),
                        Err(error) => Err(error),
                    },
                }
            }
            10 | 11 | 24 => {
                let (fd, _range, bytes) = prepared.unwrap();
                if request.command_id == 24 {
                    owner.write(fd, &bytes).map(|count| count as i32)
                } else {
                    let flags = i32::from_le_bytes(scalar(request.data, 4)?);
                    match owner.descriptor(fd) {
                        Err(error) => Err(error),
                        Ok(descriptor) => match descriptor.socket() {
                            Err(error) => Err(error),
                            Ok(socket) if request.command_id == 11 => {
                                let mut address = [0; 16];
                                request
                                    .host
                                    .read(request.input_buffer(1).address, &mut address)
                                    .map_err(ServiceFault::Host)?;
                                let address = std::net::SocketAddr::from((
                                    std::net::Ipv4Addr::new(
                                        address[4], address[5], address[6], address[7],
                                    ),
                                    u16::from_be_bytes([address[2], address[3]]),
                                ));
                                super::sockets::send_to_socket(socket, &bytes, flags, address)
                                    .map(|count| count as i32)
                            }
                            Ok(socket) => super::sockets::send_socket(socket, &bytes, flags)
                                .map(|count| count as i32),
                        },
                    }
                }
            }
            26 => owner
                .close(i32::from_le_bytes(scalar(request.data, 0)?))
                .map(|_| 0),
            27 => {
                let fd = i32::from_le_bytes(scalar(request.data, 0)?);
                scalar::<8>(request.data, 4)?;
                if self.privileged {
                    owner.duplicate(fd)
                } else {
                    Err(2.into())
                }
            }
            31 => {
                let flags = u32::from_le_bytes(scalar(request.data, 0)?);
                let value = u64::from_le_bytes(scalar(request.data, 8)?);
                Ok(owner.register_event(value, flags))
            }
            _ => return Err(native("BSD command not implemented")),
        };
        let (value, errno) = match operation {
            Ok(value) => (value, 0),
            Err(super::error::BsdError::Errno(errno)) => (-1, errno),
            Err(error) => return Err(ServiceFault::Native(Box::new(error))),
        };
        suffix.extend(bsd_values(value, errno));
        Ok(suffix)
    }
    fn receive(&self, request: &mut RequestContext<'_>) -> Result<Vec<u8>, ServiceFault> {
        let fd = i32::from_le_bytes(scalar(request.data, 0)?);
        let flags = if request.command_id == 25 {
            0
        } else {
            i32::from_le_bytes(scalar(request.data, 4)?)
        };
        let output = request.output_buffer(0);
        let mut region = crate::receiving_host(request.host)?
            .acquire_writable_region(output.address, narrowed_length(output.size)?)?;
        let owner = self
            .context
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("BSD context is null"))?;
        let descriptor = match owner.descriptor(fd) {
            Ok(descriptor) => descriptor,
            Err(super::error::BsdError::Errno(errno)) => return Ok(bsd_values(-1, errno)),
            Err(error) => return Err(ServiceFault::Native(Box::new(error))),
        };
        if request.command_id != 25 && descriptor.socket().is_err() {
            return Ok(bsd_values(-1, 9));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(region.size())
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        bytes.resize(region.size(), 0);
        let received = match &*descriptor {
            super::sockets::Descriptor::Event(event) => {
                event.read(&mut bytes).map(|count| (count, None))
            }
            super::sockets::Descriptor::Socket(socket) if request.command_id == 9 => {
                super::sockets::receive_from_socket(socket, &mut bytes, flags)
                    .map(|(count, address)| (count, Some(address)))
            }
            super::sockets::Descriptor::Socket(socket) => {
                super::sockets::receive_socket(socket, &mut bytes, flags).map(|count| (count, None))
            }
        };
        match received {
            Ok((count, address)) => {
                // MSG_TRUNC can report the datagram length beyond the written span.
                let written = count.min(bytes.len());
                if written != 0 {
                    region.write(0, &bytes[..written])?;
                }
                // Commit the payload before checking or writing the sender's address.
                region.commit()?;
                if let Some(address) = address {
                    let output = request.output_buffer(1);
                    if output.size < 16 {
                        return Ok(bsd_values(-1, 12));
                    }
                    request
                        .host
                        .write(output.address, &sockaddr(address)?)
                        .map_err(ServiceFault::Host)?;
                }
                Ok(bsd_values(count as i32, 0))
            }
            Err(super::error::BsdError::Errno(90))
                if cfg!(windows)
                    || matches!(
                        descriptor.as_ref(),
                        super::sockets::Descriptor::Socket(super::socket_owner::SocketOwner::Ldn(
                            _
                        ))
                    ) =>
            {
                // WinSock wrote the full span before WSAEMSGSIZE. Direct backing
                // exposes those bytes; skipping writeback discards staged changes.
                if !bytes.is_empty() {
                    region.write(0, &bytes)?;
                }
                Ok(bsd_values(-1, 90))
            }
            Err(super::error::BsdError::Errno(errno)) => Ok(bsd_values(-1, errno)),
            Err(error) => Err(ServiceFault::Native(Box::new(error))),
        }
    }
    fn select(&self, request: &mut RequestContext<'_>) -> Result<Vec<u8>, ServiceFault> {
        let count = i32::from_le_bytes(scalar(request.data, 0)?);
        let timeout = i32::from_le_bytes(scalar(request.data, 4)?);
        let mut groups: [Vec<Option<Arc<super::sockets::Descriptor>>>; 3] =
            std::array::from_fn(|_| Vec::new());
        let mut owner = None;
        for (index, group) in groups.iter_mut().enumerate() {
            let input = request.input_buffer(index);
            let length = narrowed_length(input.size)?;
            let mut mask = Vec::new();
            mask.try_reserve_exact(length)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            mask.resize(length, 0);
            if !mask.is_empty() {
                request
                    .host
                    .read(input.address, &mut mask)
                    .map_err(ServiceFault::Host)?;
            }
            // Acquire the input span before accessing the nullable BSD context.
            let context = self
                .context
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| native("BSD context is null"))?;
            for (byte, mut bits) in mask.into_iter().enumerate() {
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    bits &= !(1 << bit);
                    let fd = (byte.wrapping_mul(8) as i32).wrapping_add(bit as i32);
                    group
                        .try_reserve(1)
                        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                    // Retain missing descriptors as empty entries; selection ignores them.
                    group.push(context.descriptor(fd).ok());
                }
            }
            owner = Some(context);
        }
        if count == 0 || groups.iter().all(Vec::is_empty) {
            return Ok(bsd_values(0, 0));
        }
        let owner = owner.unwrap();
        let (updated, selected) = match super::native_select::select_captured(&groups, timeout) {
            Ok(selected) => selected,
            Err(error) => return Ok(bsd_values(-1, wait_errno(error)?)),
        };
        let mut regions: [Option<jinnxd_kernel::service_host::ReceivingWritableRegion>; 3] =
            std::array::from_fn(|_| None);
        let mut result = (|| {
            // Acquire all regions before writing the first readiness mask.
            for (index, region) in regions.iter_mut().enumerate() {
                let output = request.output_buffer(index);
                *region = Some(
                    crate::receiving_host(request.host)?
                        .acquire_writable_region(output.address, narrowed_length(output.size)?)?,
                );
            }
            for (region, descriptors) in regions.iter_mut().zip(selected) {
                let region = region.as_mut().unwrap();
                for descriptor in descriptors {
                    let fd = owner
                        .first_descriptor_fd(&descriptor)
                        .ok_or_else(|| native("Select descriptor is no longer registered"))?;
                    let offset = fd >> 3;
                    if offset >= region.size() {
                        return Err(native("Select mask index is outside the output span"));
                    }
                    let mut byte = [0];
                    region.read(offset, &mut byte)?;
                    byte[0] |= 1 << (fd & 7);
                    region.write(offset, &byte)?;
                }
            }
            Ok(bsd_values(updated, 0))
        })();
        // Commit regions in reverse acquisition order, including after a later
        // acquisition or mask-building fault; a commit fault replaces the prior result.
        for region in regions.into_iter().rev().flatten() {
            if let Err(fault) = region.commit() {
                result = Err(fault);
            }
        }
        result
    }
    fn mmsg(&self, request: &mut RequestContext<'_>) -> Result<Vec<u8>, ServiceFault> {
        let fd = i32::from_le_bytes(scalar(request.data, 0)?);
        let count = i32::from_le_bytes(scalar(request.data, 4)?);
        let flags = i32::from_le_bytes(scalar(request.data, 8)?);
        if request.command_id == 29 {
            scalar::<4>(request.data, 12)?;
            scalar::<16>(request.data, 16)?; // The timeout bytes are read but unused.
        }
        let range = request
            .message
            .buffers(jinnxd_ipc::BufferKind::Receive)
            .next()
            .ok_or_else(|| native("message batch receive descriptor is missing"))?;
        let mut region = crate::receiving_host(request.host)?
            .acquire_writable_region(range.address, narrowed_length(range.size)?)?;
        let owner = self
            .context
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| native("BSD context is null"))?;
        // Keep the captured descriptor through the operation; no table lookup is repeated.
        let descriptor = match owner.descriptor(fd).and_then(|descriptor| {
            descriptor.socket()?;
            Ok(descriptor)
        }) {
            Ok(descriptor) => descriptor,
            Err(super::error::BsdError::Errno(errno)) => return Ok(bsd_values(-1, errno)),
            Err(error) => return Err(ServiceFault::Native(Box::new(error))),
        };
        let mut messages = match super::mmsg::Messages::parse(&region, count) {
            Ok(messages) => messages,
            Err(super::mmsg::ParseError::Incomplete) => return Ok(bsd_values(-1, 14)),
            Err(super::mmsg::ParseError::Native(error)) => return Err(error),
        };
        let operation = messages.transfer(
            descriptor.socket().unwrap(),
            flags,
            request.command_id == 29,
        );
        match operation {
            Ok(result) => {
                messages.write(&mut region)?;
                // Successful multi-message operations return zero errno.
                region.commit()?;
                Ok(bsd_values(result, 0))
            }
            Err(super::error::BsdError::Errno(errno)) => Ok(bsd_values(-1, errno)),
            Err(error) => Err(ServiceFault::Native(Box::new(error))),
        }
    }
    fn poll(&self, request: &mut RequestContext<'_>) -> Result<Vec<u8>, ServiceFault> {
        let count = i32::from_le_bytes(scalar(request.data, 0)?);
        let timeout = i32::from_le_bytes(scalar(request.data, 4)?);
        let input = request.input_buffer(0);
        let output = request.output_buffer(0);
        if timeout < -1 || count < 0 || count.wrapping_mul(8) as u64 > input.size {
            return Ok(bsd_values(-1, 22));
        }
        let mut events = Vec::new();
        let mut descriptors = Vec::new();
        for index in 0..count {
            let mut record = [0; 8];
            request
                .host
                .read(
                    input.address.wrapping_add(index.wrapping_mul(8) as u64),
                    &mut record,
                )
                .map_err(ServiceFault::Host)?;
            let event = super::sockets::PollEvent {
                fd: i32::from_le_bytes(record[..4].try_into().unwrap()),
                requested: u16::from_le_bytes(record[4..6].try_into().unwrap()),
                returned: u16::from_le_bytes(record[6..8].try_into().unwrap()),
            };
            // Read the first record before accessing the nullable context.
            let owner = self
                .context
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| native("BSD context is null"))?;
            descriptors.push(owner.descriptor(event.fd).ok());
            events.push(event);
        }
        let mut ready = 0;
        let mut errno = 0;
        if events.iter().any(|event| event.fd >= 0) {
            let deadline = (timeout != -1)
                .then(|| std::time::Instant::now() + Duration::from_millis(timeout as u64));
            match super::sockets::poll_until(&mut events, &descriptors, deadline) {
                Ok(count) => ready = count,
                Err(error) => errno = wait_errno(error)?,
            }
        } else if timeout == -1 {
            // Nothing could end this wait, and it would hold the thread all BSD sessions share.
            errno = 22;
        } else {
            const NANOSECONDS_PER_MILLISECOND: i64 = 1_000_000;
            crate::receiving_host(request.host)?
                .sleep_current_thread(i64::from(timeout) * NANOSECONDS_PER_MILLISECOND)?;
            events.iter_mut().for_each(|event| event.returned = 0);
        }
        for (index, event) in events.iter().enumerate() {
            let mut record = [0; 8];
            record[..4].copy_from_slice(&event.fd.to_le_bytes());
            record[4..6].copy_from_slice(&event.requested.to_le_bytes());
            record[6..8].copy_from_slice(&event.returned.to_le_bytes());
            request
                .host
                .write(
                    output
                        .address
                        .wrapping_add((index as i32).wrapping_mul(8) as u64),
                    &record,
                )
                .map_err(ServiceFault::Host)?;
        }
        Ok(bsd_values(if errno == 0 { ready } else { -1 }, errno))
    }
}
/// The errno a client gets for a failed wait; a descriptor closed under it aborts the wait.
fn wait_errno(error: super::error::BsdError) -> Result<i32, ServiceFault> {
    match error {
        super::error::BsdError::Errno(errno) => Ok(errno),
        super::error::BsdError::Disposed(_) => Ok(103),
        error => Err(ServiceFault::Native(Box::new(error))),
    }
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
fn shutdown_captured(
    descriptor: &super::sockets::Descriptor,
    how: i32,
) -> super::error::BsdResult<()> {
    let socket = descriptor.socket()?;
    match shutdown_direction(how) {
        Some(how) => socket.shutdown(how),
        None => Err(22.into()),
    }
}
fn shutdown_direction(how: i32) -> Option<std::net::Shutdown> {
    match how {
        0 => Some(std::net::Shutdown::Read),
        1 => Some(std::net::Shutdown::Write),
        2 => Some(std::net::Shutdown::Both),
        _ => None,
    }
}
fn sockaddr(address: std::net::SocketAddr) -> Result<[u8; 16], ServiceFault> {
    let std::net::IpAddr::V4(ip) = address.ip() else {
        return Err(native(
            "IPv6 socket address cannot be encoded in an IPv4 reply",
        ));
    };
    let mut bytes = [0; 16];
    bytes[1] = 2;
    bytes[2..4].copy_from_slice(&address.port().to_be_bytes());
    bytes[4..8].copy_from_slice(&ip.octets());
    Ok(bytes)
}
fn narrowed_length(length: u64) -> Result<usize, ServiceFault> {
    usize::try_from(length as i32).map_err(|_| native("negative buffer length"))
}
/// Log every failure other than `EWOULDBLOCK` and encode the BSD result.
fn bsd_values(value: i32, errno: i32) -> Vec<u8> {
    if errno != 0 && errno != 11 {
        log::warn!(
            target: "ServiceBsd",
            "WriteBsdResult: Operation failed with error {}.",
            super::error::linux_error_name(errno)
        );
    }
    [value, errno]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect()
}
fn scalar<const N: usize>(data: &[u8], offset: usize) -> Result<[u8; N], ServiceFault> {
    data.get(offset..offset + N)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or_else(|| native("truncated BSD request"))
}
impl Service for BsdService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id,0..=27|29..=31|36)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        match self.execute(context) {
            Ok(data) => ServiceReply {
                data,
                ..Default::default()
            },
            Err(fault) => ServiceReply {
                fault: Some(fault),
                ..Default::default()
            },
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use jinnxd_ipc::{Message, ServiceHost, ServiceSession, SessionExport};
    struct Host;
    impl ServiceHost for Host {
        fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), u32> {
            panic!("unexpected buffer read")
        }
        fn write(&mut self, _: u64, _: &[u8]) -> Result<(), u32> {
            panic!("unexpected buffer write")
        }
        fn export_session(
            &mut self,
            _: ServiceSession,
            _: SessionExport,
        ) -> Result<u32, ServiceFault> {
            panic!("unexpected session")
        }
    }
    fn request(service: &BsdService, command_id: u32, data: &[i32]) -> ServiceReply {
        let wire = [0; 8];
        let message = Message::decode(&wire).unwrap();
        let data: Vec<_> = data.iter().flat_map(|value| value.to_le_bytes()).collect();
        service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id,
            data: &data,
            message: &message,
            objects: vec![],
            buffers: vec![],
            receive_buffers: vec![],
            publication: None,
            host: &mut Host,
        })
    }
    fn values(reply: ServiceReply) -> Vec<i32> {
        assert!(reply.fault.is_none(), "native service fault");
        assert_eq!(reply.result, 0);
        reply
            .data
            .chunks_exact(4)
            .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
            .collect()
    }
    pub(in crate::network) fn proxy_peer() -> (
        super::super::ldn::test_peer::ProxyPeer,
        Arc<super::super::ldn::proxy::ActiveProxy>,
        std::thread::JoinHandle<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        use std::{
            io::{Read, Write},
            net::{Ipv4Addr, TcpListener},
            sync::mpsc,
            time::Duration,
        };
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let (finish, finished) = mpsc::channel();
        let peer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut header = [0; 12];
            stream.read_exact(&mut header).unwrap();
            assert_eq!(&header[..4], b"RLDN");
            assert_eq!(header[4], 4);
            let mut auth = [0; 38];
            stream.read_exact(&mut auth).unwrap();
            assert_eq!(auth, [7; 38]);
            let mut configuration = [0; 20];
            configuration[..4].copy_from_slice(b"RLDN");
            configuration[4] = 17;
            configuration[5] = 1;
            configuration[8..12].copy_from_slice(&8i32.to_le_bytes());
            configuration[12..16].copy_from_slice(&0xc0a80001u32.to_le_bytes());
            configuration[16..20].copy_from_slice(&0xffff0000u32.to_le_bytes());
            stream.write_all(&configuration).unwrap();
            finished.recv_timeout(Duration::from_secs(3)).unwrap();
        });
        let (guard, active) = super::super::ldn::test_peer::authenticate(address, &[7; 38]);
        (guard, active, peer, finish)
    }
    #[test]
    fn proxy_creation_precedes_type_checks_and_sets_blocking() {
        use super::super::socket_owner::SocketOwner;
        let (guard, active, peer, finish) = proxy_peer();
        let runtime = Arc::new(BsdRuntime::new(Arc::default(), active));
        let owner = runtime.register(81);
        let service = BsdService::new(runtime.clone(), true);
        *service.context.lock().unwrap() = Some(owner.clone());
        let fd = values(request(&service, 2, &[2, 99, 17]))[0];
        assert!(fd >= 0);
        assert!(matches!(
            owner.descriptor(fd).unwrap().socket().unwrap(),
            SocketOwner::Ldn(_)
        ));
        assert!(owner.blocking(fd).unwrap());
        let nonblocking = values(request(&service, 2, &[2, 2 | 0x20000000, 0]))[0];
        assert!(!owner.blocking(nonblocking).unwrap());
        let denied = BsdService::new(runtime, false);
        assert_eq!(values(request(&denied, 2, &[2, 3, 17])), [-1, 2]);
        let native = values(request(&service, 2, &[28, 2, 17]))[0];
        assert!(matches!(
            owner.descriptor(native).unwrap().socket().unwrap(),
            SocketOwner::Native(_)
        ));
        owner.clear().unwrap();
        finish.send(()).unwrap();
        drop(guard);
        peer.join().unwrap();
    }
    #[test]
    fn proxy_socket_lives_until_final_guest_descriptor_close() {
        let (guard, active, peer, finish) = proxy_peer();
        let runtime = Arc::new(BsdRuntime::new(Arc::default(), active));
        let owner = runtime.register(82);
        let service = BsdService::new(runtime, true);
        *service.context.lock().unwrap() = Some(owner.clone());
        let fd = values(request(&service, 2, &[2, 2, 0]))[0];
        owner
            .bind(fd, (std::net::Ipv4Addr::UNSPECIFIED, 0).into())
            .unwrap();
        let port = owner.local_address(fd).unwrap().port();
        let captured = owner.descriptor(fd).unwrap();
        let alias = owner.duplicate(fd).unwrap();
        assert_eq!(values(request(&service, 26, &[fd])), [0, 0]);
        assert!(!captured.is_closed());
        assert_eq!(owner.local_address(alias).unwrap().port(), port);
        assert!(Arc::ptr_eq(&captured, &owner.descriptor(alias).unwrap()));
        assert_eq!(values(request(&service, 26, &[alias])), [0, 0]);
        assert!(captured.is_closed());
        assert_eq!(
            owner.descriptor(alias).err(),
            Some(super::super::error::BsdError::Errno(9))
        );
        let next = values(request(&service, 2, &[2, 2, 0]))[0];
        owner
            .bind(next, (std::net::Ipv4Addr::UNSPECIFIED, 0).into())
            .unwrap();
        // Unregistering removes routing but does not return the ephemeral port.
        assert_ne!(owner.local_address(next).unwrap().port(), port);
        owner.clear().unwrap();
        // Proxy properties remain accessible after closing the descriptor.
        assert!(captured.socket().unwrap().blocking().unwrap());
        finish.send(()).unwrap();
        drop(guard);
        peer.join().unwrap();
    }
    #[test]
    fn proxy_select_skips_timeout_and_counts_duplicates() {
        let (guard, active, peer, finish) = proxy_peer();
        let runtime = BsdRuntime::new(Arc::default(), active);
        let owner = runtime.register(83);
        let fd = owner.register_owner(runtime.create_socket(2, 2, 0, false).unwrap());
        let descriptor = owner.descriptor(fd).unwrap();
        let groups = [
            vec![Some(descriptor.clone())],
            vec![Some(descriptor.clone()); 65537],
            vec![Some(descriptor)],
        ];
        let (count, selected) =
            super::super::native_select::select_captured(&groups, i32::MIN).unwrap();
        assert_eq!(count, 65537);
        assert!(selected[0].is_empty());
        assert_eq!(selected[1].len(), 65537);
        assert!(selected[2].is_empty());
        owner.clear().unwrap();
        finish.send(()).unwrap();
        drop(guard);
        peer.join().unwrap();
    }
    #[test]
    fn proxy_ssl_attach_defers_socket_cast_until_handshake() {
        let (guard, active, peer, finish) = proxy_peer();
        let runtime = BsdRuntime::new(Arc::default(), active);
        let owner = runtime.register(84);
        let fd = owner.register_owner(runtime.create_socket(2, 1, 0, false).unwrap());
        let socket =
            super::super::ssl_transport::SslSocket::attach(owner.clone(), fd, 0x18).unwrap();
        socket.set_blocking(false).unwrap();
        assert!(!owner.blocking(fd).unwrap());
        let Err(ServiceFault::Native(error)) = socket.handshake(Some("localhost")) else {
            panic!("proxy cannot be cast to DefaultSocket");
        };
        assert_eq!(
            error.to_string(),
            "unsupported LDN socket is not DefaultSocket"
        );
        assert!(owner.blocking(fd).unwrap());
        drop(socket);
        owner.clear().unwrap();
        finish.send(()).unwrap();
        drop(guard);
        peer.join().unwrap();
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn socket_creation_captures_interface_for_ordinary_io() {
        use std::net::{Ipv4Addr, UdpSocket};
        let config = Arc::new(RwLock::new(
            super::super::ldn::LocalWirelessConfig::default(),
        ));
        config.write().unwrap().interface_id = "lo".into();
        let runtime = BsdRuntime::new(config.clone(), Arc::default());
        let owner = runtime.register(85);
        let fd = owner.register_owner(runtime.create_socket(2, 2, 0, false).unwrap());
        config.write().unwrap().interface_id = "0".into();
        let peer = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        peer.set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        assert_eq!(
            owner
                .send_to(fd, b"bound", peer.local_addr().unwrap())
                .unwrap(),
            5
        );
        assert_eq!(owner.local_address(fd).unwrap().ip(), Ipv4Addr::LOCALHOST);
        let mut bytes = [0; 5];
        let (count, sender) = peer.recv_from(&mut bytes).unwrap();
        assert_eq!(count, 5);
        assert_eq!(&bytes, b"bound");
        assert_eq!(sender.ip(), Ipv4Addr::LOCALHOST);
        config.write().unwrap().interface_id = "lo".into();
        let explicit = owner.register_owner(runtime.create_socket(2, 2, 0, false).unwrap());
        owner
            .bind(explicit, (Ipv4Addr::UNSPECIFIED, 0).into())
            .unwrap();
        owner
            .send_to(explicit, b"all", peer.local_addr().unwrap())
            .unwrap();
        assert_eq!(
            owner.local_address(explicit).unwrap().ip(),
            Ipv4Addr::UNSPECIFIED
        );
        let from = owner.register_owner(runtime.create_socket(2, 2, 0, false).unwrap());
        let descriptor = owner.descriptor(from).unwrap();
        assert_eq!(
            super::super::sockets::receive_from_socket(
                descriptor.socket().unwrap(),
                &mut bytes,
                0x80
            ),
            Err(95.into())
        );
        assert!(!owner.blocking(from).unwrap());
        assert!(!descriptor.socket().unwrap().is_bound());
        let receive = owner.register_owner(runtime.create_socket(2, 2, 0, false).unwrap());
        let descriptor = owner.descriptor(receive).unwrap();
        assert_eq!(
            super::super::sockets::receive_socket(descriptor.socket().unwrap(), &mut bytes, 0x80),
            Err(11.into())
        );
        assert!(owner.blocking(receive).unwrap());
        assert!(descriptor.socket().unwrap().is_bound());
        assert_eq!(
            owner.local_address(receive).unwrap().ip(),
            Ipv4Addr::LOCALHOST
        );
        owner.clear().unwrap();
    }
    #[test]
    fn socket_operation_failures_use_reply_error_override() {
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner.clone());
        let event = owner.register_event(1, 0);
        for fd in [123, event] {
            for (command, arguments) in [
                (13, vec![fd]),
                (14, vec![fd]),
                (15, vec![fd]),
                (16, vec![fd]),
                (18, vec![fd, 1]),
                (19, vec![fd, 0, 0]),
                (20, vec![fd, 3, 0]),
                (22, vec![fd, 0]),
            ] {
                assert_eq!(
                    values(request(&service, command, &arguments)),
                    [-1, 9],
                    "command {command}"
                );
            }
        }
        let fd = owner.socket(2, 1, 0, false).unwrap();
        assert_eq!(values(request(&service, 20, &[fd, 2, 0])), [-1, 95]);
        assert_eq!(values(request(&service, 22, &[fd, 3])), [-1, 22]);
        assert_eq!(values(request(&service, 19, &[fd, 0, 0])), [-1, 95]);
    }
    #[test]
    fn sysctl_and_invalid_shutdown_skip_context() {
        let service = BsdService::new(Arc::new(BsdRuntime::default()), false);
        assert_eq!(values(request(&service, 7, &[])), [-1, 95]);
        assert_eq!(values(request(&service, 23, &[3])), [-1, 22]);
    }
    #[test]
    fn poll_invalid_counts_and_timeout_skip_memory_and_context() {
        let service = BsdService::new(Arc::new(BsdRuntime::default()), false);
        for arguments in [[-1, 0], [0, -2], [0, -1], [1, 0], [0x10000000, 0]] {
            assert_eq!(values(request(&service, 6, &arguments)), [-1, 22]);
        }
    }
    #[test]
    fn socket_and_fcntl_handlers_preserve_flags_errors_and_fd_type() {
        let runtime = Arc::new(BsdRuntime::default());
        let service = BsdService::new(runtime.clone(), false);
        *service.context.lock().unwrap() = Some(runtime.register(99));
        assert_eq!(values(request(&service, 2, &[-1, 1, 0])), [-1, 93]);
        assert_eq!(values(request(&service, 2, &[2, 5, 0])), [-1, 2]);
        assert_eq!(values(request(&service, 2, &[2, 0x20000001, 0])), [0, 0]);
        assert_eq!(values(request(&service, 20, &[0, 3, 0])), [0x800, 0]);
        assert_eq!(values(request(&service, 20, &[0, 4, 0])), [0, 0]);
        assert_eq!(values(request(&service, 20, &[0, 3, 0])), [0, 0]);
        assert_eq!(values(request(&service, 20, &[0, 2, 0])), [-1, 95]);
        assert_eq!(values(request(&service, 20, &[123, 3, 0])), [-1, 9]);
        let event = runtime.context(99).unwrap().register_event(1, 0);
        assert_eq!(values(request(&service, 20, &[event, 3, 0])), [-1, 9]);
    }
    #[test]
    fn bsd_io_lengths_narrow_to_signed_i32_without_allocation() {
        assert_eq!(narrowed_length(0x100000008).unwrap(), 8);
        assert!(narrowed_length(0x80000000).is_err());
        assert!(narrowed_length(0xffffffffffffffff).is_err());
    }
    #[test]
    fn uninitialized_duplicate_returns_errno_and_rejects_tipc() {
        let service = BsdService::new(Arc::new(BsdRuntime::default()), false);
        assert_eq!(values(request(&service, 27, &[0, 0, 0])), [-1, 2]);
        assert!(service.command(Protocol::Tipc, 31).is_none());
    }
    #[test]
    fn uninitialized_socket_early_errors_skip_context() {
        use jinnxd_ipc::{BufferRange, CmifAlignment, DispatchOutcome, DomainPool, ServiceProfile};
        for (arguments, errno) in [([-1i32, 1, 0], 93), ([2, 5, 0], 2), ([2, 3, 6], 2)] {
            let service = Arc::new(BsdService::new(Arc::new(BsdRuntime::default()), false));
            let mut session = ServiceSession::new(
                service,
                ServiceProfile::Hle,
                BufferRange {
                    address: 0,
                    size: 0,
                },
                DomainPool::new(0, 0),
            );
            let mut wire = [0; 56];
            wire[..4].copy_from_slice(&4u32.to_le_bytes());
            wire[4..8].copy_from_slice(&12u32.to_le_bytes());
            wire[16..20].copy_from_slice(b"SFCI");
            wire[24..28].copy_from_slice(&2u32.to_le_bytes());
            for (index, value) in arguments.iter().enumerate() {
                wire[32 + index * 4..36 + index * 4].copy_from_slice(&value.to_le_bytes());
            }
            let message = Message::decode(&wire).unwrap();
            let DispatchOutcome::Reply(response) =
                session.dispatch(&message, CmifAlignment::MessageStart, &mut Host)
            else {
                panic!("early socket error must reply without a BSD context");
            };
            assert_eq!(values(response.reply), [-1, errno]);
        }
    }
    struct BufferHost(Vec<u8>);
    impl ServiceHost for BufferHost {
        fn read(&mut self, address: u64, bytes: &mut [u8]) -> Result<(), u32> {
            let offset = usize::try_from(address.checked_sub(0x1000).ok_or(0xbad_u32)?)
                .map_err(|_| 0xbad_u32)?;
            bytes.copy_from_slice(self.0.get(offset..offset + bytes.len()).ok_or(0xbad_u32)?);
            Ok(())
        }
        fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), u32> {
            let offset = usize::try_from(address.checked_sub(0x1000).ok_or(0xbad_u32)?)
                .map_err(|_| 0xbad_u32)?;
            self.0
                .get_mut(offset..offset + bytes.len())
                .ok_or(0xbad_u32)?
                .copy_from_slice(bytes);
            Ok(())
        }
        fn export_session(
            &mut self,
            _: ServiceSession,
            _: SessionExport,
        ) -> Result<u32, ServiceFault> {
            panic!("unexpected session")
        }
    }
    fn buffer_request(
        service: &BsdService,
        command: u32,
        arguments: &[i32],
        receive: bool,
        host: &mut BufferHost,
    ) -> ServiceReply {
        let mut wire = [0; 32];
        wire[..4].copy_from_slice(&(4u32 | 1 << if receive { 24 } else { 20 }).to_le_bytes());
        wire[8..12].copy_from_slice(&(host.0.len() as u32).to_le_bytes());
        wire[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
        let message = Message::decode(&wire).unwrap();
        let data: Vec<_> = arguments
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id: command,
            data: &data,
            message: &message,
            objects: vec![],
            buffers: vec![],
            receive_buffers: vec![],
            publication: None,
            host,
        })
    }
    #[test]
    fn fresh_proxy_peer_name_keeps_output_and_returns_not_connected() {
        let (guard, active, peer, finish) = proxy_peer();
        let runtime = Arc::new(BsdRuntime::new(Arc::default(), active));
        let owner = runtime.register(91);
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner);
        let fd = values(request(&service, 2, &[2, 2, 0]))[0];
        for size in [0, 32] {
            let mut output = BufferHost(vec![0xa5; size]);
            assert_eq!(
                values(buffer_request(&service, 15, &[fd], true, &mut output)),
                [-1, 107]
            );
            assert_eq!(output.0, vec![0xa5; size]);
        }
        finish.send(()).unwrap();
        drop(guard);
        peer.join().unwrap();
    }
    #[test]
    fn fresh_proxy_sock_name_writes_null_endpoint_before_result() {
        let (guard, active, peer, finish) = proxy_peer();
        let runtime = Arc::new(BsdRuntime::new(Arc::default(), active));
        let owner = runtime.register(92);
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner);
        let fd = values(request(&service, 2, &[2, 2, 0]))[0];
        let mut output = BufferHost(vec![0xa5; 32]);
        assert_eq!(
            values(buffer_request(&service, 16, &[fd], true, &mut output)),
            [0, 0, 16, 0, 0]
        );
        assert_eq!(&output.0[..16], &[0; 16]);
        assert_eq!(&output.0[16..], &[0xa5; 16]);
        let mut short = BufferHost(vec![0xa5; 8]);
        let failed = buffer_request(&service, 16, &[fd], true, &mut short);
        assert!(matches!(failed.fault, Some(ServiceFault::Host(0xbad))));
        assert!(
            failed.data.is_empty(),
            "sockaddr failure precedes result serialization"
        );
        assert_eq!(short.0, [0xa5; 8]);
        finish.send(()).unwrap();
        drop(guard);
        peer.join().unwrap();
    }
    fn option_service() -> (BsdService, Arc<BsdContext>, i32) {
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let fd = owner.socket(2, 1, 0, false).unwrap();
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner.clone());
        (service, owner, fd)
    }
    // Native option assertions exercise the actual retained socket owner.
    // Guest receiver-region mutation is covered separately by the real hosted fixture.
    fn native_option_values(
        owner: &BsdContext,
        fd: i32,
        level: i32,
        option: i32,
        bytes: &mut [u8],
    ) -> Vec<i32> {
        let descriptor = owner.descriptor(fd).unwrap();
        let mut temporary = vec![0; bytes.len()];
        match super::super::socket_options::get(
            descriptor.socket().unwrap(),
            level,
            option,
            &mut temporary,
        ) {
            Ok(()) => {
                bytes.copy_from_slice(&temporary);
                vec![0, 0]
            }
            Err(super::super::error::BsdError::Errno(errno)) => vec![-1, errno],
            Err(error) => panic!("unexpected native option fault: {error:?}"),
        }
    }
    #[test]
    fn empty_socket_option_span_skips_memory_before_context() {
        use jinnxd_ipc::{BufferRange, CmifAlignment, DispatchOutcome, DomainPool, ServiceProfile};
        for command in [10u32, 21, 24] {
            let service = Arc::new(BsdService::new(Arc::new(BsdRuntime::default()), false));
            let mut session = ServiceSession::new(
                service,
                ServiceProfile::Hle,
                BufferRange {
                    address: 0,
                    size: 0,
                },
                DomainPool::new(0, 0),
            );
            let mut wire = [0; 80];
            wire[..4].copy_from_slice(&(4u32 | 1 << 20).to_le_bytes());
            wire[4..8].copy_from_slice(&12u32.to_le_bytes());
            wire[12..16].copy_from_slice(&0xfffffff0u32.to_le_bytes());
            wire[32..36].copy_from_slice(b"SFCI");
            wire[40..44].copy_from_slice(&command.to_le_bytes());
            let message = Message::decode(&wire).unwrap();
            assert!(
                matches!(
                    session.dispatch(&message, CmifAlignment::MessageStart, &mut Host),
                    DispatchOutcome::Fault(ServiceFault::Native(_))
                ),
                "zero-span command must reach nullable context without a memory call"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn socket_accept_ignores_failed_receive_timeouts() {
        use std::{
            net::{SocketAddr, TcpStream},
            time::{Duration, Instant},
        };
        let mut outcomes = vec![];
        for milliseconds in [10i32, -2] {
            let (service, owner, fd) = option_service();
            owner
                .bind(fd, SocketAddr::from(([127, 0, 0, 1], 0)))
                .unwrap();
            owner.listen(fd, 4).unwrap();
            let endpoint = owner.local_address(fd).unwrap();
            let mut input = BufferHost(milliseconds.to_le_bytes().to_vec());
            assert_eq!(
                values(buffer_request(
                    &service,
                    21,
                    &[fd, 65535, 0x1006],
                    false,
                    &mut input
                )),
                if milliseconds < 0 {
                    vec![-1, 22]
                } else {
                    vec![0, 0]
                }
            );
            let peer = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(70));
                TcpStream::connect_timeout(&endpoint, Duration::from_secs(1)).unwrap()
            });
            let start = Instant::now();
            let accepted = owner.accept(fd);
            let elapsed = start.elapsed();
            let peer = peer.join().unwrap();
            if let Ok((accepted, _)) = accepted {
                owner.close(accepted).unwrap();
            }
            drop(peer);
            owner.close(fd).unwrap();
            outcomes.push((milliseconds, accepted, elapsed));
        }
        for (milliseconds, accepted, elapsed) in outcomes {
            accepted.unwrap_or_else(|error| {
                panic!("Accept incorrectly used ReceiveTimeout={milliseconds}: {error:?}")
            });
            assert!(elapsed >= Duration::from_millis(60));
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_empty_dont_fragment_checks_lifetime_before_fault() {
        let owner = BsdContext::default();
        let fd = owner.socket(2, 2, 0, false).unwrap();
        let descriptor = owner.descriptor(fd).unwrap();
        let socket = descriptor.socket().unwrap();
        assert!(matches!(
            super::super::socket_options::get(socket, 0, 67, &mut []),
            Err(super::super::error::BsdError::Unsupported(
                "empty Linux IP_DONTFRAGMENT native failure"
            ))
        ));
        owner.close(fd).unwrap();
        assert!(matches!(
            super::super::socket_options::get(socket, 0, 67, &mut []),
            Err(super::super::error::BsdError::Disposed(_))
        ));
    }
    #[test]
    fn socket_option_linger_checks_disposed_socket_before_seconds() {
        let owner = BsdContext::default();
        let fd = owner.socket(2, 1, 0, false).unwrap();
        let descriptor = owner.descriptor(fd).unwrap();
        owner.close(fd).unwrap();
        let data = [1i32.to_le_bytes(), (-1i32).to_le_bytes()].concat();
        assert!(matches!(
            super::super::socket_options::set(descriptor.socket().unwrap(), 65535, 0x80, &data),
            Err(super::super::error::BsdError::Disposed(_))
        ));
    }
    #[test]
    fn reuse_port_maps_to_reuse_address_and_get_clears_tail() {
        let (service, owner, fd) = option_service();
        let mut set = BufferHost(vec![1]);
        assert_eq!(
            values(buffer_request(
                &service,
                21,
                &[fd, 65535, 0x200],
                false,
                &mut set
            )),
            [0, 0]
        );
        let mut get = BufferHost(vec![0x55; 4]);
        assert_eq!(
            native_option_values(&owner, fd, 65535, 4, &mut get.0),
            [0, 0]
        );
        assert_eq!(get.0, [1, 0, 0, 0]);
        let mut keep_alive = BufferHost(vec![1]);
        assert_eq!(
            values(buffer_request(
                &service,
                21,
                &[fd, 65535, 8],
                false,
                &mut keep_alive
            )),
            [0, 0]
        );
        let mut tail = BufferHost(vec![0x55; 8]);
        assert_eq!(
            native_option_values(&owner, fd, 65535, 8, &mut tail.0),
            [0, 0]
        );
        assert_eq!(tail.0, [1, 0, 0, 0, 0, 0, 0, 0]);
    }
    #[test]
    fn socket_option_get_preserves_zero_and_short_native_extents() {
        let (_service, owner, fd) = option_service();
        for length in [0, 1, 4, 8] {
            let mut get = BufferHost(vec![0x55; length]);
            assert_eq!(
                native_option_values(&owner, fd, 65535, 8, &mut get.0),
                [0, 0]
            );
            let expected = vec![0; length];
            assert_eq!(get.0, expected);
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn reuse_and_type_options_require_different_get_lengths() {
        let (_service, owner, fd) = option_service();
        for (option, lengths, errno) in
            [(4, &[0usize, 1, 8][..], 22), (0x1008, &[0usize, 1][..], 95)]
        {
            for &length in lengths {
                let mut get = BufferHost(vec![0x55; length]);
                assert_eq!(
                    native_option_values(&owner, fd, 65535, option, &mut get.0),
                    [-1, errno]
                );
                assert_eq!(get.0, vec![0x55; length]);
            }
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn socket_error_converts_int_but_preserves_short_byte() {
        for length in [0usize, 1, 4, 8] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (peer, _) = listener.accept().unwrap();
            let peer = socket2::Socket::from(peer);
            peer.set_linger(Some(std::time::Duration::ZERO)).unwrap();
            let runtime = Arc::new(BsdRuntime::default());
            let owner = runtime.register(99);
            let fd = owner.register_socket(client.into(), true).unwrap();
            drop(peer);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
            let mut events = [super::super::sockets::PollEvent {
                fd,
                requested: 1,
                returned: 0,
            }];
            let descriptors = [owner.descriptor(fd).ok()];
            let ready =
                super::super::sockets::poll_until(&mut events, &descriptors, Some(deadline));
            assert_eq!(ready, Ok(1));
            let mut get = BufferHost(vec![0x55; length]);
            assert_eq!(
                native_option_values(&owner, fd, 65535, 0x1007, &mut get.0),
                [0, 0]
            );
            let mut expected = vec![0; length];
            if length == 1 {
                expected[0] = 104;
            } else if length >= 4 {
                expected[..4].copy_from_slice(&10054i32.to_le_bytes());
            }
            assert_eq!(get.0, expected);
        }
    }
    #[test]
    fn socket_option_validation_precedes_empty_value_read() {
        let (service, _owner, fd) = option_service();
        let mut empty = BufferHost(vec![]);
        for (level, option, expected) in [
            (65535, 0x1008, 95),
            (65535, 0x400, 95),
            (-1, 4, 92),
            (6, 0x4000, 92),
        ] {
            assert_eq!(
                values(buffer_request(
                    &service,
                    21,
                    &[fd, level, option],
                    false,
                    &mut empty
                )),
                [-1, expected]
            );
        }
        assert!(matches!(
            buffer_request(&service, 21, &[fd, 65535, 4], false, &mut empty).fault,
            Some(ServiceFault::Native(_))
        ));
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn socket_option_pal_unsupported_options_preserve_native_errors() {
        let (service, owner, fd) = option_service();
        for option in [0x40, 0x800] {
            let mut set = BufferHost(vec![1]);
            assert_eq!(
                values(buffer_request(
                    &service,
                    21,
                    &[fd, 65535, option],
                    false,
                    &mut set
                )),
                [-1, 95]
            );
            let mut get = BufferHost(vec![0x55; 4]);
            assert_eq!(
                native_option_values(&owner, fd, 65535, option, &mut get.0),
                [-1, 95]
            );
            assert_eq!(get.0, [0x55; 4]);
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn timeout_byte_get_returns_native_timeval() {
        let (service, owner, fd) = option_service();
        let mut set = BufferHost(75i32.to_le_bytes().to_vec());
        assert_eq!(
            values(buffer_request(
                &service,
                21,
                &[fd, 65535, 0x1006],
                false,
                &mut set
            )),
            [0, 0]
        );
        let mut small = BufferHost(vec![0x55; 4]);
        assert_eq!(
            native_option_values(&owner, fd, 65535, 0x1006, &mut small.0),
            [0, 0]
        );
        assert_eq!(small.0, [0; 4]);
        let mut raw = BufferHost(vec![0x55; 16]);
        assert_eq!(
            native_option_values(&owner, fd, 65535, 0x1006, &mut raw.0),
            [0, 0]
        );
        assert_eq!(i64::from_le_bytes(raw.0[..8].try_into().unwrap()), 0);
        let micros = i64::from_le_bytes(raw.0[8..].try_into().unwrap());
        assert!((75_000..1_000_000).contains(&micros));
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn failed_negative_timeout_only_affects_waiting_receive() {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let fd = owner.register_socket(client.into(), true).unwrap();
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner.clone());
        let mut set = BufferHost((-2i32).to_le_bytes().to_vec());
        assert_eq!(
            values(buffer_request(
                &service,
                21,
                &[fd, 65535, 0x1006],
                false,
                &mut set
            )),
            [-1, 22]
        );
        peer.write_all(b"a").unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        let mut events = [super::super::sockets::PollEvent {
            fd,
            requested: 1,
            returned: 0,
        }];
        let descriptors = [owner.descriptor(fd).ok()];
        let ready = super::super::sockets::poll_until(&mut events, &descriptors, Some(deadline));
        assert_eq!(ready, Ok(1));
        let mut byte = [0];
        assert_eq!(owner.read(fd, &mut byte), Ok(1));
        assert_eq!(byte, *b"a");
        // Bound the incorrect infinite-wait implementation without adding a fault seam.
        let producer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            peer.write_all(b"b").unwrap();
        });
        let result = owner.read(fd, &mut byte);
        producer.join().unwrap();
        assert!(
            matches!(result, Err(super::super::error::BsdError::Unsupported(_))),
            "invalid negative receive timeout must fault after an idle receive: {result:?}"
        );
    }
    #[test]
    fn socket_option_linger_validates_seconds_even_when_disabled() {
        let (service, owner, fd) = option_service();
        let mut valid = BufferHost([0i32.to_le_bytes(), 1i32.to_le_bytes()].concat());
        assert_eq!(
            values(buffer_request(
                &service,
                21,
                &[fd, 65535, 0x80],
                false,
                &mut valid
            )),
            [0, 0]
        );
        let mut get = BufferHost(vec![0x55; 8]);
        assert_eq!(
            native_option_values(&owner, fd, 65535, 0x80, &mut get.0),
            [0, 0]
        );
        #[cfg(target_os = "linux")]
        {
            assert_eq!(get.0, [0; 8]);
            // Linux ignores new seconds when disabled and keeps the previous value.
            let mut enabled = BufferHost([1i32.to_le_bytes(), 2i32.to_le_bytes()].concat());
            assert_eq!(
                values(buffer_request(
                    &service,
                    21,
                    &[fd, 65535, 0x80],
                    false,
                    &mut enabled
                )),
                [0, 0]
            );
            assert_eq!(
                values(buffer_request(
                    &service,
                    21,
                    &[fd, 65535, 0x80],
                    false,
                    &mut valid
                )),
                [0, 0]
            );
            assert_eq!(
                native_option_values(&owner, fd, 65535, 0x80, &mut get.0),
                [0, 0]
            );
            assert_eq!(get.0, [0, 0, 0, 0, 2, 0, 0, 0]);
        }
        #[cfg(target_os = "windows")]
        assert_eq!(get.0, [0, 0, 1, 0, 0, 0, 0, 0]);
        for seconds in [-1i32, 65536] {
            let mut set = BufferHost([0i32.to_le_bytes(), seconds.to_le_bytes()].concat());
            assert!(matches!(
                buffer_request(&service, 21, &[fd, 65535, 0x80], false, &mut set).fault,
                Some(ServiceFault::Native(_))
            ));
        }
    }
    #[test]
    fn open_stub_reads_path_without_requiring_client_context() {
        let service = BsdService::new(Arc::new(BsdRuntime::default()), false);
        let mut path = BufferHost(b"/test\0".to_vec());
        assert_eq!(
            values(buffer_request(&service, 4, &[0], false, &mut path)),
            [-1, 95]
        );
    }
    #[test]
    fn loopback_bind_listen_accept_send_and_shutdown_work() {
        use std::io::{Read, Write};
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let fd = owner.socket(2, 0x20000001, 0, false).unwrap();
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner.clone());
        let mut address = BufferHost(vec![0; 16]);
        address.0[1] = 2;
        address.0[4..8].copy_from_slice(&[127, 0, 0, 1]);
        assert_eq!(
            values(buffer_request(&service, 13, &[fd], false, &mut address)),
            [0, 0]
        );
        assert_eq!(values(request(&service, 18, &[fd, 4])), [0, 0]);
        assert_eq!(
            values(buffer_request(&service, 12, &[fd], true, &mut address)),
            [-1, 11]
        );
        let mut peer = std::net::TcpStream::connect(owner.local_address(fd).unwrap()).unwrap();
        peer.set_read_timeout(Some(std::time::Duration::from_secs(1)))
            .unwrap();
        let accepted = values(buffer_request(&service, 12, &[fd], true, &mut address));
        assert_eq!(accepted, [1, 0, 16]);
        assert_eq!(address.0[0..2], [0, 2]);
        assert_eq!(
            address.0[2..4],
            peer.local_addr().unwrap().port().to_be_bytes()
        );
        assert_eq!(address.0[4..8], [127, 0, 0, 1]);
        assert_eq!(values(request(&service, 20, &[1, 3, 0])), [0x800, 0]);
        let mut send = BufferHost(b"ok".to_vec());
        assert_eq!(
            values(buffer_request(&service, 10, &[1, 0x80], false, &mut send)),
            [2, 0]
        );
        let mut bytes = [0; 2];
        peer.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes, *b"ok");
        peer.write_all(b"hi").unwrap();
        let mut receive = [0; 8];
        assert_eq!(owner.read(1, &mut receive), Ok(2));
        assert_eq!(&receive[..2], b"hi");
        assert_eq!(values(request(&service, 22, &[1, 1])), [0, 0]);
        assert_eq!(peer.read(&mut [0; 1]).unwrap(), 0);
    }
    #[test]
    fn accept_registers_new_descriptor_before_sockaddr_memory_fault() {
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let fd = owner.socket(2, 1, 0, false).unwrap();
        owner.bind(fd, "127.0.0.1:0".parse().unwrap()).unwrap();
        owner.listen(fd, 1).unwrap();
        let _peer = std::net::TcpStream::connect(owner.local_address(fd).unwrap()).unwrap();
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner.clone());
        let mut address = BufferHost(vec![0; 4]);
        let reply = buffer_request(&service, 12, &[fd], true, &mut address);
        assert!(matches!(reply.fault, Some(ServiceFault::Host(0xbad))));
        assert!(owner.descriptor(1).is_ok());
    }

    #[test]
    fn shutdown_keeps_original_socket_when_fd_is_reused() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let first = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_first_peer, _) = listener.accept().unwrap();
        let owner = BsdContext::default();
        let fd = owner.register_socket(first.into(), true).unwrap();
        let captured = owner.descriptor(fd).unwrap();
        owner.close(fd).unwrap();
        let second = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut second_peer, _) = listener.accept().unwrap();
        second_peer
            .set_read_timeout(Some(std::time::Duration::from_secs(1)))
            .unwrap();
        assert_eq!(owner.register_socket(second.into(), true).unwrap(), fd);
        let result = shutdown_captured(&captured, 1);
        // A reused fd must remain usable even when the old captured object is disposed.
        assert_eq!(owner.write(fd, b"ok"), Ok(2));
        let mut bytes = [0; 2];
        second_peer.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes, *b"ok");
        assert_eq!(
            result,
            Err(super::super::error::BsdError::Disposed("socket"))
        );
        second_peer.write_all(b"hi").unwrap();
        assert_eq!(owner.read(fd, &mut bytes), Ok(2));
        assert_eq!(bytes, *b"hi");
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn socket_constructor_native_validation_precedes_guest_context() {
        let service = BsdService::new(Arc::new(BsdRuntime::default()), false);
        for (arguments, expected) in [([2, 0, 0], 91), ([2, 1, 256], 93), ([0, 1, 0], 93)] {
            assert_eq!(values(request(&service, 2, &arguments)), [-1, expected]);
        }
    }
    #[test]
    fn accept_requires_bound_listening_state_before_native_accept() {
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let fd = owner.socket(2, 0x20000001, 0, false).unwrap();
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner.clone());
        let mut address = BufferHost(vec![0; 16]);
        assert!(matches!(
            buffer_request(&service, 12, &[fd], true, &mut address).fault,
            Some(ServiceFault::Native(_))
        ));
        owner.bind(fd, "127.0.0.1:0".parse().unwrap()).unwrap();
        assert!(matches!(
            buffer_request(&service, 12, &[fd], true, &mut address).fault,
            Some(ServiceFault::Native(_))
        ));
        assert!(owner.descriptor(1).is_err());
        let implicit = owner.socket(2, 0x20000001, 0, false).unwrap();
        owner.listen(implicit, 1).unwrap();
        // Native listen may auto-bind, but the stored local endpoint remains absent.
        assert!(matches!(
            buffer_request(&service, 12, &[implicit], true, &mut address).fault,
            Some(ServiceFault::Native(_))
        ));
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn ssl_connected_gate_checks_shutdown_before_version() {
        use std::net::{TcpListener, TcpStream};
        for command in [22, 23] {
            let runtime = Arc::new(BsdRuntime::default());
            let owner = runtime.register(99);
            let service = BsdService::new(runtime, false);
            *service.context.lock().unwrap() = Some(owner.clone());
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (socket, _) = listener.accept().unwrap();
            let fd = owner.register_socket(socket.into(), false).unwrap();
            let ssl =
                super::super::ssl_transport::SslSocket::attach(owner.clone(), fd, 0x18).unwrap();
            let scalars = if command == 22 { vec![fd, 2] } else { vec![2] };
            assert_eq!(values(request(&service, command, &scalars)), [0, 0]);
            let Err(ServiceFault::Native(error)) = ssl.handshake(Some("localhost")) else {
                panic!("TLS handshake on a disconnected socket must fault")
            };
            assert!(
                error.to_string().contains("connected socket"),
                "connection validation must precede SSL version: {error}"
            );
            assert!(
                owner.blocking(fd).unwrap(),
                "handshake failure keeps forced blocking"
            );
            ssl.close();
            owner.close(fd).unwrap();
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn ssl_connected_gate_checks_option_error_before_version() {
        use std::net::{TcpListener, TcpStream};
        for get in [false, true] {
            let runtime = Arc::new(BsdRuntime::default());
            let owner = runtime.register(99);
            let service = BsdService::new(runtime, false);
            *service.context.lock().unwrap() = Some(owner.clone());
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (socket, _) = listener.accept().unwrap();
            let fd = owner.register_socket(socket.into(), false).unwrap();
            let ssl =
                super::super::ssl_transport::SslSocket::attach(owner.clone(), fd, 0x18).unwrap();
            if get {
                // On Unix, a short reuse-address option buffer returns invalid argument.
                assert_eq!(
                    native_option_values(&owner, fd, 65535, 4, &mut [0; 1]),
                    [-1, 22]
                );
            } else {
                let mut input = BufferHost((-2i32).to_le_bytes().to_vec());
                assert_eq!(
                    values(buffer_request(
                        &service,
                        21,
                        &[fd, 65535, 0x1006],
                        false,
                        &mut input
                    )),
                    [-1, 22]
                );
            }
            let Err(ServiceFault::Native(error)) = ssl.handshake(Some("localhost")) else {
                panic!("TLS handshake after a disconnecting socket error must fault")
            };
            assert!(
                error.to_string().contains("connected socket"),
                "status change must precede SSL version: {error}"
            );
            ssl.close();
            owner.close(fd).unwrap();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ssl_connected_gate_keeps_option_and_validation_errors() {
        use std::net::{TcpListener, TcpStream};
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner.clone());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let fd = owner.register_socket(socket.into(), false).unwrap();
        let ssl = super::super::ssl_transport::SslSocket::attach(owner.clone(), fd, 0x18).unwrap();
        // Validation rejects unknown options; native calls can also report unsupported operations.
        assert_eq!(
            native_option_values(&owner, fd, 65535, -1, &mut [0; 4]),
            [-1, 92]
        );
        assert_eq!(
            native_option_values(&owner, fd, 65535, 0x1008, &mut [0; 1]),
            [-1, 95]
        );
        let mut input = BufferHost([0i32.to_le_bytes(), (-1i32).to_le_bytes()].concat());
        assert!(matches!(
            buffer_request(&service, 21, &[fd, 65535, 0x80], false, &mut input).fault,
            Some(ServiceFault::Native(_))
        ));
        let Err(ServiceFault::Native(error)) = ssl.handshake(Some("localhost")) else {
            panic!("invalid SSL version must fault")
        };
        assert!(
            error.to_string().contains("SSL version"),
            "preserved Connected must reach version validation: {error}"
        );
        ssl.close();
        owner.close(fd).unwrap();
    }
    #[test]
    fn ssl_udp_checks_connection_before_socket_type() {
        let (service, owner, _) = option_service();
        let fd = owner.socket(2, 2, 0, false).unwrap();
        let ssl = super::super::ssl_transport::SslSocket::attach(owner.clone(), fd, 0x18).unwrap();
        let Err(ServiceFault::Native(error)) = ssl.handshake(Some("localhost")) else {
            panic!("TLS handshake on an unconnected socket must fault")
        };
        assert!(
            error.to_string().contains("connected socket"),
            "connection validation must precede socket type: {error}"
        );
        ssl.close();
        owner.close(fd).unwrap();
        drop(service);
    }
    #[test]
    fn listener_shutdown_preserves_disconnected_state() {
        let runtime = Arc::new(BsdRuntime::default());
        let owner = runtime.register(99);
        let fd = owner.socket(2, 0x20000001, 0, false).unwrap();
        owner.bind(fd, "127.0.0.1:0".parse().unwrap()).unwrap();
        owner.listen(fd, 1).unwrap();
        let service = BsdService::new(runtime, false);
        *service.context.lock().unwrap() = Some(owner);
        assert_eq!(values(request(&service, 22, &[fd, 2])), [0, 0]);
        // Shutdown leaves the disconnected state unchanged for a never-connected listener.
        let mut address = BufferHost(vec![0; 16]);
        assert_eq!(
            values(buffer_request(&service, 12, &[fd], true, &mut address)),
            [-1, 22]
        );
    }
}
