//! SSL connection commands retain their context PID and captured BSD descriptor.
use super::{bsd_service::BsdRuntime, dns::ascii, error::BsdError, ssl_transport::SslSocket};
use jinnxd_ipc::{
    BufferKind, BufferRange, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering},
};

const NO_SOCKET: u32 = (103 << 9) | 123;
const INVALID_SOCKET: u32 = (106 << 9) | 123;
const ALREADY_IN_USE: u32 = (203 << 9) | 123;
const INVALID_OPTION: u32 = (126 << 9) | 123;
struct State {
    connection: Option<SslSocket>,
    hostname: Option<String>,
    io_mode: u32,
    verify: u32,
    cache: u32,
    options: [bool; 4],
    alpn: Option<Vec<u8>>,
}
pub struct SslConnection {
    runtime: Arc<BsdRuntime>,
    pid: u64,
    version: u32,
    state: Mutex<State>,
    connection_count: Arc<AtomicU32>,
}
impl SslConnection {
    pub fn new(
        runtime: Arc<BsdRuntime>,
        pid: u64,
        version: u32,
        connection_count: Arc<AtomicU32>,
    ) -> Self {
        Self {
            runtime,
            pid,
            version,
            connection_count,
            state: Mutex::new(State {
                connection: None,
                hostname: None,
                io_mode: 1,
                verify: 3,
                cache: 0,
                options: [false; 4],
                alpn: None,
            }),
        }
    }
    fn execute(&self, request: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut state = self.state.lock().unwrap();
        let mut reply = ServiceReply::default();
        if matches!(request.command_id, 3 | 8..=13) && state.connection.is_none() {
            reply.result = NO_SOCKET;
            return Ok(reply);
        }
        match request.command_id {
            0 => {
                if state.connection.is_some() {
                    reply.result = ALREADY_IN_USE;
                    return Ok(reply);
                }
                let Some(context) = self.runtime.context(self.pid) else {
                    reply.result = INVALID_SOCKET;
                    return Ok(reply);
                };
                let fd = scalar(request.data, 0)? as i32;
                let socket = match SslSocket::attach(context, fd, self.version) {
                    Ok(socket) => socket,
                    Err(ServiceFault::Native(error))
                        if matches!(error.downcast_ref::<BsdError>(), Some(BsdError::Errno(9))) =>
                    {
                        reply.result = INVALID_SOCKET;
                        return Ok(reply);
                    }
                    Err(error) => return Err(error),
                };
                state.connection = Some(socket);
                reply.data = (if state.options[0] { -1 } else { fd })
                    .to_le_bytes()
                    .to_vec();
            }
            1 => {
                let bytes = read_array(request, BufferKind::Send)?;
                state.hostname = Some(
                    bytes
                        .into_iter()
                        .map(|byte| char::from(if byte < 128 { byte } else { b'?' }))
                        .collect::<String>()
                        .trim_matches('\0')
                        .into(),
                );
                log::info!(
                    target: "ServiceSsl",
                    "SetHostName: {}",
                    state.hostname.as_deref().unwrap_or_default()
                );
            }
            2 => {
                state.verify = scalar(request.data, 0)?;
                crate::stub!(
                    class "ServiceSsl",
                    "SetVerifyOption",
                    "_verifyOption" = verify_option_name(state.verify)
                );
            }
            3 => {
                state.io_mode = scalar(request.data, 0)?;
                state
                    .connection
                    .as_ref()
                    .unwrap()
                    .set_blocking(state.io_mode == 1)?;
                crate::stub!(class "ServiceSsl", "SetIoMode", "_ioMode" = io_mode_name(state.io_mode));
            }
            4 => {
                reply.data = state
                    .connection
                    .as_ref()
                    .ok_or_else(|| native("SSL connection is null"))?
                    .fd()
                    .to_le_bytes()
                    .to_vec()
            }
            5 => {
                reply.data = output(request, |bytes| {
                    let hostname = state
                        .hostname
                        .as_ref()
                        .ok_or_else(|| native("SSL hostname is null"))?;
                    let encoded: Vec<_> = ascii(hostname).collect();
                    let written = encoded.len().min(bytes.len());
                    bytes[..written].copy_from_slice(&encoded[..written]);
                    // ASCII encoding writes the available prefix before destination overflow.
                    let result = if encoded.len() > bytes.len() {
                        Err(native("SSL hostname destination is too short"))
                    } else {
                        Ok((hostname.encode_utf16().count() as u32)
                            .to_le_bytes()
                            .to_vec())
                    };
                    Ok((result, written))
                })??;
                log::info!(
                    target: "ServiceSsl",
                    "GetHostName: {}",
                    state.hostname.as_deref().unwrap_or_default()
                );
            }
            6 => {
                reply.data = state.verify.to_le_bytes().to_vec();
                crate::stub!(
                    class "ServiceSsl",
                    "GetVerifyOption",
                    "_verifyOption" = verify_option_name(state.verify)
                );
            }
            7 => {
                reply.data = state.io_mode.to_le_bytes().to_vec();
                crate::stub!(class "ServiceSsl", "GetIoMode", "_ioMode" = io_mode_name(state.io_mode));
            }
            8 | 9 => {
                let socket = state.connection.as_ref().unwrap();
                socket.handshake(state.hostname.as_deref())?;
                if request.command_id == 9 {
                    if state.options[1] {
                        let (result, size, count) = output(request, |bytes| {
                            let (result, size, count) = socket.certificate(bytes)?;
                            Ok((
                                (result, size, count),
                                if result == 0 { size as usize } else { 0 },
                            ))
                        })?;
                        reply.result = result;
                        reply.data.extend(size.to_le_bytes());
                        reply.data.extend(count.to_le_bytes());
                    } else {
                        reply.data = vec![0; 8];
                    }
                }
            }
            10 => {
                let (result, count) = output(request, |bytes| {
                    let (result, count) = state.connection.as_ref().unwrap().read(bytes)?;
                    Ok((
                        (result, count),
                        if result == 0 { count as usize } else { 0 },
                    ))
                })?;
                reply.result = result;
                if result == 0 {
                    reply.data = count.to_le_bytes().to_vec();
                }
            }
            11 => {
                // Leave the send-side writable region uncommitted.
                let range = raw_buffer(request, BufferKind::Send)?;
                let region = crate::receiving_host(request.host)?
                    .acquire_writable_region(range.address, narrowed_length(range.size)?)?;
                let mut bytes = allocate(region.size())?;
                region.read(0, &mut bytes)?;
                let (result, count) = state.connection.as_ref().unwrap().write(&bytes)?;
                reply.result = result;
                if result == 0 {
                    reply.data = count.to_le_bytes().to_vec();
                }
            }
            12 => reply.data = 0i32.to_le_bytes().to_vec(),
            13 => reply.result = output(request, |_| Ok(((204 << 9) | 123, 0)))?,
            17 => {
                let mode = scalar(request.data, 0)?;
                crate::stub!(
                    class "ServiceSsl",
                    "SetSessionCacheMode",
                    "sessionCacheMode" = session_cache_mode_name(mode)
                );
                state.cache = mode;
            }
            18 => {
                reply.data = state.cache.to_le_bytes().to_vec();
                crate::stub!(
                    class "ServiceSsl",
                    "GetSessionCacheMode",
                    "_sessionCacheMode" = session_cache_mode_name(state.cache)
                );
            }
            22 => {
                let value = scalar(request.data, 0)? != 0;
                let option = scalar(request.data, 4)?;
                crate::stub!(
                    class "ServiceSsl",
                    "SetOption",
                    "option" = option_name(option),
                    "value" = crate::log_bool(value)
                );
                match state.options.get_mut(option as usize) {
                    Some(flag) => *flag = value,
                    None => {
                        log::warn!(
                            target: "ServiceSsl",
                            "SetOption: Unsupported option {}",
                            option_name(option)
                        );
                        reply.result = INVALID_OPTION
                    }
                }
            }
            23 => {
                let option = scalar(request.data, 0)?;
                crate::stub!(class "ServiceSsl", "GetOption", "option" = option_name(option));
                match state.options.get(option as usize) {
                    Some(value) => reply.data.push(u8::from(*value)),
                    None => {
                        log::warn!(
                            target: "ServiceSsl",
                            "GetOption: Unsupported option {}",
                            option_name(option)
                        );
                        reply.result = INVALID_OPTION
                    }
                }
            }
            26 => {
                let range = raw_buffer(request, BufferKind::Send)?;
                // Publish the new array before reading guest memory.
                state.alpn = Some(allocate(array_length(range.size)?)?);
                let bytes = state.alpn.as_mut().unwrap();
                if !bytes.is_empty() {
                    request
                        .host
                        .read(range.address, bytes)
                        .map_err(ServiceFault::Host)?;
                }
                crate::stub!(class "ServiceSsl", "SetNextAlpnProto", "inputDataSize" = range.size);
            }
            27 => {
                let range = raw_buffer(request, BufferKind::Receive)?;
                let bytes = state
                    .alpn
                    .as_ref()
                    .ok_or_else(|| native("SSL next ALPN protocol is null"))?;
                if !bytes.is_empty() {
                    request
                        .host
                        .write(range.address, bytes)
                        .map_err(ServiceFault::Host)?;
                }
                reply.data = (bytes.len() as i32).to_le_bytes().to_vec();
                crate::stub!(class "ServiceSsl", "GetNextAlpnProto", "outputDataSize" = range.size);
            }
            _ => return Err(native("SSL connection command is not implemented")),
        }
        Ok(reply)
    }
}
impl Service for SslConnection {
    fn child_created(&self) {
        self.connection_count.fetch_add(1, Ordering::Relaxed);
    }
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 27).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        self.execute(context).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        if let Some(connection) = self.state.lock().unwrap().connection.as_ref() {
            connection.close();
        }
        Ok(())
    }
}
fn output<T>(
    request: &mut RequestContext<'_>,
    operation: impl FnOnce(&mut [u8]) -> Result<(T, usize), ServiceFault>,
) -> Result<T, ServiceFault> {
    let range = raw_buffer(request, BufferKind::Receive)?;
    let mut region = crate::receiving_host(request.host)?
        .acquire_writable_region(range.address, narrowed_length(range.size)?)?;
    let mut bytes = allocate(region.size())?;
    let result = operation(&mut bytes);
    if let Ok((_, written)) = &result
        && *written != 0
    {
        region.write(0, &bytes[..*written])?;
    }
    // Direct tails remain live; staged disposal commits its captured tail even on error.
    region.commit()?;
    result.map(|(value, _)| value)
}
fn read_array(request: &mut RequestContext<'_>, kind: BufferKind) -> Result<Vec<u8>, ServiceFault> {
    let range = raw_buffer(request, kind)?;
    let mut bytes = allocate(array_length(range.size)?)?;
    if !bytes.is_empty() {
        request
            .host
            .read(range.address, &mut bytes)
            .map_err(ServiceFault::Host)?;
    }
    Ok(bytes)
}
fn array_length(size: u64) -> Result<usize, ServiceFault> {
    usize::try_from(size)
        .ok()
        .filter(|size| *size <= i32::MAX as usize)
        .ok_or_else(|| native("SSL byte array length overflow"))
}
fn raw_buffer(request: &RequestContext<'_>, kind: BufferKind) -> Result<BufferRange, ServiceFault> {
    request
        .message
        .buffers(kind)
        .next()
        .map(|buffer| BufferRange {
            address: buffer.address,
            size: buffer.size,
        })
        .ok_or_else(|| native("SSL buffer descriptor is absent"))
}
fn allocate(size: usize) -> Result<Vec<u8>, ServiceFault> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    bytes.resize(size, 0);
    Ok(bytes)
}
fn narrowed_length(size: u64) -> Result<usize, ServiceFault> {
    usize::try_from(size as i32).map_err(|error| ServiceFault::Native(Box::new(error)))
}
fn scalar(data: &[u8], offset: usize) -> Result<u32, ServiceFault> {
    Ok(u32::from_le_bytes(
        data.get(offset..offset + 4)
            .ok_or_else(|| native("SSL scalar stream is truncated"))?
            .try_into()
            .unwrap(),
    ))
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
/// Format certificate verification flags for logs.
fn verify_option_name(value: u32) -> String {
    crate::log_flags(
        u64::from(value),
        &[
            (1, "PeerCa"),
            (2, "HostName"),
            (4, "DateCheck"),
            (8, "EvCertPartial"),
            (16, "EvPolicyOid"),
            (32, "EvCertFingerprint"),
        ],
    )
    .unwrap_or_else(|| value.to_string())
}
/// Format the I/O mode for logs.
fn io_mode_name(value: u32) -> String {
    match value {
        1 => "Blocking".to_owned(),
        2 => "NonBlocking".to_owned(),
        other => other.to_string(),
    }
}
/// Format the session cache mode for logs.
fn session_cache_mode_name(value: u32) -> String {
    match value {
        0 => "None".to_owned(),
        1 => "SessionId".to_owned(),
        2 => "SessionTicket".to_owned(),
        other => other.to_string(),
    }
}
/// Format a connection option for logs.
fn option_name(value: u32) -> String {
    match value {
        0 => "DoNotCloseSocket".to_owned(),
        1 => "GetServerCertChain".to_owned(),
        2 => "SkipDefaultVerify".to_owned(),
        3 => "EnableAlpn".to_owned(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_ipc::{
        BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, ServiceHost,
        ServiceProfile, ServiceSession, SessionExport,
    };
    use jinnxd_memory::GuestMemory;
    #[expect(
        dead_code,
        reason = "SSL disposal tests use receiving memory without the shared BSD request helpers"
    )]
    mod receiver_fixture {
        use crate as jinnxd_services;
        include!("../../tests/support/network_receiver.rs");
    }
    struct Host;
    impl ServiceHost for Host {
        fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), u32> {
            panic!("early SSL gate must not read memory")
        }
        fn write(&mut self, _: u64, _: &[u8]) -> Result<(), u32> {
            panic!("early SSL gate must not write memory")
        }
        fn export_session(
            &mut self,
            _: ServiceSession,
            _: SessionExport,
        ) -> Result<u32, ServiceFault> {
            panic!("connection commands do not export children")
        }
    }
    fn call(session: &mut ServiceSession, id: u32, data: &[u8]) -> ServiceReply {
        let mut wire = vec![0; 48 + data.len().next_multiple_of(4)];
        wire[..4].copy_from_slice(&4u32.to_le_bytes());
        let words = (wire.len() as u32 - 8) / 4;
        wire[4..8].copy_from_slice(&words.to_le_bytes());
        wire[16..20].copy_from_slice(b"SFCI");
        wire[24..28].copy_from_slice(&id.to_le_bytes());
        wire[32..32 + data.len()].copy_from_slice(data);
        let message = Message::decode(&wire).unwrap();
        let DispatchOutcome::Reply(response) =
            session.dispatch(&message, CmifAlignment::MessageStart, &mut Host)
        else {
            panic!("implemented CMIF connection command must reply")
        };
        assert!(response.reply.fault.is_none(), "{:?}", response.reply.fault);
        response.reply
    }
    fn session() -> ServiceSession {
        ServiceSession::new(
            Arc::new(SslConnection::new(
                Arc::new(BsdRuntime::default()),
                99,
                0x18,
                Arc::new(AtomicU32::new(0)),
            )),
            ServiceProfile::Hle,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(0, 0),
        )
    }
    #[test]
    fn ssl_socket_and_context_gates_precede_scalars_and_memory() {
        let mut session = session();
        for command in [3, 8, 9, 10, 11, 12, 13] {
            let reply = call(&mut session, command, &[]);
            assert_eq!(reply.result, (103 << 9) | 123);
            assert!(reply.data.is_empty());
        }
        let reply = call(&mut session, 0, &[]);
        assert_eq!(reply.result, (106 << 9) | 123);
        assert!(reply.data.is_empty());
    }
    #[test]
    fn ssl_defaults_and_option_widths_round_trip_without_socket() {
        let mut session = session();
        for (command, value) in [(6, 3u32), (7, 1), (18, 0)] {
            let reply = call(&mut session, command, &[]);
            assert_eq!(reply.result, 0);
            assert_eq!(reply.data, value.to_le_bytes());
        }
        for option in 0..4u32 {
            assert_eq!(call(&mut session, 23, &option.to_le_bytes()).data, [0]);
            let data = [2u32.to_le_bytes(), option.to_le_bytes()].concat();
            assert!(call(&mut session, 22, &data).data.is_empty());
            assert_eq!(call(&mut session, 23, &option.to_le_bytes()).data, [1]);
        }
        assert_eq!(
            call(&mut session, 23, &4u32.to_le_bytes()).result,
            (126 << 9) | 123
        );
        assert_eq!(
            call(
                &mut session,
                22,
                &[1u32.to_le_bytes(), 4u32.to_le_bytes()].concat()
            )
            .result,
            (126 << 9) | 123
        );
        assert!(
            call(&mut session, 2, &0xffffu32.to_le_bytes())
                .data
                .is_empty()
        );
        assert_eq!(call(&mut session, 6, &[]).data, 0xffffu32.to_le_bytes());
        assert!(call(&mut session, 17, &99u32.to_le_bytes()).data.is_empty());
        assert_eq!(call(&mut session, 18, &[]).data, 99u32.to_le_bytes());
    }
    #[test]
    fn ssl_empty_hostname_and_alpn_spans_skip_host_memory_access() {
        let mut session = session();
        for (command, receive) in [(1u32, false), (26, false), (27, true)] {
            let mut wire = [0; 64];
            wire[..4].copy_from_slice(&(4u32 | 1 << if receive { 24 } else { 20 }).to_le_bytes());
            wire[4..8].copy_from_slice(&8u32.to_le_bytes());
            wire[12..16].copy_from_slice(&0xfffffff0u32.to_le_bytes());
            wire[32..36].copy_from_slice(b"SFCI");
            wire[40..44].copy_from_slice(&command.to_le_bytes());
            let message = Message::decode(&wire).unwrap();
            let DispatchOutcome::Reply(response) =
                session.dispatch(&message, CmifAlignment::MessageStart, &mut Host)
            else {
                panic!("empty span must not fault")
            };
            assert_eq!(response.reply.result, 0);
            assert_eq!(
                response.reply.data,
                if receive {
                    0i32.to_le_bytes().to_vec()
                } else {
                    Vec::new()
                }
            );
        }
    }
    #[test]
    fn ssl_connection_only_accepts_cmif_and_faults_unsupported_ids() {
        let service = SslConnection::new(
            Arc::new(BsdRuntime::default()),
            99,
            0x18,
            Arc::new(AtomicU32::new(0)),
        );
        assert!(service.command(Protocol::Tipc, 2).is_none());
        for id in [14, 15, 16, 19, 20, 21, 24, 25] {
            assert!(service.command(Protocol::Cmif, id).is_some());
            let message = Message::decode(&[0; 8]).unwrap();
            let reply = service.dispatch(&mut RequestContext {
                protocol: Protocol::Cmif,
                command_id: id,
                data: &[],
                message: &message,
                objects: vec![],
                buffers: vec![],
                receive_buffers: vec![],
                publication: None,
                host: &mut Host,
            });
            assert!(matches!(reply.fault, Some(ServiceFault::Native(_))));
        }
    }
    #[test]
    fn ssl_disposal_fault_overrides_encoding_after_prefix_copyback() {
        let mut receiver = receiver_fixture::Receiver::new();
        let address = receiver.output(true) + 3;
        receiver.memory.write(address, &[0xa5; 2]).unwrap();
        let memory = receiver.memory.clone();
        let source = receiver.heap + 0x6000;
        let mut wire = [0; 64];
        wire[..4].copy_from_slice(&(4u32 | 1 << 24).to_le_bytes());
        wire[4..8].copy_from_slice(&8u32.to_le_bytes());
        wire[8..12].copy_from_slice(&2u32.to_le_bytes());
        wire[12..16].copy_from_slice(&(address as u32).to_le_bytes());
        let flags = (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2);
        wire[16..20].copy_from_slice(&flags.to_le_bytes());
        wire[32..36].copy_from_slice(b"SFCI");
        let message = Message::decode(&wire).unwrap();
        let result = output(
            &mut RequestContext {
                protocol: Protocol::Cmif,
                command_id: 5,
                data: &[],
                message: &message,
                objects: vec![],
                buffers: vec![],
                receive_buffers: vec![],
                publication: None,
                host: &mut receiver,
            },
            |bytes| {
                bytes.copy_from_slice(b"ab");
                memory.unmap_memory(address + 1, source, 0x1000).unwrap();
                Ok((
                    Err::<(), _>(native("SSL hostname destination is too short")),
                    2,
                ))
            },
        );
        let Err(ServiceFault::Host(code)) = result else {
            panic!("actual disposal fault must override the encoding overflow")
        };
        assert_eq!(
            code,
            jinnxd_kernel::KernelError::InvalidMemoryState.result_code()
        );
        let mut byte = [0];
        receiver.memory.read(address, &mut byte).unwrap();
        assert_eq!(byte, *b"a");
        receiver.memory.read(source, &mut byte).unwrap();
        assert_eq!(byte, [0xa5]);
    }
}
