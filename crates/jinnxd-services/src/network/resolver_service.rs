//! DNS IPC over the host resolver and captured NSD settings.
use super::{
    dns::{self, HostEntry, LookupFailure, Resolver},
    nsd::NsdState,
};
use jinnxd_ipc::{
    BufferKind, BufferRange, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceHost, ServiceReply,
};
use std::{
    io::{self, BufReader, Read},
    net::{IpAddr, Ipv4Addr},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Reloads the configured hosts file when creating each DNS session on Common.
pub fn hle_factories(
    resolver: Arc<Resolver>,
    nsd: Arc<NsdState>,
    internet_access: Arc<AtomicBool>,
    sd_root: PathBuf,
) -> Vec<(
    jinnxd_ipc::sm::ServiceName,
    jinnxd_kernel::service_host::SmServiceFactory,
)> {
    use jinnxd_ipc::sm::ServiceName;
    use jinnxd_kernel::service_host::{HostedService, SmServiceFactory};
    let factory: SmServiceFactory = Arc::new(move |_| {
        Ok(HostedService {
            object: Arc::new(
                ResolverService::new(
                    resolver.clone(),
                    nsd.clone(),
                    internet_access.clone(),
                    &sd_root,
                )
                .map_err(|fault| match fault {
                    ServiceFault::Native(error) => jinnxd_ipc::sm::SmHostFault::Native(error),
                    _ => unreachable!("hosts file loading only reports native failures"),
                })?,
            ),
            server: None,
        })
    });
    vec![(ServiceName(*b"sfdnsres"), factory)]
}

pub struct ResolverService {
    resolver: Arc<Resolver>,
    nsd: Arc<NsdState>,
    internet_access: Arc<AtomicBool>,
    hosts_file: PathBuf,
}
impl ResolverService {
    pub fn new(
        resolver: Arc<Resolver>,
        nsd: Arc<NsdState>,
        internet_access: Arc<AtomicBool>,
        sd_root: &Path,
    ) -> Result<Self, ServiceFault> {
        let service = Self {
            resolver,
            nsd,
            internet_access,
            hosts_file: sd_root.join("atmosphere/hosts/default.txt"),
        };
        service.reload_hosts()?;
        Ok(service)
    }
    fn reload_hosts(&self) -> Result<(), ServiceFault> {
        self.resolver.clear_hosts();
        if !self.hosts_file.is_file() {
            return Ok(());
        }
        let mut file = std::fs::File::open(&self.hosts_file).map_err(native_error)?;
        let mut prefix = [0; 4];
        let mut size = 0;
        while size < prefix.len() {
            let count = file.read(&mut prefix[size..]).map_err(native_error)?;
            if count == 0 {
                break;
            }
            size += count;
        }
        let (encoding, skip) = HostsEncoding::detect(&prefix[..size]);
        let mut reader = BufReader::new(io::Cursor::new(&prefix[skip..size]).chain(file));
        let mut pending = None;
        while let Some(line) =
            read_hosts_line(&mut reader, encoding, &mut pending).map_err(native_error)?
        {
            self.resolver.add_hosts_line(&line, self.nsd.environment());
        }
        Ok(())
    }
    fn execute(&self, request: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut reply = ServiceReply::default();
        match request.command_id {
            0 | 1 => {
                let cancel = u32::from_le_bytes(scalar(request.data, 0)?);
                raw_buffer(
                    request,
                    if request.command_id == 0 {
                        BufferKind::Send
                    } else {
                        BufferKind::Receive
                    },
                    0,
                )?;
                crate::stub!(
                    class "ServiceSfdnsres",
                    if request.command_id == 0 {
                        "SetDnsAddressesPrivateRequest"
                    } else {
                        "GetDnsAddressPrivateRequest"
                    },
                    "cancelHandleRequest" = cancel
                );
                reply.result = (1023 << 9) | 3;
            }
            2 | 3 | 10 | 11 => {
                let options = matches!(request.command_id, 10 | 11);
                let input = if options {
                    request.input_buffer(0)
                } else {
                    raw_buffer(request, BufferKind::Send, 0)?
                };
                let output = if options {
                    request.output_buffer(0)
                } else {
                    raw_buffer(request, BufferKind::Receive, 0)?
                };
                reply.data = if matches!(request.command_id, 2 | 10) {
                    self.host_by_name(request, input, output, options)?
                } else {
                    self.host_by_address(request, input, output, options)?
                };
            }
            4 | 5 => {
                let value = i32::from_le_bytes(scalar(request.data, 0)?);
                let text = if request.command_id == 4 {
                    netdb_error_string(value)
                } else {
                    gai_error_string(value)
                };
                let output = raw_buffer(request, BufferKind::Receive, 0)?;
                if text.len() as u64 + 1 > output.size {
                    reply.result = (1023 << 9) | 3;
                } else {
                    let mut bytes = text.as_bytes().to_vec();
                    bytes.push(0);
                    request
                        .host
                        .write(output.address, &bytes)
                        .map_err(ServiceFault::Host)?;
                }
            }
            6 | 12 => {
                let options = request.command_id == 12;
                let output = if options {
                    request.output_buffer(0)
                } else {
                    raw_buffer(request, BufferKind::Receive, 0)?
                };
                reply.data = self.addr_info(request, output, options)?;
            }
            8 => {
                scalar::<8>(request.data, 0)?;
                reply.data = 0u32.to_le_bytes().to_vec();
                crate::stub!(
                    class "ServiceSfdnsres",
                    "GetCancelHandleRequest",
                    "cancelHandleRequest" = 0
                );
            }
            9 => {
                let cancel = u32::from_le_bytes(scalar(request.data, 0)?);
                scalar::<8>(request.data, 4)?;
                crate::stub!(class "ServiceSfdnsres", "CancelRequest", "cancelHandleRequest" = cancel);
            }
            14 => {
                let input = raw_buffer(request, BufferKind::Send, 0)?;
                let unknown = u64::from_le_bytes(scalar(request.data, 0)?);
                read_array(request.host, input)?;
                crate::stub!(class "ServiceSfdnsres", "ResolverSetOptionRequest", "unknown" = unknown);
                reply.data = vec![0; 8];
            }
            65000 => self.reload_hosts()?,
            _ => return Err(native("DNS IPC command is not implemented")),
        }
        Ok(reply)
    }
    fn host_by_name(
        &self,
        request: &mut RequestContext<'_>,
        input: BufferRange,
        output: BufferRange,
        options: bool,
    ) -> Result<Vec<u8>, ServiceFault> {
        let mut host = read_ascii(request.host, input.address, input.size as i32 as i64)?;
        if host != "localhost" && !self.internet_access.load(Ordering::Relaxed) {
            log::info!(
                target: "ServiceSfdnsres",
                "GetHostByNameRequestImpl: Guest network access disabled, DNS Blocked: {host}"
            );
            return Ok(response(options, 0, 1, 7));
        }
        let nsd = i32::from_le_bytes(scalar(request.data, 0)?) & 1 != 0;
        scalar::<4>(request.data, 4)?;
        scalar::<8>(request.data, 8)?;
        if host.encode_utf16().count() > 255 {
            return Ok(response(options, 0, 1, 14));
        }
        if nsd {
            host = self.nsd.resolve(&host);
        }
        if dns::blocked(&host) {
            log::info!(target: "ServiceSfdnsres", "GetHostByNameRequestImpl: DNS Blocked: {host}");
            return Ok(response(options, 0, 1, 7));
        }
        log::info!(target: "ServiceSfdnsres", "GetHostByNameRequestImpl: Trying to resolve: {host}");
        match self.resolver.lookup(&host) {
            Ok(entry) if entry.ipv4().next().is_none() => Ok(response(options, 0, 4, 7)),
            Ok(entry) => Ok(response(
                options,
                write_host(request.host, output.address, &entry)?,
                0,
                0,
            )),
            Err(LookupFailure::Socket(code)) => {
                let (netdb, gai) = dns::guest_lookup_error(code, 14);
                Ok(response(options, 0, netdb, gai))
            }
            Err(error) => Err(native_error(error)),
        }
    }
    fn host_by_address(
        &self,
        request: &mut RequestContext<'_>,
        input: BufferRange,
        output: BufferRange,
        options: bool,
    ) -> Result<Vec<u8>, ServiceFault> {
        if !self.internet_access.load(Ordering::Relaxed) {
            log::info!(
                target: "ServiceSfdnsres",
                "GetHostByAddrRequestImpl: Guest network access disabled, DNS Blocked."
            );
            return Ok(response(options, 0, 1, 7));
        }
        let bytes = read_array(request.host, input)?;
        scalar::<4>(request.data, 0)?;
        scalar::<4>(request.data, 4)?;
        scalar::<4>(request.data, 8)?;
        scalar::<8>(request.data, 12)?;
        let Ok(address) = <[u8; 4]>::try_from(bytes.as_slice()) else {
            return Ok(response(options, 0, 4, 1));
        };
        match self
            .resolver
            .reverse_lookup(IpAddr::V4(Ipv4Addr::from(address)))
        {
            Ok(entry) => Ok(response(
                options,
                write_host(request.host, output.address, &entry)?,
                0,
                0,
            )),
            Err(LookupFailure::Socket(code)) => {
                let (netdb, gai) = dns::guest_lookup_error(code, 1);
                Ok(response(options, 0, netdb, gai))
            }
            Err(error) => Err(native_error(error)),
        }
    }
    fn addr_info(
        &self,
        request: &mut RequestContext<'_>,
        output: BufferRange,
        options: bool,
    ) -> Result<Vec<u8>, ServiceFault> {
        let nsd = i32::from_le_bytes(scalar(request.data, 0)?) & 1 != 0;
        scalar::<4>(request.data, 4)?;
        let input = raw_buffer(request, BufferKind::Send, 0)?;
        let mut host = read_ascii(request.host, input.address, input.size as i64)?;
        let input = raw_buffer(request, BufferKind::Send, 1)?;
        let service = read_ascii(request.host, input.address, input.size as i64)?;
        if !self.internet_access.load(Ordering::Relaxed) {
            log::info!(
                target: "ServiceSfdnsres",
                "GetAddrInfoRequestImpl: Guest network access disabled, DNS Blocked: {host}"
            );
            return Ok(response(options, 0, 1, 7));
        }
        let hints = raw_buffer(request, BufferKind::Send, 2)?;
        let size = narrowed_length(hints.size)?;
        let bytes = read_array(
            request.host,
            BufferRange {
                address: hints.address,
                size: size as u64,
            },
        )?;
        validate_hints(&bytes)?;
        let pid_offset = if options {
            scalar::<4>(request.data, 8)?;
            12
        } else {
            8
        };
        scalar::<8>(request.data, pid_offset)?;
        if host.encode_utf16().count() > 255 {
            return Ok(response(options, 0, 4, 1));
        }
        if nsd {
            host = self.nsd.resolve(&host);
        }
        if dns::blocked(&host) {
            log::info!(target: "ServiceSfdnsres", "GetAddrInfoRequestImpl: DNS Blocked: {host}");
            return Ok(response(options, 0, 1, 7));
        }
        log::info!(target: "ServiceSfdnsres", "GetAddrInfoRequestImpl: Trying to resolve: {host}");
        let entry = match self.resolver.lookup(&host) {
            Ok(entry) => entry,
            Err(LookupFailure::Socket(code)) => {
                let (netdb, gai) = dns::guest_lookup_error(code, 1);
                return Ok(response(options, 0, netdb, gai));
            }
            Err(error) => return Err(native_error(error)),
        };
        let port = if service.is_empty() {
            0
        } else {
            // Accept ASCII whitespace around a signed decimal port.
            let Ok(port) = service
                .trim_matches([' ', '\t', '\n', '\u{b}', '\u{c}', '\r'])
                .parse::<i32>()
            else {
                return Ok(response(options, 0, 0, 9));
            };
            port
        };
        Ok(response(
            options,
            write_addrinfo(request.host, output, &entry, port)?,
            0,
            0,
        ))
    }
}
impl Service for ResolverService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id,0..=6|8..=12|14|65000))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, request: &mut RequestContext<'_>) -> ServiceReply {
        match self.execute(request) {
            Ok(reply) => reply,
            Err(error) => ServiceReply {
                fault: Some(error),
                ..Default::default()
            },
        }
    }
}
fn native_error(error: impl std::error::Error + Send + Sync + 'static) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
fn scalar<const N: usize>(data: &[u8], offset: usize) -> Result<[u8; N], ServiceFault> {
    data.get(offset..offset + N)
        .ok_or_else(|| native("DNS scalar stream is truncated"))?
        .try_into()
        .map_err(|_| native("DNS scalar stream is truncated"))
}
fn raw_buffer(
    request: &RequestContext<'_>,
    kind: BufferKind,
    index: usize,
) -> Result<BufferRange, ServiceFault> {
    request
        .message
        .buffers(kind)
        .nth(index)
        .map(|buffer| BufferRange {
            address: buffer.address,
            size: buffer.size,
        })
        .ok_or_else(|| native("DNS alias descriptor is absent"))
}
fn read_array(host: &mut dyn ServiceHost, range: BufferRange) -> Result<Vec<u8>, ServiceFault> {
    let size = usize::try_from(range.size)
        .ok()
        .filter(|size| *size <= i32::MAX as usize)
        .ok_or_else(|| native("DNS byte array length overflow"))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(native_error)?;
    bytes.resize(size, 0);
    if size != 0 {
        host.read(range.address, &mut bytes)
            .map_err(ServiceFault::Host)?;
    }
    Ok(bytes)
}
fn read_ascii(
    host: &mut dyn ServiceHost,
    address: u64,
    maximum: i64,
) -> Result<String, ServiceFault> {
    let mut text = String::new();
    let mut offset = 0i64;
    while offset < maximum || maximum == -1 {
        let mut byte = [0];
        host.read(address.wrapping_add(offset as u64), &mut byte)
            .map_err(ServiceFault::Host)?;
        if byte[0] == 0 {
            break;
        }
        text.try_reserve(1).map_err(native_error)?;
        text.push(if byte[0] <= 127 {
            char::from(byte[0])
        } else {
            '?'
        });
        offset = offset.wrapping_add(1);
    }
    Ok(text)
}
fn response(options: bool, size: i32, netdb: i32, gai: i32) -> Vec<u8> {
    if options {
        [size, gai, netdb, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect()
    } else {
        [netdb, gai, size]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect()
    }
}
fn write_host(
    host: &mut dyn ServiceHost,
    address: u64,
    entry: &HostEntry,
) -> Result<i32, ServiceFault> {
    let mut position = address;
    let mut write = |bytes: &[u8]| -> Result<(), ServiceFault> {
        host.write(position, bytes).map_err(ServiceFault::Host)?;
        position = position.wrapping_add(bytes.len() as u64);
        Ok(())
    };
    let mut name: Vec<_> = dns::ascii(&entry.name).collect();
    name.push(0);
    write(&name)?;
    write(&(entry.aliases.len() as i32).to_be_bytes())?;
    for alias in &entry.aliases {
        let mut bytes: Vec<_> = dns::ascii(alias).collect();
        bytes.push(0);
        write(&bytes)?;
    }
    write(&2i16.to_be_bytes())?;
    write(&4i16.to_be_bytes())?;
    write(&(entry.ipv4().count() as i32).to_be_bytes())?;
    for address in entry.ipv4() {
        let mut bytes = address.octets();
        bytes.reverse();
        write(&bytes)?;
    }
    Ok(position.wrapping_sub(address) as i32)
}
fn narrowed_length(size: u64) -> Result<usize, ServiceFault> {
    usize::try_from(size as i32).map_err(|_| native("negative DNS span length"))
}
fn validate_hints(mut bytes: &[u8]) -> Result<(), ServiceFault> {
    while bytes.len() >= 24 {
        let magic = u32::from_be_bytes(bytes[..4].try_into().unwrap());
        let family = i32::from_be_bytes(bytes[8..12].try_into().unwrap());
        let length = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        bytes = &bytes[24..];
        if magic != 0xbeefcafe || length == 0 {
            break;
        }
        let size = match family {
            2 => 16,
            28 => return Err(native("IPv6 hints are not implemented")),
            _ => 4,
        };
        bytes = bytes
            .get(size..)
            .ok_or_else(|| native("DNS hint address is truncated"))?;
        // Consume through NUL, or zero bytes when there is no NUL.
        let consumed = bytes
            .iter()
            .position(|byte| *byte == 0)
            .map_or(0, |index| index + 1);
        bytes = &bytes[consumed..];
    }
    Ok(())
}
fn write_addrinfo(
    host: &dyn ServiceHost,
    output: BufferRange,
    entry: &HostEntry,
    port: i32,
) -> Result<i32, ServiceFault> {
    // Encode the canonical hostname before acquiring the writable region.
    let mut canonical = Vec::new();
    canonical
        .try_reserve_exact(entry.name.encode_utf16().count() + 1)
        .map_err(native_error)?;
    canonical.extend(dns::ascii(&entry.name));
    canonical.push(0);
    let size = narrowed_length(output.size)?;
    let mut region = crate::receiving_host(host)?.acquire_writable_region(output.address, size)?;
    let result = (|| {
        let mut offset = 0;
        for address in entry.ipv4() {
            let mut header = [0; 24];
            header[..4].copy_from_slice(&0xbeefcafeu32.to_be_bytes());
            header[8..12].copy_from_slice(&2u32.to_be_bytes());
            header[20..24].copy_from_slice(&16u32.to_be_bytes());
            region.write(offset, &header)?;
            offset += header.len();
            let mut socket_address = [0; 16];
            socket_address[..2].copy_from_slice(&[4, 2]);
            // The guest sockaddr stores the narrowed port in little-endian order.
            socket_address[2..4].copy_from_slice(&(port as i16).to_le_bytes());
            let mut bytes = address.octets();
            bytes.reverse();
            socket_address[4..8].copy_from_slice(&bytes);
            region.write(offset, &socket_address)?;
            offset += socket_address.len();
            region.write(offset, &canonical)?;
            offset += canonical.len();
        }
        region.write(offset, &[0; 4])?;
        Ok((offset + 4) as i32)
    })();
    // Commit partial writes even after serialization faults. A writeback fault
    // supersedes the serialization result.
    region.commit()?;
    result
}
fn netdb_error_string(error: i32) -> &'static str {
    match error {
        0 => "Resolver Error 0 (no error)",
        1 => "Unknown host",
        2 => "Host name lookup failure",
        3 => "Unknown server error",
        4 => "No address associated with name",
        ..=-1 => "Resolver internal error",
        _ => "Unknown resolver error",
    }
}
fn gai_error_string(error: i32) -> &'static str {
    match error.min(15) {
        1 => "Address family for hostname not supported",
        2 => "Temporary failure in name resolution",
        3 => "Invalid value for ai_flags",
        4 => "Non-recoverable failure in name resolution",
        5 => "ai_family not supported",
        6 => "Memory allocation failure",
        7 => "No address associated with hostname",
        8 => "hostname nor servname provided, or not known",
        9 => "servname not supported for ai_socktype",
        10 => "ai_socktype not supported",
        11 => "System error returned in errno",
        12 => "Invalid value for hints",
        13 => "Resolved protocol is unknown",
        14 => "Argument buffer overflow",
        15 => "Unknown error",
        _ => "Success",
    }
}
#[derive(Clone, Copy)]
enum HostsEncoding {
    Utf8,
    Utf16Le,
    Utf16Be,
    Utf32Le,
    Utf32Be,
}
impl HostsEncoding {
    fn detect(prefix: &[u8]) -> (Self, usize) {
        if prefix.starts_with(&[0xff, 0xfe, 0, 0]) {
            (Self::Utf32Le, 4)
        } else if prefix.starts_with(&[0, 0, 0xfe, 0xff]) {
            (Self::Utf32Be, 4)
        } else if prefix.starts_with(&[0xff, 0xfe]) {
            (Self::Utf16Le, 2)
        } else if prefix.starts_with(&[0xfe, 0xff]) {
            (Self::Utf16Be, 2)
        } else if prefix.starts_with(&[0xef, 0xbb, 0xbf]) {
            (Self::Utf8, 3)
        } else {
            (Self::Utf8, 0)
        }
    }
    fn read_unit(self, reader: &mut impl Read) -> io::Result<Option<u32>> {
        let size = match self {
            Self::Utf8 => 1,
            Self::Utf16Le | Self::Utf16Be => 2,
            _ => 4,
        };
        let mut bytes = [0; 4];
        let mut read = 0;
        while read < size {
            let count = reader.read(&mut bytes[read..size])?;
            if count == 0 {
                return Ok(if read == 0 { None } else { Some(0xfffd) });
            }
            read += count;
        }
        Ok(Some(match self {
            Self::Utf8 => u32::from(bytes[0]),
            Self::Utf16Le => u32::from(u16::from_le_bytes(bytes[..2].try_into().unwrap())),
            Self::Utf16Be => u32::from(u16::from_be_bytes(bytes[..2].try_into().unwrap())),
            Self::Utf32Le => u32::from_le_bytes(bytes),
            Self::Utf32Be => u32::from_be_bytes(bytes),
        }))
    }
}
fn read_hosts_line(
    reader: &mut impl Read,
    encoding: HostsEncoding,
    pending: &mut Option<u32>,
) -> io::Result<Option<String>> {
    let mut units = Vec::new();
    loop {
        let unit = match pending.take() {
            Some(unit) => Some(unit),
            None => encoding.read_unit(reader)?,
        };
        let Some(unit) = unit else {
            if units.is_empty() {
                return Ok(None);
            }
            break;
        };
        if unit == 13 {
            *pending = encoding.read_unit(reader)?.filter(|unit| *unit != 10);
            break;
        }
        if unit == 10 {
            break;
        }
        units.push(unit);
    }
    Ok(Some(match encoding {
        HostsEncoding::Utf8 => {
            String::from_utf8_lossy(&units.into_iter().map(|unit| unit as u8).collect::<Vec<_>>())
                .into_owned()
        }
        HostsEncoding::Utf16Le | HostsEncoding::Utf16Be => String::from_utf16_lossy(
            &units
                .into_iter()
                .map(|unit| unit as u16)
                .collect::<Vec<_>>(),
        ),
        HostsEncoding::Utf32Le | HostsEncoding::Utf32Be => units
            .into_iter()
            .map(|unit| char::from_u32(unit).unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect(),
    }))
}

#[cfg(test)]
mod tests {
    use super::super::dns::{HostEntry, HostLookup, LookupFailure};
    use super::*;
    use jinnxd_ipc::{BufferRange, Message, ServiceHost, ServiceSession, SessionExport};
    use std::{
        net::{IpAddr, Ipv4Addr},
        sync::{
            Mutex,
            atomic::{AtomicU64, Ordering},
        },
    };

    struct Lookup {
        entry: HostEntry,
        names: Mutex<Vec<String>>,
        addresses: Mutex<Vec<IpAddr>>,
    }
    impl HostLookup for Lookup {
        fn by_name(&self, name: &str) -> Result<HostEntry, LookupFailure> {
            self.names.lock().unwrap().push(name.into());
            Ok(self.entry.clone())
        }
        fn by_address(&self, address: IpAddr) -> Result<HostEntry, LookupFailure> {
            self.addresses.lock().unwrap().push(address);
            Ok(self.entry.clone())
        }
    }
    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/resolver-fixtures");
            let path = base.join(format!(
                "{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn hosts(&self, bytes: &[u8]) {
            let path = self.0.join("atmosphere/hosts");
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("default.txt"), bytes).unwrap();
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn entry() -> HostEntry {
        HostEntry {
            name: "canonical".into(),
            aliases: vec!["alias".into()],
            addresses: vec![Ipv4Addr::new(127, 0, 0, 1).into()],
        }
    }
    fn fixture(
        directory: &Directory,
        internet: bool,
        entry: HostEntry,
    ) -> (ResolverService, Arc<Lookup>, Arc<AtomicBool>) {
        let lookup = Arc::new(Lookup {
            entry,
            names: Mutex::new(vec![]),
            addresses: Mutex::new(vec![]),
        });
        let internet = Arc::new(AtomicBool::new(internet));
        let service = ResolverService::new(
            Arc::new(Resolver::new(lookup.clone())),
            Arc::new(NsdState::from_system_settings().unwrap()),
            internet.clone(),
            &directory.0,
        )
        .unwrap();
        (service, lookup, internet)
    }
    struct Host {
        input: Vec<u8>,
        output: Vec<u8>,
        reads: Vec<(u64, usize)>,
        writes: Vec<(u64, Vec<u8>)>,
    }
    impl ServiceHost for Host {
        fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
            self.reads.push((address, output.len()));
            let offset = address.checked_sub(0x1000).ok_or(0xbad_u32)? as usize;
            output.copy_from_slice(
                self.input
                    .get(offset..offset + output.len())
                    .ok_or(0xbad_u32)?,
            );
            Ok(())
        }
        fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
            let offset = address.checked_sub(0x2000).ok_or(0xbad_u32)? as usize;
            self.output
                .get_mut(offset..offset + input.len())
                .ok_or(0xbad_u32)?
                .copy_from_slice(input);
            self.writes.push((address, input.to_vec()));
            Ok(())
        }
        fn export_session(
            &mut self,
            _: ServiceSession,
            _: SessionExport,
        ) -> Result<u32, ServiceFault> {
            panic!("Resolver does not export sessions")
        }
    }
    fn request(
        service: &ResolverService,
        id: u32,
        data: &[u8],
        input: &[u8],
        input_size: u64,
        output_size: u64,
        backing: usize,
    ) -> (ServiceReply, Host) {
        let mut wire = [0; 48];
        wire[..4].copy_from_slice(&(4u32 | 1 << 20 | 1 << 24).to_le_bytes());
        for (offset, address, size) in [(8, 0x1000u32, input_size), (20, 0x2000u32, output_size)] {
            wire[offset..offset + 4].copy_from_slice(&(size as u32).to_le_bytes());
            wire[offset + 4..offset + 8].copy_from_slice(&address.to_le_bytes());
            wire[offset + 8..offset + 12]
                .copy_from_slice(&(((size >> 32) as u32) << 24).to_le_bytes());
        }
        let message = Message::decode(&wire).unwrap();
        let mut host = Host {
            input: input.into(),
            output: vec![0x55; backing],
            reads: vec![],
            writes: vec![],
        };
        let reply = service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id: id,
            data,
            message: &message,
            objects: vec![],
            buffers: vec![],
            receive_buffers: vec![BufferRange {
                address: 0x2000,
                size: output_size,
            }],
            publication: None,
            host: &mut host,
        });
        (reply, host)
    }
    fn values(reply: &ServiceReply) -> Vec<i32> {
        assert!(reply.fault.is_none(), "{:?}", reply.fault);
        assert_eq!(reply.result, 0);
        reply
            .data
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }
    fn addr_request(
        service: &ResolverService,
        id: u32,
        data: &[u8],
        name: &[u8],
        port: &[u8],
        hints: &[u8],
    ) -> (ServiceReply, Host) {
        let mut wire = [0; 80];
        wire[..4].copy_from_slice(&(4u32 | 3 << 20 | 1 << 24).to_le_bytes());
        let mut position = 0x1000u32;
        for (index, bytes) in [name, port, hints].into_iter().enumerate() {
            let offset = 8 + index * 12;
            wire[offset..offset + 4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            wire[offset + 4..offset + 8].copy_from_slice(&position.to_le_bytes());
            position += bytes.len() as u32;
        }
        wire[48..52].copy_from_slice(&0x2000u32.to_le_bytes());
        let message = Message::decode(&wire).unwrap();
        let mut host = Host {
            input: [name, port, hints].concat(),
            output: vec![],
            reads: vec![],
            writes: vec![],
        };
        let reply = service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id: id,
            data,
            message: &message,
            objects: vec![],
            buffers: vec![],
            receive_buffers: vec![],
            publication: None,
            host: &mut host,
        });
        (reply, host)
    }
    #[test]
    fn disabled_addrinfo_reads_names_but_skips_hints_and_pid() {
        let directory = Directory::new();
        let (service, lookup, _) = fixture(&directory, false, entry());
        for id in [6, 12] {
            let (reply, host) =
                addr_request(&service, id, &[0; 8], b"localhost\0", b"80\0", &[0xff; 24]);
            assert_eq!(
                values(&reply),
                if id == 6 {
                    vec![1, 7, 0]
                } else {
                    vec![0, 7, 1, 0]
                }
            );
            assert_eq!(host.reads.len(), 13);
            assert!(host.reads.iter().all(|(_, size)| *size == 1));
            assert!(lookup.names.lock().unwrap().is_empty());
            let (reply, host) = addr_request(&service, id, &[0; 7], b"host\0", b"80\0", &[]);
            assert!(matches!(reply.fault, Some(ServiceFault::Native(_))));
            assert!(host.reads.is_empty());
        }
    }
    #[test]
    fn addrinfo_validates_hints_before_options_and_pid() {
        let directory = Directory::new();
        let (service, lookup, _) = fixture(&directory, true, entry());
        let mut hints = [0; 24];
        hints[..4].copy_from_slice(&0xbeefcafeu32.to_be_bytes());
        hints[8..12].copy_from_slice(&28u32.to_be_bytes());
        hints[20..].copy_from_slice(&4u32.to_be_bytes());
        for id in [6, 12] {
            let (reply, host) = addr_request(&service, id, &[0; 8], b"host\0", b"80\0", &hints);
            let Some(ServiceFault::Native(error)) = reply.fault else {
                panic!("IPv6 hints must throw before the truncated scalar stream");
            };
            assert!(error.to_string().contains("IPv6 hints"));
            assert_eq!(host.reads.last(), Some(&(0x1008, 24)));
            assert!(lookup.names.lock().unwrap().is_empty());
            let (reply, host) = addr_request(&service, id, &[0; 8], b"host\0", b"80\0", &[0; 3]);
            assert!(matches!(reply.fault, Some(ServiceFault::Native(_))));
            assert_eq!(host.reads.last(), Some(&(0x1008, 3)));
        }
    }
    #[test]
    fn invalid_addrinfo_service_or_name_skips_output_acquisition() {
        let directory = Directory::new();
        let (service, lookup, _) = fixture(&directory, true, entry());
        for id in [6, 12] {
            let (reply, host) = addr_request(&service, id, &[0; 20], b"host\0", b"http\0", &[]);
            assert_eq!(
                values(&reply),
                if id == 6 {
                    vec![0, 9, 0]
                } else {
                    vec![0, 9, 0, 0]
                }
            );
            assert!(host.writes.is_empty());
            let name = format!("{}\0", "x".repeat(256));
            let (reply, _) = addr_request(&service, id, &[0; 20], name.as_bytes(), b"80\0", &[]);
            assert_eq!(
                values(&reply),
                if id == 6 {
                    vec![4, 1, 0]
                } else {
                    vec![0, 1, 4, 0]
                }
            );
        }
        assert_eq!(*lookup.names.lock().unwrap(), ["host", "host"]);
    }
    #[test]
    fn disabled_resolver_reads_host_but_skips_address_input() {
        let directory = Directory::new();
        let (service, lookup, internet) = fixture(&directory, false, entry());
        let (reply, host) = request(&service, 2, &[], b"remote\0ignored", 14, 0, 0);
        assert_eq!(values(&reply), [1, 7, 0]);
        assert_eq!(host.reads.len(), 7);
        assert!(host.writes.is_empty());
        assert!(lookup.names.lock().unwrap().is_empty());
        let (reply, host) = request(&service, 3, &[], &[], 4, 0, 0);
        assert_eq!(values(&reply), [1, 7, 0]);
        assert!(host.reads.is_empty());
        assert!(
            request(&service, 2, &[], b"localhost\0", 10, 64, 64)
                .0
                .fault
                .is_some(),
            "localhost still parses scalar input"
        );
        internet.store(true, Ordering::Relaxed);
        assert!(
            request(&service, 2, &[], b"remote\0", 7, 64, 64)
                .0
                .fault
                .is_some()
        );
    }
    #[test]
    fn resolver_name_options_keep_aliases_despite_declared_extent() {
        let directory = Directory::new();
        let expected = entry();
        let (service, lookup, _) = fixture(&directory, true, expected.clone());
        for id in [2, 10] {
            let (reply, host) = request(&service, id, &[0; 16], b"host\0", 5, 1, 64);
            let wire = b"canonical\0\0\0\0\x01alias\0\0\x02\0\x04\0\0\0\x01\x01\0\0\x7f";
            let size = wire.len() as i32;
            assert_eq!(
                values(&reply),
                if id == 10 {
                    vec![size, 0, 0, 0]
                } else {
                    vec![0, 0, size]
                }
            );
            assert_eq!(&host.output[..wire.len()], wire);
            assert_eq!(&host.output[wire.len()..], vec![0x55; 64 - wire.len()]);
            assert_eq!(
                host.writes.first(),
                Some(&(0x2000, b"canonical\0".to_vec()))
            );
            assert_eq!(host.writes[1], (0x200a, 1i32.to_be_bytes().to_vec()));
        }
        assert_eq!(*lookup.names.lock().unwrap(), ["host", "host"]);
    }
    #[test]
    fn resolver_wire_replaces_utf16_names_and_keeps_ipv4_order() {
        let directory = Directory::new();
        let (service, _, _) = fixture(
            &directory,
            true,
            HostEntry {
                name: "caf\u{e9}\u{1f600}".into(),
                aliases: vec!["\u{e9}".into()],
                addresses: vec![
                    Ipv4Addr::new(192, 0, 2, 9).into(),
                    std::net::Ipv6Addr::LOCALHOST.into(),
                    Ipv4Addr::LOCALHOST.into(),
                ],
            },
        );
        let wire = b"caf???\0\0\0\0\x01?\0\0\x02\0\x04\0\0\0\x02\x09\x02\0\xc0\x01\0\0\x7f";
        for id in [2, 3, 10, 11] {
            let input: &[u8] = if id == 3 || id == 11 {
                &[127, 0, 0, 1]
            } else {
                b"host\0"
            };
            let (reply, host) = request(&service, id, &[0; 20], input, input.len() as u64, 1, 64);
            assert_eq!(
                values(&reply),
                if id >= 10 {
                    vec![wire.len() as i32, 0, 0, 0]
                } else {
                    vec![0, 0, wire.len() as i32]
                }
            );
            assert_eq!(&host.output[..wire.len()], wire);
            assert_eq!(&host.output[wire.len()..], vec![0x55; 64 - wire.len()]);
        }
    }
    #[test]
    fn ipv6_name_has_no_address_and_ptr_writes_empty_ipv4() {
        let directory = Directory::new();
        directory.hosts(b"::1 host\n");
        let mut value = entry();
        value.addresses = vec![std::net::Ipv6Addr::LOCALHOST.into()];
        let (service, lookup, _) = fixture(&directory, true, value);
        for id in [2, 10] {
            let (reply, host) = request(&service, id, &[0; 20], b"host\0", 5, 64, 64);
            assert_eq!(
                values(&reply),
                if id == 10 {
                    vec![0, 7, 4, 0]
                } else {
                    vec![4, 7, 0]
                }
            );
            assert!(host.writes.is_empty());
        }
        assert!(lookup.names.lock().unwrap().is_empty());
        let (reply, host) = request(&service, 3, &[0; 20], &[127, 0, 0, 1], 4, 0, 64);
        assert_eq!(values(&reply), [0, 0, 28]);
        assert_eq!(
            &host.output[..28],
            b"canonical\0\0\0\0\x01alias\0\0\x02\0\x04\0\0\0\0"
        );
    }
    #[test]
    fn resolver_maps_socket_errors_and_keeps_lookup_failure() {
        struct FailureLookup(LookupFailure);
        impl HostLookup for FailureLookup {
            fn by_name(&self, _: &str) -> Result<HostEntry, LookupFailure> {
                Err(self.0)
            }
            fn by_address(&self, _: IpAddr) -> Result<HostEntry, LookupFailure> {
                Err(self.0)
            }
        }
        let directory = Directory::new();
        for error in [11001, 11002, 11003, 11004, 10060, 12345, -131073, 11] {
            let service = ResolverService::new(
                Arc::new(Resolver::new(Arc::new(FailureLookup(
                    LookupFailure::Socket(error),
                )))),
                Arc::new(NsdState::from_system_settings().unwrap()),
                Arc::new(AtomicBool::new(true)),
                &directory.0,
            )
            .unwrap();
            let netdb = match error {
                11001 => 1,
                11002 => 2,
                11003 => 3,
                11004 => 4,
                _ => -1,
            };
            for id in [2, 3, 6, 10, 11, 12] {
                let gai = match error {
                    11001 => 7,
                    10060 => 2,
                    _ if id == 2 || id == 10 => 14,
                    _ => 1,
                };
                let (reply, host) = if id == 6 || id == 12 {
                    addr_request(&service, id, &[0; 20], b"host\0", b"\0", &[])
                } else {
                    let input: &[u8] = if id == 3 || id == 11 {
                        &[127, 0, 0, 1]
                    } else {
                        b"host\0"
                    };
                    request(&service, id, &[0; 20], input, input.len() as u64, 0, 0)
                };
                assert_eq!(
                    values(&reply),
                    if id >= 10 {
                        vec![0, gai, netdb, 0]
                    } else {
                        vec![netdb, gai, 0]
                    }
                );
                assert!(host.writes.is_empty());
            }
        }
        let service = ResolverService::new(
            Arc::new(Resolver::new(Arc::new(FailureLookup(
                LookupFailure::InvalidInput,
            )))),
            Arc::new(NsdState::from_system_settings().unwrap()),
            Arc::new(AtomicBool::new(true)),
            &directory.0,
        )
        .unwrap();
        let (reply, _) = request(&service, 2, &[0; 20], b"host\0", 5, 0, 0);
        let Some(ServiceFault::Native(error)) = reply.fault else {
            panic!("native lookup failure must propagate")
        };
        assert_eq!(
            error.downcast_ref::<LookupFailure>(),
            Some(&LookupFailure::InvalidInput)
        );
    }
    #[test]
    fn resolver_gate_exempts_localhost_and_blocks_blacklist() {
        let directory = Directory::new();
        let (service, lookup, internet) = fixture(&directory, false, entry());
        assert_eq!(
            values(&request(&service, 2, &[0; 20], b"localhost\0", 10, 64, 64).0)[..2],
            [0, 0]
        );
        assert_eq!(
            values(&request(&service, 2, &[0; 20], b"LOCALHOST\0", 10, 64, 64).0),
            [1, 7, 0]
        );
        internet.store(true, Ordering::Relaxed);
        assert_eq!(
            values(
                &request(
                    &service,
                    2,
                    &[0; 20],
                    b"official-lp1.n.n.srv.nintendo.net\0",
                    34,
                    64,
                    64
                )
                .0
            ),
            [1, 7, 0]
        );
        assert_eq!(*lookup.names.lock().unwrap(), ["localhost"]);
    }
    #[test]
    fn resolver_serialization_keeps_prefix_before_memory_fault() {
        let directory = Directory::new();
        let mut short = entry();
        short.name = "x".into();
        let (service, _, _) = fixture(&directory, true, short);
        let (reply, host) = request(&service, 2, &[0; 16], b"host\0", 5, 1, 3);
        assert!(matches!(reply.fault, Some(ServiceFault::Host(0xbad))));
        assert_eq!(host.output, [b'x', 0, 0x55]);
        assert_eq!(host.writes, [(0x2000, b"x\0".to_vec())]);
    }
    #[test]
    fn resolver_checks_original_length_before_nsd_substitution() {
        let directory = Directory::new();
        let (service, lookup, _) = fixture(&directory, true, entry());
        let mut data = [0; 16];
        data[..4].copy_from_slice(&1u32.to_le_bytes());
        let input = format!("{}\0", "%".repeat(100));
        assert_eq!(
            values(
                &request(
                    &service,
                    2,
                    &data,
                    input.as_bytes(),
                    input.len() as u64,
                    64,
                    64
                )
                .0
            )[..2],
            [0, 0]
        );
        assert_eq!(*lookup.names.lock().unwrap(), ["lp1".repeat(100)]);
        let input = format!("{}\0", "x".repeat(256));
        assert_eq!(
            values(
                &request(
                    &service,
                    2,
                    &data,
                    input.as_bytes(),
                    input.len() as u64,
                    0,
                    0
                )
                .0
            ),
            [1, 14, 0]
        );
        assert_eq!(lookup.names.lock().unwrap().len(), 1);
    }
    #[test]
    fn resolver_address_options_keep_empty_ipv4_and_unpadded_pid() {
        let directory = Directory::new();
        let mut empty = entry();
        empty.addresses.clear();
        let expected = 28; // canonical NUL, alias count/name, family, length, zero address count.
        let (service, lookup, _) = fixture(&directory, true, empty);
        for id in [3, 11] {
            assert_eq!(
                values(&request(&service, id, &[0; 20], &[127, 0, 0, 1], 4, 0, 64).0),
                if id == 11 {
                    vec![expected, 0, 0, 0]
                } else {
                    vec![0, 0, expected]
                }
            );
        }
        assert_eq!(lookup.addresses.lock().unwrap().len(), 2);
        let (reply, host) = request(&service, 3, &[0; 19], &[127, 0, 0, 1], 4, 0, 64);
        assert!(matches!(reply.fault, Some(ServiceFault::Native(_))));
        assert_eq!(host.reads, [(0x1000, 4)]);
        assert_eq!(
            values(&request(&service, 3, &[0; 20], &[1, 2, 3], 3, 0, 0).0),
            [4, 1, 0]
        );
    }
    #[test]
    fn resolver_error_strings_and_stub_scalar_order_match_requests() {
        let directory = Directory::new();
        let (service, _, _) = fixture(&directory, true, entry());
        let (reply, host) = request(&service, 4, &1i32.to_le_bytes(), &[], 0, 12, 12);
        assert_eq!(reply.result, (1023 << 9) | 3);
        assert!(reply.fault.is_none());
        assert!(host.writes.is_empty());
        let (reply, host) = request(&service, 4, &1i32.to_le_bytes(), &[], 0, 13, 16);
        assert!(values(&reply).is_empty());
        assert!(host.output.starts_with(b"Unknown host\0"));
        assert_eq!(&host.output[13..], [0x55; 3]);
        let (reply, host) = request(&service, 5, &999i32.to_le_bytes(), &[], 0, 14, 16);
        assert!(values(&reply).is_empty());
        assert!(host.output.starts_with(b"Unknown error\0"));
        for id in [0, 1] {
            let (reply, host) = request(&service, id, &[0; 4], &[], 8, 8, 8);
            assert_eq!(reply.result, (1023 << 9) | 3);
            assert!(reply.fault.is_none());
            assert!(host.reads.is_empty());
            assert!(host.writes.is_empty());
        }
        assert_eq!(values(&request(&service, 8, &[0; 8], &[], 0, 0, 0).0), [0]);
        assert!(values(&request(&service, 9, &[0; 12], &[], 0, 0, 0).0).is_empty());
        assert!(
            request(&service, 9, &[0; 11], &[], 0, 0, 0)
                .0
                .fault
                .is_some()
        );
        let (reply, host) = request(&service, 14, &[0; 8], b"options", 7, 0, 0);
        assert_eq!(values(&reply), [0, 0]);
        assert_eq!(host.reads, [(0x1000, 7)]);
        assert!(service.command(Protocol::Tipc, 2).is_none());
    }
    #[test]
    fn resolver_reload_owns_sd_hosts_and_clears_missing_file() {
        let directory = Directory::new();
        directory.hosts(b"\xef\xbb\xbf127.1 host.%\n");
        let (service, lookup, _) = fixture(&directory, true, entry());
        let (reply, host) = request(&service, 2, &[0; 16], b"host.lp1\0", 9, 64, 64);
        assert_eq!(values(&reply)[..2], [0, 0]);
        assert!(host.output.starts_with(b"host.lp1\0"));
        assert!(lookup.names.lock().unwrap().is_empty());
        directory.hosts(b"127.0.0.2 host.%\n");
        assert!(values(&request(&service, 65000, &[], &[], 0, 0, 0).0).is_empty());
        let (_, host) = request(&service, 2, &[0; 16], b"host.lp1\0", 9, 64, 64);
        assert_eq!(
            &host.output[host.writes.last().unwrap().0 as usize - 0x2000..][..4],
            &[2, 0, 0, 127]
        );
        std::fs::remove_file(directory.0.join("atmosphere/hosts/default.txt")).unwrap();
        assert!(values(&request(&service, 65000, &[], &[], 0, 0, 0).0).is_empty());
        request(&service, 2, &[0; 16], b"host.lp1\0", 9, 64, 64);
        assert_eq!(*lookup.names.lock().unwrap(), ["host.lp1"]);
    }
    #[test]
    fn hosts_wildcard_does_not_override_empty_hostname() {
        let directory = Directory::new();
        directory.hosts(b"127.0.0.2 *\n");
        let (service, lookup, _) = fixture(&directory, true, entry());
        for id in [2, 10] {
            let (reply, host) = request(&service, id, &[0; 20], b"\0", 1, 64, 64);
            assert_eq!(values(&reply)[if id == 2 { 0 } else { 1 }], 0);
            assert!(host.output.starts_with(b"canonical\0"));
            assert_eq!(host.writes.last().unwrap().1, [1, 0, 0, 127]);
        }
        assert_eq!(*lookup.names.lock().unwrap(), ["", ""]);
    }
    #[test]
    fn hosts_match_escaped_and_invariant_uppercase_characters() {
        let directory = Directory::new();
        directory.hosts("127.0.0.2 local\\host\n127.0.0.3 ſervice\n".as_bytes());
        let (service, lookup, _) = fixture(&directory, true, entry());
        for (input, name, address) in [
            (&b"localhost\0"[..], &b"local\\host\0"[..], [2, 0, 0, 127]),
            (&b"SERVICE\0"[..], &b"?ervice\0"[..], [3, 0, 0, 127]),
        ] {
            let (reply, host) = request(&service, 2, &[0; 20], input, input.len() as u64, 64, 64);
            assert_eq!(values(&reply)[..2], [0, 0]);
            assert!(host.output.starts_with(name));
            assert_eq!(host.writes.last().unwrap().1, address);
        }
        assert!(lookup.names.lock().unwrap().is_empty());
    }
    #[test]
    fn hosts_keep_simple_expression_escape_fast_path() {
        let directory = Directory::new();
        directory.hosts(
            "127.0.0.2 *local\\host\n127.0.0.3 tail\\\n127.0.0.4 ques\\?ion\n127.0.0.5 ıtem\n127.0.0.6 *ſervice\n".as_bytes(),
        );
        let (service, lookup, _) = fixture(&directory, true, entry());
        for (input, address) in [
            (&b"localhost\0"[..], [1, 0, 0, 127]),
            (&b"local\\host\0"[..], [2, 0, 0, 127]),
            (&b"tail\0"[..], [3, 0, 0, 127]),
            (&b"tailX\0"[..], [3, 0, 0, 127]),
            (&b"tailXX\0"[..], [1, 0, 0, 127]),
            (&b"question\0"[..], [4, 0, 0, 127]),
            (&b"ITEM\0"[..], [1, 0, 0, 127]),
            (&b"SERVICE\0"[..], [1, 0, 0, 127]),
        ] {
            let (reply, host) = request(&service, 2, &[0; 20], input, input.len() as u64, 64, 64);
            assert_eq!(values(&reply)[..2], [0, 0]);
            assert_eq!(host.writes.last().unwrap().1, address, "{input:?}");
        }
        assert_eq!(
            *lookup.names.lock().unwrap(),
            ["localhost", "tailXX", "ITEM", "SERVICE"]
        );
    }
    #[test]
    fn blacklist_keeps_final_lf_and_dot_boundaries() {
        let directory = Directory::new();
        let (service, lookup, _) = fixture(&directory, true, entry());
        for id in [2, 10] {
            let input = b"accounts.nintendo.com\n\0";
            let (reply, host) = request(&service, id, &[0; 20], input, input.len() as u64, 64, 64);
            assert_eq!(
                values(&reply),
                if id == 2 {
                    vec![1, 7, 0]
                } else {
                    vec![0, 7, 1, 0]
                }
            );
            assert!(host.writes.is_empty());
            let input = b"x\ny-lp1.n.n.srv.nintendo.net\0";
            let (reply, host) = request(&service, id, &[0; 20], input, input.len() as u64, 64, 64);
            assert_eq!(values(&reply)[if id == 2 { 0 } else { 1 }], 0);
            assert!(host.output.starts_with(b"canonical\0"));
        }
        assert_eq!(
            *lookup.names.lock().unwrap(),
            ["x\ny-lp1.n.n.srv.nintendo.net"; 2]
        );
    }
    #[test]
    fn hosts_reader_keeps_bom_line_endings_and_delimiters() {
        let text = "127.0.0.1 host.%\r127.0.0.2\thost.%\r\n127.0.0.9\u{a0}other\n";
        let mut encodings = vec![text.as_bytes().to_vec()];
        for (prefix, little) in [([0xff, 0xfe], true), ([0xfe, 0xff], false)] {
            let mut bytes = prefix.to_vec();
            for unit in text.encode_utf16() {
                bytes.extend(if little {
                    unit.to_le_bytes()
                } else {
                    unit.to_be_bytes()
                });
            }
            encodings.push(bytes);
        }
        for (prefix, little) in [([0xff, 0xfe, 0, 0], true), ([0, 0, 0xfe, 0xff], false)] {
            let mut bytes = prefix.to_vec();
            for unit in text.chars().map(u32::from) {
                bytes.extend(if little {
                    unit.to_le_bytes()
                } else {
                    unit.to_be_bytes()
                });
            }
            encodings.push(bytes);
        }
        for bytes in encodings {
            let directory = Directory::new();
            directory.hosts(&bytes);
            let (service, lookup, _) = fixture(&directory, true, entry());
            let (reply, host) = request(&service, 2, &[0; 16], b"host.lp1\0", 9, 64, 64);
            assert_eq!(values(&reply)[..2], [0, 0]);
            assert!(host.output.starts_with(b"host.lp1\0"));
            assert_eq!(host.writes.last().unwrap().1, [2, 0, 0, 127]);
            request(&service, 2, &[0; 16], b"other\0", 6, 64, 64);
            assert_eq!(*lookup.names.lock().unwrap(), ["other"]);
        }
    }
}
