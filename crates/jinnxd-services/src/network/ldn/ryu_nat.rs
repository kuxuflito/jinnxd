use super::upnp_xml::{Query, Reply};
use std::{
    collections::{HashMap, HashSet},
    net::{Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket},
    sync::Arc,
    time::{Duration, Instant, SystemTime},
};
use url::Url;

#[derive(Debug)]
pub(super) enum NatError {
    Mapping(i32),
    Host(Box<dyn std::error::Error + Send + Sync>),
    Timeout,
}
impl std::fmt::Display for NatError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mapping(code) => write!(formatter, "UPnP mapping error {code}"),
            Self::Host(error) => error.fmt(formatter),
            Self::Timeout => formatter.write_str("UPnP request timed out"),
        }
    }
}
impl std::error::Error for NatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Host(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}
fn failed(error: impl std::error::Error + Send + Sync + 'static) -> NatError {
    NatError::Host(Box::new(error))
}
fn host(message: &str) -> NatError {
    NatError::Host(Box::new(std::io::Error::other(message)))
}
/// The largest UPnP response body read.
const MAX_RESPONSE_BYTES: u64 = 1 << 20;
/// The services of a device description, with their type and control URL.
const DESCRIPTION_SERVICES: Query<2> = Query {
    namespace: "urn:schemas-upnp-org:device-1-0",
    name: "service",
    children: ["serviceType", "controlURL"],
};
/// The error a SOAP fault reports, with its code.
const SOAP_ERRORS: Query<1> = Query {
    namespace: "urn:schemas-upnp-org:control-1-0",
    name: "UPnPError",
    children: ["errorCode"],
};
/// `text` read as UPnP XML from the device at `url` for `query`.
fn read_reply<const N: usize>(
    text: &str,
    url: &Url,
    query: &Query<N>,
) -> Result<Reply<N>, NatError> {
    let reply = Reply::read(text, query).map_err(failed)?;
    if reply.ignored_entities() {
        crate::msg!(
            log::Level::Warn,
            "ServiceLdn",
            "UPnP reply from {url} refers to entities; the references read as empty."
        );
    }
    Ok(reply)
}
pub(super) struct PortMapping {
    pub private_port: u16,
    pub public_port: u16,
    pub lifetime: u32,
}
pub(super) struct NatDevice {
    local_address: SocketAddr,
    service_type: String,
    control: Url,
}
pub(super) fn discover() -> Result<Option<Arc<NatDevice>>, NatError> {
    let sockets = match crate::network::interfaces::unicast_addresses() {
        Ok(addresses) => addresses
            .into_iter()
            .filter_map(|address| UdpSocket::bind(address).ok())
            .collect(),
        Err(_) => vec![UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).map_err(failed)?],
    };
    let targets = [
        SocketAddr::from((Ipv4Addr::new(239, 255, 255, 250), 1900)),
        SocketAddr::from(("ff02::c".parse::<Ipv6Addr>().unwrap(), 1900)),
        SocketAddr::from(("ff05::c".parse::<Ipv6Addr>().unwrap(), 1900)),
    ];
    search(sockets, &targets, Duration::from_millis(2500))
}
fn ip_endpoint(mut address: SocketAddr) -> SocketAddr {
    address.set_port(0);
    if let SocketAddr::V6(address) = &mut address {
        address.set_flowinfo(0);
    }
    address
}
fn search(
    sockets: Vec<UdpSocket>,
    targets: &[SocketAddr],
    timeout: Duration,
) -> Result<Option<Arc<NatDevice>>, NatError> {
    for socket in &sockets {
        socket.set_nonblocking(true).map_err(failed)?;
    }
    let deadline = Instant::now() + timeout;
    let mut next_search = Instant::now();
    let mut discovery = Discovery::default();
    let mut buffer = [0; 65535];
    while Instant::now() < deadline {
        if Instant::now() >= next_search {
            for socket in &sockets {
                let result = (|| {
                    for target in targets {
                        send_search(socket, *target, deadline, &mut next_search)?;
                    }
                    Ok::<_, NatError>(())
                })();
                // A failed send skips only this client's search.
                let _ = result;
            }
        }
        for socket in &sockets {
            if !available(socket)? {
                continue;
            }
            if Instant::now() >= deadline {
                break;
            }
            match socket.recv_from(&mut buffer) {
                Ok((size, endpoint)) => {
                    let local = ip_endpoint(socket.local_addr().map_err(failed)?);
                    if let Some(device) = discovery.analyse(local, &buffer[..size], endpoint) {
                        return Ok(Some(device));
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(error) => return Err(failed(error)),
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(None)
}
fn available(socket: &UdpSocket) -> Result<bool, NatError> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut bytes: libc::c_int = 0;
        // SAFETY: the live socket owns this descriptor; ioctl writes one initialized integer.
        if unsafe { libc::ioctl(socket.as_raw_fd(), libc::FIONREAD, &mut bytes) } != 0 {
            return Err(failed(std::io::Error::last_os_error()));
        }
        Ok(bytes > 0)
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawSocket;
        use windows_sys::Win32::Networking::WinSock::{
            FIONREAD, SOCKET, SOCKET_ERROR, WSAGetLastError, ioctlsocket,
        };
        let mut bytes = 0;
        // SAFETY: the live socket owns this SOCKET; ioctlsocket writes one initialized ULONG.
        if unsafe { ioctlsocket(socket.as_raw_socket() as SOCKET, FIONREAD, &mut bytes) }
            == SOCKET_ERROR
        {
            return Err(failed(std::io::Error::from_raw_os_error(unsafe {
                WSAGetLastError()
            })));
        }
        Ok(bytes > 0)
    }
}
fn send_search(
    socket: &UdpSocket,
    target: SocketAddr,
    deadline: Instant,
    next_search: &mut Instant,
) -> Result<(), NatError> {
    let local = socket.local_addr().map_err(failed)?;
    let socket_ref = socket2::SockRef::from(socket);
    match (local, target) {
        (SocketAddr::V4(local), SocketAddr::V4(_)) => {
            socket_ref.set_multicast_if_v4(local.ip()).map_err(failed)?
        }
        (SocketAddr::V6(local), SocketAddr::V6(target)) => {
            let required: Ipv6Addr = if local.ip().is_unicast_link_local() {
                "ff02::c"
            } else {
                "ff05::c"
            }
            .parse()
            .unwrap();
            if *target.ip() != required {
                return Ok(());
            }
            socket_ref
                .set_multicast_if_v6(local.scope_id())
                .map_err(failed)?;
        }
        _ => return Ok(()),
    }
    *next_search = Instant::now() + Duration::from_secs(1);
    let address = match target {
        SocketAddr::V4(address) => address.ip().to_string(),
        SocketAddr::V6(address) => format!("[{}]", address.ip()),
    };
    for service in SERVICES {
        let message = format!(
            "M-SEARCH * HTTP/1.1\r\nHOST: {address}:1900\r\nMAN: \"ssdp:discover\"\r\nMX: 3\r\nST: urn:schemas-upnp-org:service:{service}\r\n\r\n"
        );
        for _ in 0..3 {
            if Instant::now() >= deadline {
                return Ok(());
            }
            socket.send_to(message.as_bytes(), target).map_err(failed)?;
        }
    }
    Ok(())
}
#[derive(Default)]
struct Discovery {
    devices: HashSet<Url>,
    last_fetched: HashMap<SocketAddr, SystemTime>,
}
impl Discovery {
    fn analyse(
        &mut self,
        local: SocketAddr,
        bytes: &[u8],
        endpoint: SocketAddr,
    ) -> Option<Arc<NatDevice>> {
        self.decode(local, bytes, endpoint).ok().flatten()
    }
    fn decode(
        &mut self,
        local: SocketAddr,
        bytes: &[u8],
        endpoint: SocketAddr,
    ) -> Result<Option<Arc<NatDevice>>, NatError> {
        let text = String::from_utf8_lossy(bytes);
        let mut headers = HashMap::new();
        for line in text.split("\r\n").filter(|line| !line.is_empty()).skip(1) {
            let (key, value) = line.split_once(':').unwrap_or((line, ""));
            if headers.insert(key.to_uppercase(), value.trim()).is_some() {
                return Err(host("duplicate SSDP header"));
            }
        }
        let service = headers
            .get("ST")
            .ok_or_else(|| host("missing SSDP service"))?;
        if !valid_service(service) {
            return Ok(None);
        }
        // Require LOCATION; a missing header does not fall back to AL.
        let location = headers
            .get("LOCATION")
            .ok_or_else(|| host("missing SSDP location"))?;
        let location = Url::parse(location).map_err(failed)?;
        if self.devices.contains(&location) {
            return Ok(None);
        }
        let now = SystemTime::now();
        if self
            .last_fetched
            .get(&ip_endpoint(endpoint))
            .is_some_and(|last| {
                now.duration_since(*last)
                    .map_or(true, |elapsed| elapsed < Duration::from_secs(20))
            })
        {
            return Ok(None);
        }
        self.last_fetched.insert(ip_endpoint(endpoint), now);
        let device = Arc::new(NatDevice::fetch(local, &location)?);
        self.devices.insert(location);
        Ok(Some(device))
    }
}
impl NatDevice {
    pub(super) fn add_mapping(&self, mapping: &mut PortMapping) -> Result<(), NatError> {
        loop {
            let private_address = match self.local_address {
                SocketAddr::V6(address) if address.scope_id() != 0 => {
                    format!("{}%{}", address.ip(), address.scope_id())
                }
                address => address.ip().to_string(),
            };
            let arguments = vec![
                ("NewRemoteHost", String::new()),
                ("NewExternalPort", mapping.public_port.to_string()),
                ("NewProtocol", "TCP".into()),
                ("NewInternalPort", mapping.private_port.to_string()),
                ("NewInternalClient", private_address),
                ("NewEnabled", "1".into()),
                (
                    "NewPortMappingDescription",
                    "jinnxd Local Multiplayer".into(),
                ),
                ("NewLeaseDuration", mapping.lifetime.to_string()),
            ];
            match self.invoke(
                "AddPortMapping",
                arguments,
                std::time::Duration::from_secs(4),
            ) {
                Err(NatError::Mapping(724)) => mapping.public_port = mapping.private_port,
                Err(NatError::Mapping(725)) => mapping.lifetime = 0,
                Err(NatError::Mapping(726)) => {} // This caller's remote host is already wildcard.
                result => return result,
            }
        }
    }
    pub(super) fn delete_mapping(&self, mapping: &PortMapping) -> Result<(), NatError> {
        let arguments = vec![
            ("NewRemoteHost", String::new()),
            ("NewExternalPort", mapping.public_port.to_string()),
            ("NewProtocol", "TCP".into()),
        ];
        match self.invoke(
            "DeletePortMapping",
            arguments,
            std::time::Duration::from_secs(4),
        ) {
            Err(NatError::Mapping(714)) => Ok(()),
            result => result,
        }
    }
    fn fetch(local_address: SocketAddr, location: &Url) -> Result<Self, NatError> {
        let location_host = location
            .host_str()
            .ok_or_else(|| host("UPnP location host missing"))?;
        let ip_text = location_host.trim_start_matches('[').trim_end_matches(']');
        crate::network::dns::parse_ip(ip_text)
            .ok_or_else(|| host("UPnP location host is not an IP address"))?;
        let mut response = send_http(location.clone(), None)?;
        if !response.status().is_success() {
            // Read the body before rejecting the response status.
            response_bytes(&mut response, location)?;
            return Err(host("UPnP description HTTP status is not successful"));
        }
        let text = response_text(response, location)?;
        // Parse the characters already decoded by HTTP.
        let reply = read_reply(&text, location, &DESCRIPTION_SERVICES)?;
        for [service_type, control_text] in reply.elements() {
            if !valid_service(service_type) {
                continue;
            }
            let control_text = match Url::parse(control_text) {
                Ok(absolute) => {
                    let mut path = absolute.path().to_owned();
                    if let Some(query) = absolute.query() {
                        path.push('?');
                        path.push_str(query);
                    }
                    path
                }
                Err(_) => control_text.to_owned(),
            };
            let mut base = location.clone();
            base.set_scheme("http")
                .map_err(|_| host("invalid UPnP location scheme"))?;
            base.set_port(location.port_or_known_default())
                .map_err(|_| host("invalid UPnP location port"))?;
            base.set_path("/");
            base.set_query(None);
            base.set_fragment(None);
            base.set_username("")
                .map_err(|_| host("invalid UPnP location authority"))?;
            base.set_password(None)
                .map_err(|_| host("invalid UPnP location authority"))?;
            let control = base.join(&control_text).map_err(failed)?;
            return Ok(Self {
                local_address,
                service_type: service_type.to_owned(),
                control,
            });
        }
        Err(host("no valid UPnP control service"))
    }
    fn invoke(
        &self,
        operation: &'static str,
        arguments: Vec<(&'static str, String)>,
        wait: std::time::Duration,
    ) -> Result<(), NatError> {
        let body = soap_body(&self.service_type, operation, &arguments);
        let action = format!("\"{}#{operation}\"", self.service_type);
        let url = self.control.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        // The caller timeout does not cancel the underlying HTTP request.
        std::thread::Builder::new()
            .name("ldn-upnp".into())
            .spawn(move || {
                let result = send_http(url.clone(), Some((body.into_bytes(), action)))
                    .and_then(|response| response_text(response, &url))
                    .and_then(|text| soap_result(&text, &url));
                let _ = sender.send(result);
            })
            .map_err(failed)?;
        match receiver.recv_timeout(wait) {
            Ok(result) => result,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(NatError::Timeout),
            Err(error) => Err(failed(error)),
        }
    }
}
#[derive(Clone, Copy)]
enum Encoding {
    Utf8,
    Utf16(bool),
    Utf32(bool),
    Ascii,
    Latin1,
}
impl Encoding {
    fn preamble(self) -> &'static [u8] {
        match self {
            Self::Utf8 => b"\xef\xbb\xbf",
            Self::Utf16(false) => b"\xff\xfe",
            Self::Utf16(true) => b"\xfe\xff",
            Self::Utf32(false) => b"\xff\xfe\0\0",
            Self::Utf32(true) => b"\0\0\xfe\xff",
            Self::Ascii | Self::Latin1 => b"",
        }
    }
    fn decode(self, bytes: &[u8]) -> String {
        match self {
            Self::Utf8 => String::from_utf8_lossy(bytes).into_owned(),
            Self::Ascii => bytes
                .iter()
                .map(|&byte| if byte < 128 { char::from(byte) } else { '?' })
                .collect(),
            Self::Latin1 => bytes.iter().map(|&byte| char::from(byte)).collect(),
            Self::Utf16(big_endian) => {
                let units = bytes.chunks_exact(2).map(|pair| {
                    let pair = [pair[0], pair[1]];
                    if big_endian {
                        u16::from_be_bytes(pair)
                    } else {
                        u16::from_le_bytes(pair)
                    }
                });
                let mut text: String = char::decode_utf16(units)
                    .map(|value| value.unwrap_or(char::REPLACEMENT_CHARACTER))
                    .collect();
                if !bytes.len().is_multiple_of(2) {
                    text.push(char::REPLACEMENT_CHARACTER);
                }
                text
            }
            Self::Utf32(big_endian) => {
                let mut text: String = bytes
                    .chunks_exact(4)
                    .map(|word| {
                        let word = [word[0], word[1], word[2], word[3]];
                        let code = if big_endian {
                            u32::from_be_bytes(word)
                        } else {
                            u32::from_le_bytes(word)
                        };
                        char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER)
                    })
                    .collect();
                if !bytes.len().is_multiple_of(4) {
                    text.push(char::REPLACEMENT_CHARACTER);
                }
                text
            }
        }
    }
}
fn encoding(charset: &str) -> Result<Encoding, NatError> {
    let charset = if charset.len() > 2 && charset.starts_with('"') && charset.ends_with('"') {
        &charset[1..charset.len() - 1]
    } else {
        charset
    };
    match charset.to_ascii_lowercase().as_str() {
        "unicode-1-1-utf-8"
        | "unicode-2-0-utf-8"
        | "utf-8"
        | "x-unicode-1-1-utf-8"
        | "x-unicode-2-0-utf-8" => Ok(Encoding::Utf8),
        "iso-10646-ucs-2" | "ucs-2" | "unicode" | "utf-16" | "utf-16le" => {
            Ok(Encoding::Utf16(false))
        }
        "unicodefffe" | "utf-16be" => Ok(Encoding::Utf16(true)),
        "utf-32" | "utf-32le" => Ok(Encoding::Utf32(false)),
        "utf-32be" => Ok(Encoding::Utf32(true)),
        "ansi_x3.4-1968" | "ansi_x3.4-1986" | "ascii" | "cp367" | "csascii" | "ibm367"
        | "iso-ir-6" | "iso646-us" | "iso_646.irv:1991" | "us" | "us-ascii" => Ok(Encoding::Ascii),
        "cp819" | "csisolatin1" | "ibm819" | "iso-8859-1" | "iso-ir-100" | "iso8859-1"
        | "iso_8859-1" | "iso_8859-1:1987" | "l1" | "latin1" => Ok(Encoding::Latin1),
        _ => Err(host("unsupported HTTP charset")),
    }
}
fn http_text(bytes: &[u8], charset: Option<&str>) -> Result<String, NatError> {
    if bytes.is_empty() {
        return Ok(String::new());
    }
    let encoding = match charset {
        Some(value) => encoding(value)?,
        None => [
            Encoding::Utf8,
            Encoding::Utf32(false),
            Encoding::Utf16(false),
            Encoding::Utf16(true),
        ]
        .into_iter()
        .find(|encoding| bytes.starts_with(encoding.preamble()))
        .unwrap_or(Encoding::Utf8),
    };
    let bytes = bytes.strip_prefix(encoding.preamble()).unwrap_or(bytes);
    Ok(encoding.decode(bytes))
}
fn response_text(mut response: HttpResponse, url: &Url) -> Result<String, NatError> {
    let content_type = response.headers().get("content-type").cloned();
    let bytes = response_bytes(&mut response, url)?;
    let content_type = content_type
        .as_ref()
        .map(|value| value.to_str())
        .transpose()
        .map_err(failed)?;
    let charset = content_type.and_then(|value| {
        value.split(';').skip(1).find_map(|parameter| {
            let (name, value) = parameter.split_once('=')?;
            name.trim()
                .eq_ignore_ascii_case("charset")
                .then(|| value.trim().to_owned())
        })
    });
    http_text(&bytes, charset.as_deref())
}
type HttpResponse = ureq::http::Response<ureq::Body>;
/// The response body from `url`, up to [`MAX_RESPONSE_BYTES`]; a longer body
/// is an error.
fn response_bytes(response: &mut HttpResponse, url: &Url) -> Result<Vec<u8>, NatError> {
    use std::io::Read;
    let mut bytes = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(MAX_RESPONSE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(failed)?;
    if bytes.len() as u64 > MAX_RESPONSE_BYTES {
        crate::msg!(
            log::Level::Warn,
            "ServiceLdn",
            "UPnP reply from {url} is larger than {MAX_RESPONSE_BYTES} bytes; it was not read."
        );
        return Err(host("UPnP reply is too large"));
    }
    Ok(bytes)
}
fn send_http(mut url: Url, mut soap: Option<(Vec<u8>, String)>) -> Result<HttpResponse, NatError> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(100);
    let mut redirected_get_action = None;
    for redirects in 0..=50 {
        let remaining = deadline
            .checked_duration_since(std::time::Instant::now())
            .ok_or(NatError::Timeout)?;
        let agent: ureq::Agent = crate::network::http::agent_config(&url)
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(remaining))
            .build()
            .into();
        let response = if let Some((body, action)) = &soap {
            agent
                .post(url.as_str())
                .header("SOAPACTION", action.as_str())
                .header("Connection", "close")
                .header("Content-Type", "text/xml; charset=utf-8")
                .send(body.as_slice())
        } else {
            let mut request = agent.get(url.as_str());
            if let Some(action) = &redirected_get_action {
                request = request
                    .header("SOAPACTION", action)
                    .header("Connection", "close");
            } else {
                request = request.header("ACCEPT-LANGUAGE", "en");
            }
            request.call()
        }
        .map_err(failed)?;
        let code = response.status().as_u16();
        if !matches!(code, 301 | 302 | 303 | 307 | 308) {
            return Ok(response);
        }
        let Some(location) = response.headers().get("location") else {
            return Ok(response);
        };
        let next = url
            .join(location.to_str().map_err(failed)?)
            .map_err(failed)?;
        if redirects == 50 || (url.scheme() == "https" && next.scheme() != "https") {
            return Ok(response);
        }
        if (matches!(code, 301..=303))
            && let Some((_, action)) = soap.take()
        {
            redirected_get_action = Some(action);
        }
        url = next;
    }
    unreachable!()
}
const SERVICES: [&str; 4] = [
    "WANIPConnection:2",
    "WANPPPConnection:2",
    "WANIPConnection:1",
    "WANPPPConnection:1",
];
fn valid_service(value: &str) -> bool {
    let value = value.to_ascii_lowercase();
    SERVICES.iter().any(|service| {
        value.contains(&format!("urn:schemas-upnp-org:service:{service}").to_ascii_lowercase())
    })
}
fn soap_result(text: &str, url: &Url) -> Result<(), NatError> {
    let reply = read_reply(text, url, &SOAP_ERRORS)?;
    if let Some([code]) = reply.elements().next() {
        // Accept U+0009 through U+000D and U+0020 whitespace around the number.
        let code = code
            .trim_matches(|character| matches!(character, '\t'..='\r' | ' '))
            .parse::<i32>()
            .map_err(failed)?;
        return Err(NatError::Mapping(code));
    }
    Ok(())
}
fn soap_body(service: &str, operation: &str, arguments: &[(&str, String)]) -> String {
    let mut body = format!(
        "<s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\" s:encodingStyle=\"http://schemas.xmlsoap.org/soap/encoding/\"><s:Body><u:{operation} xmlns:u=\"{service}\">\n"
    );
    for (key, value) in arguments {
        body.push_str(&format!("<{key}>{value}</{key}>\n"));
    }
    body.push_str(&format!("</u:{operation}></s:Body></s:Envelope>\r\n\r\n"));
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::{IpAddr, TcpListener, TcpStream},
        sync::mpsc,
        thread,
        time::Duration,
    };
    const SERVICE: &str = "urn:schemas-upnp-org:service:WANIPConnection:2";
    struct Response {
        status: u16,
        content_type: &'static str,
        body: Vec<u8>,
    }
    fn peer(responses: Vec<Response>) -> (Url, mpsc::Receiver<String>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = Url::parse(&format!(
            "http://{}/desc/device.xml",
            listener.local_addr().unwrap()
        ))
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let task = thread::spawn(move || {
            for response in responses {
                let start = std::time::Instant::now();
                let mut stream = loop {
                    match listener.accept() {
                        Ok((stream, _)) => break stream,
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            if start.elapsed() > Duration::from_secs(3) {
                                return;
                            }
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => panic!("{error}"),
                    }
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                sender.send(request(&mut stream)).unwrap();
                write!(stream, "HTTP/1.1 {} Reply\r\nContent-Length: {}\r\nContent-Type: {}\r\nConnection: close\r\n\r\n", response.status, response.body.len(), response.content_type).unwrap();
                stream.write_all(&response.body).unwrap();
            }
        });
        (url, receiver, task)
    }
    fn request(stream: &mut TcpStream) -> String {
        let mut bytes = Vec::new();
        let mut buffer = [0; 1024];
        loop {
            let length = stream.read(&mut buffer).unwrap();
            if length == 0 {
                break;
            }
            bytes.extend_from_slice(&buffer[..length]);
            if let Some(end) = bytes.windows(4).position(|value| value == b"\r\n\r\n") {
                let header = String::from_utf8_lossy(&bytes[..end]);
                let size = header
                    .lines()
                    .find_map(|line| {
                        let (key, value) = line.split_once(':')?;
                        key.eq_ignore_ascii_case("Content-Length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                if bytes.len() >= end + 4 + size {
                    break;
                }
            }
        }
        String::from_utf8(bytes).unwrap()
    }
    fn response(status: u16, body: String) -> Response {
        Response {
            status,
            content_type: "text/xml; charset=utf-8",
            body: body.into_bytes(),
        }
    }
    fn description(control: &str) -> String {
        format!(
            "<root xmlns='urn:schemas-upnp-org:device-1-0'><device><serviceList><service><serviceType>other</serviceType><controlURL>/unused</controlURL></service><service><serviceType>{SERVICE}</serviceType><controlURL>{control}</controlURL></service><service><serviceType>urn:schemas-upnp-org:service:WANPPPConnection:1</serviceType><controlURL>/later</controlURL></service></serviceList></device></root>"
        )
    }
    fn fault(code: i32) -> String {
        format!(
            "<s:Envelope xmlns:s='http://schemas.xmlsoap.org/soap/envelope/'><s:Body><s:Fault><detail><UPnPError xmlns='urn:schemas-upnp-org:control-1-0'><errorCode>{code}</errorCode><errorDescription>router fault</errorDescription></UPnPError></detail></s:Fault></s:Body></s:Envelope>"
        )
    }
    fn device(control: Url) -> NatDevice {
        NatDevice {
            local_address: "192.0.2.7:0".parse().unwrap(),
            service_type: SERVICE.into(),
            control,
        }
    }
    fn fetched(body: String) -> Result<NatDevice, NatError> {
        let (url, requests, task) = peer(vec![response(200, body)]);
        let result = NatDevice::fetch("127.0.0.1:0".parse().unwrap(), &url);
        assert!(
            requests
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .starts_with("GET ")
        );
        task.join().unwrap();
        result
    }
    fn soap_response(body: String) -> Result<(), NatError> {
        let (url, requests, task) = peer(vec![response(500, body)]);
        let result = device(url).invoke("DeletePortMapping", vec![], Duration::from_secs(4));
        assert!(
            requests
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .starts_with("POST ")
        );
        task.join().unwrap();
        result
    }
    #[test]
    fn failed_valid_discovery_send_retains_retry_deadline() {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let initial = Instant::now();
        let mut next_search = initial;
        let result = send_search(
            &socket,
            "127.0.0.1:0".parse().unwrap(),
            initial + Duration::from_secs(2),
            &mut next_search,
        );
        assert!(result.is_err(), "port zero must reject the native send");
        assert!(next_search >= initial + Duration::from_secs(1));
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn empty_udp_head_blocks_description_until_discovery_cancel() {
        let (url, requests, task) = peer(vec![response(200, description("/control"))]);
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let retained = socket.try_clone().unwrap();
        let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
        let endpoint = socket.local_addr().unwrap();
        let reply = format!("HTTP/1.1 200 OK\r\nST: {SERVICE}\r\nLOCATION: {url}\r\n\r\n");
        sender.send_to(&[], endpoint).unwrap();
        sender.send_to(reply.as_bytes(), endpoint).unwrap();
        let found = search(vec![socket], &[], Duration::from_millis(30));
        task.join().unwrap();
        assert!(found.unwrap().is_none());
        assert!(requests.try_recv().is_err());
        let mut bytes = [0; 2048];
        assert_eq!(retained.peek_from(&mut bytes).unwrap().0, 0);
        assert_eq!(retained.recv_from(&mut bytes).unwrap().0, 0);
        let (size, _) = retained.recv_from(&mut bytes).unwrap();
        assert_eq!(&bytes[..size], reply.as_bytes());
    }
    #[test]
    fn rejected_description_reads_body_before_status() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = Url::parse(&format!(
            "http://{}/device.xml",
            listener.local_addr().unwrap()
        ))
        .unwrap();
        let (headers, ready) = mpsc::channel();
        let (release, body) = mpsc::channel();
        let peer = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert!(request(&mut stream).starts_with("GET "));
            stream.write_all(b"HTTP/1.1 503 Busy\r\nContent-Length: 4\r\nContent-Type: text/xml; charset=windows-1252\r\nConnection: close\r\n\r\n").unwrap();
            stream.flush().unwrap();
            headers.send(()).unwrap();
            body.recv_timeout(Duration::from_secs(2)).unwrap();
            let _ = stream.write_all(b"bad!");
        });
        let (complete, result) = mpsc::channel();
        let worker = thread::spawn(move || {
            complete
                .send(NatDevice::fetch("127.0.0.1:0".parse().unwrap(), &url))
                .unwrap();
        });
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        let early = result.recv_timeout(Duration::from_millis(40));
        let returned_before_body = early.is_ok();
        release.send(()).unwrap();
        let outcome =
            early.unwrap_or_else(|_| result.recv_timeout(Duration::from_secs(2)).unwrap());
        peer.join().unwrap();
        worker.join().unwrap();
        assert!(
            !returned_before_body,
            "status must await the complete response body"
        );
        assert!(
            matches!(outcome, Err(NatError::Host(error)) if error.to_string().contains("HTTP status"))
        );
    }
    #[test]
    fn description_xml_text_follows_xml_document() {
        let entities = "<!DOCTYPE root [<!ENTITY tro 'tro'><!ENTITY r 'r'><!ENTITY nested 't&r;o'><!ENTITY space ' '><!ENTITY external SYSTEM 'http://127.0.0.1:9/never-fetched'>]>";
        for (control, path) in [
            ("/con<x> </x>trol", "/control"),
            ("/con<x><![CDATA[ ]]></x>trol", "/con%20trol"),
            ("/con<x> <![CDATA[a]]> </x>trol", "/conatrol"),
            ("/con<x xml:space=' preserve '> </x>trol", "/con%20trol"),
            ("/con<x>&#x20;</x>trol", "/control"),
            ("/con<x>&#32;</x>trol", "/con%20trol"),
            ("/con<!-- --> <?p?>trol", "/control"),
            ("/con&tro;trol", "/control"),
            ("/con&nested;trol", "/control"),
            ("/con<x>a&space;</x>trol", "/conatrol"),
            ("/con&external;trol", "/control"),
            ("/con&amp;&#38;trol", "/con&&trol"),
        ] {
            let device = fetched(format!("{entities}{}", description(control))).unwrap();
            assert_eq!(device.control.path(), path, "{control}");
        }
        let preserved = description("/con<x xml:space='default'> </x>trol")
            .replace("<device>", "<device xml:space='preserve'>");
        assert_eq!(fetched(preserved).unwrap().control.path(), "/control");
    }
    #[test]
    fn description_xml_children_match_qualified_names() {
        let body = format!(
            "<root xmlns='urn:schemas-upnp-org:device-1-0' xmlns:p='urn:schemas-upnp-org:device-1-0'><service><p:serviceType>{SERVICE}</p:serviceType><controlURL>/prefixed</controlURL></service><service><serviceType>{SERVICE}</serviceType><controlURL>/control</controlURL></service></root>"
        );
        assert_eq!(fetched(body).unwrap().control.path(), "/control");
        let other_namespace =
            description("/control").replace("<controlURL>", "<controlURL xmlns='urn:other'>");
        assert_eq!(fetched(other_namespace).unwrap().control.path(), "/control");
        assert!(
            fetched(
                description("/control").replace("urn:schemas-upnp-org:device-1-0", "unrelated")
            )
            .is_err()
        );
    }
    #[test]
    fn description_xml_rejects_what_xml_document_rejects() {
        let external = TcpListener::bind("127.0.0.1:0").unwrap();
        external.set_nonblocking(true).unwrap();
        let declarations = format!(
            "<!DOCTYPE root [<!ENTITY external SYSTEM 'http://{}/never-fetched'><!ENTITY indirect 'a&external;'><!NOTATION n SYSTEM 'n'><!ENTITY unparsed SYSTEM 'u' NDATA n>]>",
            external.local_addr().unwrap()
        );
        let valid = description("/control");
        // The root and `device` hold `levels` more elements.
        let nested = |levels| {
            let chain = format!("{}{}", "<x>".repeat(levels), "</x>".repeat(levels));
            valid.replace("<device>", &format!("<device>{chain}"))
        };
        // Deep nesting after a quote inside an element or attribute-list
        // declaration, with a comment that closes the quote and the
        // declaration if the quote delimits a literal.
        let hidden = |declaration: &str, quote: char| {
            let body = nested(6_000).replacen("</x>", &format!("<!-- {quote} ]> --></x>"), 1);
            format!("<!DOCTYPE root [{declaration}]>{body}")
        };
        for body in [
            nested(6_000),
            hidden("<!ELEMENT a '>", '\''),
            hidden("<!ATTLIST a b CDATA \">", '"'),
            nested(127),
            description("/con&undeclared;trol"),
            format!("{valid}<second/>"),
            valid.replace("</root>", "<broken></root>"),
            format!("<?xml version='1.1'?>{valid}"),
            format!("<?xml version=é?>{valid}"),
            format!("<?xml\tversion=é?>{valid}"),
            valid.replace("<device>", "<device><?XML x?>"),
            valid.replace("<device>", "<device xml:space='keep'>"),
            valid.replace("<device>", "<device xmlns:p=''>"),
        ] {
            assert!(fetched(body.clone()).is_err(), "{body}");
        }
        // 128 levels, the deepest read.
        assert_eq!(fetched(nested(126)).unwrap().control.path(), "/control");
        // Declared entities read as empty, external ones included, and are
        // never fetched.
        for body in [
            valid.replace("<device>", "<device ignored='&indirect;'>"),
            description("/con&unparsed;trol"),
        ] {
            let device = fetched(format!("{declarations}{body}")).unwrap();
            assert_eq!(device.control.path(), "/control");
        }
        assert_eq!(
            external.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        for prolog in [
            "<?xml version='1.0' encoding='UTF-16'?>",
            "<?xml\tversion='1.0'?>",
        ] {
            let device = fetched(format!("{prolog}{}", description("/café"))).unwrap();
            assert_eq!(device.control.path(), "/caf%C3%A9");
        }
    }
    #[test]
    fn description_xml_ignores_declared_entities_and_logs_once() {
        // Expanded, the references below would be 25,500,000 characters.
        let body = format!(
            "<!DOCTYPE root [<!ENTITY a '{}'><!ENTITY b '{}'>]>{}",
            "x".repeat(1000),
            "&a;".repeat(255),
            description(&format!("/con{}trol", "&b;".repeat(100)))
        );
        let (device, logs) = crate::tests::capture_logs(|| fetched(body));
        assert_eq!(device.unwrap().control.path(), "/control");
        let warnings = logs
            .iter()
            .filter(|(level, target, _)| *level == log::Level::Warn && target == "Msg::ServiceLdn")
            .count();
        assert_eq!(warnings, 1);
        let (_, logs) = crate::tests::capture_logs(|| fetched(description("/control")));
        assert!(logs.iter().all(|(level, _, _)| *level != log::Level::Warn));
    }
    #[test]
    fn description_xml_reads_unterminated_references_in_linear_time() {
        // A reader that searches the rest of the body at each `&` or unclosed
        // comment takes minutes on these.
        const SIZE: usize = 900_000;
        let valid = description("/control");
        let ampersands = valid.replace("<device>", &format!("<device>{}", "&".repeat(SIZE)));
        for body in [
            ampersands.clone(),
            format!("<!DOCTYPE root [<!ENTITY a 'x'>]>{ampersands}"),
            valid.replace(
                "<device>",
                &format!("<device>{}", "<!--a>".repeat(SIZE / 6)),
            ),
        ] {
            assert!(fetched(body).is_err());
        }
    }
    #[test]
    fn upnp_reply_larger_than_one_mebibyte_is_rejected() {
        let valid = description("/control");
        let padded = |size: u64| {
            let padding = usize::try_from(size).unwrap() - valid.len();
            format!("{valid}{}", " ".repeat(padding))
        };
        assert!(fetched(padded(MAX_RESPONSE_BYTES)).is_ok());
        let (result, logs) = crate::tests::capture_logs(|| fetched(padded(MAX_RESPONSE_BYTES + 1)));
        assert!(result.is_err());
        assert_eq!(
            logs.iter()
                .filter(|(level, _, _)| *level == log::Level::Warn)
                .count(),
            1
        );
    }
    #[test]
    fn soap_xml_error_code_follows_xml_document_and_convert() {
        let external =
            "<!DOCTYPE s:Envelope [<!ENTITY external SYSTEM 'http://127.0.0.1:9/never-fetched'>]>";
        for (body, mapping) in [
            (fault(718).replace("718", "7<x>1</x>8"), Some(718)),
            (fault(718).replace("718", "7<x> </x>18"), Some(718)),
            (fault(718).replace("718", "\t718\r\n"), Some(718)),
            (
                format!("{external}{}", fault(718).replace("718", "71&external;8")),
                Some(718),
            ),
            (fault(718).replace("718", "7<x><![CDATA[ ]]></x>18"), None),
            (fault(718).replace("718", "718\u{a0}"), None),
            (
                fault(718)
                    .replace(
                        "<errorCode>",
                        "<p:errorCode xmlns:p='urn:schemas-upnp-org:control-1-0'>",
                    )
                    .replace("</errorCode>", "</p:errorCode>"),
                None,
            ),
            (format!("{}<extra/>", fault(718)), None),
        ] {
            match (soap_response(body.clone()), mapping) {
                (Err(NatError::Mapping(code)), Some(expected)) => assert_eq!(code, expected),
                (Err(NatError::Host(_)), None) => {}
                (result, _) => panic!("{body}: {result:?}"),
            }
        }
        assert!(
            soap_response(fault(718).replace("urn:schemas-upnp-org:control-1-0", "unrelated"))
                .is_ok()
        );
    }

    #[test]
    fn soap_timeout_keeps_request_alive_until_response() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = Url::parse(&format!(
            "http://{}/control",
            listener.local_addr().unwrap()
        ))
        .unwrap();
        let (arrived, arrival) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let task = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let body = request(&mut stream);
            assert!(body.contains("#DeletePortMapping\""));
            arrived.send(()).unwrap();
            released.recv_timeout(Duration::from_secs(2)).unwrap();
            // The caller has timed out, but the actual HTTP connection remains open.
            stream
                .set_read_timeout(Some(Duration::from_millis(30)))
                .unwrap();
            let mut byte = [0];
            assert!(
                matches!(stream.read(&mut byte), Err(error) if matches!(error.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut))
            );
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\n<ok/>"
            )
            .unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert_eq!(stream.read(&mut byte).unwrap(), 0);
        });
        assert!(matches!(
            device(url).invoke("DeletePortMapping", vec![], Duration::from_millis(20)),
            Err(NatError::Timeout)
        ));
        arrival.recv_timeout(Duration::from_secs(2)).unwrap();
        release.send(()).unwrap();
        task.join().unwrap();
    }
    #[test]
    fn ipv6_scope_is_retained_in_actual_mapping_client_address() {
        let (url, requests, task) = peer(vec![response(200, "<ok/>".into())]);
        let mut device = device(url);
        device.local_address =
            std::net::SocketAddrV6::new("fe80::1".parse().unwrap(), 0, 0, 17).into();
        device
            .add_mapping(&mut PortMapping {
                private_port: 12345,
                public_port: 39990,
                lifetime: 60,
            })
            .unwrap();
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.contains("<NewInternalClient>fe80::1%17</NewInternalClient>"),
            "{request}"
        );
        task.join().unwrap();
    }
    #[test]
    fn failed_description_cache_distinguishes_ipv6_responder_scopes() {
        let (url, requests, task) = peer(vec![
            response(503, description("/control")),
            response(503, description("/control")),
        ]);
        let reply = format!("HTTP/1.1 200 OK\r\nST: {SERVICE}\r\nLOCATION: {url}\r\n\r\n");
        let mut discovery = Discovery::default();
        let local = "127.0.0.1:0".parse().unwrap();
        for scope in [17, 18] {
            let endpoint =
                std::net::SocketAddrV6::new("fe80::1".parse().unwrap(), 1900, 0, scope).into();
            assert!(
                discovery
                    .analyse(local, reply.as_bytes(), endpoint)
                    .is_none()
            );
            assert!(
                requests
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap()
                    .starts_with("GET ")
            );
        }
        task.join().unwrap();
    }
    #[test]
    fn ssdp_sends_three_requests_and_fetches_description() {
        let (url, requests, http_task) = peer(vec![response(200, description("/control"))]);
        let udp = std::net::UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        udp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let target = udp.local_addr().unwrap();
        let task = thread::spawn(move || {
            let mut seen = Vec::new();
            let mut buffer = [0; 2048];
            let mut receiver = None;
            for _ in 0..12 {
                let (size, source) = udp.recv_from(&mut buffer).unwrap();
                seen.push(String::from_utf8(buffer[..size].to_vec()).unwrap());
                receiver = Some(source);
            }
            udp.send_to(
                format!("HTTP/1.1 200 OK\r\nST: {SERVICE}\r\nLOCATION: {url}\r\n\r\n").as_bytes(),
                receiver.unwrap(),
            )
            .unwrap();
            seen
        });
        let socket = std::net::UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        let found = search(vec![socket], &[target], Duration::from_millis(500))
            .unwrap()
            .unwrap();
        assert_eq!(
            found.local_address.ip(),
            "127.0.0.1".parse::<IpAddr>().unwrap()
        );
        assert_eq!(found.control.path(), "/control");
        let seen = task.join().unwrap();
        for (group, service) in seen.chunks(3).zip([
            "WANIPConnection:2",
            "WANPPPConnection:2",
            "WANIPConnection:1",
            "WANPPPConnection:1",
        ]) {
            for request in group {
                assert!(request.starts_with("M-SEARCH * HTTP/1.1\r\n"));
                assert!(request.contains("MAN: \"ssdp:discover\"\r\nMX: 3\r\n"));
                assert!(request.ends_with(&format!(
                    "ST: urn:schemas-upnp-org:service:{service}\r\n\r\n"
                )));
            }
        }
        assert!(
            requests
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .starts_with("GET ")
        );
        http_task.join().unwrap();
    }
    #[test]
    fn failed_description_suppresses_responder_and_ignores_al_only() {
        let (url, requests, task) = peer(vec![
            response(503, description("/control")),
            response(503, description("/again")),
        ]);
        let mut discovery = Discovery::default();
        let endpoint = "127.0.0.1:1900".parse().unwrap();
        let local = "127.0.0.1:0".parse().unwrap();
        let al = format!("HTTP/1.1 200 OK\r\nST: {SERVICE}\r\nAL: {url}\r\n\r\n");
        assert!(discovery.analyse(local, al.as_bytes(), endpoint).is_none());
        let reply = format!("HTTP/1.1 200 OK\r\nST: {SERVICE}\r\nLOCATION: {url}\r\n\r\n");
        assert!(
            discovery
                .analyse(local, reply.as_bytes(), endpoint)
                .is_none()
        );
        assert!(
            requests
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .starts_with("GET ")
        );
        // A different source port still shares the source IP suppression entry.
        assert!(
            discovery
                .analyse(local, reply.as_bytes(), "127.0.0.1:34567".parse().unwrap())
                .is_none()
        );
        assert!(matches!(
            requests.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        task.join().unwrap();
    }
    #[test]
    fn description_uses_first_service_and_original_control_host() {
        let (url, requests, task) = peer(vec![response(
            200,
            description("https://192.0.2.99:54321/control?x=1"),
        )]);
        let result = NatDevice::fetch("127.0.0.1:0".parse().unwrap(), &url);
        assert!(result.is_ok(), "{:#?}", result.err());
        let result = result.unwrap();
        assert_eq!(result.service_type, SERVICE);
        assert_eq!(result.control.host_str(), url.host_str());
        assert_eq!(
            result.control.port_or_known_default(),
            url.port_or_known_default()
        );
        assert_eq!(
            result.control.as_str(),
            format!(
                "http://{}/control?x=1",
                url.socket_addrs(|| None).unwrap()[0]
            )
        );
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(request.starts_with("GET /desc/device.xml HTTP/1.1\r\n"));
        assert!(
            request
                .to_ascii_lowercase()
                .contains("accept-language: en\r\n")
        );
        task.join().unwrap();
    }
    #[test]
    fn mapping_retries_port_and_lease_errors_and_keeps_mutation() {
        let (url, requests, task) = peer(vec![
            response(500, fault(724)),
            response(500, fault(725)),
            response(500, "<anything/>".into()),
        ]);
        let device = device(url);
        let mut mapping = PortMapping {
            private_port: 12345,
            public_port: 39990,
            lifetime: 60,
        };
        device.add_mapping(&mut mapping).unwrap();
        assert_eq!((mapping.public_port, mapping.lifetime), (12345, 0));
        let first = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        let second = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        let third = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        for request in [&first, &second, &third] {
            assert!(request.to_ascii_lowercase().contains(
                &format!("soapaction: \"{SERVICE}#AddPortMapping\"\r\n").to_ascii_lowercase()
            ));
            assert!(request.contains("<NewInternalClient>192.0.2.7</NewInternalClient>"));
            assert!(request.contains("<NewProtocol>TCP</NewProtocol>"));
            assert!(request.contains("<NewRemoteHost></NewRemoteHost>"));
            assert!(request.contains(
                "<NewPortMappingDescription>jinnxd Local Multiplayer</NewPortMappingDescription>"
            ));
            assert!(
                request
                    .to_ascii_lowercase()
                    .contains("connection: close\r\n")
            );
        }
        assert!(first.contains("<NewExternalPort>39990</NewExternalPort>"));
        assert!(second.contains("<NewExternalPort>12345</NewExternalPort>"));
        assert!(second.contains("<NewLeaseDuration>60</NewLeaseDuration>"));
        assert!(third.contains("<NewLeaseDuration>0</NewLeaseDuration>"));
        task.join().unwrap();
    }
    #[test]
    fn mapping_delete_ignores_only_missing_mapping() {
        let (url, requests, task) =
            peer(vec![response(500, fault(714)), response(500, fault(718))]);
        let device = device(url);
        let mapping = PortMapping {
            private_port: 12345,
            public_port: 39990,
            lifetime: 60,
        };
        device.delete_mapping(&mapping).unwrap();
        assert!(matches!(
            device.delete_mapping(&mapping),
            Err(NatError::Mapping(718))
        ));
        for _ in 0..2 {
            let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(request.contains("#DeletePortMapping\""));
            assert!(request.contains("<NewExternalPort>39990</NewExternalPort>"));
            assert!(!request.contains("NewInternalClient"));
        }
        task.join().unwrap();
    }
    #[test]
    fn http_charset_matches_core_encodings_and_explicit_bom_order() {
        assert_eq!(
            http_text(b"\x80\xff", Some("latin1")).unwrap(),
            "\u{80}\u{ff}"
        );
        assert_eq!(http_text(b"\xffA", Some("us-ascii")).unwrap(), "?A");
        assert_eq!(http_text(b"\xff\xfeA\0", None).unwrap(), "A");
        assert_eq!(http_text(b"\xff\xfeA\0", Some("utf-16")).unwrap(), "A");
        assert_eq!(
            http_text(b"\xff\xfeA\0", Some("utf-16be")).unwrap(),
            "\u{fffe}\u{4100}"
        );
        assert_eq!(
            http_text(b"\0\0\xfe\xff\0\0\0A", Some("utf-32be")).unwrap(),
            "A"
        );
        assert_ne!(http_text(b"\0\0\xfe\xff\0\0\0A", None).unwrap(), "A");
        assert!(http_text(b"x", Some("windows-1252")).is_err());
        assert_eq!(http_text(b"", Some("bad-charset")).unwrap(), "");
        assert_eq!(http_text(b"\xff\xfeA\0B", None).unwrap(), "A\u{fffd}");
    }
    #[test]
    fn description_charset_and_bom_resolve_control_url() {
        let text = description("/control");
        let utf16: Vec<u8> = b"\xff\xfe"
            .iter()
            .copied()
            .chain(text.encode_utf16().flat_map(u16::to_le_bytes))
            .collect();
        let utf32le: Vec<u8> = b"\xff\xfe\0\0"
            .iter()
            .copied()
            .chain(
                text.chars()
                    .flat_map(|value| u32::from(value).to_le_bytes()),
            )
            .collect();
        let utf32be: Vec<u8> = b"\0\0\xfe\xff"
            .iter()
            .copied()
            .chain(
                text.chars()
                    .flat_map(|value| u32::from(value).to_be_bytes()),
            )
            .collect();
        for (body, content_type, success) in [
            (utf16, "text/xml", true),
            (utf32le, "text/xml", true),
            (utf32be.clone(), "text/xml", false),
            (utf32be, "text/xml; charset=\"utf-32be\"", true),
            (text.into_bytes(), "text/xml; charset=windows-1252", false),
        ] {
            let (url, requests, task) = peer(vec![Response {
                status: 200,
                content_type,
                body,
            }]);
            let result = NatDevice::fetch("127.0.0.1:0".parse().unwrap(), &url);
            if success {
                assert_eq!(result.unwrap().control.path(), "/control");
            } else {
                assert!(matches!(result, Err(NatError::Host(_))));
            }
            assert!(
                requests
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap()
                    .starts_with("GET ")
            );
            task.join().unwrap();
        }
        let body = description("/\u{80}\u{e9}")
            .chars()
            .map(|value| value as u8)
            .collect();
        let (url, requests, task) = peer(vec![Response {
            status: 200,
            content_type: "text/xml; charset=latin1",
            body,
        }]);
        assert_eq!(
            NatDevice::fetch("127.0.0.1:0".parse().unwrap(), &url)
                .unwrap()
                .control
                .path(),
            "/%C2%80%C3%A9"
        );
        assert!(
            requests
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .starts_with("GET ")
        );
        task.join().unwrap();
    }
}
