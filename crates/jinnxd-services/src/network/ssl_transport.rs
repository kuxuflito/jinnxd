//! TLS transport retains the BSD socket captured when SSL duplicates its fd.
use super::{
    dns::{HostLookup, LookupFailure, NativeLookup},
    error::BsdError,
    socket_owner::SocketOwner,
    sockets::{BsdContext, Descriptor, send_native},
};
use jinnxd_ipc::ServiceFault;
use rustls::{
    ClientConfig, ClientConnection, StreamOwned, SupportedProtocolVersion,
    crypto::CryptoProvider,
    pki_types::ServerName,
    version::{TLS12, TLS13},
};
use rustls_platform_verifier::Verifier;
use std::{
    io::{self, Read, Write},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

const WOULD_BLOCK: u32 = (204 << 9) | 123;
const TIMEOUT: u32 = (205 << 9) | 123;
const CONNECTION_RESET: u32 = (209 << 9) | 123;
const CONNECTION_ABORT: u32 = (210 << 9) | 123;
const CERT_TOO_SMALL: u32 = (202 << 9) | 123;

pub(super) struct SslSocket {
    context: Arc<BsdContext>,
    internal_fd: i32,
    descriptor: Option<Arc<Descriptor>>,
    version: u32,
    stream: Mutex<Option<TlsStream>>,
}
type TlsStream = StreamOwned<ClientConnection, SocketTransport>;
impl SslSocket {
    pub(super) fn attach(
        context: Arc<BsdContext>,
        fd: i32,
        version: u32,
    ) -> Result<Self, ServiceFault> {
        let internal_fd = context.duplicate(fd).map_err(native_error)?;
        // Accept non-socket descriptors here; socket operations reject them on use.
        let descriptor = context.descriptor(internal_fd).ok();
        Ok(Self {
            context,
            internal_fd,
            descriptor,
            version,
            stream: Mutex::new(None),
        })
    }
    fn socket(&self) -> Result<&SocketOwner, ServiceFault> {
        match self.descriptor.as_deref() {
            Some(Descriptor::Socket(socket)) => Ok(socket),
            _ => Err(native("SSL socket is null")),
        }
    }
    pub(super) fn fd(&self) -> i32 {
        self.internal_fd
    }
    pub(super) fn set_blocking(&self, blocking: bool) -> Result<(), ServiceFault> {
        self.socket()?.set_blocking(blocking).map_err(native_error)
    }
    pub(super) fn handshake(&self, hostname: Option<&str>) -> Result<(), ServiceFault> {
        let owner = self.socket()?;
        let blocking = owner.blocking().map_err(native_error)?;
        owner.set_blocking(true).map_err(native_error)?;
        let mut stream = self.stream.lock().unwrap();
        let owner = owner.native().map_err(native_error)?;
        {
            if !owner.connected().map_err(native_error)? {
                return Err(native("TLS handshake requires a connected socket"));
            }
            let socket = owner.socket().map_err(native_error)?;
            if socket.r#type().map_err(native_error)? != socket2::Type::STREAM {
                return Err(native("TLS handshake requires a stream socket"));
            }
        }
        // Replace the stream only after validating its socket.
        stream.take();
        let resolved;
        let hostname = match hostname.filter(|name| !name.is_empty()) {
            Some(name) => name,
            None => {
                let remote = owner
                    .socket()
                    .map_err(native_error)?
                    .peer_addr()
                    .map_err(|error| native_error(owner.io_error(error)))?
                    .as_socket()
                    .ok_or_else(|| native("SSL remote endpoint is absent"))?;
                resolved = match NativeLookup.by_address(remote.ip()) {
                    Ok(entry) => entry.name,
                    Err(LookupFailure::Socket(_)) => hostname.unwrap_or("").into(),
                    Err(error) => return Err(native_error(error)),
                };
                &resolved
            }
        };
        let versions = ProtocolVersions::from_guest(self.version)?;
        if hostname.is_empty() {
            return Err(native("SSL authentication hostname is empty"));
        }
        let transport = SocketTransport(self.descriptor.as_ref().unwrap().clone());
        let config = self.context.tls_client().configs()?.select(versions);
        *stream = Some(connect_tls(hostname, transport, config)?);
        // Restore blocking mode only after successful authentication.
        owner.set_blocking(blocking).map_err(native_error)?;
        Ok(())
    }
    pub(super) fn read(&self, buffer: &mut [u8]) -> Result<(u32, i32), ServiceFault> {
        let owner = self.socket()?;
        if !owner.ready(true).map_err(native_error)? {
            return Ok((WOULD_BLOCK, -1));
        }
        let blocking = owner.blocking().map_err(native_error)?;
        owner.set_blocking(true).map_err(native_error)?;
        let mut stream = self.stream.lock().unwrap();
        let stream = stream
            .as_mut()
            .ok_or_else(|| native("SSL stream is null"))?;
        let previous = if !blocking {
            let timeout = owner
                .native()
                .map_err(native_error)?
                .read_timeout()
                .map_err(native_error)?;
            owner
                .native()
                .map_err(native_error)?
                .set_read_timeout(Some(Duration::from_millis(1)))
                .map_err(native_error)?;
            timeout
        } else {
            None
        };
        let result = match stream.read(buffer) {
            // A transport close without close_notify ends the TLS stream.
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(0),
            result => result,
        };
        if !blocking {
            owner
                .native()
                .map_err(native_error)?
                .set_read_timeout(previous)
                .map_err(native_error)?;
        }
        owner.set_blocking(blocking).map_err(native_error)?;
        match result {
            Ok(count) => Ok((0, count as i32)),
            Err(error) => translate_io(error, blocking),
        }
    }
    pub(super) fn write(&self, buffer: &[u8]) -> Result<(u32, i32), ServiceFault> {
        let owner = self.socket()?;
        if !owner.ready(false).map_err(native_error)? {
            return Ok((WOULD_BLOCK, 0));
        }
        let blocking = owner.blocking().map_err(native_error)?;
        owner.set_blocking(true).map_err(native_error)?;
        let mut stream = self.stream.lock().unwrap();
        let Some(stream) = stream.as_mut() else {
            owner.set_blocking(blocking).map_err(native_error)?;
            return Err(native("SSL stream is null"));
        };
        // Flushing hands every record to the socket and reports a transport error the
        // buffered write deferred.
        let result = stream.write_all(buffer).and_then(|()| stream.flush());
        owner.set_blocking(blocking).map_err(native_error)?;
        match result {
            Ok(()) => Ok((0, buffer.len() as i32)),
            Err(error) => translate_io(error, blocking),
        }
    }
    pub(super) fn certificate(&self, buffer: &mut [u8]) -> Result<(u32, u32, u32), ServiceFault> {
        let stream = self.stream.lock().unwrap();
        let stream = stream
            .as_ref()
            .ok_or_else(|| native("SSL stream is null"))?;
        let certificate = stream
            .conn
            .peer_certificates()
            .and_then(<[_]>::first)
            .ok_or_else(|| native("SSL remote certificate is null"))?;
        let size = certificate.len() as u32;
        if certificate.len() > buffer.len() {
            return Ok((CERT_TOO_SMALL, size, 1));
        }
        buffer[..certificate.len()].copy_from_slice(certificate);
        Ok((0, size, 1))
    }
    pub(super) fn close(&self) {
        // The do-not-close option changes the descriptor reply, not duplicate ownership.
        let _ = self.context.close(self.internal_fd);
    }
}
/// Protocol versions a guest SSL version selects. Requests for TLS 1.0 or 1.1
/// fail because Rustls does not implement those versions.
#[derive(Clone, Copy)]
enum ProtocolVersions {
    /// TLS 1.3 or 1.2, the newest both peers support.
    Auto,
    Tls12,
    Tls13,
}
impl ProtocolVersions {
    fn from_guest(version: u32) -> Result<Self, ServiceFault> {
        match version & 0xffffff {
            1 => Ok(Self::Auto),
            8 | 16 => Err(native("SSL version TLS 1.0 or 1.1 is unavailable")),
            32 => Ok(Self::Tls12),
            64 => Ok(Self::Tls13),
            _ => Err(native("unsupported SSL version")),
        }
    }
}
/// The operating system's trust store, which is read once. The platform
/// verifier checks chains against it whatever the guest's verify options.
static VERIFIER: OnceLock<Arc<Verifier>> = OnceLock::new();
fn verifier(provider: &Arc<CryptoProvider>) -> Result<Arc<Verifier>, rustls::Error> {
    if let Some(verifier) = VERIFIER.get() {
        return Ok(verifier.clone());
    }
    let verifier = Arc::new(Verifier::new(provider.clone())?);
    Ok(VERIFIER.get_or_init(|| verifier).clone())
}
/// Client configurations shared by the TLS connections of one guest process,
/// as the platform TLS stacks share theirs: sessions resume across its
/// connections, and the tickets go with the process.
#[derive(Default)]
pub(super) struct TlsClient(OnceLock<ClientConfigs>);
impl TlsClient {
    /// Builds the configurations on the first handshake; a failed build is retried.
    fn configs(&self) -> Result<&ClientConfigs, ServiceFault> {
        if let Some(configs) = self.0.get() {
            return Ok(configs);
        }
        let configs = ClientConfigs::new().map_err(native_error)?;
        Ok(self.0.get_or_init(|| configs))
    }
}
struct ClientConfigs {
    auto: Arc<ClientConfig>,
    tls12: Arc<ClientConfig>,
    tls13: Arc<ClientConfig>,
}
impl ClientConfigs {
    /// No client certificate is sent.
    fn new() -> Result<Self, rustls::Error> {
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let verifier = verifier(&provider)?;
        let config = |versions: &[&'static SupportedProtocolVersion]| {
            ClientConfig::builder_with_provider(provider.clone())
                .with_protocol_versions(versions)
                .map(|builder| {
                    Arc::new(
                        builder
                            .dangerous()
                            .with_custom_certificate_verifier(verifier.clone())
                            .with_no_client_auth(),
                    )
                })
        };
        Ok(Self {
            auto: config(&[&TLS13, &TLS12])?,
            tls12: config(&[&TLS12])?,
            tls13: config(&[&TLS13])?,
        })
    }
    fn select(&self, versions: ProtocolVersions) -> Arc<ClientConfig> {
        match versions {
            ProtocolVersions::Auto => self.auto.clone(),
            ProtocolVersions::Tls12 => self.tls12.clone(),
            ProtocolVersions::Tls13 => self.tls13.clone(),
        }
    }
}
fn connect_tls(
    hostname: &str,
    mut transport: SocketTransport,
    config: Arc<ClientConfig>,
) -> Result<TlsStream, ServiceFault> {
    let name = ServerName::try_from(hostname.to_owned()).map_err(native_error)?;
    let mut connection = ClientConnection::new(config, name).map_err(native_error)?;
    // On a blocking socket one call drives the whole handshake, its final flight included.
    connection
        .complete_io(&mut transport)
        .map_err(native_error)?;
    if connection.is_handshaking() {
        return Err(native("SSL handshake ended before completion"));
    }
    Ok(StreamOwned::new(connection, transport))
}
fn translate_io(error: io::Error, blocking: bool) -> Result<(u32, i32), ServiceFault> {
    let result = match error
        .get_ref()
        .and_then(|error| error.downcast_ref::<BsdError>())
    {
        Some(BsdError::Errno(110)) => {
            if blocking {
                TIMEOUT
            } else {
                WOULD_BLOCK
            }
        }
        Some(BsdError::Errno(103)) => CONNECTION_ABORT,
        Some(BsdError::Errno(104)) => CONNECTION_RESET,
        _ => return Err(native_error(error)),
    };
    Ok((result, -1))
}
fn native_error(error: impl std::error::Error + Send + Sync + 'static) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
fn native(message: &'static str) -> ServiceFault {
    native_error(io::Error::other(message))
}
struct SocketTransport(Arc<Descriptor>);
fn io_error(error: BsdError) -> io::Error {
    let kind = match error {
        BsdError::Errno(110) => io::ErrorKind::TimedOut,
        BsdError::Errno(103) => io::ErrorKind::ConnectionAborted,
        BsdError::Errno(104) => io::ErrorKind::ConnectionReset,
        BsdError::Errno(11) => io::ErrorKind::WouldBlock,
        _ => io::ErrorKind::Other,
    };
    io::Error::new(kind, error)
}
impl Read for SocketTransport {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let socket = self
            .0
            .socket()
            .map_err(io_error)?
            .native()
            .map_err(io_error)?;
        socket
            .io(true, false, |socket| (&*socket).read(buffer))
            .map_err(io_error)
    }
}
impl Write for SocketTransport {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        send_native(
            self.0
                .socket()
                .map_err(io_error)?
                .native()
                .map_err(io_error)?,
            buffer,
            0,
        )
        .map_err(io_error)
    }
    /// Rustls hands all queued records to one call, and makes only that call when
    /// a connection fails; sending every buffer delivers its closing alert.
    fn write_vectored(&mut self, buffers: &[io::IoSlice<'_>]) -> io::Result<usize> {
        let mut written = 0;
        for buffer in buffers {
            match self.write(buffer) {
                Ok(count) => {
                    written += count;
                    if count < buffer.len() {
                        break;
                    }
                }
                // The next write reports a failure that follows progress.
                Err(_) if written > 0 => break,
                Err(error) => return Err(error),
            }
        }
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::sockets::Descriptor;
    use super::*;
    #[cfg(target_os = "linux")]
    use std::io::Write;
    use std::{
        io::Read,
        net::{TcpListener, TcpStream},
        time::Duration,
    };

    fn pair() -> (Arc<BsdContext>, i32, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let owner = Arc::new(BsdContext::default());
        let fd = owner.register_socket(socket.into(), true).unwrap();
        (owner, fd, peer)
    }
    #[test]
    fn ssl_duplicate_keeps_socket_and_closes_only_internal_fd() {
        let (owner, fd, mut peer) = pair();
        let driver = SslSocket::attach(owner.clone(), fd, 32).unwrap();
        owner.close(fd).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut second = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        second
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        assert_eq!(owner.register_socket(socket.into(), true).unwrap(), fd);
        driver.close();
        assert_eq!(peer.read(&mut [0; 1]).unwrap(), 0);
        owner.write(fd, b"x").unwrap();
        let mut byte = [0];
        second.read_exact(&mut byte).unwrap();
        assert_eq!(byte, b"x"[..]);
        owner.close(fd).unwrap();
    }
    #[test]
    fn ssl_defers_version_error_and_keeps_forced_blocking() {
        // TLS 1.0, TLS 1.1 and a combination of version flags.
        for version in [8, 16, 0x18] {
            let (owner, fd, _peer) = pair();
            owner.set_blocking(fd, false).unwrap();
            let driver = SslSocket::attach(owner.clone(), fd, version).unwrap();
            assert!(!owner.blocking(fd).unwrap());
            let Some(ServiceFault::Native(error)) = driver.handshake(Some("localhost")).err()
            else {
                panic!("unsupported version must be native")
            };
            assert!(error.to_string().contains("SSL version"));
            assert!(owner.blocking(fd).unwrap());
            driver.close();
            owner.close(fd).unwrap();
        }
    }
    #[test]
    fn ssl_event_descriptor_attaches_but_native_socket_use_faults() {
        let owner = Arc::new(BsdContext::default());
        let fd = owner.register_event(1, 0);
        let driver = SslSocket::attach(owner.clone(), fd, 32).unwrap();
        assert!(matches!(
            driver.handshake(Some("localhost")),
            Err(ServiceFault::Native(_))
        ));
        driver.close();
        let descriptor = owner.descriptor(fd).unwrap();
        assert!(matches!(descriptor.as_ref(), Descriptor::Event(_)));
        assert!(descriptor.is_closed());
        owner.close(fd).unwrap();
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn ssl_read_timeout_uses_managed_setting_over_native_option() {
        let (owner, fd, _peer) = pair();
        let descriptor = owner.descriptor(fd).unwrap();
        let socket = descriptor.socket().unwrap().native().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_millis(23)))
            .unwrap();
        // A coarse kernel can report a different duration from the requested setting.
        socket
            .socket()
            .unwrap()
            .set_read_timeout(Some(Duration::from_millis(24)))
            .unwrap();
        assert_eq!(
            socket.read_timeout().unwrap(),
            Some(Duration::from_millis(23))
        );
        owner.close(fd).unwrap();
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn ssl_default_trust_loopback_uses_process_only_ca_fixture() {
        super::test_tls::run("network::ssl_transport::tests::ssl_loopback_process_fixture");
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn ssl_loopback_process_fixture() {
        let Some(root) = std::env::var_os("JINNXD_SSL_FIXTURE") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        // The handshake verifies the certificate's name, whatever the guest's verify options.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server_root = root.clone();
        let server = std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let versions = [&rustls::version::TLS13, &rustls::version::TLS12];
            assert!(super::test_tls::accept(&server_root, &versions, socket).is_err());
        });
        let owner = Arc::new(BsdContext::default());
        let fd = owner
            .register_socket(TcpStream::connect(address).unwrap().into(), true)
            .unwrap();
        let driver = SslSocket::attach(owner.clone(), fd, 1).unwrap();
        let Err(ServiceFault::Native(error)) = driver.handshake(Some("jinnxd.invalid")) else {
            panic!("a certificate name mismatch must fail the handshake")
        };
        let error = error
            .downcast_ref::<io::Error>()
            .and_then(io::Error::get_ref)
            .and_then(|error| error.downcast_ref::<rustls::Error>());
        assert!(
            matches!(
                error,
                Some(rustls::Error::InvalidCertificate(
                    rustls::CertificateError::NotValidForName
                        | rustls::CertificateError::NotValidForNameContext { .. }
                ))
            ),
            "{error:?}"
        );
        server.join().unwrap();
        driver.close();
        owner.close(fd).unwrap();
        // Guest automatic, TLS 1.2 and TLS 1.3 modes against a server accepting both versions.
        for (version, negotiated) in [
            (1, rustls::ProtocolVersion::TLSv1_3),
            (32, rustls::ProtocolVersion::TLSv1_2),
            (64, rustls::ProtocolVersion::TLSv1_3),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let (written, wait) = std::sync::mpsc::channel();
            let (authenticated, release) = std::sync::mpsc::channel();
            let server_root = root.clone();
            let server = std::thread::spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                socket
                    .set_write_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut tls = super::test_tls::accept(
                    &server_root,
                    &[&rustls::version::TLS13, &rustls::version::TLS12],
                    socket,
                )
                .unwrap();
                assert_eq!(tls.conn.protocol_version(), Some(negotiated));
                release.recv_timeout(Duration::from_secs(2)).unwrap();
                tls.write_all(b"response").unwrap();
                tls.flush().unwrap();
                written.send(()).unwrap();
                let mut received = [0; 7];
                tls.read_exact(&mut received).unwrap();
                assert_eq!(&received, b"request");
                release.recv_timeout(Duration::from_secs(2)).unwrap();
                tls.write_all(b"wake").unwrap();
                tls.flush().unwrap();
                written.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(2)).unwrap();
                // A partial encrypted record makes the real TLS backend read wait
                // after raw readiness, exercising the inner I/O error.
                tls.sock.write_all(b"\x17\x03\x03\0\x20\0").unwrap();
                written.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(2)).unwrap();
            });
            let owner = Arc::new(BsdContext::default());
            let fd = owner
                .register_socket(TcpStream::connect(address).unwrap().into(), false)
                .unwrap();
            let driver = SslSocket::attach(owner.clone(), fd, version).unwrap();
            driver.handshake(Some("localhost")).unwrap();
            assert!(!owner.blocking(fd).unwrap());
            authenticated.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(2)).unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !owner
                .descriptor(fd)
                .unwrap()
                .socket()
                .unwrap()
                .ready(true)
                .unwrap()
            {
                assert!(
                    std::time::Instant::now() < deadline,
                    "TLS record did not reach loopback socket"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            let mut bytes = [0xa5; 4];
            assert_eq!(driver.read(&mut bytes).unwrap(), (0, 4));
            assert_eq!(&bytes, b"resp");
            assert_eq!(
                driver.read(&mut bytes).unwrap(),
                ((204 << 9) | 123, -1),
                "raw socket gate precedes decrypted buffered bytes"
            );
            assert_eq!(driver.write(b"request").unwrap(), (0, 7));
            assert!(!owner.blocking(fd).unwrap());
            let ready = || {
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !owner
                    .descriptor(fd)
                    .unwrap()
                    .socket()
                    .unwrap()
                    .ready(true)
                    .unwrap()
                {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "TLS fixture bytes did not reach socket"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                }
            };
            authenticated.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(2)).unwrap();
            ready();
            assert_eq!(driver.read(&mut bytes).unwrap(), (0, 4));
            assert_eq!(&bytes, b"onse");
            assert_eq!(driver.read(&mut bytes).unwrap(), (0, 4));
            assert_eq!(&bytes, b"wake");
            authenticated.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(2)).unwrap();
            ready();
            let descriptor = owner.descriptor(fd).unwrap();
            let socket = descriptor.socket().unwrap().native().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_millis(23)))
                .unwrap();
            let saved_native_timeout = socket.socket().unwrap().read_timeout().unwrap();
            bytes.fill(0xa5);
            assert_eq!(driver.read(&mut bytes).unwrap(), ((204 << 9) | 123, -1));
            assert_eq!(bytes, [0xa5; 4]);
            assert!(!owner.blocking(fd).unwrap());
            assert_eq!(
                socket.read_timeout().unwrap(),
                Some(Duration::from_millis(23)),
                "SSL restores the requested managed timeout"
            );
            assert_eq!(
                socket.socket().unwrap().read_timeout().unwrap(),
                saved_native_timeout,
                "SSL restores the native timeout without rounding it again"
            );
            authenticated.send(()).unwrap();
            let der = super::test_tls::server_certificate(&root);
            assert_eq!(
                driver.certificate(&mut []).unwrap(),
                ((202 << 9) | 123, der.len() as u32, 1)
            );
            let mut output = vec![0xa5; der.len() + 3];
            assert_eq!(
                driver.certificate(&mut output).unwrap(),
                (0, der.len() as u32, 1)
            );
            assert_eq!(&output[..der.len()], der);
            assert_eq!(&output[der.len()..], [0xa5; 3]);
            server.join().unwrap();
            driver.close();
            owner.close(fd).unwrap();
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../../tests/support/network_tls.rs"]
mod test_tls;
