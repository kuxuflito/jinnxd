//! Default sink query over the PulseAudio native protocol, which PulseAudio
//! and PipeWire (through pipewire-pulse) serve. The `pulseaudio` crate speaks
//! the protocol in Rust over the server's Unix socket; no client library is
//! loaded, so hosts without a sound server only skip the query.
use super::ServerSink;
use pulseaudio::{Client, ClientError, protocol};
use std::io::ErrorKind;
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Bound on the connection and, separately, on the handshake and sink reply
/// together, as CPAL's PulseAudio host bounds its connection.
const TIMEOUT: Duration = Duration::from_secs(2);
/// Retry interval while the server's listen backlog is full.
const CONNECT_RETRY: Duration = Duration::from_millis(20);

/// The server's default sink, or `None` when no server answers.
pub(super) fn default_sink() -> Option<ServerSink> {
    default_sink_at(&pulseaudio::socket_path_from_env()?, TIMEOUT)
}

fn default_sink_at(socket_path: &Path, timeout: Duration) -> Option<ServerSink> {
    let socket = connect(socket_path, Instant::now() + timeout)?;
    // Shutting the socket down ends a handshake or reply wait that timed out,
    // and the client's reactor thread, which otherwise outlives the client
    // until the connection closes.
    let control = socket.try_clone().ok()?;
    let cookie = pulseaudio::cookie_path_from_env().and_then(|path| std::fs::read(path).ok());
    let sink = query(socket, cookie, timeout);
    let _ = control.shutdown(Shutdown::Both);
    sink
}

/// Connects without blocking: a blocking connect to a server that stopped
/// accepting waits for as long as its listen backlog stays full.
fn connect(socket_path: &Path, deadline: Instant) -> Option<UnixStream> {
    loop {
        match mio::net::UnixStream::connect(socket_path) {
            Ok(socket) => {
                let socket = UnixStream::from(socket);
                // The client's handshake expects a blocking socket.
                socket.set_nonblocking(false).ok()?;
                return Some(socket);
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock && Instant::now() < deadline => {
                std::thread::sleep(CONNECT_RETRY);
            }
            Err(_) => return None,
        }
    }
}

fn query(socket: UnixStream, cookie: Option<Vec<u8>>, timeout: Duration) -> Option<ServerSink> {
    let (sender, receiver) = mpsc::sync_channel(1);
    // Neither the handshake nor the reply has a timeout of its own, so both
    // run here and the caller's shutdown ends them after a timeout.
    std::thread::Builder::new()
        .name("audio-layout".into())
        .spawn(move || {
            let sink = Client::new_unix(c"jinnxd", socket, cookie).and_then(|client| {
                futures::executor::block_on(
                    client.sink_info_by_name(protocol::DEFAULT_SINK.to_owned()),
                )
            });
            let _ = sender.send(sink.map(|sink| u32::from(sink.sample_spec.channels)));
        })
        .ok()?;
    match receiver.recv_timeout(timeout).ok()? {
        Ok(0) => None,
        Ok(channels) => Some(ServerSink::Channels(channels)),
        // No default sink: a failed query, which the layout rule takes as
        // surround.
        Err(ClientError::ServerError(protocol::PulseError::NoEntity)) => Some(ServerSink::Missing),
        Err(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::io::{BufReader, Read, Write};
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::thread::JoinHandle;

    const TEST_TIMEOUT: Duration = Duration::from_millis(300);

    /// How the fake server treats the client.
    #[derive(Clone, Copy)]
    enum Server {
        /// Accepts the connection and never answers.
        Silent,
        /// Completes the handshake and never answers the sink query.
        NoReply,
        /// Rejects the sink query, as a server without a default sink does.
        NoSink,
        /// Answers the sink query with a corrupted sink description.
        Malformed,
        /// Answers with a default sink of this many channels.
        Sink(u8),
    }

    fn socket_path() -> PathBuf {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "jinnxd-pulse-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&path);
        path
    }

    struct FakeServer {
        path: PathBuf,
        thread: JoinHandle<Option<CString>>,
    }

    impl FakeServer {
        fn start(behaviour: Server) -> Self {
            let path = socket_path();
            let listener = UnixListener::bind(&path).unwrap();
            let thread = std::thread::spawn(move || serve(listener, behaviour));
            Self { path, thread }
        }

        /// Waits for the client to close its connection and returns the sink
        /// name it asked for.
        fn finish(self) -> Option<CString> {
            let requested = self.thread.join().unwrap();
            let _ = std::fs::remove_file(&self.path);
            requested
        }
    }

    fn sink(channels: u8) -> protocol::SinkInfo {
        let mut sink = protocol::SinkInfo::new_dummy(0);
        // The channel map keeps the dummy's two entries: only the sample
        // specification's channel count is read.
        sink.sample_spec.channels = channels;
        sink
    }

    fn serve(listener: UnixListener, behaviour: Server) -> Option<CString> {
        let (socket, _) = listener.accept().unwrap();
        // Fails the test instead of hanging if the client leaves the
        // connection open.
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut writer = socket.try_clone().unwrap();
        let mut reader = BufReader::new(socket);
        let mut version = protocol::MAX_VERSION;
        let mut requested = None;
        if !matches!(behaviour, Server::Silent) {
            while let Ok((seq, command)) = protocol::read_command_message(&mut reader, version) {
                match command {
                    protocol::Command::Auth(auth) => {
                        version = version.min(auth.version);
                        let reply = protocol::AuthReply {
                            version,
                            ..Default::default()
                        };
                        protocol::write_reply_message(&mut writer, seq, &reply, version).unwrap();
                    }
                    protocol::Command::SetClientName(_) => {
                        let reply = protocol::SetClientNameReply { client_id: 1 };
                        protocol::write_reply_message(&mut writer, seq, &reply, version).unwrap();
                    }
                    protocol::Command::GetSinkInfo(query) => {
                        requested = query.name;
                        match behaviour {
                            Server::Sink(channels) => {
                                protocol::write_reply_message(
                                    &mut writer,
                                    seq,
                                    &sink(channels),
                                    version,
                                )
                                .unwrap();
                            }
                            Server::Malformed => {
                                let mut reply = Vec::new();
                                protocol::write_reply_message(&mut reply, seq, &sink(6), version)
                                    .unwrap();
                                // Keep the descriptor, reply tag and sequence
                                // number; corrupt the sink description.
                                reply[30..].fill(0xFF);
                                writer.write_all(&reply).unwrap();
                            }
                            Server::NoSink => {
                                protocol::write_error(
                                    &mut writer,
                                    seq,
                                    &protocol::PulseError::NoEntity,
                                )
                                .unwrap();
                            }
                            Server::NoReply | Server::Silent => {}
                        }
                    }
                    other => panic!("unexpected command {:?}", other.tag()),
                }
            }
        }
        // Drain until the client closes the connection.
        let mut rest = Vec::new();
        reader
            .read_to_end(&mut rest)
            .expect("client closes its connection");
        requested
    }

    fn query_threads() -> usize {
        std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
            .filter(|name| name.trim_end() == "audio-layout")
            .count()
    }

    #[test]
    fn default_sink_channels_come_from_sample_specification() {
        for channels in [2, 6, 8] {
            let server = FakeServer::start(Server::Sink(channels));
            assert_eq!(
                default_sink_at(&server.path, TEST_TIMEOUT),
                Some(ServerSink::Channels(u32::from(channels)))
            );
            assert_eq!(server.finish(), Some(protocol::DEFAULT_SINK.to_owned()));
        }
    }

    #[test]
    fn server_without_a_default_sink_reports_it_missing() {
        let server = FakeServer::start(Server::NoSink);
        assert_eq!(
            default_sink_at(&server.path, TEST_TIMEOUT),
            Some(ServerSink::Missing)
        );
        server.finish();
    }

    #[test]
    fn failed_queries_report_nothing_and_close_the_connection() {
        for behaviour in [
            Server::Sink(0),
            Server::Malformed,
            Server::NoReply,
            Server::Silent,
        ] {
            let server = FakeServer::start(behaviour);
            let started = Instant::now();
            assert_eq!(default_sink_at(&server.path, TEST_TIMEOUT), None);
            assert!(started.elapsed() < TEST_TIMEOUT * 2);
            server.finish();
        }
        // The query thread waits on the client's reactor; it ends only when
        // the shutdown also ends the reactor.
        let deadline = Instant::now() + Duration::from_secs(5);
        while query_threads() != 0 {
            assert!(Instant::now() < deadline, "query thread outlived its query");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn full_listen_backlog_bounds_the_connection() {
        use socket2::{Domain, SockAddr, Socket, Type};
        let path = socket_path();
        let listener = Socket::new(Domain::UNIX, Type::STREAM, None).unwrap();
        listener.bind(&SockAddr::unix(&path).unwrap()).unwrap();
        listener.listen(0).unwrap();
        // The server never accepts; fill its backlog.
        let mut pending = Vec::new();
        while let Ok(socket) = mio::net::UnixStream::connect(&path) {
            pending.push(socket);
            assert!(pending.len() < 64, "backlog never filled");
        }
        let started = Instant::now();
        assert_eq!(default_sink_at(&path, TEST_TIMEOUT), None);
        let elapsed = started.elapsed();
        assert!(elapsed >= TEST_TIMEOUT && elapsed < TEST_TIMEOUT * 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn missing_server_reports_nothing() {
        assert_eq!(default_sink_at(&socket_path(), TEST_TIMEOUT), None);
    }
}
