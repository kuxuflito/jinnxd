use super::*;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{HostedThread, SvcCall, service_host::SmClient};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::ldn::{MultiplayerMode, proxy::ActiveProxy};
use std::{
    io::{Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream, UdpSocket},
    sync::{Mutex, MutexGuard, PoisonError, Weak, mpsc},
    time::{Duration, Instant},
};

/// The LDN master server port is fixed, so tests that serve it take turns.
static MASTER_PORT: Mutex<()> = Mutex::new(());
fn master_port() -> MutexGuard<'static, ()> {
    MASTER_PORT.lock().unwrap_or_else(PoisonError::into_inner)
}
/// Accepts one connection and closes the listener, giving up after a deadline so
/// a test that fails before connecting does not keep the fixed port bound.
fn accept_once(listener: TcpListener) -> TcpStream {
    listener.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match listener.accept() {
            Ok((socket, _)) => {
                socket.set_nonblocking(false).unwrap();
                return socket;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(Instant::now() < deadline, "no connection");
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("accept: {error}"),
        }
    }
}

fn request(thread: &mut HostedThread, handle: u32, command: u32, data: &[u8]) -> Vec<u8> {
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8]
        .copy_from_slice(&(((32 + data.len()).div_ceil(4) as u32) | (1 << 31)).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[32..36].copy_from_slice(b"SFCI");
    bytes[40..44].copy_from_slice(&command.to_le_bytes());
    bytes[48..48 + data.len()].copy_from_slice(data);
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })
            .unwrap()
            .result,
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    bytes
}

fn prepare_ryu_session(app: &super::tests::Application) -> Session {
    let mut options = app.options();
    options.network.local_wireless.mode = MultiplayerMode::LdnRyu;
    options.network.local_wireless.server = Some("127.0.0.1".into());
    options.network.local_wireless.disable_p2p = true;
    Session::prepare(
        options,
        LaunchRequest::new(&app.path),
        RuntimeProviders::default(),
    )
    .unwrap()
}

#[test]
fn terminal_ldn_fault_closes_connection_at_shutdown() {
    let _port = master_port();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 30456)).unwrap();
    let app = super::tests::Application::new(&[0xd40000e1]);
    let mut session = prepare_ryu_session(&app);
    let (closed, disconnected) = mpsc::channel();
    let peer = std::thread::spawn(move || {
        let mut socket = accept_once(listener);
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        loop {
            let mut header = [0; 12];
            socket.read_exact(&mut header).unwrap();
            let mut payload = vec![0; i32::from_le_bytes(header[8..].try_into().unwrap()) as usize];
            socket.read_exact(&mut payload).unwrap();
            if header[4] == 2 {
                break;
            }
        }
        let mut header = [0; 12];
        header[..4].copy_from_slice(b"RLDN");
        header[4] = 15;
        header[5] = 1;
        header[8..].copy_from_slice(&0x480i32.to_le_bytes());
        let mut packets = header.to_vec();
        packets.extend_from_slice(&[0; 0x480]);
        packets.extend_from_slice(b"bad packet!!");
        socket.write_all(&packets).unwrap();
        let mut buffer = [0; 4096];
        while socket.read(&mut buffer).unwrap() != 0 {}
        closed.send(()).unwrap();
    });
    initialize(&session);
    let (state, failure) = poll_failure(&mut session);
    session.shutdown().unwrap();
    disconnected.recv_timeout(Duration::from_secs(2)).unwrap();
    peer.join().unwrap();
    assert_failure(state, failure, "invalid Ryu packet magic");
}

fn encode(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 12];
    bytes[..4].copy_from_slice(b"RLDN");
    bytes[4] = kind;
    bytes[5] = 1;
    bytes[8..].copy_from_slice(&(payload.len() as i32).to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

fn packet_kind(socket: &mut TcpStream) -> u8 {
    let mut header = [0; 12];
    socket.read_exact(&mut header).unwrap();
    let mut payload = vec![0; i32::from_le_bytes(header[8..].try_into().unwrap()) as usize];
    socket.read_exact(&mut payload).unwrap();
    header[4]
}

/// Reads until the peer closes; a reset also proves the host released the socket.
fn closed(socket: &mut TcpStream) -> std::io::Result<()> {
    socket.set_read_timeout(Some(Duration::from_secs(3)))?;
    let mut buffer = [0; 4096];
    loop {
        match socket.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset => return Ok(()),
            Err(error) => return Err(error),
        }
    }
}

/// Waits for a registered proxy and exercises its transport-owned send path.
fn wait_for_proxy(active: &Weak<ActiveProxy>) {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(socket) = active.upgrade().unwrap().socket(2, 2, 17) {
            socket
                .send_to(b"probe", 0, (Ipv4Addr::new(192, 168, 0, 9), 9).into())
                .unwrap();
            return;
        }
        assert!(Instant::now() < deadline, "proxy was not registered");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn proxy_config(ip: u32) -> [u8; 8] {
    let mut config = [0; 8];
    config[..4].copy_from_slice(&ip.to_le_bytes());
    config[4..].copy_from_slice(&0xffff_0000u32.to_le_bytes());
    config
}

#[test]
fn terminal_fault_releases_external_proxy_at_shutdown() {
    terminal_fault_before_connected_releases_proxies(false);
}

#[test]
fn terminal_fault_releases_master_proxy_at_shutdown() {
    terminal_fault_before_connected_releases_proxies(true);
}

/// The external client exists before Connected, the registered proxy's send path
/// owns its transport client, and a terminal master fault leaves the master
/// unconnected. Session shutdown must still release both sockets and the proxy.
fn terminal_fault_before_connected_releases_proxies(master_proxy: bool) {
    let _port = master_port();
    let master = TcpListener::bind((Ipv4Addr::LOCALHOST, 30456)).unwrap();
    let external = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = external.local_addr().unwrap().port();
    let app = super::tests::Application::new(&[0xd40000e1]);
    let mut session = prepare_ryu_session(&app);
    let (next, step) = mpsc::channel::<()>();
    let master_peer = std::thread::spawn(move || {
        let mut socket = accept_once(master);
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        while packet_kind(&mut socket) != 2 {}
        // A valid external proxy arrives while CreateNetwork still waits for Connected.
        let mut config = [0; 38];
        config[..4].copy_from_slice(&Ipv4Addr::LOCALHOST.octets());
        config[16..20].copy_from_slice(&2i32.to_le_bytes());
        config[20..22].copy_from_slice(&port.to_le_bytes());
        socket.write_all(&encode(4, &config)).unwrap();
        if master_proxy {
            step.recv_timeout(Duration::from_secs(10)).unwrap();
            // Replaces the external client's registered proxy.
            socket
                .write_all(&encode(17, &proxy_config(0xc0a8_0003)))
                .unwrap();
        }
        step.recv_timeout(Duration::from_secs(10)).unwrap();
        socket.write_all(b"bad packet!!").unwrap();
        socket
    });
    let external_peer = std::thread::spawn(move || {
        let mut socket = accept_once(external);
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        assert_eq!(packet_kind(&mut socket), 4);
        socket
            .write_all(&encode(17, &proxy_config(0xc0a8_0002)))
            .unwrap();
        socket
    });
    let active = Arc::downgrade(
        &session
            .composition
            .as_ref()
            .unwrap()
            .services
            .ldn
            .as_ref()
            .unwrap()
            .active_proxy(),
    );
    // CreateNetwork returns after its Connected wait expires.
    initialize(&session);
    let mut external = external_peer.join().unwrap();
    wait_for_proxy(&active);
    if master_proxy {
        next.send(()).unwrap();
    }
    next.send(()).unwrap();
    let mut master = master_peer.join().unwrap();
    let (state, failure) = poll_failure(&mut session);
    session.shutdown().unwrap();
    assert_failure(state, failure, "invalid Ryu packet magic");
    let master_closed = closed(&mut master);
    assert!(master_closed.is_ok(), "master socket: {master_closed:?}");
    let external_closed = closed(&mut external);
    assert!(
        external_closed.is_ok(),
        "external socket: {external_closed:?}"
    );
    assert!(
        active.upgrade().is_none(),
        "active proxy outlived the session"
    );
}

fn initialize(session: &Session) {
    let registry = session.control.registry().unwrap();
    let process = registry
        .lock()
        .unwrap()
        .create_hosted(
            ProcessMemoryInput::hosted_service(b"LDN caller", PreparationOptions::default())
                .unwrap(),
        )
        .unwrap();
    process.start_hosted().unwrap();
    let pid = process.identity().id;
    session
        .composition
        .as_ref()
        .unwrap()
        .programs
        .register(pid, session.launch.clone(), false);
    let thread_id = process.main_thread_id();
    let mut thread = HostedThread::attach(process.clone(), thread_id).unwrap();
    let (finished, completion) = mpsc::channel();
    jinnxd_kernel::spawn_hosted_callback(&registry, pid, "LDN caller".into(), move || {
        let _caller = thread.enter_callback();
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let root = sm.get_service(&mut thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let reply = request(&mut thread, root, 0, &[]);
        let service = Message::decode(&reply)
            .unwrap()
            .move_handles()
            .next()
            .unwrap();
        for (command, data) in [(400, Vec::new()), (200, Vec::new()), (202, vec![0; 152])] {
            let reply = request(&mut thread, service, command, &data);
            let reply = Message::decode(&reply).unwrap();
            assert_eq!(
                &reply.cmif_data(CmifAlignment::MessageStart).unwrap()[8..12],
                &[0; 4]
            );
        }
        finished.send(()).unwrap();
        // Keep the LDN handle alive until session teardown, as a guest would.
        thread.finish()?;
        Ok(())
    })
    .unwrap();
    completion.recv_timeout(Duration::from_secs(10)).unwrap();
}

fn poll_failure(session: &mut Session) -> (SessionState, Option<jinnxd_vulkan::Error>) {
    let deadline = Instant::now() + Duration::from_secs(3);
    let failure = loop {
        if let Err(error) = GuestLifecycle::update(session) {
            break Some(error);
        }
        if Instant::now() >= deadline {
            break None;
        }
        std::thread::yield_now();
    };
    let state = session.control.state();
    (state, failure)
}

fn assert_failure(state: SessionState, failure: Option<jinnxd_vulkan::Error>, expected: &str) {
    assert_eq!(state, SessionState::Failed);
    let failure = failure.unwrap().to_string();
    assert!(failure.contains(expected));
    assert!(failure.contains("Native("));
}

#[cfg(target_os = "linux")]
#[test]
fn terminal_lan_fault_closes_transports_at_shutdown() {
    let app = super::tests::Application::new(&[0xd40000e1]);
    let mut options = app.options();
    options.network.local_wireless.mode = MultiplayerMode::LdnMitm;
    options.network.local_wireless.interface_id = "lo".into();
    let mut session = Session::prepare(
        options,
        LaunchRequest::new(&app.path),
        RuntimeProviders::default(),
    )
    .unwrap();
    initialize(&session);
    let mut socket = TcpStream::connect((Ipv4Addr::LOCALHOST, 11452)).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let remote = UdpSocket::bind((Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    remote
        .send_to(
            &jinnxd_services::network::lan::encode(1, &[7]),
            (Ipv4Addr::LOCALHOST, 11452),
        )
        .unwrap();
    let (state, failure) = poll_failure(&mut session);
    session.shutdown().unwrap();
    assert_eq!(socket.read(&mut [0]).unwrap(), 0);
    assert!(TcpListener::bind((Ipv4Addr::LOCALHOST, 11452)).is_ok());
    assert!(UdpSocket::bind((Ipv4Addr::LOCALHOST, 11452)).is_ok());
    assert_failure(state, failure, "truncated LAN NetworkInfo");
}
