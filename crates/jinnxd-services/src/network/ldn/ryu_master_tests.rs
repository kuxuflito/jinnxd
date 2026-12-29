use super::*;
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};

fn packet(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut header = [0; 12];
    stream.read_exact(&mut header).unwrap();
    assert_eq!(&header[..4], b"RLDN");
    let mut payload = vec![0; i32::from_le_bytes(header[8..].try_into().unwrap()) as usize];
    stream.read_exact(&mut payload).unwrap();
    (header[4], payload)
}
fn wait(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !predicate() {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
}
fn master(
    address: SocketAddr,
    change: NetworkChange,
) -> (Arc<MasterClient>, Arc<RwLock<LocalWirelessConfig>>) {
    let config = Arc::new(RwLock::new(LocalWirelessConfig {
        disable_p2p: true,
        passphrase: Some("first".into()),
        ..Default::default()
    }));
    let master = MasterClient::new(
        address,
        config.clone(),
        Arc::new(Mutex::new([0; 22])),
        Weak::new(),
        Arc::default(),
        change,
    );
    (master, config)
}
#[test]
fn master_scan_refreshes_passphrase_without_socket_reinitialize() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (done, acknowledged) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let (kind, phrase) = packet(&mut stream);
        assert_eq!(kind, 1);
        assert_eq!(&phrase[..6], b"first\0");
        assert_eq!(packet(&mut stream), (0, vec![0; 22]));
        stream.write_all(&encode(0, &[7; 22])).unwrap();
        let (kind, filter) = packet(&mut stream);
        assert_eq!(kind, 10);
        assert_eq!(u64::from_le_bytes(filter[..8].try_into().unwrap()), 42);
        let mut info = NetworkInfo::default();
        info.0[..8].copy_from_slice(&42u64.to_le_bytes());
        info.set_node_count(2);
        let mut bytes = encode(11, &info.0);
        bytes.extend_from_slice(&encode(12, &[]));
        stream.write_all(&bytes).unwrap();
        let (kind, phrase) = packet(&mut stream);
        assert_eq!(kind, 1);
        assert_eq!(&phrase[..127], &[b'x'; 127]);
        assert_eq!(phrase[127], 0);
        assert_eq!(packet(&mut stream).0, 10);
        info.0[..8].copy_from_slice(&43u64.to_le_bytes());
        stream.write_all(&encode(11, &info.0)).unwrap();
        stream.write_all(&encode(12, &[])).unwrap();
        acknowledged.recv_timeout(Duration::from_secs(2)).unwrap();
    });
    let (master, config) = master(
        address,
        Arc::new(|_, _, _| panic!("Scan must not publish a connection")),
    );
    let mut filter = [0; 96];
    filter[..8].copy_from_slice(&42u64.to_le_bytes());
    let games = master.scan(&filter);
    assert_eq!(games.len(), 1);
    assert_eq!(games[0].node_count(), 2);
    assert_eq!(*master.initial.lock().unwrap(), [7; 22]);
    config.write().unwrap().passphrase = Some("x".repeat(140));
    let games = master.scan(&filter);
    assert_eq!(games.len(), 1);
    assert_eq!(u64::from_le_bytes(games[0].0[..8].try_into().unwrap()), 43);
    done.send(()).unwrap();
    master.stop();
    peer.join().unwrap();
}
#[test]
fn master_connect_publishes_dummy_before_confirmed_network() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (done, acknowledged) = mpsc::channel();
    let (dummy, published) = mpsc::channel();
    let (disconnect, received_disconnect) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream).0, 1);
        assert_eq!(packet(&mut stream).0, 0);
        let (kind, request) = packet(&mut stream);
        assert_eq!(kind, 13);
        assert_eq!(request.len(), 1280);
        assert_eq!(
            u64::from_le_bytes(request[128..136].try_into().unwrap()),
            42
        );
        published.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut info = NetworkInfo::default();
        info.0.copy_from_slice(&request[128..]);
        info.set_node_count(3);
        let mut proxy = [0; 8];
        proxy[..4].copy_from_slice(&0xc0a80002u32.to_le_bytes());
        proxy[4..].copy_from_slice(&0xffff0000u32.to_le_bytes());
        stream.write_all(&encode(17, &proxy)).unwrap();
        stream.write_all(&encode(255, &4i32.to_le_bytes())).unwrap();
        stream.write_all(&encode(15, &info.0)).unwrap();
        assert_eq!(packet(&mut stream), (23, b"advertise".to_vec()));
        assert_eq!(packet(&mut stream), (22, vec![3]));
        let (kind, reject) = packet(&mut stream);
        assert_eq!(kind, 8);
        assert_eq!(u32::from_le_bytes(reject[..4].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(reject[4..].try_into().unwrap()), 5);
        stream.write_all(&encode(8, &reject)).unwrap();
        stream.write_all(&encode(255, &9i32.to_le_bytes())).unwrap();
        stream.write_all(&encode(9, &[])).unwrap();
        assert_eq!(packet(&mut stream), (16, vec![0; 4]));
        disconnect.send(()).unwrap();
        acknowledged.recv_timeout(Duration::from_secs(2)).unwrap();
    });
    let changes = Arc::new(Mutex::new(Vec::new()));
    let observed = changes.clone();
    let (master, _) = master(
        address,
        Arc::new(move |info, connected, reason| {
            let is_dummy = connected && info.0[..32] == [0; 32];
            // Record the callback before allowing the peer to respond.
            observed.lock().unwrap().push((info, connected, reason));
            if is_dummy {
                dummy.send(()).unwrap();
            }
        }),
    );
    let mut request = vec![0; 1280];
    request[128..136].copy_from_slice(&42u64.to_le_bytes());
    request[128 + 0x67] = 2;
    assert_eq!(master.connect(&request, false), 4);
    wait(|| changes.lock().unwrap().len() == 2);
    {
        let changes = changes.lock().unwrap();
        assert_eq!(changes[0].0.0[..32], [0; 32]);
        assert_eq!(changes[0].0.node_count(), 2);
        assert_eq!(changes[1].0.0[..8], 42u64.to_le_bytes());
        assert_eq!(changes[1].0.node_count(), 3);
    }
    assert_eq!(
        u32::from_le_bytes(master.proxy_config()[..4].try_into().unwrap()),
        0xc0a80002
    );
    master.advertise(b"advertise");
    master.policy(3);
    assert_eq!(master.reject(7), result(32));
    master.disconnect();
    let changes = changes.lock().unwrap();
    assert!(!changes.last().unwrap().1);
    assert_eq!(changes.last().unwrap().2, 5);
    drop(changes);
    received_disconnect
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    done.send(()).unwrap();
    master.stop();
    peer.join().unwrap();
}

#[test]
fn master_create_sends_version_and_checks_private_advertisement() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (done, acknowledged) = mpsc::channel();
    let (dummy, published) = mpsc::channel();
    let (disconnect, received_disconnect) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream).0, 1);
        assert_eq!(packet(&mut stream).0, 0);
        let (kind, create) = packet(&mut stream);
        assert_eq!(kind, 2);
        assert_eq!(create.len(), 191);
        assert_eq!(&create[148..164], b"fixture-version\0");
        assert_eq!(&create[188..], b"adv");
        published.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut info = NetworkInfo::default();
        info.0[..8].copy_from_slice(&42u64.to_le_bytes());
        info.set_node_count(1);
        stream.write_all(&encode(15, &info.0)).unwrap();
        assert_eq!(packet(&mut stream), (16, vec![0; 4]));
        // The unset private advertise data faults locally. No kind3 request is sent.
        let (kind, private) = packet(&mut stream);
        assert_eq!(kind, 14);
        assert_eq!(private.len(), 192);
        assert_eq!(&private[160..168], &42u64.to_le_bytes());
        stream.write_all(&encode(15, &info.0)).unwrap();
        assert_eq!(packet(&mut stream), (16, vec![0; 4]));
        disconnect.send(()).unwrap();
        acknowledged.recv_timeout(Duration::from_secs(2)).unwrap();
    });
    let changes = Arc::new(Mutex::new(Vec::new()));
    let observed = changes.clone();
    let (master, _) = master(
        address,
        Arc::new(move |info, connected, _| {
            if connected && info.0[..32] == [0; 32] {
                dummy.send(()).unwrap();
            }
            observed.lock().unwrap().push((info, connected));
        }),
    );
    master.version(b"fixture-version\0");
    let mut request = vec![0; 188];
    request[68..74].copy_from_slice(b"player");
    request[116..124].copy_from_slice(&42u64.to_le_bytes());
    request[134] = 8;
    assert!(master.create(request, false, Some(b"adv")).unwrap());
    wait(|| changes.lock().unwrap().len() == 2);
    {
        let changes = changes.lock().unwrap();
        assert_eq!(changes[0].0.0[..32], [0; 32]);
        assert_eq!(changes[0].0.0[0x67], 1);
        assert_eq!(changes[0].0.0[0x26a..0x26c], 3u16.to_le_bytes());
        assert!(
            changes[0].0.0[0x26c..0x26c + 3]
                .iter()
                .all(|&byte| byte == 0)
        );
        assert_eq!(&changes[0].0.node(0)[12..18], b"player");
        assert_eq!(changes[1].0.0[..8], 42u64.to_le_bytes());
    }
    master.disconnect();
    assert!(matches!(
        master.create(vec![0; 316], true, None),
        Err(ServiceFault::Native(_))
    ));
    let before_private = changes.lock().unwrap().len();
    let mut request = vec![0; 192];
    request[160..168].copy_from_slice(&42u64.to_le_bytes());
    assert_eq!(master.connect(&request, true), 0);
    wait(|| changes.lock().unwrap().len() == before_private + 1);
    master.disconnect();
    received_disconnect
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    done.send(()).unwrap();
    master.stop();
    peer.join().unwrap();
}

#[test]
fn master_idle_timeout_allows_reentrant_stop() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream).0, 1);
        assert_eq!(packet(&mut stream).0, 0);
        assert_eq!(packet(&mut stream).0, 10);
        // The protocol accepts Connected even while Scan's idle timer is active.
        stream
            .write_all(&encode(15, &NetworkInfo::default().0))
            .unwrap();
        stream.write_all(&encode(12, &[])).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(8)))
            .unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    });
    let slot = Arc::new(Mutex::new(Weak::<MasterClient>::new()));
    let callback_slot = slot.clone();
    let (stopped, stop_received) = mpsc::channel();
    let (master, _) = master(
        address,
        Arc::new(move |_, connected, _| {
            if !connected {
                callback_slot.lock().unwrap().upgrade().unwrap().stop();
                stopped.send(()).unwrap();
            }
        }),
    );
    *slot.lock().unwrap() = Arc::downgrade(&master);
    assert!(master.scan(&[0; 96]).is_empty());
    stop_received.recv_timeout(Duration::from_secs(8)).unwrap();
    assert!(!master.link.is_connected());
    assert!(!master.state.lock().unwrap().network_connected);
    peer.join().unwrap();
}

#[test]
fn master_ping_echo_survives_coalesced_receive_fault() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (release, held) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream).0, 1);
        assert_eq!(packet(&mut stream).0, 0);
        assert_eq!(packet(&mut stream).0, 10);
        let mut bytes = encode(254, &[0, 0]);
        bytes.extend_from_slice(&encode(20, &[0; 19]));
        stream.write_all(&bytes).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(400)))
            .unwrap();
        let mut echo = [0; 14];
        let result = stream.read_exact(&mut echo).map(|()| echo);
        held.recv_timeout(Duration::from_secs(2)).unwrap();
        result
    });
    let (master, _) = master(address, Arc::new(|_, _, _| panic!("no network change")));
    assert!(master.scan(&[0; 96]).is_empty());
    wait(|| master.faults.0.lock().unwrap().is_some());
    assert!(matches!(
        &*master.faults.take().unwrap(),
        ServiceFault::Native(_)
    ));
    assert!(master.link.is_connected());
    release.send(()).unwrap();
    let echo = peer.join().unwrap();
    master.stop();
    assert_eq!(echo.unwrap().to_vec(), encode(254, &[0, 0]));
}

#[test]
fn master_send_progresses_while_notification_is_held() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (entered, callback_entered) = mpsc::channel();
    let (release, held) = mpsc::channel();
    let held = Arc::new(Mutex::new(held));
    let (sent, observed) = mpsc::channel();
    let (finish, finished) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream).0, 1);
        assert_eq!(packet(&mut stream).0, 0);
        stream
            .write_all(&encode(15, &NetworkInfo::default().0))
            .unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(400)))
            .unwrap();
        let mut policy = [0; 13];
        sent.send(stream.read_exact(&mut policy).map(|()| policy))
            .unwrap();
        finished.recv_timeout(Duration::from_secs(2)).unwrap();
    });
    let (master, _) = master(
        address,
        Arc::new(move |_, connected, _| {
            if connected {
                entered.send(()).unwrap();
                held.lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap();
            }
        }),
    );
    assert!(master.ensure());
    callback_entered
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    master.policy(3);
    let policy = observed.recv_timeout(Duration::from_secs(2)).unwrap();
    release.send(()).unwrap();
    finish.send(()).unwrap();
    peer.join().unwrap();
    master.stop();
    assert_eq!(policy.unwrap().to_vec(), encode(22, &[3]));
}
