use super::*;

struct Client(Arc<LanClient>);
impl std::ops::Deref for Client {
    type Target = Arc<LanClient>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl Drop for Client {
    fn drop(&mut self) {
        self.0.disconnect_and_stop().unwrap();
        self.0.dispose().unwrap();
    }
}
fn client(local: Ipv4Addr, port: u16) -> (Client, mpsc::Receiver<NetworkInfo>) {
    let (send, receive) = mpsc::channel();
    let callback: NetworkChange = Arc::new(move |info, connected, reason| {
        assert!(connected);
        assert_eq!(reason, 0);
        let _ = send.send(info);
    });
    let client = LanClient::bind(
        local,
        Ipv4Addr::new(255, 0, 0, 0),
        port,
        callback,
        Arc::new(HostFaultSlot::default()),
    )
    .unwrap();
    (Client(client), receive)
}
#[cfg(target_os = "linux")]
fn reserve_sockets(address: Ipv4Addr, port: u16) -> io::Result<(Socket, Socket)> {
    let tcp = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP))?;
    tcp.bind(&SocketAddr::from((address, port)).into())?;
    let endpoint = tcp.local_addr()?;
    let udp = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    udp.bind(&endpoint)?;
    Ok((tcp, udp))
}
#[cfg(target_os = "linux")]
fn reserve_ephemeral_sockets(address: Ipv4Addr) -> (Socket, Socket) {
    const ATTEMPTS: usize = 128;
    for _ in 0..ATTEMPTS {
        match reserve_sockets(address, 0) {
            Ok(sockets) => return sockets,
            // TCP's ephemeral allocator does not check the UDP port namespace.
            Err(error) if error.kind() == io::ErrorKind::AddrInUse => {}
            Err(error) => panic!("reserving fixture sockets: {error}"),
        }
    }
    panic!("no common TCP/UDP fixture port after {ATTEMPTS} reservations");
}
#[cfg(target_os = "linux")]
fn reserve_port() -> ((Socket, Socket), u16) {
    let (tcp, udp) = reserve_ephemeral_sockets(Ipv4Addr::UNSPECIFIED);
    let port = tcp.local_addr().unwrap().as_socket().unwrap().port();
    // Wildcard guards exclude non-reusing fixture reservations and source binds.
    // Reuse lets the client's specific endpoints bind while both guards stay owned.
    tcp.set_reuse_address(true).unwrap();
    udp.set_reuse_address(true).unwrap();
    ((tcp, udp), port)
}
#[cfg(not(target_os = "linux"))]
fn reserve_port() -> (TcpListener, u16) {
    let reservation = TcpListener::bind((Ipv4Addr::new(127, 0, 0, 100), 0)).unwrap();
    let port = reservation.local_addr().unwrap().port();
    (reservation, port)
}
fn user(name: &[u8]) -> [u8; 48] {
    let mut user = [0; 48];
    user[..name.len()].copy_from_slice(name);
    user
}
fn create(client: &Client, receive: &mpsc::Receiver<NetworkInfo>) -> NetworkInfo {
    let mut config = [0; 32];
    config[..8].copy_from_slice(&0x1122334455667788u64.to_le_bytes());
    config[10..12].copy_from_slice(&0x4567u16.to_le_bytes());
    config[18] = 1;
    config[20..22].copy_from_slice(&0x1234u16.to_le_bytes());
    let mut security = [0; 68];
    security[..2].copy_from_slice(&2u16.to_le_bytes());
    assert!(
        client
            .create_network(&security, &user(b"Host"), &config)
            .unwrap()
    );
    receive.recv_timeout(Duration::from_secs(2)).unwrap()
}
fn raw_tcp(address: Ipv4Addr, port: u16) -> TcpStream {
    let socket = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap();
    socket
        .bind(&SocketAddr::from((Ipv4Addr::new(127, 0, 0, 3), 0)).into())
        .unwrap();
    socket
        .connect(&SocketAddr::from((address, port)).into())
        .unwrap();
    let stream = TcpStream::from(socket);
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
}
fn raw_tcp_and_udp(address: Ipv4Addr, port: u16) -> (TcpStream, UdpSocket) {
    #[cfg(target_os = "linux")]
    {
        let (tcp, udp) = reserve_ephemeral_sockets(Ipv4Addr::new(127, 0, 0, 3));
        tcp.connect(&SocketAddr::from((address, port)).into())
            .unwrap();
        let stream = TcpStream::from(tcp);
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        (stream, udp.into())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let stream = raw_tcp(address, port);
        let udp = UdpSocket::bind(stream.local_addr().unwrap()).unwrap();
        (stream, udp)
    }
}
fn packet(stream: &mut TcpStream, decoder: &mut Decoder) -> Packet {
    let mut bytes = [0; 4096];
    loop {
        let count = stream.read(&mut bytes).unwrap();
        assert!(count > 0);
        let mut packets = decoder.read(&bytes[..count]).unwrap();
        if !packets.is_empty() {
            assert_eq!(packets.len(), 1);
            return packets.remove(0);
        }
    }
}
fn sync(stream: &mut TcpStream, decoder: &mut Decoder) -> NetworkInfo {
    let packet = packet(stream, decoder);
    assert_eq!(packet.kind, 3);
    NetworkInfo(packet.data.try_into().unwrap())
}
fn udp() -> UdpSocket {
    let socket = UdpSocket::bind((Ipv4Addr::new(127, 0, 0, 3), 0)).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_millis(150)))
        .unwrap();
    socket
}
fn udp_packet(socket: &UdpSocket) -> Packet {
    let mut bytes = [0; 4096];
    let (count, _) = socket.recv_from(&mut bytes).unwrap();
    let mut packets = Decoder::default().read(&bytes[..count]).unwrap();
    assert_eq!(packets.len(), 1);
    packets.remove(0)
}
fn drain(socket: &UdpSocket) {
    let mut bytes = [0; 4096];
    while socket.recv_from(&mut bytes).is_ok() {}
}
fn wait(mut condition: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(2);
    while !condition() {
        assert!(Instant::now() < end, "worker did not publish outcome");
        thread::sleep(Duration::from_millis(2));
    }
}

#[cfg(target_os = "linux")]
#[test]
fn port_guards_reject_collisions_and_preserve_client_io() {
    let address = Ipv4Addr::new(127, 0, 0, 2);
    let tcp = TcpListener::bind((address, 0)).unwrap();
    let occupied_tcp = tcp.local_addr().unwrap().port();
    assert!(matches!(
        reserve_sockets(Ipv4Addr::UNSPECIFIED, occupied_tcp),
        Err(error) if error.kind() == io::ErrorKind::AddrInUse
    ));
    let (udp_tcp, udp) = reserve_ephemeral_sockets(address);
    let udp = UdpSocket::from(udp);
    let occupied_udp = udp.local_addr().unwrap().port();
    drop(udp_tcp);
    assert!(matches!(
        reserve_sockets(Ipv4Addr::UNSPECIFIED, occupied_udp),
        Err(error) if error.kind() == io::ErrorKind::AddrInUse
    ));
    let (_reservation, port) = reserve_port();
    assert_ne!(port, occupied_tcp);
    assert_ne!(port, occupied_udp);
    for local in [address, Ipv4Addr::new(127, 0, 0, 3)] {
        let socket = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap();
        assert!(matches!(
            socket.bind(&SocketAddr::from((local, port)).into()),
            Err(error) if error.kind() == io::ErrorKind::AddrInUse
        ));
    }
    assert!(UdpSocket::bind((address, port)).is_err());
    let (client, receive) = client(address, port);
    let info = create(&client, &receive);
    let (mut remote, datagram) = raw_tcp_and_udp(address, port);
    assert_eq!(remote.local_addr().unwrap(), datagram.local_addr().unwrap());
    remote
        .write_all(&encode(2, &node(address, &user(b"Station"), 1)))
        .unwrap();
    assert_eq!(sync(&mut remote, &mut Decoder::default()).node_count(), 2);
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    datagram
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    datagram.send_to(&encode(0, &[]), (address, port)).unwrap();
    let discovered = NetworkInfo(udp_packet(&datagram).data.try_into().unwrap());
    assert_eq!(discovered.node(0), info.node(0));
    assert_eq!(discovered.node_count(), 2);
}

#[test]
fn lan_host_nodes_advertise_disconnect_and_reuse() {
    let (_reservation, port) = reserve_port();
    let address = Ipv4Addr::new(127, 0, 0, 2);
    let (client, receive) = client(address, port);
    let info = create(&client, &receive);
    assert_eq!(&info.0[MAC..MAC + 6], &[2, 0, 127, 0, 0, 2]);
    assert_eq!(info.node_count(), 1);
    assert_eq!(&info.node(0)[..4], &0x7f000002u32.to_le_bytes());
    assert_eq!(&info.node(0)[12..17], b"Host\0");
    assert_eq!(&info.node(0)[46..48], &0x1234u16.to_le_bytes());
    assert_eq!(&info.0[CHANNEL..CHANNEL + 2], &6u16.to_le_bytes());
    assert_eq!(info.0[NODE_MAX], 1);
    assert_eq!(
        &info.0[SECURITY_MODE..SECURITY_MODE + 2],
        &2u16.to_le_bytes()
    );
    assert_eq!(info.0[SSID], 32);
    assert_eq!(info.0[SSID + 33], 0);
    assert_ne!(&info.0[16..32], &[0; 16]);
    let mut remote = raw_tcp(address, port);
    let mut requested = node(Ipv4Addr::new(10, 1, 2, 3), &user(b"Station"), 9);
    requested[10] = 77;
    requested[11] = 0;
    let wire = encode(2, &requested);
    remote.write_all(&wire[..5]).unwrap();
    remote.write_all(&wire[5..]).unwrap();
    let mut decoder = Decoder::default();
    let info = sync(&mut remote, &mut decoder);
    assert_eq!(info.node_count(), 2); // Configured maximum does not reject the station.
    requested[10] = 1;
    requested[11] = 1;
    assert_eq!(info.node(1), &requested);
    assert_eq!(receive.recv_timeout(Duration::from_secs(2)).unwrap(), info);
    client.set_advertise(b"ABC").unwrap();
    let _ = sync(&mut remote, &mut decoder);
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    client.set_advertise(b"D").unwrap();
    let info = sync(&mut remote, &mut decoder);
    assert_eq!(&info.0[ADVERTISE..ADVERTISE + 3], b"DBC");
    assert_eq!(
        &info.0[ADVERTISE_SIZE..ADVERTISE_SIZE + 2],
        &1u16.to_le_bytes()
    );
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    client.set_advertise(&[5; 385]).unwrap();
    assert!(receive.recv_timeout(Duration::from_millis(50)).is_err());
    remote.shutdown(Shutdown::Both).unwrap();
    let info = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(info.node_count(), 1);
    assert_eq!(info.node(1), &[0; 64]);
    let mut next = raw_tcp(address, port);
    next.write_all(&encode(2, &requested)).unwrap();
    assert_eq!(sync(&mut next, &mut Decoder::default()).node(1)[10], 1);
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    client.destroy_network().unwrap();
    let info = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(info.node_count(), 1);
    assert_eq!(next.read(&mut [0; 1]).unwrap(), 0);
    // Destruction retains UDP discovery and recreation does not reset the node count.
    let info = create(&client, &receive);
    assert_eq!(info.node_count(), 2);
}

#[test]
fn lan_station_sync_and_disposal_keep_change_events_accurate() {
    let listener = TcpListener::bind((Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let (client, receive) = client(Ipv4Addr::new(127, 0, 0, 3), port);
    let mut info = NetworkInfo::default();
    info.set_node_count(1);
    *info.node_mut(0) = node(Ipv4Addr::new(127, 0, 0, 2), &user(b"Host"), 1);
    let sender = client.0.clone();
    let request = info.clone();
    let task = thread::spawn(move || sender.connect(&request, &user(b"Station"), 0x12345678));
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let request = packet(&mut peer, &mut Decoder::default());
    assert_eq!(request.kind, 2);
    assert_eq!(&request.data[..4], &0x7f000003u32.to_le_bytes());
    assert_eq!(&request.data[46..48], &0x5678u16.to_le_bytes());
    assert_eq!(&request.data[12..20], b"Station\0");
    let wire = encode(3, &info.0);
    peer.write_all(&wire[..7]).unwrap();
    peer.write_all(&wire[7..]).unwrap();
    assert_eq!(task.join().unwrap().unwrap(), 0);
    assert_eq!(receive.recv_timeout(Duration::from_secs(2)).unwrap(), info);
    peer.write_all(&wire).unwrap();
    assert!(receive.recv_timeout(Duration::from_millis(80)).is_err());
    client.dispose().unwrap();
    assert_eq!(peer.read(&mut [0; 1]).unwrap(), 0);
    assert!(receive.recv_timeout(Duration::from_millis(50)).is_err());
}

#[test]
fn lan_connect_refusal_and_timeout_keep_results_and_lifetime() {
    let (_reservation, port) = reserve_port();
    let address = Ipv4Addr::new(127, 0, 0, 2);
    let (client, receive) = client(address, port);
    create(&client, &receive);
    assert_eq!(
        client
            .connect(&NetworkInfo::default(), &user(b"X"), 0)
            .unwrap(),
        -1
    );
    let mut peer = raw_tcp(address, port);
    peer.write_all(&encode(2, &node(address, &user(b"Y"), 0)))
        .unwrap();
    assert_eq!(sync(&mut peer, &mut Decoder::default()).node_count(), 2);
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    client.destroy_network().unwrap();
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    let mut info = NetworkInfo::default();
    info.set_node_count(1);
    *info.node_mut(0) = node(address, &user(b"Host"), 0);
    assert_eq!(client.connect(&info, &user(b"X"), 0).unwrap(), 5);
    let listener = TcpListener::bind((address, port)).unwrap();
    let request = info.clone();
    let owner = client.0.clone();
    let task = thread::spawn(move || owner.connect(&request, &user(b"X"), 0));
    let (mut socket, _) = listener.accept().unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_eq!(packet(&mut socket, &mut Decoder::default()).kind, 2);
    assert_eq!(task.join().unwrap().unwrap(), 7);
    let state = client.state.lock().unwrap();
    let Some(TcpOwner::Client(owner)) = &state.tcp else {
        panic!()
    };
    assert!(
        owner
            .lock()
            .unwrap()
            .peer
            .as_ref()
            .unwrap()
            .connected
            .load(Ordering::Acquire)
    );
    drop(state);
    client.disconnect_and_stop().unwrap();
    assert_eq!(socket.read(&mut [0; 1]).unwrap(), 0);
}

#[test]
fn lan_tcp_start_escapes_but_partial_udp_failure_is_caught() {
    let listener = TcpListener::bind((Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let (client, _receive) = client(Ipv4Addr::new(127, 0, 0, 2), port);
    assert!(matches!(
        client.create_network(&[0; 68], &[0; 48], &[0; 32]),
        Err(ServiceFault::Native(_))
    ));
    // Local bind fails after Linux's broadcast socket was constructed.
    let (reservation, port) = reserve_port();
    let callback = Arc::new(|_, _, _| {});
    let partial = Client(
        LanClient::bind(
            Ipv4Addr::new(192, 0, 2, 1),
            Ipv4Addr::UNSPECIFIED,
            port,
            callback,
            Arc::new(HostFaultSlot::default()),
        )
        .unwrap(),
    );
    assert!(!partial.state.lock().unwrap().initialized);
    assert!(matches!(
        partial.scan(0, &[0; 96]),
        Err(ServiceFault::Native(_))
    ));
    drop(reservation);
    if cfg!(target_os = "linux") {
        assert!(partial.state.lock().unwrap().broadcast_udp.is_some());
        partial.dispose().unwrap();
        assert!(UdpSocket::bind((Ipv4Addr::BROADCAST, port)).is_err());
        partial.disconnect_and_stop().unwrap();
        assert!(UdpSocket::bind((Ipv4Addr::BROADCAST, port)).is_ok());
    }
}

#[test]
fn lan_discovery_recovers_headers_and_keeps_compression_prefix() {
    let (_reservation, port) = reserve_port();
    let address = Ipv4Addr::new(127, 0, 0, 2);
    let (client, receive) = client(address, port);
    let info = create(&client, &receive);
    let remote = udp();
    let target = SocketAddr::from((address, port));
    remote.send_to(&[0; 12], target).unwrap();
    remote.send_to(&encode(0, &[]), target).unwrap();
    let response = udp_packet(&remote);
    assert_eq!(response.kind, 1);
    assert_eq!(response.data, info.0);
    drain(&remote);
    let mut oversized = encode(0, &[]);
    oversized[6..8].copy_from_slice(&2048u16.to_le_bytes());
    remote.send_to(&oversized, target).unwrap();
    remote.send_to(&encode(0, &[]), target).unwrap();
    assert_eq!(udp_packet(&remote).data, info.0);
    drain(&remote);
    let mut broken = encode(0, &[]);
    broken[5] = 1;
    broken[6..8].copy_from_slice(&1u16.to_le_bytes());
    broken[8..10].copy_from_slice(&1u16.to_le_bytes());
    broken.push(0);
    let mut wire = encode(0, &[]);
    wire.extend(broken);
    remote.send_to(&wire, target).unwrap();
    assert_eq!(udp_packet(&remote).data, info.0);
    drain(&remote);
    remote.send_to(&encode(0, &[]), target).unwrap();
    assert!(remote.recv_from(&mut [0; 4096]).is_err());
    let endpoint = client.state.lock().unwrap().udp.clone().unwrap();
    assert!(!endpoint.stopped.load(Ordering::Acquire));
    assert!(endpoint.terminal.lock().unwrap().is_none());
}

#[test]
fn lan_bad_tcp_record_keeps_prefix_without_disconnect() {
    let (_reservation, port) = reserve_port();
    let address = Ipv4Addr::new(127, 0, 0, 2);
    let (client, receive) = client(address, port);
    create(&client, &receive);
    let mut remote = raw_tcp(address, port);
    let mut wire = encode(2, &node(address, &user(b"Station"), 1));
    wire.extend(encode(3, &[1]));
    remote.write_all(&wire).unwrap();
    assert_eq!(sync(&mut remote, &mut Decoder::default()).node_count(), 2);
    assert_eq!(
        receive
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .node_count(),
        2
    );
    let peer = client.state.lock().unwrap().stations[0].clone();
    wait(|| peer.terminal.lock().unwrap().is_some());
    let outcome = peer.terminal.lock().unwrap();
    let fault = outcome.as_ref().unwrap().as_ref().unwrap_err();
    assert!(matches!(fault.as_ref(), ServiceFault::Native(_)));
    assert!(Arc::ptr_eq(
        fault,
        client.host_fault.0.lock().unwrap().as_ref().unwrap()
    ));
    drop(outcome);
    assert!(peer.connected.load(Ordering::Acquire));
    client.set_advertise(b"still usable").unwrap();
    assert_eq!(
        &sync(&mut remote, &mut Decoder::default()).0[ADVERTISE..ADVERTISE + 12],
        b"still usable"
    );
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    // Further receive processing stops, while the socket and sender remain owned.
    remote
        .write_all(&encode(2, &node(address, &user(b"Ignored"), 2)))
        .unwrap();
    assert!(receive.recv_timeout(Duration::from_millis(80)).is_err());
    assert_eq!(client.state.lock().unwrap().info.node_count(), 2);
}

#[test]
fn lan_bad_udp_record_keeps_prior_discovery_reply() {
    let (_reservation, port) = reserve_port();
    let address = Ipv4Addr::new(127, 0, 0, 2);
    let (client, receive) = client(address, port);
    let info = create(&client, &receive);
    let remote = udp();
    let target = SocketAddr::from((address, port));
    let mut wire = encode(0, &[]);
    wire.extend(encode(1, &[7]));
    remote.send_to(&wire, target).unwrap();
    assert_eq!(udp_packet(&remote).data, info.0);
    drain(&remote);
    let endpoint = client.state.lock().unwrap().udp.clone().unwrap();
    wait(|| endpoint.terminal.lock().unwrap().is_some());
    let outcome = endpoint.terminal.lock().unwrap();
    let fault = outcome.as_ref().unwrap().as_ref().unwrap_err();
    assert!(matches!(fault.as_ref(), ServiceFault::Native(_)));
    assert!(Arc::ptr_eq(
        fault,
        client.host_fault.0.lock().unwrap().as_ref().unwrap()
    ));
    drop(outcome);
    assert!(!endpoint.stopped.load(Ordering::Acquire));
    remote.send_to(&encode(0, &[]), target).unwrap();
    assert!(remote.recv_from(&mut [0; 4096]).is_err());
    assert!(client.state.lock().unwrap().tcp.is_some());
}

fn broadcast_receiver(port: u16) -> UdpSocket {
    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP)).unwrap();
    socket.set_reuse_address(true).unwrap();
    socket.set_broadcast(true).unwrap();
    socket
        .bind(&SocketAddr::from((Ipv4Addr::new(127, 255, 255, 255), port)).into())
        .unwrap();
    let socket = UdpSocket::from(socket);
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    socket
}
fn response(mac: u8, name: &[u8]) -> NetworkInfo {
    let mut info = NetworkInfo::default();
    info.0[MAC..MAC + 6].copy_from_slice(&[2, 0, 0, 0, 0, mac]);
    info.set_node_count(1);
    *info.node_mut(0) = node(Ipv4Addr::new(127, 0, 0, 2), &user(name), 1);
    info.0[SSID] = 32;
    info.0[SSID + 1..SSID + 33].fill(mac);
    info.0[0x4b] = 2;
    info.0[..8].copy_from_slice(&42u64.to_le_bytes());
    info.0[10..12].copy_from_slice(&7u16.to_le_bytes());
    info.0[16..32].fill(mac);
    info
}
#[test]
fn lan_scan_broadcasts_and_refreshes_cached_mac() {
    let (_reservation, port) = reserve_port();
    let local = Ipv4Addr::new(127, 0, 0, 3);
    let broadcast = broadcast_receiver(port);
    let (client, _receive) = client(local, port);
    let first = response(1, b"Host");
    let mut replaced = first.clone();
    replaced.node_mut(0)[12..17].copy_from_slice(b"New!\0");
    let silent = response(2, b"");
    let server = thread::spawn(move || {
        let send = UdpSocket::bind((Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
        let mut bytes = [0; 4096];
        for scan in 0..4 {
            let (count, endpoint) = broadcast.recv_from(&mut bytes).unwrap();
            assert_eq!(endpoint.ip(), local);
            let decoded = Decoder::default().read(&bytes[..count]).unwrap();
            assert_eq!(decoded[0].kind, 0);
            if scan < 2 {
                let data = if scan == 0 { &first } else { &replaced };
                send.send_to(&encode(1, &data.0), (local, port)).unwrap();
                send.send_to(&encode(1, &silent.0), (local, port)).unwrap();
            }
        }
    });
    let first = client.scan(999, &[0; 96]).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(&first[0].node(0)[12..17], b"Host\0");
    let second = client.scan(0, &[0; 96]).unwrap();
    assert_eq!(second.len(), 1);
    assert_eq!(&second[0].node(0)[12..17], b"New!\0");
    assert_eq!(client.scan(65535, &[0; 96]).unwrap(), second);
    assert!(client.scan(0, &[0; 96]).unwrap().is_empty());
    server.join().unwrap();
}
#[test]
fn lan_scan_keeps_mac_and_ssid_and_checks_after_id_mismatch() {
    let (_reservation, port) = reserve_port();
    let local = Ipv4Addr::new(127, 0, 0, 3);
    let broadcast = broadcast_receiver(port);
    let (client, _receive) = client(local, port);
    let info = response(1, b"Host");
    let transmitted = info.clone();
    let server = thread::spawn(move || {
        let send = UdpSocket::bind((Ipv4Addr::new(127, 0, 0, 2), 0)).unwrap();
        let mut bytes = [0; 4096];
        for _ in 0..3 {
            broadcast.recv_from(&mut bytes).unwrap();
            send.send_to(&encode(1, &transmitted.0), (local, port))
                .unwrap();
        }
    });
    let mut filter = [0; 96];
    filter[0x5c] = 8 | 16;
    filter[42] = 32;
    filter[43..75].fill(99);
    // Different SSID prefixes and MAC bytes match: filtering compares suffixes and ignores MAC.
    assert_eq!(client.scan(1, &filter).unwrap(), vec![info]);
    filter[0x5c] = 1 | 2 | 4 | 32;
    assert!(client.scan(1, &filter).unwrap().is_empty());
    filter[0x5c] = 1 | 16;
    filter[42] = 34;
    assert!(matches!(
        client.scan(1, &filter),
        Err(ServiceFault::Native(_))
    ));
    server.join().unwrap();
}

#[test]
fn lan_udp_connect_matches_session_and_keeps_duplicate_station() {
    let (_reservation, port) = reserve_port();
    let address = Ipv4Addr::new(127, 0, 0, 2);
    let (client, receive) = client(address, port);
    create(&client, &receive);
    let (mut remote, datagram) = raw_tcp_and_udp(address, port);
    let mut decoder = Decoder::default();
    let requested = node(Ipv4Addr::new(127, 0, 0, 3), &user(b"Station"), 1);
    remote.write_all(&encode(2, &requested)).unwrap();
    assert_eq!(sync(&mut remote, &mut decoder).node_count(), 2);
    let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    datagram
        .send_to(&encode(2, &requested), (address, port))
        .unwrap();
    // One session is registered twice, and both registrations use node ID 2.
    let mut bytes = [0; 4096];
    let end = Instant::now() + Duration::from_secs(2);
    let mut packets = Vec::new();
    while packets.len() < 2 {
        assert!(Instant::now() < end);
        let count = remote.read(&mut bytes).unwrap();
        assert!(count > 0);
        packets.extend(decoder.read(&bytes[..count]).unwrap());
    }
    for packet in packets {
        assert_eq!(packet.kind, 3);
        let info = NetworkInfo(packet.data.try_into().unwrap());
        assert_eq!(info.node_count(), 3);
        assert_eq!(info.node(1)[10], 1);
        assert_eq!(info.node(2)[10], 2);
    }
    assert_eq!(
        receive
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .node_count(),
        3
    );
}

mod lifetime_and_receive_boundaries {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn lan_stop_cancels_pending_connect_without_late_peer() {
        let address = Ipv4Addr::new(127, 0, 0, 2);
        let listener = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap();
        listener
            .bind(&SocketAddr::from((address, 0)).into())
            .unwrap();
        listener.listen(0).unwrap();
        let port = listener.local_addr().unwrap().as_socket().unwrap().port();
        let queued = TcpStream::connect((address, port)).unwrap();
        let (client, _receive) = client(Ipv4Addr::new(127, 0, 0, 3), port);
        let mut info = NetworkInfo::default();
        info.set_node_count(1);
        *info.node_mut(0) = node(address, &user(b"Host"), 0);
        let (completed, result) = mpsc::channel();
        let owner = client.0.clone();
        let task = thread::spawn(move || {
            completed
                .send(owner.connect(&info, &user(b"Station"), 0))
                .unwrap()
        });
        wait(|| matches!(client.state.lock().unwrap().tcp, Some(TcpOwner::Client(_))));
        // An occupied accept queue keeps the actual localhost connect pending.
        thread::sleep(Duration::from_millis(30));
        client.disconnect_and_stop().unwrap();
        let early = result.recv_timeout(Duration::from_millis(300));
        drop(listener);
        drop(queued);
        let was_canceled = early.is_ok();
        let finished = match early {
            Ok(value) => value,
            Err(_) => result.recv_timeout(Duration::from_secs(5)).unwrap(),
        };
        task.join().unwrap();
        assert!(
            was_canceled,
            "stop did not cancel the pending native connect"
        );
        assert_eq!(finished.unwrap(), 5);
        assert!(client.state.lock().unwrap().tcp.is_none());
    }

    #[test]
    fn lan_server_send_limit_disposes_but_client_stays_connected() {
        let (_reservation, port) = reserve_port();
        let address = Ipv4Addr::new(127, 0, 0, 2);
        let (client, receive) = client(address, port);
        create(&client, &receive);
        let mut remote = raw_tcp(address, port);
        remote
            .write_all(&encode(2, &node(address, &user(b"Station"), 0)))
            .unwrap();
        let _ = sync(&mut remote, &mut Decoder::default());
        let _ = receive.recv_timeout(Duration::from_secs(2)).unwrap();
        let peer = client.state.lock().unwrap().stations[0].clone();
        assert!(!peer.send(vec![1; 8193]).unwrap());
        let disposed = !peer.connected.load(Ordering::Acquire);
        let removed = client.state.lock().unwrap().info.node_count() == 1;
        client.destroy_network().unwrap();
        assert!(
            disposed,
            "session SendError did not dispose the slow station"
        );
        assert!(removed);
        let listener = TcpListener::bind((address, port)).unwrap();
        let mut info = NetworkInfo::default();
        info.set_node_count(1);
        *info.node_mut(0) = node(address, &user(b"Host"), 0);
        let request = info.clone();
        let owner = client.0.clone();
        let task = thread::spawn(move || owner.connect(&request, &user(b"Station"), 0));
        let (mut remote, _) = listener.accept().unwrap();
        remote
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = packet(&mut remote, &mut Decoder::default());
        remote.write_all(&encode(3, &info.0)).unwrap();
        assert_eq!(task.join().unwrap().unwrap(), 0);
        let state = client.state.lock().unwrap();
        let Some(TcpOwner::Client(owner)) = &state.tcp else {
            panic!()
        };
        let peer = owner.lock().unwrap().peer.clone().unwrap();
        drop(state);
        assert!(!peer.send(vec![1; 8193]).unwrap());
        assert!(peer.connected.load(Ordering::Acquire));
    }
    fn padding(mut count: usize) -> Vec<u8> {
        let mut output = Vec::new();
        while count > 0 {
            let mut size = count.min(2048);
            if count > size && count - size < 12 {
                size -= 12;
            }
            assert!(size >= 12);
            output.extend(0x11451400u32.to_le_bytes());
            output.extend([255, 0]);
            output.extend(((size - 12) as u16).to_le_bytes());
            output.extend([0; 4]);
            output.resize(output.len() + size - 12, 1);
            count -= size;
        }
        output
    }
    #[test]
    fn udp_rearms_old_array_before_growth_then_uses_new_capacity() {
        let (_reservation, port) = reserve_port();
        let address = Ipv4Addr::new(127, 0, 0, 2);
        let (client, receive) = client(address, port);
        let info = create(&client, &receive);
        let remote = udp();
        let mut first = padding(8192 - 12);
        first.extend(encode(0, &[]));
        remote.send_to(&first, (address, port)).unwrap();
        assert_eq!(udp_packet(&remote).data, info.0);
        drain(&remote);
        let mut larger = padding(8192);
        larger.extend(encode(0, &[]));
        larger.extend(padding(4096 - 12));
        remote.send_to(&larger, (address, port)).unwrap();
        let mut ignored = [0; 4096];
        assert!(
            remote.recv_from(&mut ignored).is_err(),
            "the already armed old array was replaced before its completion"
        );
        remote.send_to(&larger, (address, port)).unwrap();
        assert_eq!(udp_packet(&remote).data, info.0);
    }
    #[test]
    fn udp_queued_completion_dispatches_before_deferred_growth() {
        let (_reservation, port) = reserve_port();
        let address = Ipv4Addr::new(127, 0, 0, 2);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let held = gate.clone();
        let (enter, entered) = mpsc::channel();
        let (send, receive) = mpsc::channel();
        let first = response(1, b"First");
        let second = response(2, b"Second");
        let first_callback = first.clone();
        let callback: NetworkChange = Arc::new(move |info, _, _| {
            if info == first_callback {
                enter.send(()).unwrap();
                let (lock, ready) = &*held;
                let _released = ready
                    .wait_while(lock.lock().unwrap(), |released| !*released)
                    .unwrap();
            }
            let _ = send.send(info);
        });
        let client = Client(
            LanClient::bind(
                address,
                Ipv4Addr::new(255, 0, 0, 0),
                port,
                callback,
                Arc::new(HostFaultSlot::default()),
            )
            .unwrap(),
        );
        let remote = udp();
        let mut full = encode(3, &first.0);
        full.extend(padding(8192 - full.len()));
        remote.send_to(&full, (address, port)).unwrap();
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        remote
            .send_to(&encode(3, &second.0), (address, port))
            .unwrap();
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        assert_eq!(receive.recv_timeout(Duration::from_secs(2)).unwrap(), first);
        assert_eq!(
            receive.recv_timeout(Duration::from_secs(2)).unwrap(),
            second,
            "a queued completion was discarded before deferred buffer growth"
        );
        assert_eq!(client.state.lock().unwrap().info, second);
    }
    #[test]
    fn lan_full_tcp_receive_dispatches_prefix_before_disconnect() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let mut remote = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let (_reservation, port) = reserve_port();
        let (client, receive) = client(Ipv4Addr::new(127, 0, 0, 3), port);
        let info = response(1, b"Prefix");
        let mut wire = encode(3, &info.0);
        wire.extend(padding(12288 - wire.len()));
        remote.write_all(&wire).unwrap();
        let mut peek = [0; 12288];
        wait(|| socket.peek(&mut peek).unwrap() == peek.len());
        let peer = TcpPeer::new(&client, socket, None);
        peer.start().unwrap();
        assert_eq!(receive.recv_timeout(Duration::from_secs(2)).unwrap(), info);
        let end = Instant::now() + Duration::from_secs(2);
        while peer.connected.load(Ordering::Acquire) && Instant::now() < end {
            thread::sleep(Duration::from_millis(2));
        }
        let disconnected = !peer.connected.load(Ordering::Acquire);
        peer.stop().unwrap();
        assert!(
            disconnected,
            "a full grown8192 receive buffer did not disconnect"
        );
    }
    #[test]
    fn lan_node_publication_stays_ordered_during_callback() {
        let (_reservation, port) = reserve_port();
        let address = Ipv4Addr::new(127, 0, 0, 2);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let blocked = gate.clone();
        let (enter, entered) = mpsc::channel();
        let (send, receive) = mpsc::channel();
        let callback: NetworkChange = Arc::new(move |info, _, _| {
            if info.node_count() == 3 {
                enter.send(()).unwrap();
                let (lock, ready) = &*blocked;
                let _released = ready
                    .wait_while(lock.lock().unwrap(), |released| !*released)
                    .unwrap();
            }
            let _ = send.send(info);
        });
        let client = Client(
            LanClient::bind(
                address,
                Ipv4Addr::new(255, 0, 0, 0),
                port,
                callback,
                Arc::new(HostFaultSlot::default()),
            )
            .unwrap(),
        );
        create(&client, &receive);
        let mut first = raw_tcp(address, port);
        first
            .write_all(&encode(2, &node(address, &user(b"First"), 0)))
            .unwrap();
        let _ = sync(&mut first, &mut Decoder::default());
        assert_eq!(
            receive
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .node_count(),
            2
        );
        let mut second = raw_tcp(address, port);
        second
            .write_all(&encode(2, &node(address, &user(b"Second"), 0)))
            .unwrap();
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        first.shutdown(Shutdown::Both).unwrap();
        let premature = receive.recv_timeout(Duration::from_millis(80)).ok();
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let next = receive.recv_timeout(Duration::from_secs(2)).unwrap();
        let last = if let Some(info) = premature.clone() {
            info
        } else {
            receive.recv_timeout(Duration::from_secs(2)).unwrap()
        };
        assert!(
            premature.is_none(),
            "disconnect overtook the held join publication"
        );
        assert_eq!(next.node_count(), 3);
        assert_eq!(last.node_count(), 2);
    }
}

mod datagram_completion_boundaries {
    use super::*;
    #[test]
    fn lan_send_completion_error_keeps_acceptance_and_buffer() {
        let (_reservation, port) = reserve_port();
        let address = Ipv4Addr::new(127, 0, 0, 2);
        let (client, _receive) = client(address, port);
        let endpoint = client.state.lock().unwrap().udp.clone().unwrap();
        let failed = encode(0, &[]);
        // Native send-to port zero fails after the asynchronous send is accepted.
        assert!(endpoint.send(&failed, SocketAddr::from((Ipv4Addr::LOCALHOST, 0))));
        wait(|| !endpoint.send_state.lock().unwrap().sending);
        assert_eq!(endpoint.send_state.lock().unwrap().bytes, failed);
        let remote = udp();
        let next = encode(255, &[9]);
        assert!(endpoint.send(&next, remote.local_addr().unwrap()));
        let mut bytes = [0; 4096];
        let (count, _) = remote.recv_from(&mut bytes).unwrap();
        let packets = Decoder::default().read(&bytes[..count]).unwrap();
        assert_eq!(
            packets,
            vec![
                Packet {
                    kind: 0,
                    data: vec![]
                },
                Packet {
                    kind: 255,
                    data: vec![9]
                }
            ]
        );
        wait(|| !endpoint.send_state.lock().unwrap().sending);
        assert!(endpoint.send_state.lock().unwrap().bytes.is_empty());
    }
    #[test]
    fn lan_udp_error_rearms_without_reset_or_disconnect() {
        let (_reservation, port) = reserve_port();
        let address = Ipv4Addr::new(127, 0, 0, 2);
        let (client, receive) = client(address, port);
        let info = create(&client, &receive);
        let endpoint = client.state.lock().unwrap().udp.clone().unwrap();
        let mut decoder = ReceiveState::default();
        let bytes = vec![0; 8192];
        // Windows WSAEMSGSIZE is injected only at the concrete completion consumer;
        // no Windows runtime reproduction is claimed by this native Linux test.
        endpoint
            .received(
                &client,
                &mut decoder,
                &bytes,
                Err(io::Error::from_raw_os_error(10040)),
            )
            .unwrap();
        assert!(!endpoint.stopped.load(Ordering::Acquire));
        assert!(endpoint.terminal.lock().unwrap().is_none());
        let remote = udp();
        remote.send_to(&encode(0, &[]), (address, port)).unwrap();
        assert_eq!(udp_packet(&remote).data, info.0);
    }
}
