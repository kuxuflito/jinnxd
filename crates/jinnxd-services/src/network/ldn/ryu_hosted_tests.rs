use super::*;
use std::{net::SocketAddr, sync::mpsc};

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
fn token(ip: u32, identity: u8, physical: [u8; 16], family: i32) -> [u8; 40] {
    let mut bytes = [0; 40];
    bytes[..4].copy_from_slice(&ip.to_le_bytes());
    bytes[4..20].fill(identity);
    bytes[20..36].copy_from_slice(&physical);
    bytes[36..].copy_from_slice(&family.to_le_bytes());
    bytes
}
fn auth(identity: u8) -> [u8; 38] {
    let mut bytes = [0; 38];
    bytes[22..].fill(identity);
    bytes
}
fn hosted() -> (Arc<HostedProxy>, mpsc::Receiver<Vec<u8>>) {
    let (send, receive) = mpsc::channel();
    let server = HostedProxy::new(0, Arc::new(move |bytes| send.send(bytes).is_ok()));
    server.start().unwrap();
    (server, receive)
}
fn connect(server: &HostedProxy, identity: u8) -> TcpStream {
    connect_with(server, identity, None)
}
/// A receive buffer must be set before the handshake to limit the advertised window.
fn connect_with(server: &HostedProxy, identity: u8, receive_buffer: Option<usize>) -> TcpStream {
    let address = server
        .state
        .lock()
        .unwrap()
        .listener
        .as_ref()
        .unwrap()
        .local_addr()
        .unwrap();
    let socket = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None).unwrap();
    if let Some(size) = receive_buffer {
        socket.set_recv_buffer_size(size).unwrap();
    }
    socket
        .connect(&SocketAddr::from((Ipv4Addr::LOCALHOST, address.port())).into())
        .unwrap();
    let mut socket = TcpStream::from(socket);
    socket.write_all(&encode(4, &auth(identity))).unwrap();
    socket
}
fn routing(source: u32, destination: u32, text: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 20];
    bytes[..4].copy_from_slice(&source.to_le_bytes());
    bytes[4..6].copy_from_slice(&777u16.to_le_bytes());
    bytes[6..10].copy_from_slice(&destination.to_le_bytes());
    bytes[10..12].copy_from_slice(&888u16.to_le_bytes());
    bytes[12..16].copy_from_slice(&17i32.to_le_bytes());
    bytes[16..20].copy_from_slice(&(text.len() as u32).to_le_bytes());
    bytes.extend_from_slice(text);
    bytes
}
#[test]
fn hosted_auth_routes_without_rewriting_destination() {
    let (server, notifications) = hosted();
    let mut physical = [0; 16];
    physical[..4].copy_from_slice(&Ipv4Addr::LOCALHOST.octets());
    server.token(token(0xc0a80001, 1, physical, 2));
    server.token(token(0xc0a80002, 2, [0; 16], 23));
    let mut first = connect(&server, 1);
    let mut second = connect(&server, 2);
    assert_eq!(packet(&mut first).0, 17);
    let (kind, config) = packet(&mut second);
    assert_eq!(kind, 17);
    assert_eq!(
        u32::from_le_bytes(config[..4].try_into().unwrap()),
        0xc0a80002
    );
    assert_eq!(
        u32::from_le_bytes(config[4..].try_into().unwrap()),
        0xffff0000
    );
    first
        .write_all(&encode(
            18,
            &routing(0, 0xc0a80002, b"unused trailing bytes"),
        ))
        .unwrap();
    let (kind, fixed) = packet(&mut second);
    assert_eq!(kind, 18);
    assert_eq!(fixed.len(), 16);
    assert_eq!(
        u32::from_le_bytes(fixed[..4].try_into().unwrap()),
        0xc0a80001
    );
    first
        .write_all(&encode(20, &routing(0, 0xc0a80002, b"unicast")))
        .unwrap();
    let (kind, bytes) = packet(&mut second);
    assert_eq!(kind, 20);
    assert_eq!(
        u32::from_le_bytes(bytes[..4].try_into().unwrap()),
        0xc0a80001
    );
    assert_eq!(&bytes[20..], b"unicast");
    first
        .write_all(&encode(20, &routing(0, 0xc0a800ff, b"broadcast")))
        .unwrap();
    for socket in [&mut first, &mut second] {
        let (_, bytes) = packet(socket);
        assert_eq!(
            u32::from_le_bytes(bytes[6..10].try_into().unwrap()),
            0xc0a800ff
        );
        assert_eq!(&bytes[20..], b"broadcast");
    }
    // A forged source is ignored; the next legitimate packet remains next.
    first
        .write_all(&encode(20, &routing(0xc0a80002, 0xc0a80002, b"spoof")))
        .unwrap();
    first
        .write_all(&encode(20, &routing(0, 0xc0a80002, b"after")))
        .unwrap();
    assert_eq!(&packet(&mut second).1[20..], b"after");
    server.connection_state(0xc0a80001, false);
    let mut byte = [0];
    assert_eq!(first.read(&mut byte).unwrap(), 0);
    assert!(notifications.try_recv().is_err());
    drop(second);
    let bytes = notifications.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(bytes[4], 6);
    assert_eq!(
        u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        0xc0a80002
    );
    assert_eq!(bytes[16], 0);
    server.dispose();
}
#[test]
fn hosted_auth_waits_for_token_and_bad_payload_closes_only_peer() {
    let (server, notifications) = hosted();
    let mut socket = connect(&server, 7);
    let tokens = server.clone();
    let arrived = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        tokens.token(token(0xc0a80007, 7, [0; 16], 2));
    });
    assert_eq!(packet(&mut socket).0, 17);
    arrived.join().unwrap();
    socket.write_all(&encode(20, &[0; 19])).unwrap();
    let mut byte = [0];
    assert_eq!(socket.read(&mut byte).unwrap(), 0);
    let bytes = notifications.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        0xc0a80007
    );
    // A failed hosted session leaves the listener usable.
    server.token(token(0xc0a80008, 8, [0; 16], 2));
    let mut next = connect(&server, 8);
    assert_eq!(packet(&mut next).0, 17);
    server.dispose();
    assert_eq!(next.read(&mut byte).unwrap(), 0);
}
#[test]
fn hosted_wrong_identity_keeps_token_until_timeout() {
    let (server, notifications) = hosted();
    let mut physical = [0; 16];
    physical[..4].copy_from_slice(&[192, 0, 2, 1]);
    server.token(token(0xc0a80001, 1, physical, 2));
    let mut socket = connect(&server, 1);
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut byte = [0];
    assert_eq!(socket.read(&mut byte).unwrap(), 0);
    assert_eq!(server.state.lock().unwrap().tokens.len(), 1);
    assert!(notifications.try_recv().is_err());
    server.dispose();
}

#[test]
fn hosted_send_progresses_while_peer_waits_for_auth_token() {
    let (server, _) = hosted();
    server.token(token(0xc0a80001, 1, [0; 16], 2));
    server.token(token(0xc0a80002, 2, [0; 16], 2));
    let mut first = connect(&server, 1);
    let mut second = connect(&server, 2);
    assert_eq!(packet(&mut first).0, 17);
    assert_eq!(packet(&mut second).0, 17);
    first.write_all(&encode(4, &auth(3))).unwrap();
    // This authentication has no token yet; its one-second receive wait is live.
    thread::sleep(Duration::from_millis(60));
    second
        .write_all(&encode(20, &routing(0, 0xc0a80001, b"during auth")))
        .unwrap();
    first
        .set_read_timeout(Some(Duration::from_millis(400)))
        .unwrap();
    let mut forwarded = [0; 43];
    let result = first.read_exact(&mut forwarded);
    // Complete the actual token flow before cleanup, even when the send assertion fails.
    server.token(token(0xc0a80001, 3, [0; 16], 2));
    server.dispose();
    result.unwrap();
    assert_eq!(forwarded[4], 20);
    assert_eq!(&forwarded[32..], b"during auth");
}

#[test]
fn hosted_partial_sends_keep_queue_progress_and_order() {
    // 10 ms pacing after each completed write needs over 10 s for the queued packets.
    const PACKETS: usize = 1024;
    let (server, _notifications) = hosted();
    server.token(token(0xc0a80007, 7, [0; 16], 2));
    // Small buffers on both ends make the prefix block the writer about a hundred
    // times; a wait that missed its wakeup would cost 100 ms each.
    let mut socket = connect_with(&server, 7, Some(4096));
    assert_eq!(packet(&mut socket).0, 17);
    let peer = server.state.lock().unwrap().players[0].clone();
    socket2::SockRef::from(&**peer.socket.lock().unwrap().as_ref().unwrap())
        .set_send_buffer_size(4096)
        .unwrap();
    let prefix: Vec<_> = (0..1024 * 1024).map(|index| (index % 251) as u8).collect();
    let deadline = Instant::now() + Duration::from_secs(5);
    peer.send(prefix.clone());
    for index in 0..PACKETS {
        peer.send(vec![index as u8; 32]);
    }
    let mut received = vec![0; prefix.len() + PACKETS * 32];
    let outcome = super::super::test_peer::read_by(&mut socket, &mut received, deadline);
    server.dispose();
    assert!(outcome.is_ok(), "hosted sends stalled: {outcome:?}");
    assert_eq!(received[..prefix.len()], prefix);
    for (index, bytes) in received[prefix.len()..].chunks_exact(32).enumerate() {
        assert_eq!(bytes, &[index as u8; 32]);
    }
}

#[test]
fn hosted_large_receive_routes_last_packet() {
    let (server, _notifications) = hosted();
    server.token(token(0xc0a80007, 7, [0; 16], 2));
    let mut socket = connect(&server, 7);
    assert_eq!(packet(&mut socket).0, 17);
    let mut padding = Vec::new();
    for _ in 0..256 {
        padding.extend_from_slice(&encode(123, &[1; 8192]));
    }
    padding.extend_from_slice(&encode(20, &routing(0xc0a80007, 0xc0a80007, b"last")));
    let mut writer = socket.try_clone().unwrap();
    let sent = thread::spawn(move || writer.write_all(&padding));
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut header = [0; 12];
    let outcome = socket.read_exact(&mut header);
    server.dispose();
    let sent = sent.join().unwrap();
    assert!(outcome.is_ok(), "hosted reads stalled: {outcome:?}");
    assert!(sent.is_ok());
    assert_eq!(header[4], 20);
}
