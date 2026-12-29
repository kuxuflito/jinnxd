use super::*;
use crate::network::error::BsdError;
use std::{
    io::{Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    sync::mpsc,
    thread,
    time::Instant,
};

fn listener() -> TcpListener {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap()
}
fn packet(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut header = [0; 12];
    stream.read_exact(&mut header).unwrap();
    assert_eq!(&header[..4], b"RLDN");
    let mut data = vec![0; i32::from_le_bytes(header[8..].try_into().unwrap()) as usize];
    stream.read_exact(&mut data).unwrap();
    (header[4], data)
}
fn wait(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !predicate() {
        assert!(
            Instant::now() < deadline,
            "Ryu peer did not publish its result"
        );
        thread::sleep(Duration::from_millis(5));
    }
}
fn config(ip: u32) -> [u8; 8] {
    let mut config = [0; 8];
    config[..4].copy_from_slice(&ip.to_le_bytes());
    config[4..].copy_from_slice(&0xffff0000u32.to_le_bytes());
    config
}
fn data(port: u16, bytes: &[u8]) -> Vec<u8> {
    let mut payload = vec![0; 20];
    super::super::proxy::Routing {
        source: 0xc0a80002,
        source_port: 1234,
        destination: 0xc0a80001,
        destination_port: port,
        protocol: 17,
    }
    .write(&mut payload);
    // Packet decoding ignores the declared data length.
    payload[16..20].copy_from_slice(&999u32.to_le_bytes());
    payload.extend_from_slice(bytes);
    payload
}

#[test]
fn ryu_auth_publishes_proxy_and_udp_prefix_before_size_error() {
    let listener = listener();
    let address = listener.local_addr().unwrap();
    let (send, receive) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream), (4, vec![7; 38]));
        let reply = encode(17, &config(0xc0a80001));
        // Real fragmented TCP delivery exercises the stateful packet assembler.
        stream.write_all(&reply[..5]).unwrap();
        stream.write_all(&reply[5..]).unwrap();
        let (kind, payload) = packet(&mut stream);
        assert_eq!(kind, 20);
        assert_eq!(&payload[20..], b"request");
        let port = u16::from_le_bytes(payload[4..6].try_into().unwrap());
        stream
            .write_all(&encode(20, &data(port, b"abcdef")))
            .unwrap();
        receive.recv_timeout(Duration::from_secs(2)).unwrap();
    });
    let (client, active) = super::super::test_peer::authenticate(address, &[7; 38]);
    assert!(active.socket(23, 2, 17).is_none());
    // Supported checks protocol/family and deliberately ignores socket type.
    let socket = active.socket(2, 1, 17).unwrap();
    let mut socket_type = [0xa5; 5];
    socket.get_option(65535, 0x1008, &mut socket_type).unwrap();
    assert_eq!(socket_type, [1, 0, 0, 0, 0xa5]);
    let datagram = active.socket(2, 2, 17).unwrap();
    datagram
        .get_option(65535, 0x1008, &mut socket_type)
        .unwrap();
    assert_eq!(socket_type, [2, 0, 0, 0, 0xa5]);
    assert!(!socket.is_bound());
    socket
        .send_to(b"request", 0, (Ipv4Addr::new(192, 168, 0, 2), 1234).into())
        .unwrap();
    assert_eq!(
        socket.local_addr().unwrap().ip(),
        Ipv4Addr::new(192, 168, 0, 1)
    );
    assert!(!socket.is_bound());
    wait(|| socket.available().unwrap() == 6);
    let mut output = [0xa5; 5];
    let mut remote = (Ipv4Addr::UNSPECIFIED, 0).into();
    assert_eq!(
        socket.receive_from(&mut output[..3], 0, &mut remote),
        Err(BsdError::Errno(90))
    );
    assert_eq!(output, [b'a', b'b', b'c', 0xa5, 0xa5]);
    assert_eq!(remote, (Ipv4Addr::new(192, 168, 0, 2), 1234).into());
    assert_eq!(socket.available().unwrap(), 0);
    send.send(()).unwrap();
    drop(client);
    peer.join().unwrap();
}

#[test]
fn ryu_retained_socket_uses_replaced_transport() {
    let listener = listener();
    let address = listener.local_addr().unwrap();
    let (send, receive) = mpsc::channel();
    let (acknowledge, observed) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream).0, 4);
        stream.write_all(&encode(17, &config(0xc0a80001))).unwrap();
        assert_eq!(packet(&mut stream).0, 20);
        stream.write_all(&encode(17, &config(0xc0a80003))).unwrap();
        let (kind, bytes) = packet(&mut stream);
        assert_eq!(kind, 20);
        assert_eq!(
            u32::from_le_bytes(bytes[..4].try_into().unwrap()),
            0xc0a80001
        );
        assert_eq!(&bytes[20..], b"retained");
        acknowledge.send(()).unwrap();
        receive.recv_timeout(Duration::from_secs(2)).unwrap();
    });
    let active = Arc::new(ActiveProxy::default());
    let client = ExternalClient::new(address, Arc::downgrade(&active), Arc::default());
    assert!(client.authenticate(&[0; 38]));
    assert!(client.ready());
    let socket = active.socket(2, 2, 17).unwrap();
    let destination = (Ipv4Addr::new(192, 168, 0, 2), 1234).into();
    socket.send_to(b"initial", 0, destination).unwrap();
    wait(|| client.config() == config(0xc0a80003));
    active.unregister();
    assert!(active.socket(2, 2, 17).is_none());
    assert_eq!(socket.send_to(b"retained", 0, destination).unwrap(), 8);
    assert!(!socket.is_closed());
    observed.recv_timeout(Duration::from_secs(2)).unwrap();
    send.send(()).unwrap();
    client.dispose();
    peer.join().unwrap();
}

#[test]
fn ryu_bad_callback_keeps_prefix_without_guest_disconnect() {
    let listener = listener();
    let address = listener.local_addr().unwrap();
    let (send, receive) = mpsc::channel();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut stream).0, 4);
        let mut reply = encode(17, &config(0xc0a80001));
        reply.extend_from_slice(&encode(20, &[0; 19]));
        stream.write_all(&reply).unwrap();
        receive.recv_timeout(Duration::from_secs(2)).unwrap();
    });
    let faults = Arc::new(HostFaultSlot::default());
    let active = Arc::new(ActiveProxy::default());
    let client = ExternalClient::new(address, Arc::downgrade(&active), faults.clone());
    assert!(client.authenticate(&[0; 38]));
    assert!(client.ready());
    wait(|| faults.0.lock().unwrap().is_some());
    let fault = faults.take().unwrap();
    assert!(matches!(&*fault, ServiceFault::Native(_)));
    assert!(faults.take().is_none());
    assert!(client.link.is_connected());
    assert!(active.socket(2, 2, 17).is_some());
    send.send(()).unwrap();
    client.dispose();
    peer.join().unwrap();
}
