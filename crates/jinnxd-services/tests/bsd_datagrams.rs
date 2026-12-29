#[expect(
    dead_code,
    reason = "this test binary uses only part of the shared native receiver and BSD helpers"
)]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_ipc::{DispatchOutcome, ServiceFault, ServiceSession};
use jinnxd_kernel::{KernelError, SvcCall};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::{
    bsd_service::{BsdRuntime, BsdService},
    sockets::BsdContext,
};
use receiver_fixture::{Receiver, session};
use std::{
    net::{SocketAddr, UdpSocket},
    sync::Arc,
    time::Duration,
};

fn client(receiver: &mut Receiver) -> (ServiceSession, Arc<BsdContext>, Arc<BsdRuntime>) {
    let runtime = Arc::new(BsdRuntime::default());
    let mut client = session(Arc::new(BsdService::new(runtime.clone(), false)));
    let handle = {
        let _callback = receiver.thread.enter_callback();
        receiver.thread.call(SvcCall::CreateTransferMemory {
            address: receiver.heap,
            size: 0x1000,
            permission: 0,
        })
    }
    .unwrap()
    .outputs[0] as u32;
    receiver.call(&mut client, 0, &[0; 48], &[handle], &[], &[]);
    let context = runtime
        .context(receiver.thread.ipc_context().process.process_id)
        .unwrap();
    (client, context, runtime)
}
fn result(reply: jinnxd_ipc::ServiceReply) -> (i32, i32) {
    assert_eq!(reply.result, 0);
    assert_eq!(
        reply.data.len(),
        8,
        "the reply contains no extra sockaddr-length output"
    );
    (
        i32::from_le_bytes(reply.data[..4].try_into().unwrap()),
        i32::from_le_bytes(reply.data[4..].try_into().unwrap()),
    )
}
fn arguments(fd: i32, flags: i32) -> Vec<u8> {
    [fd.to_le_bytes(), flags.to_le_bytes()].concat()
}
fn sockaddr(address: SocketAddr) -> [u8; 16] {
    let SocketAddr::V4(address) = address else {
        panic!("loopback fixture uses IPv4")
    };
    let mut bytes = [0; 16];
    bytes[1] = 2;
    bytes[2..4].copy_from_slice(&address.port().to_be_bytes());
    bytes[4..8].copy_from_slice(&address.ip().octets());
    bytes
}
#[test]
fn udp_send_to_marks_bound_after_success_and_allows_recv_from() {
    let mut receiver = Receiver::new();
    let (mut client, owner, _) = client(&mut receiver);
    let fd = result(receiver.call(
        &mut client,
        2,
        &[2i32.to_le_bytes(), 2i32.to_le_bytes(), 0i32.to_le_bytes()].concat(),
        &[],
        &[],
        &[],
    ))
    .0;
    let heap = receiver.heap;
    let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    peer.set_write_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    receiver.memory.write(heap + 0x1000, b"ping").unwrap();
    #[cfg(target_os = "linux")]
    {
        receiver
            .memory
            .write(heap + 0x1100, &sockaddr("127.0.0.1:0".parse().unwrap()))
            .unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                11,
                &arguments(fd, 0),
                &[],
                &[(heap + 0x1000, 4), (heap + 0x1100, 16)],
                &[],
            )),
            (-1, 22)
        );
        // A failed native send may allocate an OS port without recording a bound endpoint.
        assert_eq!(
            result(receiver.call(
                &mut client,
                9,
                &arguments(fd, 0x80),
                &[],
                &[],
                &[(heap + 0x2000, 8), (heap + 0x2100, 16)],
            )),
            (-1, 95)
        );
        owner.set_blocking(fd, true).unwrap();
    }
    receiver
        .memory
        .write(heap + 0x1100, &sockaddr(peer.local_addr().unwrap()))
        .unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            11,
            &arguments(fd, 0),
            &[],
            &[(heap + 0x1000, 4), (heap + 0x1100, 16)],
            &[],
        )),
        (4, 0)
    );
    let mut sent = [0; 8];
    let (count, source) = peer.recv_from(&mut sent).unwrap();
    assert_eq!(&sent[..count], b"ping");
    assert_eq!(owner.local_address(fd).unwrap().port(), source.port());
    peer.send_to(b"pong", source).unwrap();
    receiver.memory.write(heap + 0x2000, &[0xa5; 8]).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            9,
            &arguments(fd, 0),
            &[],
            &[],
            &[(heap + 0x2000, 8), (heap + 0x2100, 16)],
        )),
        (4, 0)
    );
    receiver.memory.read(heap + 0x2000, &mut sent).unwrap();
    assert_eq!(sent, [b'p', b'o', b'n', b'g', 0xa5, 0xa5, 0xa5, 0xa5]);
    let mut remote = [0; 16];
    receiver.memory.read(heap + 0x2100, &mut remote).unwrap();
    assert_eq!(remote, sockaddr(peer.local_addr().unwrap()));
}
#[test]
fn bsd_send_to_reads_payload_before_fd_but_sockaddr_after_fd() {
    let mut receiver = Receiver::new();
    let (mut client, owner, _) = client(&mut receiver);
    let heap = receiver.heap;
    receiver.memory.write(heap + 0x1000, b"send").unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            11,
            &arguments(-1, 0),
            &[],
            &[(heap + 0x1000, 4), (0xfffffff0, 0)],
            &[]
        )),
        (-1, 9)
    );
    let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
    sender
        .set_write_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let fd = owner.register_socket(sender.into(), true).unwrap();
    let mut address = sockaddr(peer.local_addr().unwrap());
    address[0] = 255;
    address[1] = 99; // Address conversion uses address and port, ignoring guest length and family.
    receiver.memory.write(heap + 0x1100, &address).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            11,
            &arguments(fd, 0),
            &[],
            &[(heap + 0x1000, 4), (heap + 0x1100, 0)],
            &[]
        )),
        (4, 0)
    );
    let mut bytes = [0; 8];
    let (count, source) = peer.recv_from(&mut bytes).unwrap();
    assert_eq!(count, 4);
    assert_eq!(&bytes[..count], b"send");
    assert_eq!(source, owner.local_address(fd).unwrap());
}
#[test]
fn recv_from_commits_payload_before_sockaddr_capacity_error() {
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner, _) = client(&mut receiver);
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let address = socket.local_addr().unwrap();
        let fd = owner.register_socket(socket.into(), true).unwrap();
        peer.send_to(b"recv", address).unwrap();
        let output = receiver.output(staged);
        let source = receiver.heap + 0x1000;
        receiver.memory.write(output, &[0xa5; 8]).unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                9,
                &arguments(fd, 0x82),
                &[],
                &[],
                &[(output, 8), (source, 16)]
            )),
            (4, 0)
        );
        assert!(
            owner.blocking(fd).unwrap(),
            "bound DontWait restores blocking"
        );
        let mut bytes = [0; 16];
        receiver.memory.read(source, &mut bytes).unwrap();
        assert_eq!(bytes, sockaddr(peer.local_addr().unwrap()));
        let mut payload = [0; 8];
        receiver.memory.read(output, &mut payload).unwrap();
        assert_eq!(payload, [b'r', b'e', b'c', b'v', 0xa5, 0xa5, 0xa5, 0xa5]);
        receiver.memory.write(output, &[0x3c; 8]).unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                9,
                &arguments(fd, 0x80),
                &[],
                &[],
                &[(output, 8), (0xfffffff0, 8)]
            )),
            (-1, 12)
        );
        receiver.memory.read(output, &mut payload).unwrap();
        assert_eq!(payload, [b'r', b'e', b'c', b'v', 0x3c, 0x3c, 0x3c, 0x3c]);
        assert_eq!(
            result(receiver.call(
                &mut client,
                9,
                &arguments(fd, 0x80),
                &[],
                &[],
                &[(output, 8), (source, 16)]
            )),
            (-1, 11),
            "previous receive consumed the datagram"
        );
    }
}
#[test]
fn bsd_recv_from_unbound_dont_wait_retains_nonblocking_state() {
    let mut receiver = Receiver::new();
    let (mut client, owner, _) = client(&mut receiver);
    let fd = owner.socket(2, 2, 0, false).unwrap();
    let output = receiver.heap + 0x1000;
    assert_eq!(
        result(receiver.call(
            &mut client,
            9,
            &arguments(fd, 0x80),
            &[],
            &[],
            &[(output, 8), (output + 0x100, 16)]
        )),
        (-1, 95)
    );
    assert!(
        !owner.blocking(fd).unwrap(),
        "unbound early return skips blocking restoration"
    );
}
#[test]
fn bsd_receive_acquires_memory_before_fd_checks() {
    let mut receiver = Receiver::new();
    let (mut client, _, _) = client(&mut receiver);
    for command in [8u32, 9, 25] {
        let DispatchOutcome::Fault(fault) = receiver.dispatch(
            &mut client,
            command,
            &arguments(-1, 0),
            &[],
            &[],
            &[(0xfffffff0, 8)],
        ) else {
            panic!("unmapped receiver must fault before fd lookup")
        };
        assert!(
            matches!(fault, ServiceFault::Host(code)
            if code == KernelError::InvalidMemoryState.result_code()),
            "{fault:?}"
        );
        assert_eq!(
            result(receiver.call(
                &mut client,
                command,
                &arguments(-1, 0),
                &[],
                &[],
                &[(0xfffffff0, 0)]
            )),
            (-1, 9)
        );
    }
}

#[test]
fn bsd_receive_preserves_empty_peek_and_consuming_read_tails() {
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
    };
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner, _) = client(&mut receiver);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let fd = owner.register_socket(socket.into(), true).unwrap();
        peer.write_all(b"hi").unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                8,
                &arguments(fd, 0),
                &[],
                &[],
                &[(0xfffffff0, 0)]
            )),
            (0, 0)
        );
        let output = receiver.output(staged);
        receiver.memory.write(output, &[0x55; 8]).unwrap();
        assert_eq!(
            result(receiver.call(&mut client, 8, &arguments(fd, 2), &[], &[], &[(output, 8)])),
            (2, 0)
        );
        let mut bytes = [0; 8];
        receiver.memory.read(output, &mut bytes).unwrap();
        assert_eq!(bytes, [b'h', b'i', 0x55, 0x55, 0x55, 0x55, 0x55, 0x55]);
        receiver.memory.write(output, &[0x44; 8]).unwrap();
        assert_eq!(
            result(receiver.call(&mut client, 25, &fd.to_le_bytes(), &[], &[], &[(output, 8)])),
            (2, 0)
        );
        receiver.memory.read(output, &mut bytes).unwrap();
        assert_eq!(bytes, [b'h', b'i', 0x44, 0x44, 0x44, 0x44, 0x44, 0x44]);
        assert_eq!(
            result(receiver.call(
                &mut client,
                8,
                &arguments(fd, 0x80),
                &[],
                &[],
                &[(output, 8)]
            )),
            (-1, 11)
        );
        assert!(owner.blocking(fd).unwrap());
    }
}
#[test]
fn bsd_read_validates_memory_before_event_and_context() {
    let mut receiver = Receiver::new();
    let (mut client, owner, runtime) = client(&mut receiver);
    let event = owner.register_event(9, 0);
    for fd in [event, 123] {
        let DispatchOutcome::Fault(fault) = receiver.dispatch(
            &mut client,
            25,
            &fd.to_le_bytes(),
            &[],
            &[],
            &[(0xfffffff0, 8)],
        ) else {
            panic!("full receiver preparation must precede event/fd lookup")
        };
        assert!(
            matches!(fault, ServiceFault::Host(code)
            if code == KernelError::InvalidMemoryState.result_code()),
            "{fault:?}"
        );
    }
    let mut bytes = [0; 8];
    owner.read(event, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 9);
    let mut uninitialized = session(Arc::new(BsdService::new(runtime, false)));
    for command in [8, 9, 25] {
        let DispatchOutcome::Fault(ServiceFault::Native(error)) = receiver.dispatch(
            &mut uninitialized,
            command,
            &arguments(0, 0),
            &[],
            &[],
            &[(0xfffffff0, 0)],
        ) else {
            panic!("empty region must reach nullable context without memory access")
        };
        assert!(error.to_string().contains("BSD context is null"), "{error}");
    }
}
#[cfg(target_os = "linux")]
#[test]
fn bsd_receive_errors_keep_ssl_policy_and_socket_open() {
    use jinnxd_services::network::ssl_connection::SslConnection;
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
        sync::atomic::AtomicU32,
    };
    for (flags, errno, fault) in [(1, 22, "connected socket"), (0, 11, "SSL version")] {
        let mut receiver = Receiver::new();
        let (mut client, owner, runtime) = client(&mut receiver);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let fd = owner.register_socket(socket.into(), false).unwrap();
        let mut ssl = session(Arc::new(SslConnection::new(
            runtime,
            receiver.thread.ipc_context().process.process_id,
            0x18,
            Arc::new(AtomicU32::new(0)),
        )));
        receiver.call(&mut ssl, 0, &fd.to_le_bytes(), &[], &[], &[]);
        let hostname = receiver.heap + 0x1000;
        receiver.memory.write(hostname, b"localhost").unwrap();
        receiver.call(&mut ssl, 1, &[], &[], &[(hostname, 9)], &[]);
        let output = hostname + 0x100;
        receiver.memory.write(output, &[0xa5]).unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                8,
                &arguments(fd, flags),
                &[],
                &[],
                &[(output, 1)]
            )),
            (-1, errno)
        );
        let mut bytes = [0];
        receiver.memory.read(output, &mut bytes).unwrap();
        assert_eq!(bytes, [0xa5]);
        let DispatchOutcome::Fault(ServiceFault::Native(error)) =
            receiver.dispatch(&mut ssl, 8, &[], &[], &[], &[])
        else {
            panic!("TLS socket or version validation must fault")
        };
        assert!(error.to_string().contains(fault), "{error}");
        peer.write_all(b"x").unwrap();
        assert_eq!(owner.read(fd, &mut bytes), Ok(1));
        assert_eq!(bytes, *b"x", "logical status does not close the OS socket");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn bsd_empty_receive_uses_one_byte_peek_without_consuming_data() {
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
    };
    let mut receiver = Receiver::new();
    let (mut client, owner, _) = client(&mut receiver);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    let fd = owner.register_socket(socket.into(), false).unwrap();
    for command in [8, 25] {
        assert_eq!(
            result(receiver.call(
                &mut client,
                command,
                &arguments(fd, 0),
                &[],
                &[],
                &[(0xfffffff0, 0)]
            )),
            (-1, 11)
        );
    }
    peer.write_all(b"x").unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            8,
            &arguments(fd, 0),
            &[],
            &[],
            &[(0xfffffff0, 0)]
        )),
        (0, 0)
    );
    let mut byte = [0];
    assert_eq!(owner.read(fd, &mut byte), Ok(1));
    assert_eq!(byte, *b"x");
    let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
    let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = socket.local_addr().unwrap();
    let fd = owner.register_socket(socket.into(), false).unwrap();
    peer.send_to(b"peek", address).unwrap();
    let output = receiver.heap + 0x1000;
    assert_eq!(
        result(receiver.call(
            &mut client,
            9,
            &arguments(fd, 0),
            &[],
            &[],
            &[(0xfffffff0, 0), (output, 16)]
        )),
        (0, 0)
    );
    assert_eq!(
        result(receiver.call(
            &mut client,
            9,
            &arguments(fd, 0),
            &[],
            &[],
            &[(output + 0x100, 4), (output, 16)]
        )),
        (4, 0)
    );
    let mut bytes = [0; 4];
    receiver.memory.read(output + 0x100, &mut bytes).unwrap();
    assert_eq!(bytes, *b"peek");
}
#[cfg(target_os = "linux")]
#[test]
fn recv_from_truncation_keeps_count_and_receiver_extent() {
    let mut receiver = Receiver::new();
    let (mut client, owner, _) = client(&mut receiver);
    let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
    let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = socket.local_addr().unwrap();
    let fd = owner.register_socket(socket.into(), false).unwrap();
    peer.send_to(b"truncated", address).unwrap();
    let output = receiver.heap + 0x1000;
    receiver.memory.write(output, &[0xa5; 8]).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            9,
            &arguments(fd, 0x10),
            &[],
            &[],
            &[(output, 4), (output + 0x100, 16)]
        )),
        (9, 0)
    );
    let mut bytes = [0; 8];
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(bytes, [b't', b'r', b'u', b'n', 0xa5, 0xa5, 0xa5, 0xa5]);
}

#[cfg(windows)]
#[test]
fn windows_oversized_datagrams_preserve_direct_error_writes() {
    for command in [8u32, 9, 25] {
        for staged in [false, true] {
            let mut receiver = Receiver::new();
            let (mut client, owner, _) = client(&mut receiver);
            let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
            let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let address = socket.local_addr().unwrap();
            let fd = owner.register_socket(socket.into(), true).unwrap();
            let output = receiver.output(staged);
            let source = receiver.heap + 0x1000;
            receiver.memory.write(output, &[0xa5; 12]).unwrap();
            receiver.memory.write(source, &[0x3c; 16]).unwrap();
            peer.send_to(b"truncate-more", address).unwrap();
            assert_eq!(
                result(receiver.call(
                    &mut client,
                    command,
                    &arguments(fd, 0),
                    &[],
                    &[],
                    &[(output, 8), (source, 16)]
                )),
                (-1, 90)
            );
            let mut bytes = [0; 12];
            receiver.memory.read(output, &mut bytes).unwrap();
            let mut expected = [0xa5; 12];
            if !staged {
                expected[..8].copy_from_slice(b"truncate");
            }
            assert_eq!(bytes, expected, "command {command}, staged {staged}");
            let mut sockaddr = [0; 16];
            receiver.memory.read(source, &mut sockaddr).unwrap();
            assert_eq!(sockaddr, [0x3c; 16], "error never publishes sockaddr");
            assert!(owner.blocking(fd).unwrap());
            assert_eq!(
                result(receiver.call(
                    &mut client,
                    9,
                    &arguments(fd, 0x80),
                    &[],
                    &[],
                    &[(output, 8), (source, 16)]
                )),
                (-1, 11),
                "truncated UDP datagram was consumed"
            );
        }
    }
}

#[cfg(windows)]
#[test]
fn bsd_windows_receive_shutdown_keeps_native_error_and_output() {
    use std::net::{TcpListener, TcpStream};
    for command in [8u32, 9, 25] {
        for staged in [false, true] {
            let mut receiver = Receiver::new();
            let (mut client, owner, _) = client(&mut receiver);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let fd = owner.register_socket(socket.into(), true).unwrap();
            assert_eq!(
                result(receiver.call(&mut client, 22, &arguments(fd, 0), &[], &[], &[])),
                (0, 0)
            );
            let output = receiver.output(staged);
            let source = receiver.heap + 0x1000;
            receiver.memory.write(output, &[0xa5; 8]).unwrap();
            assert_eq!(
                result(receiver.call(
                    &mut client,
                    command,
                    &arguments(fd, 0),
                    &[],
                    &[],
                    &[(output, 8), (source, 16)]
                )),
                (-1, 108)
            );
            let mut bytes = [0; 8];
            receiver.memory.read(output, &mut bytes).unwrap();
            assert_eq!(bytes, [0xa5; 8]);
        }
    }
}
