#[expect(
    dead_code,
    reason = "this test binary uses only part of the shared native receiver and BSD helpers"
)]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;

use jinnxd_ipc::{DispatchOutcome, ServiceFault, ServiceReply, ServiceSession};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::{
    bsd_service::{BsdRuntime, BsdService},
    sockets::BsdContext,
};
use receiver_fixture::{Receiver, session};
use std::{
    io::Read,
    net::{TcpListener, TcpStream, UdpSocket},
    sync::Arc,
    time::Duration,
};

fn client(receiver: &mut Receiver) -> (ServiceSession, Arc<BsdContext>) {
    let runtime = Arc::new(BsdRuntime::default());
    let mut client = session(Arc::new(BsdService::new(runtime.clone(), false)));
    let handle = {
        let _callback = receiver.thread.enter_callback();
        receiver
            .thread
            .call(jinnxd_kernel::SvcCall::CreateTransferMemory {
                address: receiver.heap,
                size: 0x1000,
                permission: 0,
            })
    }
    .unwrap()
    .outputs[0] as u32;
    receiver.call(&mut client, 0, &[0; 48], &[handle], &[], &[]);
    let owner = runtime
        .context(receiver.thread.ipc_context().process.process_id)
        .unwrap();
    (client, owner)
}
fn arguments(command: u32, fd: i32, count: i32, flags: i32) -> Vec<u8> {
    let mut bytes: Vec<u8> = [fd, count, flags]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    if command == 29 {
        bytes.extend_from_slice(&0u32.to_le_bytes());
        // The timeout is unused, even when its bytes do not encode a valid timeval.
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    }
    bytes
}
fn result(reply: ServiceReply) -> (i32, i32) {
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data.len(), 8);
    (
        i32::from_le_bytes(reply.data[..4].try_into().unwrap()),
        i32::from_le_bytes(reply.data[4..].try_into().unwrap()),
    )
}
fn message(
    bytes: &mut Vec<u8>,
    name: &[u8],
    vectors: &[&[u8]],
    flags: i32,
    length: u32,
) -> (Vec<usize>, usize) {
    bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
    bytes.extend_from_slice(name);
    bytes.extend_from_slice(&(vectors.len() as u32).to_le_bytes());
    let mut offsets = Vec::new();
    for vector in vectors {
        bytes.extend_from_slice(&(vector.len() as u64).to_le_bytes());
        offsets.push(bytes.len());
        bytes.extend_from_slice(vector);
    }
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&flags.to_le_bytes());
    let length_offset = bytes.len();
    bytes.extend_from_slice(&length.to_le_bytes());
    (offsets, length_offset)
}
fn read(receiver: &Receiver, address: u64, size: usize) -> Vec<u8> {
    let mut bytes = vec![0; size];
    receiver.memory.read(address, &mut bytes).unwrap();
    bytes
}

fn dispatch_with_receive_list(
    receiver: &mut Receiver,
    client: &mut ServiceSession,
    command: u32,
    data: &[u8],
    map: Option<(u64, u64)>,
    pointer: Option<(u64, u16)>,
) -> DispatchOutcome {
    let mut bytes = [0; 256];
    bytes[..4].copy_from_slice(&(4u32 | (u32::from(map.is_some()) << 24)).to_le_bytes());
    let words = (32 + data.len() + 4).div_ceil(4) as u32;
    bytes[4..8]
        .copy_from_slice(&(words | ((u32::from(pointer.is_some()) * 3) << 10)).to_le_bytes());
    let mut position = 8usize;
    if let Some((address, size)) = map {
        for word in [
            size as u32,
            address as u32,
            (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
        ] {
            bytes[position..position + 4].copy_from_slice(&word.to_le_bytes());
            position += 4;
        }
    }
    let cmif = position.next_multiple_of(16);
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&command.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    if let Some((address, size)) = pointer {
        let end = position + words as usize * 4;
        bytes[end..end + 8].copy_from_slice(&(address | (u64::from(size) << 48)).to_le_bytes());
    }
    let message = jinnxd_ipc::Message::decode(&bytes).unwrap();
    client.dispatch(&message, jinnxd_ipc::CmifAlignment::MessageStart, receiver)
}

#[test]
fn mmsg_uses_map_alias_receive_and_ignores_pointer_list() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
    let fd = owner.register_socket(socket.into(), false).unwrap();
    let map = receiver.heap + 0x1000;
    let pointer = receiver.heap + 0x1100;
    for command in [29, 30] {
        receiver.memory.write(map, &[0x77]).unwrap();
        receiver.memory.write(pointer, &[0x33]).unwrap();
        let DispatchOutcome::Reply(reply) = dispatch_with_receive_list(
            &mut receiver,
            &mut client,
            command,
            &arguments(command, fd, 0, 0),
            Some((map, 1)),
            Some((pointer, 1)),
        ) else {
            panic!("MMsg must select the B descriptor even with a C entry");
        };
        assert_eq!(result(reply.reply), (0, 0));
        assert_eq!(read(&receiver, map, 1), [8]);
        assert_eq!(read(&receiver, pointer, 1), [0x33]);
        assert!(matches!(
            dispatch_with_receive_list(
                &mut receiver,
                &mut client,
                command,
                &arguments(command, fd, 0, 0),
                Some((0xfffffff0, 1)),
                Some((pointer, 1))
            ),
            DispatchOutcome::Fault(ServiceFault::Host(_))
        ));
        assert_eq!(read(&receiver, pointer, 1), [0x33]);
        for pointer in [None, Some((pointer, 1))] {
            assert!(
                matches!(
                    dispatch_with_receive_list(
                        &mut receiver,
                        &mut client,
                        command,
                        &arguments(command, -1, 0, 0),
                        None,
                        pointer
                    ),
                    DispatchOutcome::Fault(ServiceFault::Native(_))
                ),
                "missing B faults before the fd gate, even with a C receive entry"
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn recv_mmsg_caps_vectors_at_available_native_prefix() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
    let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    peer.send_to(b"x", socket.local_addr().unwrap()).unwrap();
    assert_eq!(socket.peek_from(&mut [0; 1]).unwrap().0, 1);
    let fd = owner.register_socket(socket.into(), true).unwrap();
    let mut bytes = vec![0x77];
    let vectors: Vec<&[u8]> = vec![b"\xa5"; 1025];
    let (offsets, length) = message(&mut bytes, &[], &vectors, 0, 123);
    bytes.extend_from_slice(&[0x33; 7]);
    let output = receiver.heap + 0x1000;
    receiver.memory.write(output, &bytes).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            29,
            &arguments(29, fd, 1, 0),
            &[],
            &[],
            &[(output, bytes.len() as u64)]
        )),
        (1, 0)
    );
    bytes[0] = 8;
    bytes[offsets[0]] = b'x';
    bytes[length..length + 4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(read(&receiver, output, bytes.len()), bytes);
}

#[test]
fn mmsg_acquires_memory_then_checks_context_fd_and_header() {
    let mut receiver = Receiver::new();
    let mut uninitialized = session(Arc::new(BsdService::new(
        Arc::new(BsdRuntime::default()),
        false,
    )));
    for command in [29, 30] {
        assert!(matches!(
            receiver.dispatch(
                &mut uninitialized,
                command,
                &arguments(command, -1, -1, 0),
                &[],
                &[],
                &[(0xfffffff0, 1)]
            ),
            DispatchOutcome::Fault(ServiceFault::Host(_))
        ));
    }
    let (mut client, owner) = client(&mut receiver);
    let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
    let fd = owner.register_socket(socket.into(), false).unwrap();
    for command in [29, 30] {
        assert_eq!(
            result(receiver.call(
                &mut client,
                command,
                &arguments(command, -1, -1, 0),
                &[],
                &[],
                &[(0, 0)]
            )),
            (-1, 9)
        );
        assert!(matches!(
            receiver.dispatch(
                &mut client,
                command,
                &arguments(command, fd, 0, 0),
                &[],
                &[],
                &[(0, 0)]
            ),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        let output = receiver.heap + 0x1000;
        receiver.memory.write(output, &[0xab]).unwrap();
        assert!(matches!(
            receiver.dispatch(
                &mut client,
                command,
                &arguments(command, fd, -1, 0),
                &[],
                &[],
                &[(output, 1)]
            ),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert_eq!(
            result(receiver.call(
                &mut client,
                command,
                &arguments(command, fd, 1, 0),
                &[],
                &[],
                &[(output, 1)]
            )),
            (-1, 14)
        );
        assert_eq!(read(&receiver, output, 1), [0xab]);
        assert_eq!(
            result(receiver.call(
                &mut client,
                command,
                &arguments(command, fd, 0, 0),
                &[],
                &[],
                &[(output, 1)]
            )),
            (0, 0)
        );
        assert_eq!(read(&receiver, output, 1), [8]);
    }
}

#[test]
fn send_mmsg_flattens_datagrams_and_preserves_tail() {
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner) = client(&mut receiver);
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.connect(peer.local_addr().unwrap()).unwrap();
        let fd = owner.register_socket(socket.into(), true).unwrap();
        let mut bytes = vec![0x77];
        let (_, first) = message(&mut bytes, &[], &[b"ab", b"c"], 0x1234, 123);
        let (_, second) = message(&mut bytes, &[], &[b"de"], 0x5678, 456);
        bytes.extend_from_slice(&[0xa5; 7]);
        let output = receiver.output(staged);
        receiver.memory.write(output, &bytes).unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                30,
                &arguments(30, fd, 2, 0),
                &[],
                &[],
                &[(output, bytes.len() as u64)]
            )),
            (2, 0)
        );
        bytes[0] = 8;
        bytes[first..first + 4].copy_from_slice(&3u32.to_le_bytes());
        bytes[second..second + 4].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(read(&receiver, output, bytes.len()), bytes);
        let mut datagram = [0; 16];
        let count = peer.recv(&mut datagram).unwrap();
        assert_eq!(&datagram[..count], b"abcde");
        peer.set_nonblocking(true).unwrap();
        assert_eq!(
            peer.recv(&mut datagram).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}

#[test]
fn recv_mmsg_updates_lengths_and_peek_keeps_datagram() {
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner) = client(&mut receiver);
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let address = socket.local_addr().unwrap();
        let fd = owner.register_socket(socket.into(), true).unwrap();
        peer.send_to(b"abc", address).unwrap();
        let mut initial = vec![0x77];
        let (first_iov, first) = message(&mut initial, &[], &[&[0xa5; 2]], 0x1234, 123);
        let (second_iov, second) = message(&mut initial, &[], &[&[0x3c; 4]], 0x5678, 456);
        initial.extend_from_slice(&[0xb6; 7]);
        let output = receiver.output(staged);
        for flags in [2, 0] {
            receiver.memory.write(output, &initial).unwrap();
            assert_eq!(
                result(receiver.call(
                    &mut client,
                    29,
                    &arguments(29, fd, 2, flags),
                    &[],
                    &[],
                    &[(output, initial.len() as u64)]
                )),
                (2, 0)
            );
            let mut expected = initial.clone();
            expected[0] = 8;
            expected[first_iov[0]..first_iov[0] + 2].copy_from_slice(b"ab");
            expected[second_iov[0]] = b'c';
            expected[first..first + 4].copy_from_slice(&2u32.to_le_bytes());
            expected[second..second + 4].copy_from_slice(&1u32.to_le_bytes());
            assert_eq!(read(&receiver, output, initial.len()), expected);
        }
        owner.set_blocking(fd, false).unwrap();
        receiver.memory.write(output, &initial).unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                29,
                &arguments(29, fd, 2, 0),
                &[],
                &[],
                &[(output, initial.len() as u64)]
            )),
            (-1, 11)
        );
        assert_eq!(read(&receiver, output, initial.len()), initial);
    }
}

#[test]
fn mmsg_rejects_named_messages_and_null_vectors_without_writes() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
    let fd = owner.register_socket(socket.into(), false).unwrap();
    for staged in [false, true] {
        for command in [29, 30] {
            let output = receiver.output(staged);
            let mut bytes = vec![0x77];
            message(&mut bytes, b"name", &[b"x"], 0, 123);
            receiver.memory.write(output, &bytes).unwrap();
            assert_eq!(
                result(receiver.call(
                    &mut client,
                    command,
                    &arguments(command, fd, 1, 0),
                    &[],
                    &[],
                    &[(output, bytes.len() as u64)]
                )),
                (-1, 95)
            );
            assert_eq!(read(&receiver, output, bytes.len()), bytes);
            let mut bytes = vec![0x77];
            message(&mut bytes, &[], &[], 0, 123);
            receiver.memory.write(output, &bytes).unwrap();
            assert!(matches!(
                receiver.dispatch(
                    &mut client,
                    command,
                    &arguments(command, fd, 1, 0),
                    &[],
                    &[],
                    &[(output, bytes.len() as u64)]
                ),
                DispatchOutcome::Fault(ServiceFault::Native(_))
            ));
            assert_eq!(read(&receiver, output, bytes.len()), bytes);
        }
    }
}

#[test]
fn bsd_send_mmsg_accumulates_stream_progress_across_vectors() {
    for blocking in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner) = client(&mut receiver);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let sender = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let socket = socket2::Socket::from(sender);
        socket.set_send_buffer_size(4096).unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let fd = owner.register_socket(socket, blocking).unwrap();
        let payload = vec![0x45; 512 * 1024];
        let mut bytes = vec![0x77];
        let (_, first) = message(&mut bytes, &[], &[&payload[..65536]], 0, 123);
        let (_, second) = message(&mut bytes, &[], &[&payload[65536..]], 0, 456);
        let output = receiver.heap + 0x1000;
        receiver.memory.write(output, &bytes).unwrap();
        let (resume, start) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            if blocking {
                std::thread::sleep(Duration::from_millis(30));
            } else {
                start.recv_timeout(Duration::from_secs(2)).unwrap();
            }
            let mut received = Vec::new();
            peer.read_to_end(&mut received).unwrap();
            received
        });
        let (count, errno) = result(receiver.call(
            &mut client,
            30,
            &arguments(30, fd, 2, 0),
            &[],
            &[],
            &[(output, bytes.len() as u64)],
        ));
        assert_eq!(errno, 0);
        let output_bytes = read(&receiver, output, bytes.len());
        let first_length =
            u32::from_le_bytes(output_bytes[first..first + 4].try_into().unwrap()) as usize;
        let second_length =
            u32::from_le_bytes(output_bytes[second..second + 4].try_into().unwrap()) as usize;
        let transferred = first_length + second_length;
        assert!(transferred > 0);
        assert_eq!(count, if transferred > 65536 { 2 } else { 1 });
        if blocking {
            assert_eq!(transferred, payload.len());
        } else {
            assert!(
                transferred < payload.len(),
                "nonblocking send returns accumulated progress"
            );
        }
        if !blocking {
            resume.send(()).unwrap();
        }
        owner.close(fd).unwrap();
        assert_eq!(reader.join().unwrap(), payload[..transferred]);
    }
}

#[test]
fn recv_mmsg_nonblocking_eof_clears_lengths_and_succeeds() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (peer, _) = listener.accept().unwrap();
    peer.shutdown(std::net::Shutdown::Write).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    assert_eq!(socket.peek(&mut [0; 1]).unwrap(), 0);
    let fd = owner.register_socket(socket.into(), false).unwrap();
    let output = receiver.heap + 0x1000;
    let mut bytes = vec![0x77];
    let (_, length) = message(&mut bytes, &[], &[b"keep"], 0x1234, 123);
    receiver.memory.write(output, &bytes).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            29,
            &arguments(29, fd, 1, 0),
            &[],
            &[],
            &[(output, bytes.len() as u64)]
        )),
        (0, 0)
    );
    bytes[0] = 8;
    bytes[length..length + 4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(read(&receiver, output, bytes.len()), bytes);
}

#[test]
fn send_mmsg_shutdown_error_preserves_guest_memory() {
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner) = client(&mut receiver);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_peer, _) = listener.accept().unwrap();
        let fd = owner.register_socket(socket.into(), true).unwrap();
        assert_eq!(
            result(receiver.call(&mut client, 22, &arguments(22, fd, 1, 0), &[], &[], &[])),
            (0, 0)
        );
        let output = receiver.output(staged);
        let mut bytes = vec![0x77];
        message(&mut bytes, &[], &[b"data"], 0, 123);
        receiver.memory.write(output, &bytes).unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                30,
                &arguments(30, fd, 1, 0),
                &[],
                &[],
                &[(output, bytes.len() as u64)]
            )),
            (-1, 108)
        );
        // Linux EPIPE maps to the shutdown error and then to the WinSock value
        // returns ESHUTDOWN. The ordinary exception path retains raw EPIPE.
        assert_eq!(read(&receiver, output, bytes.len()), bytes);
    }
}
