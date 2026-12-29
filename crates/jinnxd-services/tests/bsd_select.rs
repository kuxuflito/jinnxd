#[expect(
    dead_code,
    reason = "this test binary uses only part of the shared native receiver and BSD helpers"
)]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_ipc::{DispatchOutcome, ServiceFault, ServiceSession};
use jinnxd_kernel::SvcCall;
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::{
    bsd_service::{BsdRuntime, BsdService},
    sockets::BsdContext,
};
use receiver_fixture::{Receiver, session};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn client(receiver: &mut Receiver) -> (ServiceSession, Arc<BsdContext>) {
    client_of(receiver, Arc::new(BsdRuntime::default()))
}
fn client_of(
    receiver: &mut Receiver,
    runtime: Arc<BsdRuntime>,
) -> (ServiceSession, Arc<BsdContext>) {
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
    let owner = runtime
        .context(receiver.thread.ipc_context().process.process_id)
        .unwrap();
    (client, owner)
}
const POLL_IN: u16 = 1;
const POLL_URGENT: u16 = 2;
/// Polls `(fd, requested)` records whose `returned` flags start out set, and returns the reply
/// with the flags written for each.
fn poll(
    receiver: &mut Receiver,
    client: &mut ServiceSession,
    events: &[(i32, u16)],
    timeout: i32,
) -> ((i32, i32), Vec<u16>) {
    let records: Vec<u8> = events
        .iter()
        .flat_map(|(fd, requested)| {
            let flags = [requested.to_le_bytes(), 0x55u16.to_le_bytes()].concat();
            [&fd.to_le_bytes()[..], &flags].concat()
        })
        .collect();
    let address = receiver.heap + 0x1000;
    receiver.memory.write(address, &records).unwrap();
    let range = [(address, records.len() as u64)];
    let reply = result(receiver.call(
        client,
        6,
        &arguments(events.len() as i32, timeout),
        &[],
        &range,
        &range,
    ));
    let mut written = vec![0; records.len()];
    receiver.memory.read(address, &mut written).unwrap();
    let returned = written
        .chunks(8)
        .map(|record| u16::from_le_bytes([record[6], record[7]]))
        .collect();
    (reply, returned)
}
/// A game can poll without waiting once per frame, on a thread its simulation waits for.
#[test]
fn poll_without_timeout_returns_at_once() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let events = [
        (owner.register_event(0, 0), POLL_IN),
        (owner.socket(2, 2, 0, false).unwrap(), POLL_IN),
    ];
    let start = Instant::now();
    for _ in 0..200 {
        let ((ready, errno), returned) = poll(&mut receiver, &mut client, &events, 0);
        assert_eq!((ready, errno, returned), (0, 0, vec![0, 0]));
    }
    assert!(start.elapsed() < Duration::from_secs(5));
}
#[test]
fn poll_reports_each_descriptor_as_bsd_does() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let idle = owner.register_event(0, 0);
    let set = owner.register_event(1, 0);
    let unconnected = owner.socket(2, 1, 0, false).unwrap();
    let events = [
        (-1, POLL_IN),
        (99, POLL_IN),
        (idle, POLL_IN),
        (set, POLL_IN),
        (set, POLL_IN),
        (unconnected, POLL_IN),
    ];
    assert_eq!(
        poll(&mut receiver, &mut client, &events, -1),
        ((3, 0), vec![0, 0x20, 0, 1, 1, 0]),
        "ready descriptors are counted once each, and an unknown one is invalid"
    );
    // Only skipped descriptors: the call sleeps out its timeout.
    assert_eq!(
        poll(&mut receiver, &mut client, &[(-1, POLL_IN)], 20),
        ((0, 0), vec![0])
    );
}
#[test]
fn poll_wait_ends_on_readiness_close_or_timeout() {
    const LIMIT: Duration = Duration::from_secs(10);
    let mut receiver = Receiver::new();
    let runtime = Arc::new(BsdRuntime::default());
    let (mut client, owner) = client_of(&mut receiver, runtime.clone());
    let event = owner.register_event(0, 0);
    let socket = owner.socket(2, 2, 0, false).unwrap();
    owner.bind(socket, ([127, 0, 0, 1], 0).into()).unwrap();
    let address = owner.local_address(socket).unwrap();
    let events = [(event, POLL_IN), (socket, POLL_IN)];
    let expired = poll(&mut receiver, &mut client, &events, 30);
    assert_eq!(expired, ((0, 0), vec![0, 0]));

    let mut poll_during = |timeout: i32, change: &(dyn Fn() + Sync)| {
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(100));
                change();
            });
            let start = Instant::now();
            let (reply, _) = poll(&mut receiver, &mut client, &events, timeout);
            assert!(start.elapsed() < LIMIT);
            reply
        })
    };
    let peer = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let send = || assert_eq!(peer.send_to(b"x", address).unwrap(), 1);
    assert_eq!(poll_during(60_000, &send), (1, 0));
    owner.read(socket, &mut [0; 1]).unwrap();
    // Stopping the game closes the descriptors under a wait without limit. If the close comes
    // first, the descriptors are unknown to the poll.
    let stopped = poll_during(-1, &|| runtime.close_all());
    assert!(matches!(stopped, (-1, 103) | (2, 0)), "{stopped:?}");
}
/// The host wakes a wait for a pending socket error, so Select must count it as ready.
#[cfg(target_os = "linux")]
#[test]
fn select_read_returns_for_a_pending_socket_error() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let closed = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    socket.connect(closed.local_addr().unwrap()).unwrap();
    drop(closed);
    socket.send(b"x").unwrap();
    assert_eq!(owner.register_socket(socket.into(), true), Ok(0));
    let input = receiver.heap + 0x1000;
    let output = receiver.heap + 0x1100;
    receiver.memory.write(input, &[1]).unwrap();
    receiver.memory.write(output, &[0; 8]).unwrap();
    let reply = receiver.call(
        &mut client,
        5,
        &arguments(1, 5_000_000),
        &[],
        &[(input, 1), (input, 0), (input, 0)],
        &[(output, 8), (output, 0), (output, 0)],
    );
    assert_eq!(result(reply), (1, 0));
}
/// Urgent data wakes the host's wait on a read too, which must then not report it.
#[cfg(target_os = "linux")]
#[test]
fn poll_reports_urgent_data_only_on_request() {
    use std::{net::TcpListener, os::fd::AsRawFd};
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let peer = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    let fd = owner.register_socket(socket.into(), true).unwrap();
    // SAFETY: sends one byte from a live buffer on a socket this test owns.
    let sent = unsafe { libc::send(peer.as_raw_fd(), b"x".as_ptr().cast(), 1, libc::MSG_OOB) };
    assert_eq!(sent, 1);
    let urgent = [(fd, POLL_URGENT)];
    assert_eq!(
        poll(&mut receiver, &mut client, &urgent, 5_000),
        ((1, 0), vec![POLL_URGENT])
    );
    let start = Instant::now();
    assert_eq!(
        poll(&mut receiver, &mut client, &[(fd, POLL_IN)], 100),
        ((0, 0), vec![0])
    );
    assert!(start.elapsed() >= Duration::from_millis(100));
}
fn arguments(count: i32, timeout: i32) -> Vec<u8> {
    [count.to_le_bytes(), timeout.to_le_bytes()].concat()
}
fn result(reply: jinnxd_ipc::ServiceReply) -> (i32, i32) {
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data.len(), 8);
    (
        i32::from_le_bytes(reply.data[..4].try_into().unwrap()),
        i32::from_le_bytes(reply.data[4..].try_into().unwrap()),
    )
}
#[test]
fn bsd_select_zero_count_reads_input_but_never_acquires_output() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let fd = owner.register_event(1, 0);
    assert_eq!(fd, 0);
    let input = receiver.heap + 0x1000;
    receiver.memory.write(input, &[1]).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            5,
            &arguments(0, -2),
            &[],
            &[(input, 1), (0xfffffff0, 0), (0xfffffff0, 0)],
            &[(0xfffffff0, 8); 3]
        )),
        (0, 0)
    );
    let DispatchOutcome::Fault(fault) = receiver.dispatch(
        &mut client,
        5,
        &arguments(0, 0),
        &[],
        &[(0xfffffff0, 1), (input, 0), (input, 0)],
        &[],
    ) else {
        panic!("input translation must happen before the zero-count return")
    };
    assert!(matches!(fault, ServiceFault::Host(1)));
}
#[test]
fn select_event_manager_preserves_masks() {
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let fd = owner.register_event(1, 0);
    assert_eq!(fd, 0);
    let input = receiver.heap + 0x1000;
    let output = receiver.heap + 0x1100;
    receiver.memory.write(input, &[1]).unwrap();
    receiver.memory.write(output, &[0x80; 3]).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            5,
            &arguments(-1, -2),
            &[],
            &[(input, 1); 3],
            &[(output, 1), (output + 1, 1), (output + 2, 1)]
        )),
        (0, 0)
    );
    let mut bytes = [0; 3];
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(bytes, [0x80; 3]);
}
#[test]
fn select_retains_socket_identity_and_counts_duplicate_sets() {
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
        time::Duration,
    };
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner) = client(&mut receiver);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        peer.set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        assert_eq!(owner.register_socket(socket.into(), true), Ok(0));
        assert_eq!(owner.duplicate(0), Ok(1));
        peer.write_all(b"ready").unwrap();
        let input = receiver.heap + 0x1000;
        receiver.memory.write(input, &[2]).unwrap();
        let output = receiver.output(staged);
        receiver.memory.write(output, &[0x80; 12]).unwrap();
        assert_eq!(
            result(receiver.call(
                &mut client,
                5,
                &arguments(1, 0),
                &[],
                &[(input, 1), (input, 1), (input + 1, 0)],
                &[(output, 8), (output + 8, 1), (output + 9, 1)]
            )),
            (2, 0)
        );
        let mut bytes = [0; 12];
        receiver.memory.read(output, &mut bytes).unwrap();
        let mut expected = [0x80; 12];
        expected[0] = 0x81;
        expected[8] = 0x81;
        assert_eq!(bytes, expected, "staged {staged}");
    }
}
#[test]
fn select_ready_socket_accepts_negative_microsecond_timeout() {
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
    };
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    assert_eq!(owner.register_socket(socket.into(), true), Ok(0));
    peer.write_all(b"ready").unwrap();
    let input = receiver.heap + 0x1000;
    let output = receiver.heap + 0x1100;
    receiver.memory.write(input, &[1]).unwrap();
    receiver.memory.write(output, &[0x80; 8]).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            5,
            &arguments(1, -2),
            &[],
            &[(input, 1), (input, 0), (input, 0)],
            &[(output, 8), (output, 0), (output, 0)]
        )),
        (1, 0)
    );
    let mut bytes = [0; 8];
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(bytes, [0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80]);
}

#[cfg(target_os = "linux")]
#[test]
fn select_negative_timeout_uses_linux_millisecond_validation() {
    use std::net::{TcpListener, TcpStream};
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    assert_eq!(owner.register_socket(socket.into(), true), Ok(0));
    let input = receiver.heap + 0x1000;
    receiver.memory.write(input, &[1]).unwrap();
    let inputs = [(input, 1), (input, 0), (input, 0)];
    let outputs = [(0xfffffff0, 8); 3];
    let DispatchOutcome::Fault(ServiceFault::Host(code)) =
        receiver.dispatch(&mut client, 5, &arguments(1, -2), &[], &inputs, &outputs)
    else {
        panic!("-2us truncates to zero and reaches output acquisition")
    };
    assert_eq!(
        code,
        jinnxd_kernel::KernelError::InvalidMemoryState.result_code()
    );
    assert_eq!(
        result(receiver.call(&mut client, 5, &arguments(1, -2000), &[], &inputs, &outputs)),
        (-1, 22),
        "timeout validation rejects -2ms before output acquisition"
    );
    owner
        .descriptor(0)
        .unwrap()
        .socket()
        .unwrap()
        .close()
        .unwrap();
    assert_eq!(
        result(receiver.call(&mut client, 5, &arguments(1, -2000), &[], &inputs, &outputs)),
        (-1, 103),
        "socket capture precedes timeout validation failure"
    );
}

#[test]
fn bsd_select_commits_ready_prefix_when_later_mask_index_faults() {
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
    };
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let (mut client, owner) = client(&mut receiver);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        assert_eq!(owner.register_socket(socket.into(), true), Ok(0));
        peer.write_all(b"ready").unwrap();
        let input = receiver.heap + 0x1000;
        receiver.memory.write(input, &[1]).unwrap();
        let output = receiver.output(staged);
        receiver.memory.write(output, &[0x80; 8]).unwrap();
        let DispatchOutcome::Fault(ServiceFault::Native(error)) = receiver.dispatch(
            &mut client,
            5,
            &arguments(1, 0),
            &[],
            &[(input, 1), (input, 1), (input, 0)],
            &[(output, 8), (output + 8, 0), (output + 8, 0)],
        ) else {
            panic!("ready write socket must fault on the empty write mask")
        };
        assert!(error.to_string().contains("Select mask index"), "{error}");
        let mut bytes = [0; 8];
        receiver.memory.read(output, &mut bytes).unwrap();
        assert_eq!(
            bytes,
            [0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
            "staged {staged}"
        );
    }
}

#[test]
fn select_final_duplicate_close_retires_infinite_wait() {
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
        time::{Duration, Instant},
    };
    let timeouts = if cfg!(target_os = "linux") {
        [-1, -1000]
    } else {
        [-1, -2]
    };
    for timeout in timeouts {
        let mut receiver = Receiver::new();
        let (mut client, owner) = client(&mut receiver);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        peer.set_write_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        assert_eq!(owner.register_socket(socket.into(), true), Ok(0));
        assert_eq!(owner.duplicate(0), Ok(1));
        owner.close(0).unwrap();
        let input = receiver.heap + 0x1000;
        let output = receiver.heap + 0x1100;
        receiver.memory.write(input, &[2]).unwrap();
        receiver.memory.write(output, &[0x80; 8]).unwrap();
        let closing = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            owner.close(1)
        });
        // A bounded peer write releases a broken uncancellable wait, so a failed
        // assertion cannot leave this fixture blocked indefinitely.
        let rescue = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(1));
            let _ = peer.write_all(b"rescue");
        });
        let started = Instant::now();
        let outcome = receiver.dispatch(
            &mut client,
            5,
            &arguments(1, timeout),
            &[],
            &[(input, 1), (input, 0), (input, 0)],
            &[(output, 8); 3],
        );
        let elapsed = started.elapsed();
        assert_eq!(closing.join().unwrap(), Ok(()));
        rescue.join().unwrap();
        let DispatchOutcome::Reply(reply) = outcome else {
            panic!("final close must cancel the captured Select socket")
        };
        assert_eq!(result(reply.reply), (-1, 103));
        assert!(elapsed < Duration::from_millis(500), "{elapsed:?}");
        let mut bytes = [0; 8];
        receiver.memory.read(output, &mut bytes).unwrap();
        assert_eq!(bytes, [0x80; 8], "cancellation precedes output acquisition");
    }
}

#[test]
fn bsd_select_preserves_more_than_64_duplicate_native_entries() {
    use std::{
        io::Write,
        net::{TcpListener, TcpStream},
    };
    let mut receiver = Receiver::new();
    let (mut client, owner) = client(&mut receiver);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (socket, _) = listener.accept().unwrap();
    assert_eq!(owner.register_socket(socket.into(), true), Ok(0));
    for fd in 1..70 {
        assert_eq!(owner.duplicate(0), Ok(fd));
    }
    peer.write_all(b"ready").unwrap();
    let input = receiver.heap + 0x1000;
    let output = receiver.heap + 0x1100;
    receiver
        .memory
        .write(
            input,
            &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x3f],
        )
        .unwrap();
    receiver.memory.write(output, &[0x80; 9]).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            5,
            &arguments(1, 0),
            &[],
            &[(input, 9), (input, 0), (input, 0)],
            &[(output, 9), (output, 0), (output, 0)]
        )),
        (70, 0)
    );
    let mut bytes = [0; 9];
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(
        bytes,
        [0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80]
    );
}
