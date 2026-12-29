#![cfg(target_os = "linux")]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
#[path = "support/network_tls.rs"]
mod tls_fixture;
use receiver_fixture::{Receiver, session};

use jinnxd_memory::GuestMemory;
use jinnxd_services::network::{bsd_service::BsdRuntime, ssl_connection::SslConnection};
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

/// Whether the guest's socket, which `probe` shares, holds data or the end of the stream.
fn readable(probe: &TcpStream) -> bool {
    match probe.peek(&mut [0]) {
        Ok(_) => true,
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(error) => panic!("peeking the guest's socket failed: {error}"),
    }
}

#[derive(Debug)]
struct FragmentedRecord {
    socket: TcpStream,
    armed: bool,
    header: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
}
impl Read for FragmentedRecord {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        self.socket.read(bytes)
    }
}
impl Write for FragmentedRecord {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.armed {
            self.armed = false;
            let prefix = bytes.len().min(6);
            self.socket.write_all(&bytes[..prefix])?;
            self.header.send(()).unwrap();
            self.release.recv_timeout(Duration::from_secs(2)).unwrap();
            self.socket.write_all(&bytes[prefix..])?;
            Ok(bytes.len())
        } else {
            self.socket.write(bytes)
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.socket.flush()
    }
}
#[test]
fn ssl_output_disposal_uses_tls_records() {
    tls_fixture::run("ssl_ipc_retained_output_child");
}
#[test]
fn ssl_ipc_retained_output_child() {
    let Some(root) = std::env::var_os("JINNXD_SSL_FIXTURE") else {
        return;
    };
    let root = std::path::PathBuf::from(root);
    let der = tls_fixture::server_certificate(&root);
    for (staged, timed_out) in [(false, false), (true, false), (false, true), (true, true)] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (header, wait_header) = mpsc::channel();
        let (release_record, wait_record) = mpsc::channel();
        let (start_record, wait_start) = mpsc::channel();
        let server_root = root.clone();
        let peer = std::thread::spawn(move || {
            let socket = listener.accept().unwrap().0;
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            socket
                .set_write_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut tls = tls_fixture::accept(
                &server_root,
                &[&rustls::version::TLS12],
                FragmentedRecord {
                    socket,
                    armed: false,
                    header,
                    release: wait_record,
                },
            )
            .unwrap();
            wait_start.recv_timeout(Duration::from_secs(2)).unwrap();
            tls.sock.armed = true;
            tls.write_all(b"read").unwrap();
            if !timed_out {
                let mut received = [0; 4];
                tls.read_exact(&mut received).unwrap();
                assert_eq!(&received, b"send");
            }
        });
        let mut receiver = Receiver::new();
        let runtime = Arc::new(BsdRuntime::default());
        let owner = receiver.initialize_bsd(runtime.clone());
        let socket = TcpStream::connect(address).unwrap();
        socket
            .set_read_timeout(Some(if timed_out {
                Duration::from_millis(100)
            } else {
                Duration::from_secs(2)
            }))
            .unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let probe = socket.try_clone().unwrap();
        let fd = owner.register_socket(socket.into(), true).unwrap();
        let mut ssl = session(Arc::new(SslConnection::new(
            runtime,
            receiver.thread.ipc_context().process.process_id,
            32,
            Arc::new(std::sync::atomic::AtomicU32::new(0)),
        )));
        assert_eq!(
            receiver
                .call(&mut ssl, 0, &fd.to_le_bytes(), &[], &[], &[])
                .result,
            0
        );
        let hostname = receiver.heap + 0x1000;
        receiver.memory.write(hostname, b"localhost\0").unwrap();
        assert_eq!(
            receiver
                .call(&mut ssl, 1, &[], &[], &[(hostname, 10)], &[])
                .result,
            0
        );
        assert_eq!(
            receiver
                .call(
                    &mut ssl,
                    22,
                    &[1u32.to_le_bytes(), 1u32.to_le_bytes()].concat(),
                    &[],
                    &[],
                    &[]
                )
                .result,
            0
        );
        let certificate = receiver.heap + 0x8000;
        receiver
            .memory
            .write(certificate, &vec![0xa5; der.len() + 3])
            .unwrap();
        let reply = receiver.call(
            &mut ssl,
            9,
            &[],
            &[],
            &[],
            &[(certificate, (der.len() + 3) as u64)],
        );
        assert_eq!(reply.result, 0);
        assert_eq!(
            reply.data,
            [(der.len() as u32).to_le_bytes(), 1u32.to_le_bytes()].concat()
        );
        let mut actual = vec![0; der.len() + 3];
        receiver.memory.read(certificate, &mut actual).unwrap();
        assert_eq!(&actual[..der.len()], der);
        assert_eq!(&actual[der.len()..], [0xa5; 3]);
        let output = receiver.output(staged);
        receiver.memory.write(output, &[0xa5; 8]).unwrap();
        let mut acquired = receiver.server.acquire_writable_region(output, 8).unwrap();
        acquired.write(7, &[0x2a]).unwrap();
        let mut visible = [0];
        receiver.memory.read(output + 7, &mut visible).unwrap();
        assert_eq!(
            visible,
            if staged { [0xa5] } else { [0x2a] },
            "receiver view write visibility"
        );
        drop(acquired);
        receiver.memory.write(output, &[0xa5; 8]).unwrap();
        let mut tail = receiver
            .server
            .acquire_writable_region(output + 4, 4)
            .unwrap();
        start_record.send(()).unwrap();
        wait_header.recv_timeout(Duration::from_secs(2)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        while !readable(&probe) {
            assert!(
                Instant::now() < deadline,
                "held TLS record header did not reach receiver"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let writer_release = release_record.clone();
        let writer = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(1);
            loop {
                if !readable(&probe) {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "SSL read did not consume the held record header"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            tail.write(0, &[0x3c; 4]).unwrap();
            tail.commit().unwrap();
            if !timed_out {
                writer_release.send(()).unwrap();
            }
        });
        let reply = receiver.call(&mut ssl, 10, &[], &[], &[], &[(output, 8)]);
        assert_eq!(reply.result, if timed_out { (205 << 9) | 123 } else { 0 });
        if timed_out {
            assert!(reply.data.is_empty());
        } else {
            assert_eq!(reply.data, 4i32.to_le_bytes());
        }
        writer.join().unwrap();
        let mut actual = [0; 8];
        receiver.memory.read(output, &mut actual).unwrap();
        if timed_out {
            release_record.send(()).unwrap();
        } else {
            receiver.memory.write(hostname, b"send").unwrap();
            let reply = receiver.call(&mut ssl, 11, &[], &[], &[(hostname, 4)], &[]);
            assert_eq!(reply.result, 0);
            assert_eq!(reply.data, 4i32.to_le_bytes());
        }
        peer.join().unwrap();
        ssl.close().unwrap();
        owner.close(fd).unwrap();
        assert_eq!(&actual[..4], if timed_out { &[0xa5; 4] } else { b"read" });
        assert_eq!(
            &actual[4..],
            if staged { &[0xa5; 4] } else { &[0x3c; 4] },
            "writeback after failure, staged={staged}, timeout={timed_out}"
        );
    }
}

#[test]
fn ssl_handshake_constructor_failure_retains_stream() {
    tls_fixture::run("ssl_repeated_handshake_retained_stream_child");
}
#[test]
fn ssl_repeated_handshake_retained_stream_child() {
    use jinnxd_ipc::{DispatchOutcome, ServiceFault};
    use jinnxd_services::network::bsd_service::BsdService;
    let Some(root) = std::env::var_os("JINNXD_SSL_FIXTURE") else {
        return;
    };
    let root = std::path::PathBuf::from(root);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let peer = std::thread::spawn(move || {
        let socket = listener.accept().unwrap().0;
        socket
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut tls = tls_fixture::accept(&root, &[&rustls::version::TLS12], socket).unwrap();
        let mut bytes = [0; 4];
        tls.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"send");
        tls.write_all(b"read").unwrap();
    });
    let mut receiver = Receiver::new();
    let runtime = Arc::new(BsdRuntime::default());
    let owner = receiver.initialize_bsd(runtime.clone());
    let socket = TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    socket
        .set_write_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let probe = socket.try_clone().unwrap();
    let fd = owner.register_socket(socket.into(), true).unwrap();
    let mut bsd = session(Arc::new(BsdService::new(runtime.clone(), false)));
    let transfer = {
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
    receiver.call(&mut bsd, 0, &[0; 48], &[transfer], &[], &[]);
    let mut ssl = session(Arc::new(SslConnection::new(
        runtime,
        receiver.thread.ipc_context().process.process_id,
        32,
        Arc::new(std::sync::atomic::AtomicU32::new(0)),
    )));
    receiver.call(&mut ssl, 0, &fd.to_le_bytes(), &[], &[], &[]);
    let input = receiver.heap + 0x1000;
    receiver.memory.write(input, b"localhost").unwrap();
    receiver.call(&mut ssl, 1, &[], &[], &[(input, 9)], &[]);
    receiver.call(&mut ssl, 8, &[], &[], &[], &[]);
    let output = receiver.heap + 0x2000;
    let reply = receiver.call(
        &mut bsd,
        8,
        &[fd.to_le_bytes(), 1u32.to_le_bytes()].concat(),
        &[],
        &[],
        &[(output, 1)],
    );
    assert_eq!(
        reply.data,
        [(-1i32).to_le_bytes(), 22i32.to_le_bytes()].concat()
    );
    let DispatchOutcome::Fault(ServiceFault::Native(error)) =
        receiver.dispatch(&mut ssl, 8, &[], &[], &[], &[])
    else {
        panic!("TLS handshake on a logically disconnected socket must fail")
    };
    assert!(error.to_string().contains("connected socket"), "{error}");
    receiver.memory.write(input, b"send").unwrap();
    let reply = receiver.call(&mut ssl, 11, &[], &[], &[(input, 4)], &[]);
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 4i32.to_le_bytes());
    let deadline = Instant::now() + Duration::from_secs(2);
    while !readable(&probe) {
        assert!(Instant::now() < deadline, "peer response did not arrive");
        std::thread::sleep(Duration::from_millis(1));
    }
    let reply = receiver.call(&mut ssl, 10, &[], &[], &[], &[(output, 4)]);
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 4i32.to_le_bytes());
    let mut bytes = [0; 4];
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(&bytes, b"read");
    peer.join().unwrap();
    // The peer closes without close_notify, which ends the stream for the guest.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !readable(&probe) {
        assert!(Instant::now() < deadline, "peer close did not arrive");
        std::thread::sleep(Duration::from_millis(1));
    }
    let reply = receiver.call(&mut ssl, 10, &[], &[], &[], &[(output, 4)]);
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 0i32.to_le_bytes());
    ssl.close().unwrap();
    owner.close(fd).unwrap();
}
