#[expect(
    dead_code,
    reason = "this test binary uses only part of the shared native receiver and BSD helpers"
)]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_ipc::{CmifAlignment, DispatchOutcome, Message, ServiceFault};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::{bsd_service::BsdRuntime, ssl_connection::SslConnection};
use receiver_fixture::{Receiver, session};
use std::sync::{Arc, atomic::AtomicU32};

#[test]
fn ssl_failed_input_replaces_alpn_but_preserves_hostname() {
    let mut receiver = Receiver::new();
    let mut connection = session(Arc::new(SslConnection::new(
        Arc::new(BsdRuntime::default()),
        0,
        32,
        Arc::new(AtomicU32::new(0)),
    )));
    let address = receiver.heap;
    receiver.memory.write(address, b"old!").unwrap();
    receiver.call(&mut connection, 1, &[], &[], &[(address, 4)], &[]);
    receiver.call(&mut connection, 26, &[], &[], &[(address, 4)], &[]);
    for command in [1u32, 26] {
        let mut wire = [0; 64];
        wire[..4].copy_from_slice(&(4u32 | 1 << 20).to_le_bytes());
        wire[4..8].copy_from_slice(&8u32.to_le_bytes());
        wire[8..12].copy_from_slice(&6u32.to_le_bytes());
        wire[12..16].copy_from_slice(&0xfffffff0u32.to_le_bytes());
        wire[32..36].copy_from_slice(b"SFCI");
        wire[40..44].copy_from_slice(&command.to_le_bytes());
        let message = Message::decode(&wire).unwrap();
        let DispatchOutcome::Fault(fault) =
            connection.dispatch(&message, CmifAlignment::MessageStart, &mut receiver)
        else {
            panic!("unmapped input must propagate its memory fault")
        };
        assert!(matches!(fault, ServiceFault::Host(1)), "{fault:?}");
    }
    let output = address + 0x100;
    receiver.memory.write(output, &[0xa5; 8]).unwrap();
    let reply = receiver.call(&mut connection, 5, &[], &[], &[], &[(output, 8)]);
    assert_eq!(reply.data, 4u32.to_le_bytes());
    let mut bytes = [0; 8];
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(bytes, [b'o', b'l', b'd', b'!', 0xa5, 0xa5, 0xa5, 0xa5]);
    let reply = receiver.call(&mut connection, 27, &[], &[], &[], &[(output, 2)]);
    assert_eq!(reply.data, 6i32.to_le_bytes());
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(bytes, [0, 0, 0, 0, 0, 0, 0xa5, 0xa5]);
}

#[test]
fn ssl_hostname_overflow_publishes_ascii_prefix() {
    for staged in [false, true] {
        let mut receiver = Receiver::new();
        let mut connection = session(Arc::new(SslConnection::new(
            Arc::new(BsdRuntime::default()),
            0,
            32,
            Arc::new(AtomicU32::new(0)),
        )));
        let hostname = receiver.heap + 0x1000;
        receiver.memory.write(hostname, b"abcd").unwrap();
        receiver.call(&mut connection, 1, &[], &[], &[(hostname, 4)], &[]);
        let output = receiver.output(staged);
        receiver.memory.write(output, &[0xa5; 8]).unwrap();
        let DispatchOutcome::Fault(ServiceFault::Native(error)) =
            receiver.dispatch(&mut connection, 5, &[], &[], &[], &[(output + 3, 2)])
        else {
            panic!("short hostname destination must retain the Native overflow")
        };
        assert!(error.to_string().contains("too short"), "{error}");
        let mut bytes = [0; 8];
        receiver.memory.read(output, &mut bytes).unwrap();
        assert_eq!(bytes, [0xa5, 0xa5, 0xa5, b'a', b'b', 0xa5, 0xa5, 0xa5]);
        receiver.memory.write(output, &[0xa5; 8]).unwrap();
        let reply = receiver.call(&mut connection, 5, &[], &[], &[], &[(output, 8)]);
        assert_eq!(reply.data, 4u32.to_le_bytes());
        receiver.memory.read(output, &mut bytes).unwrap();
        assert_eq!(bytes, [b'a', b'b', b'c', b'd', 0xa5, 0xa5, 0xa5, 0xa5]);
        connection.close().unwrap();
    }
}
