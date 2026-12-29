#[expect(
    dead_code,
    reason = "this test binary uses only part of the shared native receiver and BSD helpers"
)]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;

use jinnxd_ipc::ServiceSession;
use jinnxd_ipc::{DispatchOutcome, ServiceFault, ServiceReply};
use jinnxd_services::network::bsd_service::{BsdRuntime, BsdService};
use receiver_fixture::{Receiver, session};
use std::sync::Arc;

fn arguments(family: i32, kind: i32, protocol: i32) -> Vec<u8> {
    [family, kind, protocol]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect()
}
fn result(reply: ServiceReply) -> (i32, i32) {
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data.len(), 8);
    (
        i32::from_le_bytes(reply.data[..4].try_into().unwrap()),
        i32::from_le_bytes(reply.data[4..].try_into().unwrap()),
    )
}
fn client(receiver: &mut Receiver) -> (ServiceSession, Arc<BsdRuntime>) {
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
    (client, runtime)
}

#[test]
fn socket_exempt_checks_creation_before_context() {
    let mut receiver = Receiver::new();
    let mut client = session(Arc::new(BsdService::new(
        Arc::new(BsdRuntime::default()),
        false,
    )));
    for (input, expected) in [
        (arguments(-1, 1, 0), (-1, 93)),
        (arguments(2, 5, 0), (-1, 2)),
        (arguments(2, 3, 0), (-1, 2)),
    ] {
        assert_eq!(
            result(receiver.call(&mut client, 3, &input, &[], &[], &[])),
            expected
        );
    }
    let DispatchOutcome::Fault(ServiceFault::Native(error)) =
        receiver.dispatch(&mut client, 3, &arguments(6, 1, 0), &[], &[], &[])
    else {
        panic!("address-family conversion precedes the nullable context")
    };
    assert_eq!(error.to_string(), "unsupported address family");
}

#[cfg(windows)]
#[test]
fn windows_socket_exempt_retains_fd_after_disconnect_error() {
    let mut receiver = Receiver::new();
    let (mut client, runtime) = client(&mut receiver);
    let DispatchOutcome::Fault(ServiceFault::Native(error)) =
        receiver.dispatch(&mut client, 3, &arguments(2, 1, 0), &[], &[], &[])
    else {
        panic!("DisconnectEx requires a connected socket")
    };
    // WinSock documents WSAENOTCONN for a socket outside the connected state.
    assert_eq!(error.to_string(), "BSD errno 107");
    let owner = runtime
        .context(receiver.thread.ipc_context().process.process_id)
        .unwrap();
    let descriptor = owner.descriptor(0).unwrap();
    assert!(!descriptor.is_closed());
    assert_eq!(owner.blocking(0), Ok(true));
    assert_eq!(
        result(receiver.call(&mut client, 26, &0i32.to_le_bytes(), &[], &[], &[])),
        (0, 0)
    );
    assert!(descriptor.is_closed());
}

#[cfg(target_os = "linux")]
#[test]
fn socket_exempt_retains_fd_after_disconnect_error() {
    for kind in [1, 2, 1 | 0x20000000] {
        let mut receiver = Receiver::new();
        let (mut client, runtime) = client(&mut receiver);
        let DispatchOutcome::Fault(ServiceFault::Native(error)) =
            receiver.dispatch(&mut client, 3, &arguments(2, kind, 0), &[], &[], &[])
        else {
            panic!("fresh exempt socket reports the native disconnect failure")
        };
        assert_eq!(error.to_string(), "BSD errno 107");
        let owner = runtime
            .context(receiver.thread.ipc_context().process.process_id)
            .unwrap();
        let descriptor = owner.descriptor(0).unwrap();
        assert!(!descriptor.is_closed());
        assert_eq!(owner.blocking(0), Ok(kind & 0x20000000 == 0));
        assert_eq!(
            result(receiver.call(&mut client, 2, &arguments(2, 1, 0), &[], &[], &[])),
            (1, 0)
        );
        assert_eq!(
            result(receiver.call(&mut client, 26, &0i32.to_le_bytes(), &[], &[], &[])),
            (0, 0)
        );
        assert!(descriptor.is_closed());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn socket_exempt_disconnect_failure_prevents_connect() {
    let mut receiver = Receiver::new();
    let (mut client, runtime) = client(&mut receiver);
    assert!(matches!(
        receiver.dispatch(&mut client, 3, &arguments(2, 1, 0), &[], &[], &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let owner = runtime
        .context(receiver.thread.ipc_context().process.process_id)
        .unwrap();
    assert!(owner.descriptor(0).is_ok());
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let mut sockaddr = [0; 16];
    sockaddr[1] = 2;
    sockaddr[2..4].copy_from_slice(&address.port().to_be_bytes());
    sockaddr[4..8].copy_from_slice(&[127, 0, 0, 1]);
    use jinnxd_memory::GuestMemory;
    let input = receiver.heap + 0x1000;
    receiver.memory.write(input, &sockaddr).unwrap();
    assert_eq!(
        result(receiver.call(
            &mut client,
            14,
            &0i32.to_le_bytes(),
            &[],
            &[(input, 16)],
            &[]
        )),
        (-1, 106)
    );
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    assert!(!owner.descriptor(0).unwrap().is_closed());
}
