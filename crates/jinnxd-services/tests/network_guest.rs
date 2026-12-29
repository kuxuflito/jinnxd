#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

#[expect(
    dead_code,
    reason = "this test uses the certificate catalog fixture but not the store or override helpers"
)]
#[path = "support/network_certificates.rs"]
mod certificate_fixture;
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, SvcCall,
    service_host::{HostedOptions, HostedRunError, HostedService, ServiceStorage, start_hle},
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::bsd_service::{BsdRuntime, BsdService};
use std::sync::Arc;
use support::GuestRuntime;

/// Network request encoder for PID, copied-handle and map-alias layouts.
#[expect(
    clippy::too_many_arguments,
    reason = "wire requests specify scalar data, copied handles and each independent HIPC descriptor family"
)]
fn exchange_message(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    copy: &[u32],
    send_pid: bool,
    send: &[(u64, u64)],
    receive: &[(u64, u64)],
) -> Result<Vec<u8>, HostedRunError> {
    let context = thread.ipc_context().clone();
    let special = send_pid || !copy.is_empty();
    let mut bytes = vec![0; 0x100];
    let word0 = 4 | ((send.len() as u32) << 20) | ((receive.len() as u32) << 24);
    bytes[..4].copy_from_slice(&word0.to_le_bytes());
    bytes[4..8].copy_from_slice(
        &(((32 + data.len()).div_ceil(4) as u32) | (u32::from(special) << 31)).to_le_bytes(),
    );
    let mut position = 8;
    if special {
        bytes[position..position + 4]
            .copy_from_slice(&(u32::from(send_pid) | ((copy.len() as u32) << 1)).to_le_bytes());
        position += 4;
        if send_pid {
            position += 8;
        }
        for handle in copy {
            bytes[position..position + 4].copy_from_slice(&handle.to_le_bytes());
            position += 4;
        }
    }
    for &(address, size) in send.iter().chain(receive) {
        let high = (((address >> 32) as u32 & 15) << 28)
            | (((address >> 36) as u32 & 7) << 2)
            | (((size >> 32) as u32 & 15) << 24);
        for word in [size as u32, address as u32, high] {
            bytes[position..position + 4].copy_from_slice(&word.to_le_bytes());
            position += 4;
        }
    }
    let cmif = position.next_multiple_of(16);
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&command.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0,
        "network request handle {handle}, command {command}"
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    Ok(bytes)
}
#[expect(
    clippy::too_many_arguments,
    reason = "wire requests specify scalar data, copied handles and each independent HIPC descriptor family"
)]
fn exchange(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    copy: &[u32],
    send_pid: bool,
    send: &[(u64, u64)],
    receive: &[(u64, u64)],
) -> Result<Vec<u8>, HostedRunError> {
    let bytes = exchange_message(thread, handle, command, data, copy, send_pid, send, receive)?;
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(&raw[..4], b"SFCO");
    Ok(raw.to_vec())
}
#[expect(
    clippy::too_many_arguments,
    reason = "wire requests specify scalar data, copied handles and each independent HIPC descriptor family"
)]
fn request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    copy: &[u32],
    send_pid: bool,
    send: &[(u64, u64)],
    receive: &[(u64, u64)],
) -> Result<Vec<u8>, HostedRunError> {
    let raw = exchange(thread, handle, command, data, copy, send_pid, send, receive)?;
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
    let length = if matches!(command, 15 | 16) && raw[16..24] == [0; 8] {
        20
    } else if matches!(command, 0) {
        4
    } else {
        8
    };
    Ok(raw[16..16 + length].to_vec())
}
fn pair(runtime: &GuestRuntime, state: Arc<BsdRuntime>) {
    pair_with_option_audit(runtime, state, None);
}
fn pair_with_option_audit(
    runtime: &GuestRuntime,
    state: Arc<BsdRuntime>,
    audit: Option<Arc<std::sync::Mutex<Vec<u8>>>>,
) {
    let owner = start_hle(
        &runtime.processes,
        b"Bsd",
        HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
        None,
    )
    .unwrap();
    let server = owner.server().unwrap();
    if audit.is_none() {
        for (name, factory) in jinnxd_services::network::bsd_service::hle_factories(state, server) {
            runtime.services.register_factory(name, factory).unwrap();
        }
        return;
    }
    for (name, privileged) in [(*b"bsd:u\0\0\0", false), (*b"bsd:s\0\0\0", true)] {
        let state = state.clone();
        let server = server.clone();
        let audit = audit.clone();
        runtime
            .services
            .register_factory(
                ServiceName(name),
                Arc::new(move |_| {
                    let bsd = BsdService::new(state.clone(), privileged);
                    let object: jinnxd_ipc::ServiceObject = match &audit {
                        Some(bytes) => Arc::new(OptionAudit {
                            bsd,
                            bytes: bytes.clone(),
                        }),
                        None => Arc::new(bsd),
                    };
                    Ok(HostedService {
                        object,
                        server: Some(server.clone()),
                    })
                }),
            )
            .unwrap();
    }
}
// Only initializes/observes bytes in the actual receiving process. The BSD
// handler still acquires the kernel's real region and owns all descriptor work.
struct OptionAudit {
    bsd: BsdService,
    bytes: Arc<std::sync::Mutex<Vec<u8>>>,
}
impl jinnxd_ipc::Service for OptionAudit {
    fn command(&self, protocol: jinnxd_ipc::Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.bsd.command(protocol, id)
    }
    fn dispatch(&self, context: &mut jinnxd_ipc::RequestContext<'_>) -> jinnxd_ipc::ServiceReply {
        if context.command_id != 17 {
            return self.bsd.dispatch(context);
        }
        let output = context.output_buffer(0);
        assert!(output.size <= 16);
        context
            .host
            .write(output.address, &vec![0x55; output.size as usize])
            .unwrap();
        let reply = self.bsd.dispatch(context);
        let mut bytes = vec![0; output.size as usize];
        context.host.read(output.address, &mut bytes).unwrap();
        *self.bytes.lock().unwrap() = bytes;
        reply
    }
}
fn result(data: &[u8]) -> (i32, i32) {
    (
        i32::from_le_bytes(data[..4].try_into().unwrap()),
        i32::from_le_bytes(data[4..8].try_into().unwrap()),
    )
}

#[test]
fn bsd_initialize_retires_copied_memory_and_shares_pid_events() {
    let runtime = GuestRuntime::new();
    let state = Arc::new(BsdRuntime::default());
    pair(&runtime, state.clone());
    let (client, thread) = runtime.client();
    let pid = client.identity().id;
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let heap = heap.outputs[0];
        let transfer = thread.call(SvcCall::CreateTransferMemory {
            address: heap,
            size: 0x1000,
            permission: 0,
        })?;
        assert_eq!(transfer.result, 0);
        let transfer = transfer.outputs[0] as u32;
        let user = sm.get_service(thread, ServiceName(*b"bsd:u\0\0\0"))?;
        let data = request(thread, user, 0, &[0; 48], &[transfer], true, &[], &[])?;
        assert_eq!(i32::from_le_bytes(data[..4].try_into().unwrap()), 0);
        assert!(
            state.context(pid).is_some(),
            "Initialize must use kernel-supplied PID"
        );
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: transfer as i32
                })?
                .result,
            0
        );
        let transfer = thread.call(SvcCall::CreateTransferMemory {
            address: heap,
            size: 0x1000,
            permission: 0,
        })?;
        assert_eq!(
            transfer.result, 0,
            "copied transfer memory must retire and release the original reservation"
        );
        let transfer = transfer.outputs[0] as u32;
        let mut event = [0; 16];
        event[..4].copy_from_slice(&1u32.to_le_bytes());
        event[8..].copy_from_slice(&2u64.to_le_bytes());
        assert_eq!(
            result(&request(thread, user, 31, &event, &[], false, &[], &[])?),
            (0, 0)
        );
        assert_eq!(
            result(&request(thread, user, 31, &event, &[], false, &[], &[])?),
            (1, 0)
        );
        let memory = thread.ipc_context().process.memory.clone();
        let poll_record = |fd: i32, requested: u16, returned: u16| {
            [
                fd.to_le_bytes().as_slice(),
                requested.to_le_bytes().as_slice(),
                returned.to_le_bytes().as_slice(),
            ]
            .concat()
        };
        // A ready event returns immediately and overwrites only its returned mask.
        memory
            .write(heap + 0x1100, &poll_record(0, 3, 0x55))
            .unwrap();
        let poll = [1i32.to_le_bytes(), 0i32.to_le_bytes()].concat();
        assert_eq!(
            result(&request(
                thread,
                user,
                6,
                &poll,
                &[],
                false,
                &[(heap + 0x1100, 8)],
                &[(heap + 0x1200, 8)]
            )?),
            (1, 0)
        );
        let mut actual = [0; 8];
        memory.read(heap + 0x1200, &mut actual).unwrap();
        assert_eq!(actual.as_slice(), poll_record(0, 3, 3));
        memory.write(heap + 0x1000, &[0xa5; 16]).unwrap();
        assert_eq!(
            result(&request(
                thread,
                user,
                25,
                &0i32.to_le_bytes(),
                &[],
                false,
                &[],
                &[(heap + 0x1000, 16)]
            )?),
            (8, 0)
        );
        let mut counter = [0; 8];
        memory.read(heap + 0x1000, &mut counter).unwrap();
        assert_eq!(u64::from_le_bytes(counter), 1);
        memory.read(heap + 0x1008, &mut counter).unwrap();
        assert_eq!(
            counter, [0; 8],
            "receive-only map alias starts with zeroed receiver bytes"
        );
        // Event 0 still contains one; consume it, so a timeout-zero Poll finds nothing ready.
        request(
            thread,
            user,
            25,
            &0i32.to_le_bytes(),
            &[],
            false,
            &[],
            &[(heap + 0x1000, 8)],
        )?;
        memory
            .write(heap + 0x1100, &poll_record(0, 1, 0x55))
            .unwrap();
        assert_eq!(
            result(&request(
                thread,
                user,
                6,
                &poll,
                &[],
                false,
                &[(heap + 0x1100, 8)],
                &[(heap + 0x1200, 8)]
            )?),
            (0, 0)
        );
        memory.read(heap + 0x1200, &mut actual).unwrap();
        assert_eq!(
            actual.as_slice(),
            poll_record(0, 1, 0),
            "an event with nothing to report clears its returned bits"
        );
        memory.write(heap + 0x1000, &3u64.to_le_bytes()).unwrap();
        assert_eq!(
            result(&request(
                thread,
                user,
                24,
                &0i32.to_le_bytes(),
                &[],
                false,
                &[(heap + 0x1000, 8)],
                &[]
            )?),
            (8, 0)
        );
        let system = sm.get_service(thread, ServiceName(*b"bsd:s\0\0\0"))?;
        request(thread, system, 0, &[0; 48], &[transfer], true, &[], &[])?;
        let mut duplicate = [0; 12];
        duplicate[4..].copy_from_slice(&0x12345678u64.to_le_bytes());
        assert_eq!(
            result(&request(
                thread,
                system,
                27,
                &duplicate,
                &[],
                false,
                &[],
                &[]
            )?),
            (2, 0)
        );
        assert_eq!(
            result(&request(
                thread,
                user,
                27,
                &duplicate,
                &[],
                false,
                &[],
                &[]
            )?),
            (-1, 2)
        );
        assert_eq!(
            result(&request(
                thread,
                user,
                26,
                &0i32.to_le_bytes(),
                &[],
                false,
                &[],
                &[]
            )?),
            (0, 0)
        );
        assert!(
            state
                .context(pid)
                .unwrap()
                .descriptor(2)
                .unwrap()
                .is_closed(),
            "event zero starts with no descriptor references"
        );
        for handle in [user, system, transfer] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
}

#[test]
fn bsd_guest_tcp_io_preserves_sockaddr_response_order() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        time::{Duration, Instant},
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let peer = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut peer = loop {
            match listener.accept() {
                Ok((peer, _)) => break peer,
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && Instant::now() < deadline =>
                {
                    std::thread::yield_now()
                }
                Err(error) => return Err(error),
            }
        };
        peer.set_read_timeout(Some(Duration::from_secs(1)))?;
        peer.set_write_timeout(Some(Duration::from_secs(1)))?;
        let mut bytes = [0; 4];
        peer.read_exact(&mut bytes)?;
        if &bytes != b"ping" {
            return Err(std::io::Error::other("unexpected guest payload"));
        }
        peer.write_all(b"ok")
    });
    let runtime = GuestRuntime::new();
    let state = Arc::new(BsdRuntime::default());
    pair(&runtime, state);
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let heap = heap.outputs[0];
        let transfer = thread.call(SvcCall::CreateTransferMemory {
            address: heap,
            size: 0x1000,
            permission: 0,
        })?;
        assert_eq!(transfer.result, 0);
        let transfer = transfer.outputs[0] as u32;
        let handle = sm.get_service(thread, ServiceName(*b"bsd:u\0\0\0"))?;
        request(thread, handle, 0, &[0; 48], &[transfer], true, &[], &[])?;
        let data: Vec<_> = [2i32, 1, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(
            result_values(&request(thread, handle, 2, &data, &[], false, &[], &[])?),
            [0, 0]
        );
        let memory = thread.ipc_context().process.memory.clone();
        let mut address = [0; 16];
        address[0] = 16;
        address[1] = 2;
        address[2..4].copy_from_slice(&port.to_be_bytes());
        address[4..8].copy_from_slice(&[127, 0, 0, 1]);
        memory.write(heap + 0x1000, &address).unwrap();
        assert_eq!(
            result_values(&request(
                thread,
                handle,
                14,
                &0i32.to_le_bytes(),
                &[],
                false,
                &[(heap + 0x1000, 16)],
                &[]
            )?),
            [0, 0]
        );
        for command in [15, 16] {
            let reply = request(
                thread,
                handle,
                command,
                &0i32.to_le_bytes(),
                &[],
                false,
                &[],
                &[(heap + 0x1000, 16)],
            )?;
            // Successful address queries write a result, address length, then a second result.
            assert_eq!(result_values(&reply), [0, 0, 16, 0, 0]);
            let mut actual = [0; 16];
            memory.read(heap + 0x1000, &mut actual).unwrap();
            assert_eq!(&actual[..2], &[0, 2]);
            assert_eq!(&actual[4..8], &[127, 0, 0, 1]);
            if command == 15 {
                assert_eq!(&actual[2..4], &port.to_be_bytes());
            }
        }
        memory.write(heap + 0x1000, b"ping").unwrap();
        assert_eq!(
            result_values(&request(
                thread,
                handle,
                10,
                &[0; 8],
                &[],
                false,
                &[(heap + 0x1000, 4)],
                &[]
            )?),
            [4, 0]
        );
        assert_eq!(
            result_values(&request(
                thread,
                handle,
                8,
                &[0; 8],
                &[],
                false,
                &[],
                &[(heap + 0x1000, 2)]
            )?),
            [2, 0]
        );
        let mut bytes = [0; 2];
        memory.read(heap + 0x1000, &mut bytes).unwrap();
        assert_eq!(&bytes, b"ok");
        assert_eq!(
            result_values(&request(
                thread,
                handle,
                26,
                &0i32.to_le_bytes(),
                &[],
                false,
                &[],
                &[]
            )?),
            [0, 0]
        );
        for handle in [handle, transfer] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
    let peer = peer.join().unwrap();
    peer.unwrap();
}
fn result_values(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

#[test]
#[cfg(target_os = "linux")]
fn bsd_get_sock_opt_uses_receiver_memory_and_mutates_errors() {
    let runtime = GuestRuntime::new();
    let state = Arc::new(BsdRuntime::default());
    let audit = Arc::new(std::sync::Mutex::new(Vec::new()));
    pair_with_option_audit(&runtime, state, Some(audit.clone()));
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let heap = heap.outputs[0];
        let transfer = thread.call(SvcCall::CreateTransferMemory {
            address: heap,
            size: 0x1000,
            permission: 0,
        })?;
        assert_eq!(transfer.result, 0);
        let transfer = transfer.outputs[0] as u32;
        let user = sm.get_service(thread, ServiceName(*b"bsd:u\0\0\0"))?;
        request(thread, user, 0, &[0; 48], &[transfer], true, &[], &[])?;
        let parameters = [2i32.to_le_bytes(), 1i32.to_le_bytes(), 0i32.to_le_bytes()].concat();
        let data = request(thread, user, 2, &parameters, &[], false, &[], &[])?;
        let (fd, errno) = result(&data);
        assert_eq!(errno, 0);
        let get = |fd: i32, option: i32| {
            [
                fd.to_le_bytes(),
                65535i32.to_le_bytes(),
                option.to_le_bytes(),
            ]
            .concat()
        };
        for size in [0, 1, 4, 8] {
            assert_eq!(
                result(&request(
                    thread,
                    user,
                    17,
                    &get(fd, 0x1008),
                    &[],
                    false,
                    &[],
                    &[(heap + 0x1000, size)]
                )?),
                if size < 4 { (-1, 95) } else { (0, 0) }
            );
            let expected = if size < 4 {
                vec![0x55; size as usize]
            } else {
                let mut bytes = vec![0; size as usize];
                bytes[..4].copy_from_slice(&1i32.to_le_bytes());
                bytes
            };
            assert_eq!(*audit.lock().unwrap(), expected);
        }
        for (fd, option, errno, expected) in [
            (fd, 0x400, 95, vec![0; 8]), // Valid but unmapped: Clear is visible before error return.
            (fd, 0x1008, 0, vec![1, 0, 0, 0, 0, 0, 0, 0]),
            (fd, 0x4000, 95, vec![0x55; 8]), // Wrong direction: no mutation.
            (fd, -1, 92, vec![0x55; 8]),
            (-1, 0x400, 9, vec![0x55; 8]), // Invalid descriptor precedes option validation.
        ] {
            assert_eq!(
                result(&request(
                    thread,
                    user,
                    17,
                    &get(fd, option),
                    &[],
                    false,
                    &[],
                    &[(heap + 0x1000, 8)]
                )?),
                if errno == 0 { (0, 0) } else { (-1, errno) }
            );
            assert_eq!(*audit.lock().unwrap(), expected);
        }
        request(thread, user, 26, &fd.to_le_bytes(), &[], false, &[], &[])?;
        for handle in [user, transfer] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
}

#[test]
fn ssl_uses_bsd_pid_and_retained_receive_regions() {
    use jinnxd_services::network::ssl_connection::SslConnection;
    use std::net::{TcpListener, TcpStream};
    let runtime = GuestRuntime::new();
    let state = Arc::new(BsdRuntime::default());
    pair(&runtime, state.clone());
    let (client, thread) = runtime.client();
    let pid = client.identity().id;
    let connection = Arc::new(SslConnection::new(
        state.clone(),
        pid,
        32,
        Arc::new(std::sync::atomic::AtomicU32::new(0)),
    ));
    let object = connection.clone();
    // This fixture exposes the connection child directly; root/context creation
    // has separate PID and child-export ordering requirements.
    let name = ServiceName(*b"ssl\0\0\0\0\0");
    runtime
        .services
        .register_factory(
            name,
            Arc::new(move |_| {
                Ok(HostedService {
                    object: object.clone(),
                    server: None,
                })
            }),
        )
        .unwrap();
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let memory = thread.ipc_context().process.memory.clone();
        let ssl = sm.get_service(thread, name)?;
        let reply = exchange(thread, ssl, 0, &[], &[], false, &[], &[])?;
        assert_eq!(
            u32::from_le_bytes(reply[8..12].try_into().unwrap()),
            (106 << 9) | 123
        );
        let transfer = thread
            .call(SvcCall::CreateTransferMemory {
                address: heap,
                size: 0x1000,
                permission: 0,
            })?
            .outputs[0] as u32;
        let bsd = sm.get_service(thread, ServiceName(*b"bsd:u\0\0\0"))?;
        request(thread, bsd, 0, &[0; 48], &[transfer], true, &[], &[])?;
        thread.call(SvcCall::CloseHandle {
            handle: transfer as i32,
        })?;
        let owner = state.context(pid).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let fd = owner
            .register_socket(listener.accept().unwrap().0.into(), false)
            .unwrap();
        let reply = exchange(thread, ssl, 0, &fd.to_le_bytes(), &[], false, &[], &[])?;
        assert_eq!(u32::from_le_bytes(reply[8..12].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(reply[16..20].try_into().unwrap()), fd);
        let reply = exchange(thread, ssl, 0, &[], &[], false, &[], &[])?;
        assert_eq!(
            u32::from_le_bytes(reply[8..12].try_into().unwrap()),
            (203 << 9) | 123
        );
        let reply = exchange(thread, ssl, 4, &[], &[], false, &[], &[])?;
        let internal = i32::from_le_bytes(reply[16..20].try_into().unwrap());
        assert_ne!(internal, fd);
        owner.close(fd).unwrap();
        assert!(owner.descriptor(internal).is_ok());
        memory.write(heap + 0x1000, b"\0local\xffhost\0").unwrap();
        exchange(thread, ssl, 1, &[], &[], false, &[(heap + 0x1000, 12)], &[])?;
        let reply = exchange(thread, ssl, 5, &[], &[], false, &[], &[(heap + 0x1100, 16)])?;
        assert_eq!(u32::from_le_bytes(reply[16..20].try_into().unwrap()), 10);
        let mut hostname = [0; 16];
        memory.read(heap + 0x1100, &mut hostname).unwrap();
        assert_eq!(&hostname[..10], b"local?host");
        assert_eq!(&hostname[10..], [0; 6]);
        for command in [10, 13] {
            let reply = exchange(
                thread,
                ssl,
                command,
                &[],
                &[],
                false,
                &[],
                &[(heap + 0x1200, 16)],
            )?;
            assert_eq!(
                u32::from_le_bytes(reply[8..12].try_into().unwrap()),
                (204 << 9) | 123
            );
            let mut bytes = [0xa5; 16];
            memory.read(heap + 0x1200, &mut bytes).unwrap();
            assert_eq!(bytes, [0; 16]);
        }
        exchange(thread, ssl, 3, &2u32.to_le_bytes(), &[], false, &[], &[])?;
        assert!(!owner.blocking(internal).unwrap());
        let mut close = [0; 0x100];
        close[..4].copy_from_slice(&2u32.to_le_bytes());
        let tls = thread.ipc_context().tls_address;
        memory.write(tls, &close).unwrap();
        assert_eq!(
            thread
                .call(SvcCall::SendSyncRequest { handle: ssl as i32 })?
                .result,
            u64::from(jinnxd_kernel::KernelError::PortRemoteClosed.result_code())
        );
        thread.call(SvcCall::CloseHandle { handle: ssl as i32 })?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while owner.descriptor(internal).is_ok() {
            assert!(
                std::time::Instant::now() < deadline,
                "CMIF session close did not dispose the captured duplicate"
            );
            thread.call(SvcCall::SleepThread { timeout: 1_000_000 })?;
        }
        thread.call(SvcCall::CloseHandle { handle: bsd as i32 })?;
        Ok(())
    });
}

#[test]
fn ssl_factories_create_root_context_and_connection_through_sm() {
    use certificate_fixture::InstalledCertificates;
    use jinnxd_services::network::ssl_service::{SslCertificateStore, hle_factories};
    let installed = InstalledCertificates::new(None);
    let certificates =
        Arc::new(SslCertificateStore::from_content(&installed.content, &installed.root).unwrap());
    let runtime = GuestRuntime::new();
    for (name, factory) in hle_factories(Arc::new(BsdRuntime::default()), certificates) {
        runtime.services.register_factory(name, factory).unwrap();
    }
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let memory = thread.ipc_context().process.memory.clone();
        for (name, create) in [
            (ServiceName(*b"ssl\0\0\0\0\0"), 0),
            (ServiceName(*b"ssl:s\0\0\0"), 100),
        ] {
            let root = sm.get_service(thread, name)?;
            let mut data = Vec::from(32u32.to_le_bytes());
            data.extend(0u64.to_le_bytes());
            let bytes = exchange_message(thread, root, create, &data, &[], true, &[], &[])?;
            let context = child_handle(&bytes);
            let bytes = exchange_message(thread, context, 2, &[], &[], false, &[], &[])?;
            let connection = child_handle(&bytes);
            let count = exchange(thread, context, 3, &[], &[], false, &[], &[])?;
            assert_eq!(&count[16..20], &1u32.to_le_bytes());
            let mode = exchange(thread, connection, 7, &[], &[], false, &[], &[])?;
            assert_eq!(&mode[16..20], &1u32.to_le_bytes());
            close_session(thread, connection)?;
            let count = exchange(thread, context, 3, &[], &[], false, &[], &[])?;
            assert_eq!(&count[16..20], &1u32.to_le_bytes());
            memory.write(heap, &1u32.to_le_bytes()).unwrap();
            let size = exchange(thread, root, 3, &[], &[], false, &[(heap, 4)], &[])?;
            let size = u32::from_le_bytes(size[16..20].try_into().unwrap()) as usize;
            assert!(size > 24);
            let mut output = vec![0xa5; size];
            memory.write(heap + 0x100, &output).unwrap();
            let reply = exchange(
                thread,
                root,
                2,
                &[],
                &[],
                false,
                &[(heap, 4)],
                &[(heap + 0x100, size as u64)],
            )?;
            assert_eq!(u32::from_le_bytes(reply[16..20].try_into().unwrap()), 1);
            memory.read(heap + 0x100, &mut output).unwrap();
            assert_eq!(u32::from_le_bytes(output[..4].try_into().unwrap()), 1);
            assert_eq!(u32::from_le_bytes(output[4..8].try_into().unwrap()), 1);
            let certificate_size = u64::from_le_bytes(output[8..16].try_into().unwrap()) as usize;
            let offset = u64::from_le_bytes(output[16..24].try_into().unwrap()) as usize;
            assert_eq!(offset, 24);
            assert!(certificate_size != 0);
            assert_eq!(size, offset + certificate_size.next_multiple_of(4));
            let der = rustls::pki_types::CertificateDer::from(
                output[offset..offset + certificate_size].to_vec(),
            );
            rustls::RootCertStore::empty().add(der).unwrap();
            close_session(thread, context)?;
            close_session(thread, root)?;
        }
        Ok(())
    });
}
fn child_handle(bytes: &[u8]) -> u32 {
    let message = Message::decode(bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(&raw[..4], b"SFCO");
    assert_eq!(&raw[8..12], &[0; 4]);
    let handles: Vec<_> = message.move_handles().collect();
    assert_eq!(handles.len(), 1);
    handles[0]
}
fn close_session(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    let context = thread.ipc_context();
    let mut close = [0; 0x100];
    close[..4].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &close)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        u64::from(jinnxd_kernel::KernelError::PortRemoteClosed.result_code())
    );
    assert_eq!(
        thread
            .call(SvcCall::CloseHandle {
                handle: handle as i32
            })?
            .result,
        0
    );
    Ok(())
}

#[test]
fn network_factories_reload_hosts_and_sample_live_internet() {
    use jinnxd_services::network::{
        dns::{HostEntry, HostLookup, LookupFailure, Resolver},
        nsd::NsdState,
    };
    use std::{
        net::IpAddr,
        path::PathBuf,
        sync::atomic::{AtomicBool, Ordering},
    };
    struct NoLookup;
    impl HostLookup for NoLookup {
        fn by_name(&self, _: &str) -> Result<HostEntry, LookupFailure> {
            panic!("configured hosts must avoid native DNS")
        }
        fn by_address(&self, _: IpAddr) -> Result<HostEntry, LookupFailure> {
            panic!("configured hosts must avoid reverse DNS")
        }
    }
    struct Hosts(PathBuf);
    impl Drop for Hosts {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }
    let hosts =
        Hosts(std::env::temp_dir().join(format!("network-factory-hosts-{}", std::process::id())));
    let file = hosts.0.join("atmosphere/hosts/default.txt");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, "127.0.0.2 test.%\n").unwrap();
    let runtime = GuestRuntime::new();
    let nsd = Arc::new(NsdState::from_system_settings().unwrap());
    for (name, factory) in jinnxd_services::network::nsd::hle_factories(nsd.clone()) {
        runtime.services.register_factory(name, factory).unwrap();
    }
    let internet = Arc::new(AtomicBool::new(true));
    for (name, factory) in jinnxd_services::network::resolver_service::hle_factories(
        Arc::new(Resolver::new(Arc::new(NoLookup))),
        nsd,
        internet.clone(),
        hosts.0.clone(),
    ) {
        runtime.services.register_factory(name, factory).unwrap();
    }
    for (name, factory) in jinnxd_services::network::registrations::empty_hle_factories() {
        runtime.services.register_factory(name, factory).unwrap();
    }
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })?
            .outputs[0];
        let memory = thread.ipc_context().process.memory.clone();
        for name in [*b"nsd:a\0\0\0", *b"nsd:u\0\0\0"] {
            let handle = sm.get_service(thread, ServiceName(name))?;
            let reply = exchange(thread, handle, 11, &[], &[], false, &[], &[(heap, 8)])?;
            assert_eq!(u32::from_le_bytes(reply[8..12].try_into().unwrap()), 0);
            let mut environment = [0; 8];
            memory.read(heap, &mut environment).unwrap();
            assert_eq!(environment, *b"lp1\0\0\0\0\0");
            close_session(thread, handle)?;
        }
        memory.write(heap + 0x100, b"test.%\0").unwrap();
        let query = |thread: &mut HostedThread, handle| {
            exchange(
                thread,
                handle,
                2,
                &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                &[],
                false,
                &[(heap + 0x100, 7)],
                &[(heap + 0x1000, 0x1000)],
            )
        };
        let first = sm.get_service(thread, ServiceName(*b"sfdnsres"))?;
        let reply = query(thread, first)?;
        assert_eq!(&reply[16..24], &[0; 8]);
        assert_eq!(i32::from_le_bytes(reply[24..28].try_into().unwrap()), 25);
        let mut wire = [0; 30];
        memory.read(heap + 0x1000, &mut wire).unwrap();
        // Canonical name/alias sentinel/family/width/count precede reversed IPv4.
        assert_eq!(&wire[..9], b"test.lp1\0");
        assert_eq!(&wire[9..13], &[0; 4]);
        assert_eq!(&wire[13..17], &[0, 2, 0, 4]);
        assert_eq!(&wire[17..21], &[0, 0, 0, 1]);
        assert_eq!(&wire[21..25], &[2, 0, 0, 127]);
        std::fs::write(&file, "127.0.0.3 test.%\n").unwrap();
        let second = sm.get_service(thread, ServiceName(*b"sfdnsres"))?;
        query(thread, first)?;
        memory.read(heap + 0x1000, &mut wire).unwrap();
        assert_eq!(
            &wire[21..25],
            &[3, 0, 0, 127],
            "new session reload affects shared hosts"
        );
        internet.store(false, Ordering::Relaxed);
        let reply = query(thread, second)?;
        assert_eq!(&reply[16..28], &[1, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0]);
        for name in [*b"bsdcfg\0\0", *b"ethc:c\0\0", *b"ethc:i\0\0"] {
            let handle = sm.get_service(thread, ServiceName(name))?;
            close_session(thread, handle)?;
        }
        for handle in [first, second] {
            close_session(thread, handle)?;
        }
        Ok(())
    });
}
