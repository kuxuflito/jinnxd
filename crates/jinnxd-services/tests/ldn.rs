#[expect(
    dead_code,
    reason = "this test binary uses only part of the shared native receiver and BSD helpers"
)]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use jinnxd_ipc::{
    CmifAlignment, Message, Protocol, RequestContext, Service, ServiceObject, ServiceReply,
    sm::ServiceName,
};
use jinnxd_kernel::{
    HostedThread, KernelError, SvcCall,
    service_host::{
        HleServerOwner, HostedOptions, HostedRunError, HostedServer, ServiceStorage, start_hle,
    },
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::{
    filesystem::LoadedPrograms,
    network::ldn::{self, LdnRuntime, LocalWirelessConfig},
};
use std::sync::{Arc, Mutex, RwLock};
use support::{GuestRuntime, request};

#[derive(Default)]
struct Replies {
    dispatch: Vec<(u64, u32, Vec<u8>)>,
    events: Vec<u32>,
    empty_creators: Vec<ServiceName>,
    children: Vec<ServiceObject>,
}
struct Observed {
    inner: ServiceObject,
    replies: Arc<Mutex<Replies>>,
}
impl Service for Observed {
    fn command(&self, protocol: Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.inner.command(protocol, id)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = self.inner.dispatch(context);
        let pid = jinnxd_services::receiving_host(context.host)
            .unwrap()
            .process_id();
        let mut records = self.replies.lock().unwrap();
        records
            .dispatch
            .push((pid, context.command_id, reply.data.clone()));
        records.events.extend(reply.copy_handles.iter().copied());
        records
            .children
            .extend(reply.objects.iter().flatten().cloned());
        drop(records);
        for object in reply.objects.iter_mut().flatten() {
            *object = Arc::new(Self {
                inner: object.clone(),
                replies: self.replies.clone(),
            });
        }
        reply
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.close()
    }
}
fn runtime() -> (
    GuestRuntime,
    Arc<HostedServer>,
    Arc<HleServerOwner>,
    Arc<Mutex<Replies>>,
) {
    runtime_setup(None)
}
fn runtime_setup(
    mode: Option<ldn::MultiplayerMode>,
) -> (
    GuestRuntime,
    Arc<HostedServer>,
    Arc<HleServerOwner>,
    Arc<Mutex<Replies>>,
) {
    let runtime = GuestRuntime::new();
    let owner = start_hle(
        &runtime.processes,
        b"Ldn",
        HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
        None,
    )
    .unwrap();
    let server = owner.wait_ready().unwrap();
    let programs = Arc::new(LoadedPrograms::new(
        runtime.processes.lock().unwrap().kernel.clone(),
    ));
    if mode.is_some() {
        let mut bytes = [0; 0x4000];
        bytes[0x30b0..0x30b8].copy_from_slice(&42u64.to_le_bytes());
        bytes[0x3060..0x3063].copy_from_slice(b"1.0");
        programs.register(
            server.process_id(),
            Arc::new(jinnxd_catalog::LaunchContent {
                source: "homebrew.nro".into(),
                application_id: 42,
                program_id: 42,
                program_index: 0,
                metadata: jinnxd_catalog::ProgramMetadata::default(),
                control: jinnxd_content::nacp::Nacp::parse(&bytes).unwrap(),
                modules: Vec::new(),
                exefs: None,
                romfs: None,
                content_metadata: None,
                homebrew: true,
                program_name: "wireless fixture".into(),
                display_version: String::new(),
                add_on_content: Default::default(),
            }),
            false,
        );
    }
    let config = Arc::new(RwLock::new(LocalWirelessConfig {
        mode: mode.unwrap_or_default(),
        interface_id: "lo".into(),
        server: (mode == Some(ldn::MultiplayerMode::LdnRyu)).then(|| "127.0.0.1".into()),
        disable_p2p: true,
        ..Default::default()
    }));
    let ldn = Arc::new(LdnRuntime::new(config, programs));
    let replies = Arc::new(Mutex::new(Replies::default()));
    for (name, factory) in ldn::hle_factories(ldn, server.clone()) {
        let replies = replies.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |context| {
                    let mut hosted = factory(context)?;
                    if name != ServiceName(*b"ldn:u\0\0\0") {
                        assert!(hosted.object.command(Protocol::Cmif, 0).is_none());
                        assert!(hosted.object.command(Protocol::Cmif, 1).is_none());
                        replies.lock().unwrap().empty_creators.push(name);
                    }
                    hosted.object = Arc::new(Observed {
                        inner: hosted.object,
                        replies: replies.clone(),
                    });
                    Ok(hosted)
                }),
            )
            .unwrap();
    }
    (runtime, server, owner, replies)
}
fn raw(bytes: &[u8]) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec()
}
fn result(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(raw(bytes)[8..12].try_into().unwrap())
}
fn child(bytes: &[u8]) -> u32 {
    assert_eq!(u32::from_le_bytes(raw(bytes)[8..12].try_into().unwrap()), 0);
    Message::decode(bytes)
        .unwrap()
        .move_handles()
        .next()
        .unwrap()
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &wire)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        u64::from(KernelError::PortRemoteClosed.result_code())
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
fn ldn_factories_assign_receivers_and_keep_empty_roots() {
    let (runtime, server, _owner, replies) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        for name in ["ldn:s", "ldn:m"] {
            let root = sm.get_service(thread, ServiceName::decode(name.as_bytes()).unwrap())?;
            close(thread, root)?;
        }
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let monitor = child(&request(thread, root, 1, &[], false)?);
        // Client registration ignores the documented PID inputs.
        let response = request(thread, monitor, 0, &[], false)?;
        assert_eq!(
            u32::from_le_bytes(raw(&response)[8..12].try_into().unwrap()),
            0
        );
        close(thread, monitor)?;
        close(thread, root)?;
        Ok(())
    });
    let records = replies.lock().unwrap();
    assert_eq!(
        records.empty_creators,
        [ServiceName(*b"ldn:s\0\0\0"), ServiceName(*b"ldn:m\0\0\0")]
    );
    assert_eq!(records.dispatch.len(), 2);
    assert!(
        records
            .dispatch
            .iter()
            .all(|row| row.0 == server.process_id())
    );
    assert_eq!(records.dispatch[1].2, Vec::<u8>::new());
}

#[test]
fn ldn_state_and_disconnect_reason_use_wire_scalar_widths() {
    let (runtime, _, _owner, replies) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        request(thread, service, 0, &[], false)?;
        request(thread, service, 3, &[], false)?;
        close(thread, service)?;
        close(thread, root)?;
        Ok(())
    });
    let records = replies.lock().unwrap();
    assert_eq!(records.dispatch[1].2, 0i32.to_le_bytes());
    assert_eq!(records.dispatch[2].2, 0i16.to_le_bytes());
}

#[test]
fn ldn_events_cache_handles_and_signal_copies_on_finalize() {
    let (runtime, server, _owner, replies) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        let mut copies = Vec::new();
        for _ in 0..2 {
            let response = request(thread, service, 100, &[], false)?;
            if let Some(handle) = Message::decode(&response).unwrap().copy_handles().next() {
                copies.push(handle);
            }
        }
        request(thread, service, 401, &[], false)?;
        request(thread, service, 0, &[], false)?;
        let response = request(thread, service, 100, &[], false)?;
        if let Some(handle) = Message::decode(&response).unwrap().copy_handles().next() {
            copies.push(handle);
        }
        close(thread, service)?;
        for event in copies {
            let context = thread.ipc_context().clone();
            let address = context.tls_address + 0x180;
            context
                .process
                .memory
                .write(address, &event.to_le_bytes())
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::WaitSynchronization {
                        handles_ptr: address,
                        handles_count: 1,
                        timeout: 0
                    })?
                    .result,
                0
            );
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: event as i32
                    })?
                    .result,
                0
            );
        }
        close(thread, root)?;
        Ok(())
    });
    let records = replies.lock().unwrap();
    assert_eq!(records.events.len(), 3);
    assert_eq!(records.events[0], records.events[1]);
    assert_ne!(records.events[1], records.events[2]);
    assert!(
        server
            .readable_event_from_handle(records.events[0])
            .is_none()
    );
    assert!(
        server
            .readable_event_from_handle(records.events[2])
            .unwrap()
            .is_signaled()
    );
    // Finalizing without a role succeeds, then setting the disconnect reason initializes state.
    assert_eq!(
        records.dispatch.iter().rfind(|row| row.1 == 0).unwrap().2,
        1i32.to_le_bytes()
    );
    server.close_handle(records.events[2]).unwrap();
}

#[test]
fn ldn_restriction_checks_value_before_state() {
    let (runtime, _, _owner, _) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        assert_eq!(
            result(&request(thread, service, 104, &2u32.to_le_bytes(), false)?),
            203 | (96 << 9)
        );
        assert_eq!(
            result(&request(thread, service, 104, &0u32.to_le_bytes(), false)?),
            203 | (32 << 9)
        );
        request(thread, service, 401, &[], false)?;
        for value in [0u32, 1] {
            assert_eq!(
                result(&request(thread, service, 104, &value.to_le_bytes(), false)?),
                0
            );
        }
        close(thread, service)?;
        close(thread, root)?;
        Ok(())
    });
}

#[test]
fn ldn_protocol_and_station_list_stubs_preserve_state() {
    let (runtime, _, _owner, _) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        for protocol in [1u32, 3] {
            assert_eq!(
                result(&request(
                    thread,
                    service,
                    106,
                    &protocol.to_le_bytes(),
                    false
                )?),
                0
            );
        }
        // The station-list implementations ignore their documented buffer inputs.
        for command in [208, 209] {
            assert_eq!(result(&request(thread, service, command, &[], false)?), 0);
        }
        assert_eq!(
            raw(&request(thread, service, 0, &[], false)?)[16..20],
            0i32.to_le_bytes()
        );
        close(thread, service)?;
        close(thread, root)?;
        Ok(())
    });
}

#[test]
fn ldn_close_roles_rejects_inactive_states_without_changes() {
    let (runtime, _, _owner, _) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        for expected in [0i32, 1] {
            for command in [201, 301] {
                assert_eq!(
                    result(&request(thread, service, command, &[], false)?),
                    203 | (32 << 9)
                );
            }
            assert_eq!(
                raw(&request(thread, service, 0, &[], false)?)[16..20],
                expected.to_le_bytes()
            );
            if expected == 0 {
                request(thread, service, 401, &[], false)?;
            }
        }
        close(thread, service)?;
        close(thread, root)?;
        Ok(())
    });
}

#[test]
fn ldn_protocol_scalar_faults_preserve_state() {
    let (runtime, _, _owner, replies) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        close(thread, service)?;
        close(thread, root)?;
        Ok(())
    });
    // Use the actual SM-created service object with the existing concrete
    // receiver so a service fault does not strand a guest request sender.
    let object = replies.lock().unwrap().children[0].clone();
    let mut session = receiver_fixture::session(object);
    let mut receiver = receiver_fixture::Receiver::new();
    assert!(matches!(
        receiver.dispatch(&mut session, 106, &2u32.to_le_bytes(), &[], &[], &[]),
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
    ));
    let mut wire = [0; 64];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    wire[4..8].copy_from_slice(&6u32.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&104u32.to_le_bytes());
    let message = Message::decode(&wire).unwrap();
    assert!(matches!(
        session.dispatch(&message, CmifAlignment::MessageStart, &mut receiver),
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
    ));
    let reply = receiver.call(&mut session, 0, &[], &[], &[], &[]);
    assert_eq!(reply.data, 0i32.to_le_bytes());
}

fn create_request(id: u64) -> Vec<u8> {
    let mut bytes = vec![0; 152];
    bytes[..2].copy_from_slice(&2u16.to_le_bytes());
    bytes[68..74].copy_from_slice(b"player");
    bytes[120..128].copy_from_slice(&id.to_le_bytes());
    bytes[136..138].copy_from_slice(&13u16.to_le_bytes());
    bytes[138] = 8;
    bytes[140..142].copy_from_slice(&123u16.to_le_bytes());
    bytes
}
#[test]
fn disabled_ldn_initialization_notifies_without_connecting() {
    let (runtime, _, _owner, _) = runtime_setup(Some(ldn::MultiplayerMode::Disabled));
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        assert_eq!(result(&request(thread, service, 400, &[], false)?), 0);
        assert_eq!(
            result(&request(thread, service, 400, &[], false)?),
            203 | (96 << 9)
        );
        assert_eq!(result(&request(thread, service, 200, &[], false)?), 0);
        let attach = request(thread, service, 100, &[], false)?;
        let event = Message::decode(&attach)
            .unwrap()
            .copy_handles()
            .next()
            .unwrap();
        assert_eq!(
            thread
                .call(SvcCall::ResetSignal {
                    handle: event as i32
                })?
                .result,
            0
        );
        assert_eq!(
            result(&request(thread, service, 202, &create_request(43), false)?),
            203 | (97 << 9)
        );
        assert_eq!(
            result(&request(
                thread,
                service,
                202,
                &create_request(u64::MAX),
                false
            )?),
            0
        );
        assert_eq!(
            raw(&request(thread, service, 0, &[], false)?)[16..20],
            2i32.to_le_bytes()
        );
        let address = thread.ipc_context().tls_address + 0x180;
        thread
            .ipc_context()
            .process
            .memory
            .write(address, &event.to_le_bytes())
            .unwrap();
        assert_eq!(
            thread
                .call(SvcCall::WaitSynchronization {
                    handles_ptr: address,
                    handles_count: 1,
                    timeout: 0
                })?
                .result,
            0
        );
        assert_eq!(result(&request(thread, service, 201, &[], false)?), 0);
        assert_eq!(
            raw(&request(thread, service, 0, &[], false)?)[16..20],
            1i32.to_le_bytes()
        );
        close(thread, service)?;
        thread.call(SvcCall::CloseHandle {
            handle: event as i32,
        })?;
        close(thread, root)?;
        Ok(())
    });
}
#[cfg(target_os = "linux")]
#[test]
fn lan_create_publishes_config_state_and_event_synchronously() {
    let (runtime, _, _owner, _) = runtime_setup(Some(ldn::MultiplayerMode::LdnMitm));
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        assert_eq!(result(&request(thread, service, 400, &[], false)?), 0);
        assert_eq!(result(&request(thread, service, 200, &[], false)?), 0);
        let attach = request(thread, service, 100, &[], false)?;
        let event = Message::decode(&attach)
            .unwrap()
            .copy_handles()
            .next()
            .unwrap();
        thread.call(SvcCall::ResetSignal {
            handle: event as i32,
        })?;
        assert_eq!(
            result(&request(thread, service, 202, &create_request(43), false)?),
            0
        );
        assert_eq!(
            raw(&request(thread, service, 0, &[], false)?)[16..20],
            3i32.to_le_bytes()
        );
        let config = raw(&request(thread, service, 5, &[], false)?);
        assert_eq!(&config[16..24], &43u64.to_le_bytes());
        assert_eq!(&config[32..34], &6u16.to_le_bytes());
        assert_eq!(config[34], 8);
        assert_eq!(&config[36..38], &123u16.to_le_bytes());
        let address = thread.ipc_context().tls_address + 0x180;
        thread
            .ipc_context()
            .process
            .memory
            .write(address, &event.to_le_bytes())
            .unwrap();
        assert_eq!(
            thread
                .call(SvcCall::WaitSynchronization {
                    handles_ptr: address,
                    handles_count: 1,
                    timeout: 0
                })?
                .result,
            0
        );
        assert_eq!(result(&request(thread, service, 204, &[], false)?), 0);
        assert_eq!(
            raw(&request(thread, service, 0, &[], false)?)[16..20],
            2i32.to_le_bytes()
        );
        close(thread, service)?;
        thread.call(SvcCall::CloseHandle {
            handle: event as i32,
        })?;
        close(thread, root)?;
        Ok(())
    });
}

fn descriptor_request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    input: Option<(u64, u16)>,
    alias: Option<(u64, u32)>,
    output: Option<(u64, u16)>,
) -> Result<Vec<u8>, HostedRunError> {
    let mut wire = vec![0; 0x100];
    wire[..4].copy_from_slice(
        &(4 | (u32::from(input.is_some()) << 16) | (u32::from(alias.is_some()) << 24))
            .to_le_bytes(),
    );
    let mut offset: usize = 8;
    if let Some((address, size)) = input {
        let bits = (u32::from(size) << 16)
            | ((address >> 20) as u32 & 0xf000)
            | ((address >> 30) as u32 & 0x1c0);
        wire[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
        wire[offset + 4..offset + 8].copy_from_slice(&(address as u32).to_le_bytes());
        offset += 8;
    }
    if let Some((address, size)) = alias {
        wire[offset..offset + 4].copy_from_slice(&size.to_le_bytes());
        wire[offset + 4..offset + 8].copy_from_slice(&(address as u32).to_le_bytes());
        let high = ((address >> 4) as u32 & 0xf0000000) | ((address >> 34) as u32 & 0x1c);
        wire[offset + 8..offset + 12].copy_from_slice(&high.to_le_bytes());
        offset += 12;
    }
    let start = offset.next_multiple_of(16);
    let end = (start + 16 + data.len() + 16).next_multiple_of(4);
    let raw_words = ((end - offset) / 4) as u32;
    wire[4..8]
        .copy_from_slice(&(raw_words | if output.is_some() { 3 << 10 } else { 0 }).to_le_bytes());
    wire[start..start + 4].copy_from_slice(b"SFCI");
    wire[start + 8..start + 12].copy_from_slice(&command.to_le_bytes());
    wire[start + 16..start + 16 + data.len()].copy_from_slice(data);
    if let Some((address, size)) = output {
        wire[end - 4..end - 2].copy_from_slice(&size.to_le_bytes());
        wire[end..end + 8].copy_from_slice(&(address | (u64::from(size) << 48)).to_le_bytes());
    }
    let context = thread.ipc_context().clone();
    context
        .process
        .memory
        .write(context.tls_address, &wire)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut wire)
        .unwrap();
    Ok(wire)
}

#[test]
fn ryu_guest_scan_create_and_connect_exchange_master_packets() {
    use std::{
        io::{Read, Write},
        net::{Ipv4Addr, TcpListener, TcpStream},
        time::Duration,
    };
    fn packet(stream: &mut TcpStream) -> (u8, Vec<u8>) {
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut header = [0; 12];
        stream.read_exact(&mut header).unwrap();
        assert_eq!(&header[..4], b"RLDN");
        let mut data = vec![0; i32::from_le_bytes(header[8..].try_into().unwrap()) as usize];
        stream.read_exact(&mut data).unwrap();
        (header[4], data)
    }
    fn send(stream: &mut TcpStream, kind: u8, data: &[u8]) {
        let mut header = [0; 12];
        header[..4].copy_from_slice(b"RLDN");
        header[4] = kind;
        header[5] = 1;
        header[8..].copy_from_slice(&(data.len() as i32).to_le_bytes());
        stream.write_all(&header).unwrap();
        stream.write_all(data).unwrap();
    }
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 30456)).unwrap();
    let mut info = [0; 0x480];
    info[..8].copy_from_slice(&42u64.to_le_bytes());
    info[0x60..0x62].copy_from_slice(&1u16.to_le_bytes());
    info[0x66] = 8;
    info[0x67] = 1;
    info[0x68 + 11] = 1;
    info[0x68 + 46..0x68 + 48].copy_from_slice(&123u16.to_le_bytes());
    let (disconnected, acknowledged) = std::sync::mpsc::channel();
    let peer = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        assert_eq!(packet(&mut socket).0, 1);
        assert_eq!(packet(&mut socket).0, 0);
        let (kind, filter) = packet(&mut socket);
        assert_eq!(kind, 10);
        assert_eq!(&filter[..8], &42u64.to_le_bytes());
        send(&mut socket, 11, &info);
        send(&mut socket, 12, &[]);
        let (kind, create) = packet(&mut socket);
        assert_eq!(kind, 2);
        assert_eq!(create.len(), 188);
        assert_eq!(&create[..2], &1u16.to_le_bytes());
        assert_eq!(&create[116..124], &42u64.to_le_bytes());
        assert_eq!(&create[132..134], &[0; 2]);
        assert_eq!(&create[148..152], b"1.0\0");
        send(&mut socket, 15, &info);
        assert_eq!(packet(&mut socket), (16, vec![0; 4]));
        let (kind, connect) = packet(&mut socket);
        assert_eq!(kind, 13);
        assert_eq!(connect.len(), 1280);
        assert_eq!(&connect[128..], &info);
        let mut proxy = [0; 8];
        proxy[..4].copy_from_slice(&0xc0a80002u32.to_le_bytes());
        proxy[4..].copy_from_slice(&0xffff0000u32.to_le_bytes());
        send(&mut socket, 17, &proxy);
        send(&mut socket, 15, &info);
        assert_eq!(packet(&mut socket), (16, vec![0; 4]));
        disconnected.send(()).unwrap();
        let mut byte = [0];
        assert_eq!(socket.read(&mut byte).unwrap(), 0);
    });
    let (runtime, _, _owner, _) = runtime_setup(Some(ldn::MultiplayerMode::LdnRyu));
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        assert_eq!(result(&request(thread, service, 400, &[], false)?), 0);
        let heap_reply = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap_reply.result, 0);
        let heap = heap_reply.outputs[0];
        let memory = thread.ipc_context().process.memory.clone();
        let mut scan = [0; 104];
        scan[8..16].fill(0xff);
        memory.write(heap, &[0xa5; 0x90d]).unwrap();
        let reply =
            descriptor_request(thread, service, 103, &scan, None, Some((heap, 0x908)), None)?;
        assert_eq!(result(&reply), 0);
        assert_eq!(&raw(&reply)[16..24], &1u64.to_le_bytes());
        let mut scanned = [0; 0x90d];
        memory.read(heap, &mut scanned).unwrap();
        assert_eq!(&scanned[..0x480], &info);
        assert!(scanned[0x480..0x908].iter().all(|&byte| byte == 0));
        assert_eq!(&scanned[0x908..], &[0xa5; 5]);
        assert_eq!(result(&request(thread, service, 200, &[], false)?), 0);
        assert_eq!(
            result(&request(
                thread,
                service,
                202,
                &create_request(u64::MAX),
                false
            )?),
            0
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            let config = raw(&request(thread, service, 5, &[], false)?);
            if config[16..24] == 42u64.to_le_bytes() {
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(
            result(&descriptor_request(
                thread,
                service,
                101,
                &[],
                None,
                None,
                Some((heap + 0x2000, 0x480))
            )?),
            0
        );
        let mut latest = [0; 0x480];
        memory.read(heap + 0x2000, &mut latest).unwrap();
        // The first receive list receives both latest rows and network info.
        assert_eq!(latest, info);
        assert_eq!(result(&request(thread, service, 201, &[], false)?), 0);
        assert_eq!(result(&request(thread, service, 300, &[], false)?), 0);
        memory.write(heap + 0x1000, &info).unwrap();
        let mut connect = [0; 124];
        connect[116..120].copy_from_slice(&123u32.to_le_bytes());
        assert_eq!(
            result(&descriptor_request(
                thread,
                service,
                302,
                &connect,
                Some((heap + 0x1000, 0x480)),
                None,
                None
            )?),
            0
        );
        let ip = raw(&request(thread, service, 2, &[], false)?);
        assert_eq!(&ip[16..20], &0xc0a80002u32.to_le_bytes());
        assert_eq!(&ip[20..24], &0xffff0000u32.to_le_bytes());
        assert_eq!(result(&request(thread, service, 304, &[], false)?), 0);
        assert_eq!(
            &raw(&request(thread, service, 3, &[], false)?)[16..18],
            &1i16.to_le_bytes()
        );
        acknowledged.recv_timeout(Duration::from_secs(3)).unwrap();
        close(thread, service)?;
        close(thread, root)?;
        Ok(())
    });
    peer.join().unwrap();
}

#[test]
fn ldn_scan_and_connect_preserve_guest_memory_access_order() {
    use jinnxd_ipc::{
        BufferRange, DispatchOutcome, DomainPool, ServiceFault, ServiceProfile, ServiceSession,
    };
    let (runtime, _, _owner, replies) = runtime_setup(Some(ldn::MultiplayerMode::Disabled));
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ldn:u\0\0\0"))?;
        let service = child(&request(thread, root, 0, &[], false)?);
        assert_eq!(result(&request(thread, service, 400, &[], false)?), 0);
        close(thread, service)?;
        close(thread, root)?;
        Ok(())
    });
    let object = replies.lock().unwrap().children[0].clone();
    let mut receiver = receiver_fixture::Receiver::new();
    let output = receiver.heap + 0x1000;
    let mut session = receiver_fixture::session(object.clone());
    let mut scan = [0; 104];
    scan[8..16].copy_from_slice(&42u64.to_le_bytes());
    receiver.memory.write(output, &[0xa5; 33]).unwrap();
    assert!(matches!(
        receiver.dispatch(&mut session, 102, &scan, &[], &[], &[(output, 33)]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let mut bytes = [0; 33];
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(&bytes[..32], &[0; 32]);
    assert_eq!(bytes[32], 0xa5);
    scan[8 + 92] = 8;
    receiver.memory.write(output, &[0xa5; 33]).unwrap();
    assert!(matches!(
        receiver.dispatch(&mut session, 102, &scan, &[], &[], &[(output, 33)]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(bytes, [0xa5; 33]);

    // A valid struct followed by an unmapped declared pointer tail faults
    // before the Initialized-state check or application lookup.
    let boundary = receiver.heap + 0x1ffe00;
    receiver.memory.write(boundary, &[0xa5; 512]).unwrap();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&(4u32 | (1 << 16)).to_le_bytes());
    wire[4..8].copy_from_slice(&39u32.to_le_bytes());
    let bits =
        (0x800u32 << 16) | ((boundary >> 20) as u32 & 0xf000) | ((boundary >> 30) as u32 & 0x1c0);
    wire[8..12].copy_from_slice(&bits.to_le_bytes());
    wire[12..16].copy_from_slice(&(boundary as u32).to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&302u32.to_le_bytes());
    let message = Message::decode(&wire).unwrap();
    assert!(matches!(
        session.dispatch(&message, CmifAlignment::MessageStart, &mut receiver),
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));

    // GetNetworkInfo clears 0x480 before testing whether a role is open.
    let mut session = ServiceSession::new(
        object,
        ServiceProfile::Hle,
        BufferRange {
            address: boundary,
            size: 0x480,
        },
        DomainPool::new(0, 0),
    );
    let mut wire = [0; 48];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    wire[4..8].copy_from_slice(&(8u32 | (3 << 10)).to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&1u32.to_le_bytes());
    wire[36..38].copy_from_slice(&0x480u16.to_le_bytes());
    wire[40..48].copy_from_slice(&(boundary | (0x480u64 << 48)).to_le_bytes());
    let message = Message::decode(&wire).unwrap();
    assert!(matches!(
        session.dispatch(&message, CmifAlignment::MessageStart, &mut receiver),
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    let mut prefix = [0xa5; 512];
    receiver.memory.read(boundary, &mut prefix).unwrap();
    assert_eq!(prefix, [0; 512]);
    assert_eq!(
        receiver.call(&mut session, 0, &[], &[], &[], &[]).data,
        1i32.to_le_bytes()
    );
}
