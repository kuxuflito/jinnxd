use jinnxd_ipc::{result::sm, sm::*, *};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

fn name(bytes: &[u8]) -> ServiceName {
    let mut name = [0; 8];
    name[..bytes.len()].copy_from_slice(bytes);
    ServiceName(name)
}
struct Port(Arc<AtomicUsize>);
impl Drop for Port {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn registry_retains_ports_and_reports_registration_changes() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut registry = ServiceRegistry::new();
    assert!(registry.get(name(b"late")).is_none());
    assert_eq!(
        registry.register(name(b"late"), || Ok(Port(drops.clone()))),
        Ok(())
    );
    assert_eq!(registry.generation(), 1);
    assert_eq!(
        registry.register(name(b"late"), || panic!("duplicate must not allocate")),
        Err(sm::ALREADY_REGISTERED)
    );
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    registry.unregister(name(b"late")).unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(registry.unregister(name(b"late")), Err(sm::NOT_REGISTERED));
    assert_eq!(registry.register(name(b"bad"), || Err(77)), Err(77));
    assert!(registry.get(name(b"bad")).is_none());
    assert_eq!(registry.generation(), 1);
}

#[test]
fn active_sm_filters_names_and_has_no_registration_limit() {
    assert_eq!(ServiceName::decode(&[b'a', 0, b'b', 255]), Ok(name(b"ab")));
    assert_eq!(ServiceName::decode(&[255; 8]), Err(sm::INVALID_NAME));
    let mut registry = ServiceRegistry::new();
    for index in 0..300 {
        let encoded = format!("s{index:03}");
        registry
            .register(name(encoded.as_bytes()), || Ok(index))
            .unwrap();
    }
    registry.unregister(name(b"s299")).unwrap();
}

#[derive(Default)]
struct Backend {
    registrations: Vec<(ServiceName, i32, bool)>,
    gets: Vec<ServiceName>,
    unregistrations: Vec<ServiceName>,
    error: Option<SmBackendError>,
}
impl SmBackend for Backend {
    fn get_service(
        &mut self,
        name: ServiceName,
        _context: &mut RequestContext<'_>,
    ) -> Result<u32, SmBackendError> {
        self.gets.push(name);
        self.error.take().map_or(Ok(70), Err)
    }
    fn register_service(
        &mut self,
        name: ServiceName,
        max_sessions: i32,
        is_light: bool,
    ) -> Result<u32, SmBackendError> {
        self.registrations.push((name, max_sessions, is_light));
        Ok(71)
    }
    fn unregister_service(&mut self, name: ServiceName) -> Result<(), SmBackendError> {
        self.unregistrations.push(name);
        Ok(())
    }
}
struct Host;
impl ServiceHost for Host {
    fn read(&mut self, _address: u64, _output: &mut [u8]) -> Result<(), u32> {
        panic!("no buffer")
    }
    fn write(&mut self, _address: u64, _input: &[u8]) -> Result<(), u32> {
        panic!("no buffer")
    }
    fn export_session(
        &mut self,
        _session: ServiceSession,
        _kind: SessionExport,
    ) -> Result<u32, ServiceFault> {
        panic!("no object")
    }
}
fn wire(protocol: Protocol, id: u32, data: &[u8], pid: Option<u64>) -> Vec<u8> {
    let raw_start = if pid.is_some() { 20usize } else { 8 };
    let raw_size = if protocol == Protocol::Cmif {
        (32 + data.len()).next_multiple_of(4)
    } else {
        data.len().next_multiple_of(4)
    };
    let mut bytes = vec![0; raw_start + raw_size];
    let command_type = if protocol == Protocol::Cmif {
        4
    } else {
        16 + id
    };
    bytes[..4].copy_from_slice(&command_type.to_le_bytes());
    let header = (raw_size as u32 / 4) | if pid.is_some() { 1 << 31 } else { 0 };
    bytes[4..8].copy_from_slice(&header.to_le_bytes());
    if let Some(pid) = pid {
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[12..20].copy_from_slice(&pid.to_le_bytes());
    }
    let data_start = if protocol == Protocol::Cmif {
        let header = raw_start.next_multiple_of(16);
        bytes[header..header + 4].copy_from_slice(&0x49434653u32.to_le_bytes());
        bytes[header + 8..header + 12].copy_from_slice(&id.to_le_bytes());
        header + 16
    } else {
        raw_start
    };
    bytes[data_start..data_start + data.len()].copy_from_slice(data);
    bytes
}
fn call(
    session: &mut ServiceSession,
    protocol: Protocol,
    id: u32,
    data: &[u8],
    pid: Option<u64>,
) -> ServiceResponse {
    let bytes = wire(protocol, id, data, pid);
    let message = Message::decode(&bytes).unwrap();
    match session.dispatch(&message, CmifAlignment::MessageStart, &mut Host) {
        DispatchOutcome::Reply(response) => response,
        _ => panic!("expected SM reply"),
    }
}

#[test]
fn sm_native_dispatch_uses_active_cmif_and_tipc_register_order() {
    for protocol in [Protocol::Cmif, Protocol::Tipc] {
        let backend = Arc::new(Mutex::new(Backend::default()));
        let object = Arc::new(SmUserService::new(backend.clone()));
        let mut session = ServiceSession::new(
            object,
            ServiceProfile::Hle,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(4, 1),
        );
        let failure = call(&mut session, protocol, 1, &name(b"foo").0, None);
        assert_eq!(failure.reply.result, sm::INVALID_CLIENT);
        assert_eq!(
            failure.reply.move_handles,
            if protocol == Protocol::Tipc {
                vec![0]
            } else {
                vec![]
            }
        );
        assert_eq!(
            call(&mut session, protocol, 0, &[], Some(444)).reply.result,
            0
        );
        let mut data = name(b"foo").0.to_vec();
        let fields: [u32; 2] = if protocol == Protocol::Cmif {
            [1, 9]
        } else {
            [9, 1]
        };
        for field in fields {
            data.extend_from_slice(&field.to_le_bytes());
        }
        assert_eq!(
            call(&mut session, protocol, 2, &data, None)
                .reply
                .move_handles,
            vec![71]
        );
        assert_eq!(
            backend.lock().unwrap().registrations,
            vec![(name(b"foo"), 9, true)]
        );
        assert_eq!(
            call(&mut session, protocol, 1, &name(b"foo").0, None)
                .reply
                .move_handles,
            vec![70]
        );
        assert_eq!(backend.lock().unwrap().gets, vec![name(b"foo")]);
        let response = call(&mut session, protocol, 1, &name(b"foo").0, None);
        let mut output = [0; 128];
        let length = response.encode(&mut output, 0).unwrap();
        let message = Message::decode(&output[..length]).unwrap();
        assert_eq!(message.receive_mode(), ReceiveMode::Auto);
        if protocol == Protocol::Tipc {
            assert_eq!(message.command_type(), 17);
            assert_eq!(&message.raw_data()[..4], &0u32.to_le_bytes());
        } else {
            assert_eq!(
                message
                    .receive_list(ReceivePlacement::AfterRawData)
                    .unwrap()
                    .len(),
                1
            );
        }
    }
}

#[test]
fn sm_host_faults_bypass_guest_result_serialization() {
    for protocol in [Protocol::Cmif, Protocol::Tipc] {
        let backend = Arc::new(Mutex::new(Backend::default()));
        let object = Arc::new(SmUserService::new(backend.clone()));
        let mut session = ServiceSession::new(
            object,
            ServiceProfile::Hle,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(4, 1),
        );
        call(&mut session, protocol, 0, &[], None);
        backend.lock().unwrap().error = Some(SmBackendError::Result(sm::NOT_REGISTERED));
        assert_eq!(
            call(&mut session, protocol, 1, &name(b"foo").0, None)
                .reply
                .result,
            sm::NOT_REGISTERED
        );
        let bytes = wire(protocol, 1, &name(b"foo").0, None);
        let message = Message::decode(&bytes).unwrap();
        backend.lock().unwrap().error = Some(SmBackendError::HostFault(
            SmHostFault::MissingService(name(b"foo")),
        ));
        assert!(matches!(
            session.dispatch(&message, CmifAlignment::MessageStart, &mut Host),
            DispatchOutcome::Fault(ServiceFault::Sm(SmHostFault::MissingService(actual)))
                if actual == name(b"foo")
        ));
        backend.lock().unwrap().error =
            Some(SmBackendError::HostFault(SmHostFault::Native(Box::new(
                std::io::Error::new(std::io::ErrorKind::Interrupted, "native retirement"),
            ))));
        match session.dispatch(&message, CmifAlignment::MessageStart, &mut Host) {
            DispatchOutcome::Fault(ServiceFault::Sm(SmHostFault::Native(error))) => {
                let cause = error.downcast::<std::io::Error>().unwrap();
                assert_eq!(cause.kind(), std::io::ErrorKind::Interrupted);
                assert_eq!(cause.to_string(), "native retirement");
            }
            _ => panic!("native retirement failure must bypass reply serialization"),
        }
        backend.lock().unwrap().error =
            Some(SmBackendError::HostFault(SmHostFault::Native(Box::new(
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "native creation"),
            ))));
        match session.dispatch(&message, CmifAlignment::MessageStart, &mut Host) {
            DispatchOutcome::Fault(ServiceFault::Sm(SmHostFault::Native(error))) => {
                let cause = error.downcast::<std::io::Error>().unwrap();
                assert_eq!(cause.kind(), std::io::ErrorKind::PermissionDenied);
                assert_eq!(cause.to_string(), "native creation");
            }
            _ => panic!("native exception must bypass reply serialization"),
        }
        assert_eq!(backend.lock().unwrap().gets.len(), 4);
    }
}

#[test]
fn domain_sm_unregister_reads_unused_padding_fields() {
    let backend = Arc::new(Mutex::new(Backend::default()));
    let mut session = ServiceSession::new(
        Arc::new(SmUserService::new(backend.clone())),
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(4, 1),
    );
    call(&mut session, Protocol::Cmif, 0, &[], None);
    let mut convert = wire(Protocol::Cmif, 0, &[], None);
    convert[..4].copy_from_slice(&5u32.to_le_bytes());
    let message = Message::decode(&convert).unwrap();
    let root = match session.dispatch(&message, CmifAlignment::MessageStart, &mut Host) {
        DispatchOutcome::Reply(response) => {
            u32::from_le_bytes(response.reply.data[..4].try_into().unwrap())
        }
        _ => panic!("expected domain conversion"),
    };
    let mut bytes = vec![0; 64];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&14u32.to_le_bytes());
    bytes[16] = 1;
    bytes[18..20].copy_from_slice(&24u16.to_le_bytes());
    bytes[20..24].copy_from_slice(&root.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&3u32.to_le_bytes());
    bytes[48..56].copy_from_slice(&name(b"foo").0);
    let message = Message::decode(&bytes).unwrap();
    let response = match session.dispatch(&message, CmifAlignment::MessageStart, &mut Host) {
        DispatchOutcome::Reply(response) => response,
        _ => panic!("expected unregister result"),
    };
    assert_eq!(response.reply.result, 0);
    assert_eq!(backend.lock().unwrap().unregistrations, vec![name(b"foo")]);
}
