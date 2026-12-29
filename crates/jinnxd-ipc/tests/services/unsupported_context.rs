use super::*;

struct Root(Arc<Child>);
struct Child;
impl Service for Root {
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 0).then_some(CommandSpec {
            input_size: Some(0),
            output_objects: 1,
            ..Default::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            objects: vec![Some(self.0.clone())],
            ..Default::default()
        }
    }
}
impl Service for Child {
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 1).then_some(CommandSpec {
            input_size: Some(4),
            ..Default::default()
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            data: context.data[..4].to_vec(),
            ..Default::default()
        }
    }
}
fn unsupported(
    outcome: DispatchOutcome,
    protocol: Protocol,
    command: u32,
) -> Box<UnsupportedRequest> {
    match outcome {
        DispatchOutcome::Unsupported {
            protocol: actual,
            command_id,
            request,
        } => {
            assert_eq!(actual, protocol);
            assert_eq!(command_id, command);
            request
        }
        _ => panic!("expected the existing unsupported outcome"),
    }
}

#[test]
fn unsupported_children_outlive_input_and_owner() {
    for profile in [ServiceProfile::Hle, ServiceProfile::Horizon] {
        let child = Arc::new(Child);
        let root = Arc::new(Root(child.clone()));
        let weak_root = Arc::downgrade(&root);
        let weak_child = Arc::downgrade(&child);
        let mut service = session(root.clone(), profile, DomainPool::new(8, 4));
        let mut host = Host::default();
        reply(call(&mut service, &mut host, &request(4, 0, &[])));
        let mut exported = host.sessions.remove(0);
        let mut wire = request(4, 99, b"OWNEDREQ");
        let expected = Message::decode(&wire).unwrap().raw_data().to_vec();
        let captured = unsupported(call(&mut exported, &mut host, &wire), Protocol::Cmif, 99);
        wire.fill(0xa5);
        drop(wire);
        assert_eq!(captured.interface_name(), std::any::type_name::<Child>());
        assert_eq!(captured.raw_data(), expected);
        assert!(!captured.raw_data_truncated());
        let root_id = convert(&mut service, &mut host);
        let child_id = reply(call(
            &mut service,
            &mut host,
            &domain_request(root_id, 0, &[], &[]),
        ))
        .domain_objects
        .unwrap()[0];
        let value = 0x12345678u32.to_le_bytes();
        let handled = reply(call(
            &mut service,
            &mut host,
            &domain_request(child_id, 1, &value, &[]),
        ));
        assert_eq!(handled.reply.data, value);
        let domain = unsupported(
            call(
                &mut service,
                &mut host,
                &domain_request(child_id, 99, b"DOMAIN", &[]),
            ),
            Protocol::Cmif,
            99,
        );
        assert_eq!(domain.interface_name(), std::any::type_name::<Child>());
        exported.close().unwrap();
        if profile == ServiceProfile::Hle {
            service.destroy_at_exit().unwrap();
        }
        service.close().unwrap();
        drop((exported, service, host, root, child));
        assert!(weak_root.upgrade().is_none());
        assert!(weak_child.upgrade().is_none());
        assert!(captured.to_string().contains("4f 57 4e 45 44 52 45 51"));
        assert!(domain.to_string().contains("Child"));
    }
}

#[test]
fn unsupported_controls_retain_root_and_copied_child_identity() {
    for profile in [ServiceProfile::Hle, ServiceProfile::Horizon] {
        let mut service = session(
            Arc::new(Root(Arc::new(Child))),
            profile,
            DomainPool::new(8, 4),
        );
        let mut host = Host::default();
        let root_id = convert(&mut service, &mut host);
        let child_id = reply(call(
            &mut service,
            &mut host,
            &domain_request(root_id, 0, &[], &[]),
        ))
        .domain_objects
        .unwrap()[0];
        let clone_data = if profile == ServiceProfile::Hle {
            &[0; 4][..]
        } else {
            &[]
        };
        reply(call(&mut service, &mut host, &request(5, 2, clone_data)));
        let mut clone = host.sessions.remove(0);
        let cloned = unsupported(
            call(&mut clone, &mut host, &request(5, 99, &[])),
            Protocol::Cmif,
            99,
        );
        assert_eq!(cloned.interface_name(), std::any::type_name::<Root>());
        if profile == ServiceProfile::Horizon {
            reply(call(
                &mut service,
                &mut host,
                &request(5, 1, &child_id.to_le_bytes()),
            ));
            let mut copied = host.sessions.remove(0);
            let copied_context = unsupported(
                call(&mut copied, &mut host, &request(5, 99, &[])),
                Protocol::Cmif,
                99,
            );
            assert_eq!(
                copied_context.interface_name(),
                std::any::type_name::<Child>()
            );
            copied.close().unwrap();
        }
        let mut remove = domain_request(root_id, 0, &[], &[]);
        remove[16] = 2;
        reply(call(&mut service, &mut host, &remove));
        let retired = unsupported(
            call(&mut service, &mut host, &request(5, 99, &[])),
            Protocol::Cmif,
            99,
        );
        assert_eq!(retired.interface_name(), std::any::type_name::<Root>());
        if profile == ServiceProfile::Horizon {
            convert(&mut service, &mut host);
            let nested = unsupported(
                call(&mut service, &mut host, &request(5, 99, &[])),
                Protocol::Cmif,
                99,
            );
            assert_eq!(nested.interface_name(), std::any::type_name::<Root>());
        }
        clone.close().unwrap();
        if profile == ServiceProfile::Hle {
            service.destroy_at_exit().unwrap();
        }
        service.close().unwrap();
    }
}

struct Probe(Arc<AtomicUsize>);
impl Service for Probe {
    fn diagnostic_name(&self) -> &'static str {
        self.0.fetch_add(1, Ordering::Relaxed);
        "Probe"
    }
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 1).then_some(CommandSpec {
            input_size: Some(4),
            ..Default::default()
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            data: context.data[..4].to_vec(),
            ..Default::default()
        }
    }
}

#[test]
fn unsupported_capture_preserves_dispatch_outcomes() {
    for profile in [ServiceProfile::Hle, ServiceProfile::Horizon] {
        let names = Arc::new(AtomicUsize::new(0));
        let mut service = session(
            Arc::new(Probe(names.clone())),
            profile,
            DomainPool::new(8, 2),
        );
        let mut host = Host::default();
        service.ignore_missing = true;
        for _ in 0..2 {
            assert_eq!(
                reply(call(&mut service, &mut host, &request(4, 99, &[])))
                    .reply
                    .result,
                0
            );
            assert_eq!(
                reply(call(&mut service, &mut host, &request(4, 1, &[7, 6, 5, 4])))
                    .reply
                    .data,
                [7, 6, 5, 4]
            );
        }
        assert_eq!(
            names.load(Ordering::Relaxed),
            0,
            "handled/ignored commands must not enter capture"
        );
        let mut malformed = request(4, 99, &[]);
        if profile == ServiceProfile::Hle {
            let header = u32::from_le_bytes(malformed[4..8].try_into().unwrap()) | (2 << 10);
            malformed[4..8].copy_from_slice(&header.to_le_bytes());
            assert!(matches!(
                call(&mut service, &mut host, &malformed),
                DispatchOutcome::Fault(ServiceFault::MalformedReceiveList)
            ));
        } else {
            malformed[16] = 0;
            assert!(matches!(
                call(&mut service, &mut host, &malformed),
                DispatchOutcome::Rejected(sf::INVALID_IN_HEADER)
            ));
        }
        assert_eq!(names.load(Ordering::Relaxed), 0);
        let control = call(&mut service, &mut host, &request(5, 99, &[]));
        if profile == ServiceProfile::Horizon {
            assert_eq!(reply(control).reply.result, 0);
            assert_eq!(names.load(Ordering::Relaxed), 0);
        } else {
            assert_eq!(
                unsupported(control, Protocol::Cmif, 99).interface_name(),
                "Probe"
            );
            assert_eq!(names.load(Ordering::Relaxed), 1);
            service.ignore_missing = false;
            let mut tipc = vec![0; 12];
            tipc[..4].copy_from_slice(&115u32.to_le_bytes());
            tipc[4..8].copy_from_slice(&1u32.to_le_bytes());
            tipc[8..12].copy_from_slice(b"TIPC");
            let captured = unsupported(call(&mut service, &mut host, &tipc), Protocol::Tipc, 99);
            tipc.fill(0);
            assert_eq!(captured.raw_data(), b"TIPC");
            assert_eq!(captured.interface_name(), "Probe");
        }
    }
}

struct NoMemory;
impl ServiceHost for NoMemory {
    fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), u32> {
        panic!("diagnostics must not read descriptor payloads")
    }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<(), u32> {
        panic!("diagnostics must not write descriptor payloads")
    }
    fn export_session(&mut self, _: ServiceSession, _: SessionExport) -> Result<u32, ServiceFault> {
        unreachable!()
    }
}
struct LongName;
impl Service for LongName {
    fn diagnostic_name(&self) -> &'static str {
        static NAME: [u8; 20_000] = [b'X'; 20_000];
        std::str::from_utf8(&NAME).unwrap()
    }
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!()
    }
}

#[test]
fn unsupported_metadata_and_dumps_avoid_payload_access() {
    let raw_start = 8 + 4 + 8 + 30 * 4 + 15 * 8 + 45 * 12;
    let mut bytes = vec![0; raw_start + 4092 + 13 * 8];
    bytes[..4].copy_from_slice(&0xffff0004u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&(0x80000000u32 | 1023 | (15 << 10)).to_le_bytes());
    bytes[8..12].copy_from_slice(&511u32.to_le_bytes());
    bytes[12..20].copy_from_slice(&0x1234u64.to_le_bytes());
    for index in 0..30 {
        bytes[20 + index * 4..24 + index * 4]
            .copy_from_slice(&(0xdead0000 + index as u32).to_le_bytes());
    }
    for index in 0..15 {
        let offset = 140 + index * 8;
        bytes[offset..offset + 4].copy_from_slice(&(0x10000 | index as u32).to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&0xfffffff0u32.to_le_bytes());
    }
    for index in 0..45 {
        let offset = 260 + index * 12;
        for (word, value) in [0x100u32, 0xdeadbeef, 1].into_iter().enumerate() {
            bytes[offset + word * 4..offset + word * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    bytes[raw_start..raw_start + 4].copy_from_slice(b"SFCI");
    bytes[raw_start + 8..raw_start + 12].copy_from_slice(&99u32.to_le_bytes());
    bytes[raw_start + 16..raw_start + 23].copy_from_slice(b"BOUNDED");
    bytes[raw_start + 300..raw_start + 308].copy_from_slice(b"NOTSHOWN");
    for index in 0..13 {
        let offset = raw_start + 4092 + index * 8;
        bytes[offset..offset + 8].copy_from_slice(&0x1234ffffffffffffu64.to_le_bytes());
    }
    let message = Message::decode(&bytes).unwrap();
    let mut service = session(
        Arc::new(LongName),
        ServiceProfile::Horizon,
        DomainPool::new(8, 2),
    );
    let captured = unsupported(
        service.dispatch(&message, CmifAlignment::MessageStart, &mut NoMemory),
        Protocol::Cmif,
        99,
    );
    assert_eq!(captured.header_words(), [0xffff0004, 0x80003fff]);
    assert_eq!(captured.special_header_word(), Some(511));
    assert_eq!(captured.pid(), Some(0x1234));
    assert_eq!(captured.copy_handles().len(), 15);
    assert_eq!(captured.move_handles()[14], 0xdead001d);
    assert_eq!(captured.descriptors().len(), 73);
    assert_eq!(captured.raw_data().len(), 256);
    assert!(captured.raw_data_truncated());
    let expected_raw = message.raw_data()[..256].to_vec();
    bytes.fill(0);
    assert_eq!(captured.raw_data(), expected_raw);
    let text = captured.to_string();
    assert!(text.len() <= 16_384);
    let name = text
        .lines()
        .next()
        .unwrap()
        .strip_prefix("interface: ")
        .unwrap();
    assert!(name.len() <= 256);
    assert!(name.ends_with("[truncated]"));
    assert!(text.contains("256 of 4092 bytes; truncated"));
    assert!(text.contains("42 4f 55 4e 44 45 44"));
    assert!(!text.contains("4e 4f 54 53 48 4f 57 4e"));
    assert!(text.contains("ReceiveList address: 0x0000ffffffffffff size: 0x0000000000001234"));
    eprintln!(
        "context bytes={} descriptor bytes={} maximum retained payload bound={}",
        std::mem::size_of::<UnsupportedRequest>(),
        std::mem::size_of::<CapturedDescriptor>(),
        std::mem::size_of::<UnsupportedRequest>()
            + 73 * std::mem::size_of::<CapturedDescriptor>()
            + 30 * 4
            + 256
    );
}

#[test]
fn unsupported_metadata_keeps_ranges_and_fault_order() {
    let (service_object, _, _) = object(None, 0);
    let mut service = session(service_object, ServiceProfile::Hle, DomainPool::new(8, 2));
    service.pointer_buffer.address = 0x8000;
    let mut wire = request(4, 99, &[]);
    let raw_words = u32::from_le_bytes(wire[4..8].try_into().unwrap());
    wire[4..8].copy_from_slice(&(raw_words | (3 << 10)).to_le_bytes());
    let end = wire.len();
    wire[end - 4..end - 2].copy_from_slice(&12u16.to_le_bytes());
    wire.extend(0x0004000000001234u64.to_le_bytes());
    let captured = unsupported(
        call(&mut service, &mut Host::default(), &wire),
        Protocol::Cmif,
        99,
    );
    match captured.descriptors()[0] {
        CapturedDescriptor::ReceiveList {
            entry,
            effective: Some(effective),
        } => {
            assert_eq!((entry.address, entry.size), (0x1234, 4));
            assert_eq!((effective.address, effective.size), (0x8000, 12));
        }
        other => panic!("missing effective HLE range: {other:?}"),
    }
    let (service_object, _, _) = object(None, 0);
    let mut service = session(
        service_object,
        ServiceProfile::Horizon,
        DomainPool::new(8, 2),
    );
    let mut wire = request(4, 99, &[]);
    let header = u32::from_le_bytes(wire[4..8].try_into().unwrap()) | (1 << 20);
    wire[4..8].copy_from_slice(&header.to_le_bytes());
    let captured = unsupported(
        call(&mut service, &mut Host::default(), &wire),
        Protocol::Cmif,
        99,
    );
    assert!(
        captured
            .to_string()
            .contains("Receive list unavailable: invalid IPC layout")
    );
}
