use jinnxd_ipc::result::{hipc, sf};
use jinnxd_ipc::*;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[path = "services/unsupported_context.rs"]
mod unsupported_context;

fn native_fault(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}

fn assert_native_fault(fault: ServiceFault, message: &str) {
    let ServiceFault::Native(error) = fault else {
        panic!("native failure must retain its concrete cause");
    };
    let cause = error.downcast::<std::io::Error>().unwrap();
    assert_eq!(cause.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(cause.to_string(), message);
}

#[derive(Default)]
struct Host {
    sessions: Vec<ServiceSession>,
    memory: Vec<u8>,
    fail_export: bool,
    export_fault: Option<ServiceFault>,
}
impl ServiceHost for Host {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        let start = address as usize;
        let bytes = self.memory.get(start..start + output.len()).ok_or(99u32)?;
        output.copy_from_slice(bytes);
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        let start = address as usize;
        self.memory
            .get_mut(start..start + input.len())
            .ok_or(99u32)?
            .copy_from_slice(input);
        Ok(())
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        _kind: SessionExport,
    ) -> Result<u32, ServiceFault> {
        if let Some(fault) = self.export_fault.take() {
            return Err(fault);
        }
        if self.fail_export {
            return Err(ServiceFault::Host(88));
        }
        self.sessions.push(session);
        Ok(self.sessions.len() as u32 + 100)
    }
}
struct Echo {
    calls: Arc<AtomicUsize>,
    closes: Arc<AtomicUsize>,
    child: Option<ServiceObject>,
    failure: u32,
}
impl Service for Echo {
    fn command(&self, _protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            0 => Some(CommandSpec {
                input_size: Some(4),
                ..CommandSpec::default()
            }),
            1 => Some(CommandSpec {
                input_size: Some(0),
                output_objects: 1,
                ..CommandSpec::default()
            }),
            2 => Some(CommandSpec {
                input_size: Some(0),
                input_objects: 1,
                ..CommandSpec::default()
            }),
            3 => Some(CommandSpec {
                input_size: Some(0),
                input_objects: 1,
                output_objects: 1,
                ..CommandSpec::default()
            }),
            4 => Some(CommandSpec {
                input_size: Some(0),
                output_objects: 2,
                ..CommandSpec::default()
            }),
            _ => None,
        }
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match context.command_id {
            0 => ServiceReply {
                data: context.data[..4].to_vec(),
                ..ServiceReply::default()
            },
            1 => ServiceReply {
                result: self.failure,
                objects: vec![self.child.clone()],
                ..ServiceReply::default()
            },
            2 => ServiceReply {
                result: if context.objects[0].is_some() {
                    0
                } else {
                    sf::INVALID_IN_OBJECT
                },
                ..ServiceReply::default()
            },
            _ => unreachable!(),
        }
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}
fn object(
    child: Option<ServiceObject>,
    failure: u32,
) -> (ServiceObject, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let closes = Arc::new(AtomicUsize::new(0));
    (
        Arc::new(Echo {
            calls: calls.clone(),
            closes: closes.clone(),
            child,
            failure,
        }),
        calls,
        closes,
    )
}
fn session(object: ServiceObject, profile: ServiceProfile, pool: DomainPool) -> ServiceSession {
    ServiceSession::new(
        object,
        profile,
        BufferRange {
            address: 0,
            size: 64,
        },
        pool,
    )
}
fn request(kind: u16, id: u32, data: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 8 + (32 + data.len()).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&u32::from(kind).to_le_bytes());
    let words = (bytes.len() - 8) as u32 / 4;
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    bytes[16..20].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&id.to_le_bytes());
    bytes[32..32 + data.len()].copy_from_slice(data);
    bytes
}
fn domain_request(id: u32, command: u32, data: &[u8], objects: &[u32]) -> Vec<u8> {
    let mut bytes = vec![0; 8 + (48 + data.len() + objects.len() * 4).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    let words = (bytes.len() - 8) as u32 / 4;
    bytes[4..8].copy_from_slice(&words.to_le_bytes());
    bytes[16] = 1;
    bytes[17] = objects.len() as u8;
    bytes[18..20].copy_from_slice(&((16 + data.len()) as u16).to_le_bytes());
    bytes[20..24].copy_from_slice(&id.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&command.to_le_bytes());
    bytes[48..48 + data.len()].copy_from_slice(data);
    for (index, object) in objects.iter().enumerate() {
        bytes[48 + data.len() + index * 4..52 + data.len() + index * 4]
            .copy_from_slice(&object.to_le_bytes());
    }
    bytes
}
fn call(session: &mut ServiceSession, host: &mut Host, bytes: &[u8]) -> DispatchOutcome {
    let message = Message::decode(bytes).unwrap();
    session.dispatch(&message, CmifAlignment::MessageStart, host)
}
fn reply(outcome: DispatchOutcome) -> ServiceResponse {
    match outcome {
        DispatchOutcome::Reply(reply) => reply,
        _ => panic!("expected reply"),
    }
}
fn convert(session: &mut ServiceSession, host: &mut Host) -> u32 {
    let response = reply(call(session, host, &request(5, 0, &[])));
    u32::from_le_bytes(response.reply.data[..4].try_into().unwrap())
}

#[test]
fn review_shutdown_callback_can_close_a_retained_domain_session() {
    struct Reentrant {
        retained: Mutex<Option<ServiceSession>>,
        closes: AtomicUsize,
    }
    impl Service for Reentrant {
        fn command(&self, _protocol: Protocol, _id: u32) -> Option<CommandSpec> {
            None
        }
        fn dispatch(&self, _context: &mut RequestContext<'_>) -> ServiceReply {
            unreachable!()
        }
        fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
            let retained = self.retained.lock().unwrap().take();
            retained.unwrap().close().unwrap();
            Ok(())
        }
    }
    let object = Arc::new(Reentrant {
        retained: Mutex::new(None),
        closes: AtomicUsize::new(0),
    });
    let mut session = session(object.clone(), ServiceProfile::Hle, DomainPool::new(2, 1));
    convert(&mut session, &mut Host::default());
    *object.retained.lock().unwrap() = Some(session.clone());
    let (completed, receive) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        session.destroy_at_exit().unwrap();
        completed.send(()).unwrap();
    });
    receive
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("shutdown callback must run without the domain root lock");
    worker.join().unwrap();
    assert_eq!(object.closes.load(Ordering::SeqCst), 1);
}

#[test]
fn horizon_handler_fault_retains_reserved_domain_output_ids() {
    struct Faulting(bool);
    impl Service for Faulting {
        fn command(&self, _protocol: Protocol, _id: u32) -> Option<CommandSpec> {
            Some(CommandSpec {
                input_size: Some(0),
                output_objects: 1,
                ..CommandSpec::default()
            })
        }
        fn dispatch(&self, _context: &mut RequestContext<'_>) -> ServiceReply {
            ServiceReply {
                fault: Some(if self.0 {
                    native_fault("handler abort")
                } else {
                    ServiceFault::Host(77)
                }),
                ..ServiceReply::default()
            }
        }
    }
    for native in [false, true] {
        let mut session = session(
            Arc::new(Faulting(native)),
            ServiceProfile::Horizon,
            DomainPool::new(2, 1),
        );
        let mut host = Host::default();
        let root = convert(&mut session, &mut host);
        let wire = domain_request(root, 0, &[], &[]);
        match (call(&mut session, &mut host, &wire), native) {
            (DispatchOutcome::Fault(fault), true) => assert_native_fault(fault, "handler abort"),
            (DispatchOutcome::Fault(ServiceFault::Host(77)), false) => {}
            _ => panic!("handler failure must bypass reply serialization"),
        }
        assert!(matches!(
            call(&mut session, &mut host, &wire),
            DispatchOutcome::Rejected(sf::OUT_OF_DOMAIN_ENTRIES)
        ));
    }
}

#[test]
fn cmif_dispatch_validates_before_handler_and_encodes_result() {
    let (object, calls, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    let mut host = Host::default();
    let response = reply(call(
        &mut session,
        &mut host,
        &request(4, 0, &7u32.to_le_bytes()),
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let mut output = [0; 128];
    let length = response.encode(&mut output, 0).unwrap();
    let message = Message::decode(&output[..length]).unwrap();
    let parsed =
        CmifRequest::decode(message.cmif_data(CmifAlignment::MessageStart).unwrap()).unwrap();
    assert_eq!(parsed.header.magic, 0x4f434653);
    assert_eq!(parsed.header.command_id, 0);
    assert_eq!(&parsed.data[..4], &7u32.to_le_bytes());
    let mut invalid = request(4, 0, &0u32.to_le_bytes());
    invalid[16] = 0;
    assert!(matches!(
        call(&mut session, &mut host, &invalid),
        DispatchOutcome::Rejected(sf::INVALID_IN_HEADER)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(matches!(
        call(&mut session, &mut host, &request(4, 99, &[])),
        DispatchOutcome::Unsupported { command_id: 99, .. }
    ));
}

#[test]
fn domain_outputs_publish_before_encoding_and_close() {
    let (child, _, closes) = object(None, 0);
    let (object, _, _) = object(Some(child), 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(4, 2));
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let response = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 1, &[], &[]),
    ));
    let child = response.domain_objects.as_ref().unwrap()[0];
    assert!(response.encode(&mut [0; 8], 0).is_err());
    let response = reply(call(
        &mut session,
        &mut host,
        &request(5, 1, &child.to_le_bytes()),
    ));
    assert_eq!(response.reply.move_handles, vec![101]);
    let mut close = domain_request(child, 0, &[], &[]);
    close[16] = 2;
    close[18..20].fill(0);
    let response = reply(call(&mut session, &mut host, &close));
    let mut output = vec![0; close.len()];
    response.encode(&mut output, 0).unwrap();
    assert_eq!(Message::decode(&output).unwrap().command_type(), 4);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    assert!(matches!(
        call(
            &mut session,
            &mut host,
            &domain_request(child, 0, &0u32.to_le_bytes(), &[])
        ),
        DispatchOutcome::Rejected(sf::TARGET_NOT_FOUND)
    ));
}

#[test]
fn horizon_failed_commands_release_input_reservations() {
    let (object, _, _) = object(None, 99);
    let pool = DomainPool::new(2, 2);
    let mut session = session(object, ServiceProfile::Horizon, pool);
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    for _ in 0..3 {
        let response = reply(call(
            &mut session,
            &mut host,
            &domain_request(root, 1, &[], &[]),
        ));
        assert_eq!(response.reply.result, 99);
        assert!(response.domain_objects.unwrap().is_empty());
    }
    assert!(matches!(
        call(
            &mut session,
            &mut host,
            &domain_request(root, 2, &[], &[root]),
        ),
        DispatchOutcome::Rejected(sf::INVALID_IN_OBJECT)
    ));
}

#[test]
fn horizon_disposal_retains_entries_and_closes_shared_objects() {
    let (object, _, closes) = object(None, 0);
    let pool = DomainPool::new(1, 1);
    let mut first = session(object.clone(), ServiceProfile::Horizon, pool.clone());
    let mut host = Host::default();
    convert(&mut first, &mut host);
    first.close().unwrap();
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    let mut second = session(object, ServiceProfile::Horizon, pool);
    assert_eq!(
        reply(call(&mut second, &mut host, &request(5, 0, &[])))
            .reply
            .result,
        sf::OUT_OF_DOMAIN_ENTRIES
    );
}

#[test]
fn session_outputs_and_control_errors_retain_source_order() {
    let (child, _, _) = object(None, 0);
    let (object, _, _) = object(Some(child), 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    let mut host = Host::default();
    assert_eq!(
        reply(call(
            &mut session,
            &mut host,
            &request(5, 1, &1u32.to_le_bytes())
        ))
        .reply
        .result,
        hipc::TARGET_NOT_DOMAIN
    );
    let response = reply(call(&mut session, &mut host, &request(4, 1, &[])));
    assert_eq!(response.reply.move_handles, vec![101]);
    assert!(response.encode(&mut [0; 8], 0).is_err());
    assert_eq!(host.sessions.len(), 1);
    host.fail_export = true;
    assert!(matches!(
        call(&mut session, &mut host, &request(5, 2, &[])),
        DispatchOutcome::Fault(ServiceFault::Host(88))
    ));
    assert_eq!(host.sessions.len(), 1);
}

#[test]
fn hle_clone_and_input_objects_keep_distinct_domain_rules() {
    let (object, _, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Hle, DomainPool::new(8, 2));
    let mut clone = session.clone();
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    assert_eq!(convert(&mut clone, &mut host), root);
    let response = reply(call(
        &mut clone,
        &mut host,
        &domain_request(root, 2, &[], &[root]),
    ));
    assert_eq!(response.reply.result, 0);
    assert!(matches!(
        call(&mut clone, &mut host, &domain_request(root, 99, &[], &[])),
        DispatchOutcome::Unsupported { command_id: 99, .. }
    ));
}

#[test]
fn hle_domains_reuse_ids_and_outlive_initial_session() {
    let (child, _, _) = object(None, 0);
    let (object, _, _) = object(Some(child), 0);
    let mut first = session(object, ServiceProfile::Hle, DomainPool::new(1, 1));
    let mut clone = first.clone();
    let mut host = Host::default();
    let root = convert(&mut first, &mut host);
    let ids: Vec<_> = (0..3)
        .map(|_| {
            reply(call(
                &mut first,
                &mut host,
                &domain_request(root, 1, &[], &[]),
            ))
            .domain_objects
            .unwrap()[0]
        })
        .collect();
    assert_eq!(ids, vec![2, 3, 4]);
    for id in [2, 3] {
        let mut bytes = domain_request(id, 0, &[], &[]);
        bytes[16] = 2;
        bytes[18..20].fill(0);
        reply(call(&mut first, &mut host, &bytes));
    }
    drop(first);
    assert_eq!(
        reply(call(
            &mut clone,
            &mut host,
            &domain_request(root, 1, &[], &[])
        ))
        .domain_objects
        .unwrap(),
        vec![2]
    );
}

#[test]
fn horizon_controls_check_pid_before_side_effects() {
    let (object, _, closes) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(4, 1));
    let mut host = Host::default();
    let mut bytes = vec![0; 52];
    bytes[..4].copy_from_slice(&5u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&(8u32 | (1 << 31)).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[12..20].copy_from_slice(&123u64.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        call(&mut session, &mut host, &bytes),
        DispatchOutcome::Rejected(hipc::INVALID_CMIF_REQUEST)
    ));
    assert!(host.sessions.is_empty());
    reply(call(
        &mut session,
        &mut host,
        &request(5, 4, &99u32.to_le_bytes()),
    ));
    host.sessions[0].close().unwrap();
    session.close().unwrap();
    assert_eq!(closes.load(Ordering::SeqCst), 2);
}

#[test]
fn horizon_metadata_errors_precede_object_marshalling() {
    let (object, calls, closes) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(4, 1));
    let mut host = Host::default();
    for kind in 4..=7u32 {
        let mut bytes = [0; 12];
        bytes[..4].copy_from_slice(&kind.to_le_bytes());
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            call(&mut session, &mut host, &bytes),
            DispatchOutcome::Rejected(hipc::INVALID_REQUEST_SIZE)
        ));
    }
    let mut bytes = vec![0; 52];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&(8u32 | (1 << 31)).to_le_bytes());
    bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    bytes[12..20].copy_from_slice(&123u64.to_le_bytes());
    bytes[32..36].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        call(&mut session, &mut host, &bytes),
        DispatchOutcome::Rejected(hipc::INVALID_CMIF_REQUEST)
    ));
    assert!(matches!(
        call(&mut session, &mut host, &request(4, 2, &[])),
        DispatchOutcome::Rejected(sf::NOT_SUPPORTED)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(matches!(
        call(&mut session, &mut host, &request(15, 0, &[])),
        DispatchOutcome::Rejected(hipc::UNKNOWN_COMMAND_TYPE)
    ));
    assert_eq!(closes.load(Ordering::SeqCst), 0);
    session.close().unwrap();
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[test]
fn horizon_partial_reservations_keep_allocated_ids() {
    for command in [3, 4] {
        let (object, calls, _) = object(None, 0);
        let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(2, 1));
        let mut host = Host::default();
        let root = convert(&mut session, &mut host);
        let inputs = if command == 3 { vec![root] } else { vec![] };
        assert!(
            matches!(call(&mut session, &mut host, &domain_request(root, command, &[], &inputs)), DispatchOutcome::Rejected(result) if result == if command == 3 { sf::INVALID_IN_OBJECT } else { sf::OUT_OF_DOMAIN_ENTRIES })
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(matches!(
            call(&mut session, &mut host, &domain_request(root, 1, &[], &[])),
            DispatchOutcome::Rejected(sf::OUT_OF_DOMAIN_ENTRIES)
        ));
    }
}

#[test]
fn nested_horizon_send_preserves_unsupported_failure() {
    let (object, calls, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(4, 2));
    let mut host = Host::default();
    let inner = convert(&mut session, &mut host);
    let outer = convert(&mut session, &mut host);
    let mut bytes = domain_request(outer, 0, &[0; 20], &[]);
    bytes[32] = 1;
    bytes[33] = 0;
    bytes[34..36].copy_from_slice(&20u16.to_le_bytes());
    bytes[36..40].copy_from_slice(&inner.to_le_bytes());
    bytes[40..48].fill(0);
    bytes[48..52].copy_from_slice(&0x49434653u32.to_le_bytes());
    assert!(matches!(
        call(&mut session, &mut host, &bytes),
        DispatchOutcome::Fault(ServiceFault::NestedDomainDispatch)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn hle_domain_handlers_can_read_data_after_declared_payload() {
    let (object, _, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Hle, DomainPool::new(1, 1));
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let mut bytes = domain_request(root, 0, &7u32.to_le_bytes(), &[]);
    bytes[18..20].copy_from_slice(&16u16.to_le_bytes());
    let response = reply(call(&mut session, &mut host, &bytes));
    assert_eq!(response.reply.data, 7u32.to_le_bytes());
}

#[test]
fn horizon_domain_disposes_in_registration_order_after_id_reuse() {
    struct OrderedService {
        name: &'static str,
        closes: Arc<Mutex<Vec<&'static str>>>,
        children: Mutex<std::collections::VecDeque<ServiceObject>>,
    }
    impl Service for OrderedService {
        fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
            (id == 1).then_some(CommandSpec {
                input_size: Some(0),
                output_objects: 1,
                ..CommandSpec::default()
            })
        }
        fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
            ServiceReply {
                objects: vec![self.children.lock().unwrap().pop_front()],
                ..ServiceReply::default()
            }
        }
        fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
            self.closes.lock().unwrap().push(self.name);
            Ok(())
        }
    }
    let closes = Arc::new(Mutex::new(Vec::new()));
    let children = ["removed", "older", "reused"]
        .into_iter()
        .map(|name| {
            Arc::new(OrderedService {
                name,
                closes: closes.clone(),
                children: Mutex::new(Default::default()),
            }) as ServiceObject
        })
        .collect();
    let root_object = Arc::new(OrderedService {
        name: "root",
        closes: closes.clone(),
        children: Mutex::new(children),
    });
    let pool = DomainPool::new(3, 1);
    let mut first = session(root_object, ServiceProfile::Horizon, pool.clone());
    let mut host = Host::default();
    let root = convert(&mut first, &mut host);
    for expected in [2, 3] {
        assert_eq!(
            reply(call(
                &mut first,
                &mut host,
                &domain_request(root, 1, &[], &[])
            ))
            .domain_objects,
            Some(vec![expected])
        );
    }
    let mut close = domain_request(2, 0, &[], &[]);
    close[16] = 2;
    reply(call(&mut first, &mut host, &close));
    assert_eq!(
        reply(call(
            &mut first,
            &mut host,
            &domain_request(root, 1, &[], &[])
        ))
        .domain_objects,
        Some(vec![2])
    );
    first.close().unwrap();
    assert_eq!(
        *closes.lock().unwrap(),
        ["removed", "root", "older", "reused"]
    );
    // The entry freed last is allocated first.
    drop(first);
    let mut next = session(object(None, 0).0, ServiceProfile::Horizon, pool);
    assert_eq!(convert(&mut next, &mut host), 2);
}

#[test]
fn dropped_domain_session_frees_its_objects_and_ids() {
    let pool = DomainPool::new(1, 1);
    for _ in 0..2 {
        let (object, ..) = object(None, 0);
        let released = Arc::downgrade(&object);
        let mut session = session(object, ServiceProfile::Horizon, pool.clone());
        assert_eq!(convert(&mut session, &mut Host::default()), 1);
        drop(session);
        assert!(released.upgrade().is_none());
    }
}

#[test]
fn only_horizon_ignores_missing_control_commands() {
    for profile in [ServiceProfile::Horizon, ServiceProfile::Hle] {
        let (object, calls, _) = object(None, 0);
        let mut session = session(object, profile, DomainPool::new(4, 1));
        session.ignore_missing = true;
        let mut host = Host::default();
        let outcome = call(&mut session, &mut host, &request(5, 99, &[]));
        if profile == ServiceProfile::Horizon {
            let response = reply(outcome);
            assert_eq!(response.reply.result, 0);
            assert_eq!(response.domain_objects, None);
        } else {
            assert!(matches!(
                outcome,
                DispatchOutcome::Unsupported { command_id: 99, .. }
            ));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn review_control_handler_failure_is_a_result_reply() {
    let (object, _, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    let response = reply(call(
        &mut session,
        &mut Host::default(),
        &request(5, 1, &1u32.to_le_bytes()),
    ));
    assert_eq!(response.reply.result, hipc::TARGET_NOT_DOMAIN);
    assert!(response.reply.move_handles.is_empty());
}

#[test]
fn review_domain_input_validation_precedes_handler() {
    let (object, calls, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    assert!(matches!(
        call(
            &mut session,
            &mut host,
            &domain_request(root, 2, &[], &[root])
        ),
        DispatchOutcome::Rejected(sf::INVALID_IN_OBJECT)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn domain_close_ignores_extent_and_send_checks_target_first() {
    let (object, _, closes) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let mut close = domain_request(root, 0, &[], &[]);
    close[16] = 2;
    close[17] = 255;
    close[18..20].copy_from_slice(&u16::MAX.to_le_bytes());
    reply(call(&mut session, &mut host, &close));
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    close[16] = 1;
    assert!(matches!(
        call(&mut session, &mut host, &close),
        DispatchOutcome::Rejected(sf::TARGET_NOT_FOUND)
    ));
}

#[test]
fn review_horizon_domain_header_retains_request_fields() {
    let (object, _, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let response = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 0, &7u32.to_le_bytes(), &[]),
    ));
    let mut output = [0; 128];
    let length = response.encode(&mut output, 0).unwrap();
    let message = Message::decode(&output[..length]).unwrap();
    let domain =
        DomainRequest::decode(message.cmif_data(CmifAlignment::MessageStart).unwrap()).unwrap();
    assert_eq!(domain.header.command, 1);
    assert_eq!(domain.header.data_size, 20);
    assert_eq!(domain.header.object_id, root);
    let result = CmifRequest::decode(domain.data()).unwrap();
    assert_eq!(result.header.magic, 0x4f434653);
    assert_eq!(result.header.command_id, 0);
    assert_eq!(&result.data[..4], &7u32.to_le_bytes());
}

#[test]
fn review_horizon_ignored_domain_command_has_bare_cmif_reply() {
    let (object, _, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    session.ignore_missing = true;
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let response = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 99, &[], &[]),
    ));
    let mut output = [0; 128];
    let length = response.encode(&mut output, 0).unwrap();
    let message = Message::decode(&output[..length]).unwrap();
    let result =
        CmifRequest::decode(message.cmif_data(CmifAlignment::MessageStart).unwrap()).unwrap();
    assert_eq!(result.header.magic, 0x4f434653);
    assert_eq!(result.header.command_id, 0);
}

#[test]
fn export_native_fault_stops_control_reply() {
    let (object, _, _) = object(None, 0);
    let mut session = session(object, ServiceProfile::Horizon, DomainPool::new(8, 2));
    let mut host = Host {
        export_fault: Some(native_fault("session export")),
        ..Host::default()
    };
    let DispatchOutcome::Fault(fault) = call(&mut session, &mut host, &request(5, 2, &[])) else {
        panic!("session export failure must stop the control reply");
    };
    assert_native_fault(fault, "session export");
    assert!(host.sessions.is_empty());
}

#[test]
fn shutdown_fault_precedes_hle_domain_child_disposal() {
    struct Root(ServiceObject);
    impl Service for Root {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            Some(CommandSpec {
                output_objects: 1,
                ..CommandSpec::default()
            })
        }
        fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
            ServiceReply {
                objects: vec![Some(self.0.clone())],
                ..ServiceReply::default()
            }
        }
        fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
            Err(native_fault("root shutdown"))
        }
    }
    let (child, calls, closes) = object(None, 0);
    let mut session = session(
        Arc::new(Root(child)),
        ServiceProfile::Hle,
        DomainPool::new(4, 1),
    );
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let response = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 1, &[], &[]),
    ));
    let child = response.domain_objects.unwrap()[0];
    assert_native_fault(session.destroy_at_exit().unwrap_err(), "root shutdown");
    assert_eq!(closes.load(Ordering::SeqCst), 0);
    let response = reply(call(
        &mut session,
        &mut host,
        &domain_request(child, 0, &9u32.to_le_bytes(), &[]),
    ));
    assert_eq!(&response.reply.data, &9u32.to_le_bytes());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn child_creation_notifications_follow_publication() {
    struct Child(Arc<AtomicUsize>);
    impl Service for Child {
        fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
            None
        }
        fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
            unreachable!()
        }
        fn child_created(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    for profile in [ServiceProfile::Hle, ServiceProfile::Horizon] {
        let created = Arc::new(AtomicUsize::new(0));
        let (root, _, _) = object(Some(Arc::new(Child(created.clone()))), 0);
        let mut parent = session(root, profile, DomainPool::new(4, 2));
        let mut host = Host {
            fail_export: true,
            ..Host::default()
        };
        assert!(matches!(
            call(&mut parent, &mut host, &request(4, 1, &[])),
            DispatchOutcome::Fault(ServiceFault::Host(88))
        ));
        assert_eq!(created.load(Ordering::SeqCst), 0);
        host.fail_export = false;
        let response = reply(call(&mut parent, &mut host, &request(4, 1, &[])));
        assert_eq!(response.reply.move_handles, vec![101]);
        assert_eq!(created.load(Ordering::SeqCst), 1);
        let mut child = host.sessions[0].clone();
        let control_data = if profile == ServiceProfile::Hle {
            vec![0; 4]
        } else {
            vec![]
        };
        reply(call(&mut child, &mut host, &request(5, 2, &control_data)));
        assert_eq!(created.load(Ordering::SeqCst), 1);
        child.close().unwrap();
        assert_eq!(created.load(Ordering::SeqCst), 1);

        let root_id = convert(&mut parent, &mut host);
        // Root conversion also retains the existing object.
        assert_eq!(created.load(Ordering::SeqCst), 1);
        let response = reply(call(
            &mut parent,
            &mut host,
            &domain_request(root_id, 1, &[], &[]),
        ));
        let child_id = response.domain_objects.unwrap()[0];
        assert_eq!(created.load(Ordering::SeqCst), 2);
        assert!(response.reply.move_handles.is_empty());
        // Horizon supports CopyFromCurrentDomain; HLE intentionally does not.
        if profile == ServiceProfile::Horizon {
            reply(call(
                &mut parent,
                &mut host,
                &request(5, 1, &child_id.to_le_bytes()),
            ));
            assert_eq!(created.load(Ordering::SeqCst), 2);
        }
        let mut close = domain_request(child_id, 0, &[], &[]);
        close[16] = 2;
        reply(call(&mut parent, &mut host, &close));
        assert_eq!(created.load(Ordering::SeqCst), 2);
    }
}

struct CloseFault {
    calls: Mutex<usize>,
    fail: AtomicBool,
}
impl Service for CloseFault {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(|| CommandSpec {
            input_size: Some(0),
            ..Default::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply::default()
    }
    fn close(&self) -> Result<(), ServiceFault> {
        *self.calls.lock().unwrap() += 1;
        if self.fail.load(Ordering::SeqCst) {
            Err(native_fault("close failed"))
        } else {
            Ok(())
        }
    }
}
fn close_fault() -> Arc<CloseFault> {
    Arc::new(CloseFault {
        calls: Mutex::new(0),
        fail: AtomicBool::new(true),
    })
}
fn assert_close_fault(outcome: DispatchOutcome) {
    let DispatchOutcome::Fault(fault) = outcome else {
        panic!("close must retain the Native fault")
    };
    assert_native_fault(fault, "close failed");
}
fn remove_wire(id: u32) -> Vec<u8> {
    let mut wire = domain_request(id, 0, &[], &[]);
    wire[16] = 2;
    wire[18..20].fill(0);
    wire
}

#[test]
fn close_fault_closes_session_without_poisoning_shared_object() {
    for profile in [ServiceProfile::Hle, ServiceProfile::Horizon] {
        let object = close_fault();
        let mut session = session(object.clone(), profile, DomainPool::new(4, 2));
        let mut host = Host::default();
        let wire = request(2, 0, &[]);
        assert_close_fault(call(&mut session, &mut host, &wire));
        assert_eq!(*object.calls.lock().unwrap(), 1);
        assert!(matches!(
            call(&mut session, &mut host, &wire),
            DispatchOutcome::Closed
        ));
        assert_eq!(*object.calls.lock().unwrap(), 1);
        let mut clone = session_for_close_probe(object, profile);
        assert_eq!(
            reply(call(&mut clone, &mut host, &request(4, 0, &[])))
                .reply
                .result,
            0
        );
    }
}
fn session_for_close_probe(object: ServiceObject, profile: ServiceProfile) -> ServiceSession {
    session(object, profile, DomainPool::new(4, 2))
}

#[test]
fn hle_remove_fault_keeps_deleted_id_reusable() {
    let child = close_fault();
    let (root_object, _, _) = object(Some(child.clone()), 0);
    let mut session = session(root_object, ServiceProfile::Hle, DomainPool::new(4, 1));
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let child_id = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 1, &[], &[]),
    ))
    .domain_objects
    .unwrap()[0];
    assert_close_fault(call(&mut session, &mut host, &remove_wire(child_id)));
    assert!(
        matches!(call(&mut session, &mut host, &domain_request(child_id, 0, &[], &[])), DispatchOutcome::Fault(ServiceFault::MissingDomainTarget(id)) if id == child_id)
    );
    assert_eq!(
        reply(call(
            &mut session,
            &mut host,
            &domain_request(root, 1, &[], &[])
        ))
        .domain_objects,
        Some(vec![child_id])
    );
    assert_eq!(*child.calls.lock().unwrap(), 1);
}

#[test]
fn horizon_remove_fault_retains_entry_until_disposal() {
    let child = close_fault();
    let (root_object, _, _) = object(Some(child.clone()), 0);
    let pool = DomainPool::new(3, 1);
    let mut session = session(root_object.clone(), ServiceProfile::Horizon, pool.clone());
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let first = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 1, &[], &[]),
    ))
    .domain_objects
    .unwrap()[0];
    assert_close_fault(call(&mut session, &mut host, &remove_wire(first)));
    assert!(matches!(
        call(&mut session, &mut host, &domain_request(first, 0, &[], &[])),
        DispatchOutcome::Rejected(sf::TARGET_NOT_FOUND)
    ));
    let next = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 1, &[], &[]),
    ))
    .domain_objects
    .unwrap()[0];
    assert_ne!(next, first);
    assert!(matches!(
        call(&mut session, &mut host, &domain_request(root, 1, &[], &[])),
        DispatchOutcome::Rejected(sf::OUT_OF_DOMAIN_ENTRIES)
    ));
    let mut retry = session.clone();
    assert_native_fault(session.close().unwrap_err(), "close failed");
    assert_eq!(
        *child.calls.lock().unwrap(),
        2,
        "failed unregister retains the object for domain disposal"
    );
    // Use the same concrete pool; allocation must remain exhausted on fault.
    let mut another = ServiceSession::new(
        close_fault(),
        ServiceProfile::Horizon,
        BufferRange {
            address: 0,
            size: 64,
        },
        pool.clone(),
    );
    assert_eq!(
        reply(call(&mut another, &mut host, &request(5, 0, &[])))
            .reply
            .result,
        hipc::OUT_OF_DOMAINS
    );
    child.fail.store(false, Ordering::SeqCst);
    retry.close().unwrap();
    assert_eq!(*child.calls.lock().unwrap(), 4);
    let mut released = session_for_pool_probe(pool);
    assert_eq!(
        reply(call(&mut released, &mut host, &request(5, 0, &[])))
            .reply
            .result,
        sf::OUT_OF_DOMAIN_ENTRIES,
        "successful retry releases domain capacity while registered entries remain"
    );
}

#[test]
fn hle_destroy_fault_keeps_table_until_children_finish() {
    let child = close_fault();
    let (root_object, _, _) = object(Some(child.clone()), 0);
    let mut session = session(root_object, ServiceProfile::Hle, DomainPool::new(4, 1));
    let mut host = Host::default();
    let root = convert(&mut session, &mut host);
    let id = reply(call(
        &mut session,
        &mut host,
        &domain_request(root, 1, &[], &[]),
    ))
    .domain_objects
    .unwrap()[0];
    assert_native_fault(session.destroy_at_exit().unwrap_err(), "close failed");
    assert_eq!(*child.calls.lock().unwrap(), 1);
    assert_eq!(
        reply(call(
            &mut session,
            &mut host,
            &domain_request(id, 0, &[], &[])
        ))
        .reply
        .result,
        0
    );
    child.fail.store(false, Ordering::SeqCst);
    session.destroy_at_exit().unwrap();
    assert_eq!(*child.calls.lock().unwrap(), 2);
    assert!(matches!(
        call(&mut session, &mut host, &domain_request(id, 0, &[], &[])),
        DispatchOutcome::Fault(ServiceFault::MissingDomainTarget(target)) if target == id
    ));
}

fn session_for_pool_probe(pool: DomainPool) -> ServiceSession {
    session(close_fault(), ServiceProfile::Horizon, pool)
}

struct PublishedChild {
    created: AtomicUsize,
}
impl Service for PublishedChild {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(|| CommandSpec {
            input_size: Some(0),
            ..Default::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            data: b"child".to_vec(),
            ..Default::default()
        }
    }
    fn child_created(&self) {
        self.created.fetch_add(1, Ordering::SeqCst);
    }
}
struct PublishingRoot {
    child: Arc<PublishedChild>,
    fail_after: bool,
}
impl Service for PublishingRoot {
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 0).then(|| CommandSpec {
            input_size: Some(0),
            ..Default::default()
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let token = match context.publish_hle_object(self.child.clone()) {
            Ok(token) => token,
            Err(fault) => {
                return ServiceReply {
                    fault: Some(fault),
                    ..Default::default()
                };
            }
        };
        if self.fail_after {
            return ServiceReply {
                fault: Some(native_fault("after publication")),
                ..Default::default()
            };
        }
        match token {
            PublishedObject::Domain(id) => ServiceReply {
                published_domain_objects: vec![id],
                objects: vec![Some(self.child.clone())],
                ..Default::default()
            },
            PublishedObject::Session(_) => ServiceReply {
                copy_handles: vec![17],
                ..Default::default()
            },
        }
    }
}
fn publishing_root(fail_after: bool) -> (ServiceObject, Arc<PublishedChild>) {
    let child = Arc::new(PublishedChild {
        created: AtomicUsize::new(0),
    });
    (
        Arc::new(PublishingRoot {
            child: child.clone(),
            fail_after,
        }),
        child,
    )
}
#[test]
fn hle_session_publication_survives_later_fault() {
    let (root, child) = publishing_root(true);
    let mut session = session(root, ServiceProfile::Hle, DomainPool::new(4, 2));
    let mut host = Host::default();
    let DispatchOutcome::Fault(fault) = call(&mut session, &mut host, &request(4, 0, &[])) else {
        panic!("later handler fault must bypass reply");
    };
    assert_native_fault(fault, "after publication");
    assert_eq!(
        host.sessions.len(),
        1,
        "published child remains receiver-owned"
    );
    assert_eq!(child.created.load(Ordering::SeqCst), 1);
    let mut published = host.sessions.remove(0);
    assert_eq!(
        reply(call(&mut published, &mut host, &request(4, 0, &[])))
            .reply
            .data,
        b"child"
    );
}
#[test]
fn hle_immediate_ids_precede_automatic_objects() {
    let (root, child) = publishing_root(false);
    let mut session = session(root, ServiceProfile::Hle, DomainPool::new(4, 2));
    let mut host = Host::default();
    let root_id = convert(&mut session, &mut host);
    let response = reply(call(
        &mut session,
        &mut host,
        &domain_request(root_id, 0, &[], &[]),
    ));
    assert_eq!(response.domain_objects, Some(vec![2, 3]));
    assert_eq!(child.created.load(Ordering::SeqCst), 2);
    for id in [2, 3] {
        assert_eq!(
            reply(call(
                &mut session,
                &mut host,
                &domain_request(id, 0, &[], &[])
            ))
            .reply
            .data,
            b"child"
        );
    }
    assert!(host.sessions.is_empty());
}
/// Returns its child on a session of its own, as a copied handle.
struct ExportingRoot {
    child: Arc<PublishedChild>,
}
impl Service for ExportingRoot {
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 0).then(|| CommandSpec {
            input_size: Some(0),
            ..Default::default()
        })
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        match context.export_session(self.child.clone()) {
            Ok(handle) => ServiceReply {
                copy_handles: vec![handle],
                ..Default::default()
            },
            Err(fault) => ServiceReply {
                fault: Some(fault),
                ..Default::default()
            },
        }
    }
}
#[test]
fn domain_request_exports_a_session_of_its_own() {
    let child = Arc::new(PublishedChild {
        created: AtomicUsize::new(0),
    });
    let root = Arc::new(ExportingRoot {
        child: child.clone(),
    });
    let mut session = session(root, ServiceProfile::Hle, DomainPool::new(4, 2));
    let mut host = Host::default();
    let root_id = convert(&mut session, &mut host);
    let response = reply(call(
        &mut session,
        &mut host,
        &domain_request(root_id, 0, &[], &[]),
    ));
    assert_eq!(response.domain_objects, Some(vec![]));
    assert_eq!(response.reply.copy_handles.len(), 1);
    assert_eq!(host.sessions.len(), 1, "the child has a session of its own");
    assert_eq!(child.created.load(Ordering::SeqCst), 1);
    let mut exported = host.sessions.remove(0);
    assert_eq!(
        reply(call(&mut exported, &mut host, &request(4, 0, &[])))
            .reply
            .data,
        b"child"
    );
}
#[test]
fn horizon_rejects_immediate_child_publication() {
    let (root, child) = publishing_root(false);
    let mut session = session(root, ServiceProfile::Horizon, DomainPool::new(4, 2));
    let mut host = Host::default();
    assert!(matches!(
        call(&mut session, &mut host, &request(4, 0, &[])),
        DispatchOutcome::Fault(ServiceFault::ObjectPublicationUnavailable)
    ));
    assert!(host.sessions.is_empty());
    assert_eq!(child.created.load(Ordering::SeqCst), 0);
}

#[test]
fn immediate_publication_requires_receiving_context_authority() {
    let (_, child) = publishing_root(false);
    let wire = request(4, 0, &[]);
    let message = Message::decode(&wire).unwrap();
    let mut host = Host::default();
    let mut context = RequestContext {
        protocol: Protocol::Cmif,
        command_id: 0,
        data: &[],
        message: &message,
        objects: vec![],
        buffers: vec![],
        receive_buffers: vec![],
        host: &mut host,
        publication: None,
    };
    assert!(matches!(
        context.publish_hle_object(child),
        Err(ServiceFault::ObjectPublicationUnavailable)
    ));
    assert!(host.sessions.is_empty());
}

#[path = "services/log_events.rs"]
mod log_events;
