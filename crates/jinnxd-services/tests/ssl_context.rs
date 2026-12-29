use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, ServiceFault, ServiceHost,
    ServiceProfile, ServiceReply, ServiceSession, SessionExport,
};
use jinnxd_services::network::{bsd_service::BsdRuntime, ssl_context::SslContext};
use std::sync::Arc;

#[derive(Default)]
struct Host {
    sessions: Vec<ServiceSession>,
    memory: Vec<u8>,
    fail_export: bool,
    reads: Vec<(u64, usize)>,
}
impl ServiceHost for Host {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        self.reads.push((address, output.len()));
        output.copy_from_slice(
            self.memory
                .get(address as usize..address as usize + output.len())
                .ok_or(99u32)?,
        );
        Ok(())
    }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<(), u32> {
        panic!("context does not write guest memory")
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        _: SessionExport,
    ) -> Result<u32, ServiceFault> {
        if self.fail_export {
            return Err(ServiceFault::Host(88));
        }
        self.sessions.push(session);
        Ok(self.sessions.len() as u32)
    }
}
fn session() -> ServiceSession {
    ServiceSession::new(
        Arc::new(SslContext::new(Arc::new(BsdRuntime::default()), 99, 0x18)),
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(4, 1),
    )
}
fn request(kind: u32, id: u32, data: &[u8], send: &[(u64, u64)]) -> Vec<u8> {
    let position = 8 + send.len() * 12;
    let cmif = position.next_multiple_of(16);
    let mut bytes = vec![0; position + (32 + data.len()).next_multiple_of(4)];
    bytes[..4].copy_from_slice(&(kind | ((send.len() as u32) << 20)).to_le_bytes());
    bytes[4..8]
        .copy_from_slice(&(((32 + data.len()).next_multiple_of(4) / 4) as u32).to_le_bytes());
    for (i, &(address, size)) in send.iter().enumerate() {
        let at = 8 + i * 12;
        bytes[at..at + 4].copy_from_slice(&(size as u32).to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&(address as u32).to_le_bytes());
        let high = (((address >> 32) as u32 & 15) << 28)
            | (((address >> 36) as u32 & 7) << 2)
            | (((size >> 32) as u32 & 15) << 24);
        bytes[at + 8..at + 12].copy_from_slice(&high.to_le_bytes());
    }
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&id.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    bytes
}
fn call(session: &mut ServiceSession, host: &mut Host, wire: &[u8]) -> DispatchOutcome {
    session.dispatch(
        &Message::decode(wire).unwrap(),
        CmifAlignment::MessageStart,
        host,
    )
}
fn reply(outcome: DispatchOutcome) -> ServiceReply {
    let DispatchOutcome::Reply(response) = outcome else {
        panic!("expected SSL context reply")
    };
    assert_eq!(response.reply.result, 0);
    response.reply
}
fn count(session: &mut ServiceSession, host: &mut Host) -> u32 {
    u32::from_le_bytes(
        reply(call(session, host, &request(4, 3, &[], &[])))
            .data
            .try_into()
            .unwrap(),
    )
}
#[test]
fn ssl_context_counts_successful_creations_after_clone_close() {
    let mut context = session();
    let mut host = Host::default();
    assert_eq!(count(&mut context, &mut host), 0);
    host.fail_export = true;
    assert!(matches!(
        call(&mut context, &mut host, &request(4, 2, &[], &[])),
        DispatchOutcome::Fault(ServiceFault::Host(88))
    ));
    assert_eq!(count(&mut context, &mut host), 0);
    host.fail_export = false;
    assert_eq!(
        reply(call(&mut context, &mut host, &request(4, 2, &[], &[]))).move_handles,
        [1]
    );
    assert_eq!(count(&mut context, &mut host), 1);
    let mut child = host.sessions[0].clone();
    assert_eq!(
        reply(call(&mut child, &mut host, &request(4, 7, &[], &[]))).data,
        1u32.to_le_bytes()
    );
    reply(call(&mut child, &mut host, &request(5, 2, &[0; 4], &[])));
    child.close().unwrap();
    assert_eq!(count(&mut context, &mut host), 1);
    reply(call(&mut context, &mut host, &request(4, 2, &[], &[])));
    assert_eq!(count(&mut context, &mut host), 2);
}
#[test]
fn ssl_server_import_uses_metadata_without_reading_certificate() {
    let mut context = session();
    let mut host = Host::default();
    for expected in 0..2u64 {
        let response = reply(call(
            &mut context,
            &mut host,
            &request(4, 4, &99u32.to_le_bytes(), &[(0xffff_ffff, 128)]),
        ));
        assert_eq!(response.data, expected.to_le_bytes());
    }
    assert!(host.reads.is_empty());
    assert!(matches!(
        call(
            &mut context,
            &mut host,
            &request(4, 4, &99u32.to_le_bytes(), &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(
        reply(call(
            &mut context,
            &mut host,
            &request(4, 4, &0u32.to_le_bytes(), &[(0, 0)])
        ))
        .data,
        2u64.to_le_bytes()
    );
}
#[test]
fn ssl_client_import_reads_password_before_advancing_id() {
    let mut context = session();
    let mut host = Host {
        memory: vec![0, b'a', 0xff, 0, b'b', 0],
        ..Host::default()
    };
    let wire = request(4, 5, &[], &[(0xffff_ffff, 128), (0, 6)]);
    assert_eq!(
        reply(call(&mut context, &mut host, &wire)).data,
        0u64.to_le_bytes()
    );
    assert_eq!(host.reads, [(0, 6)]);
    assert!(matches!(
        call(
            &mut context,
            &mut host,
            &request(4, 5, &[], &[(0, 0), (16, 1)])
        ),
        DispatchOutcome::Fault(ServiceFault::Host(99))
    ));
    assert_eq!(
        reply(call(&mut context, &mut host, &wire)).data,
        1u64.to_le_bytes()
    );
    let reads_before = host.reads.len();
    assert_eq!(
        reply(call(
            &mut context,
            &mut host,
            &request(4, 5, &[], &[(0, 0), (0xffff_ffff, 0)])
        ))
        .data,
        2u64.to_le_bytes()
    );
    assert_eq!(host.reads.len(), reads_before);
    // Server and client IDs advance independently.
    assert_eq!(
        reply(call(
            &mut context,
            &mut host,
            &request(4, 4, &[0; 4], &[(0, 0)])
        ))
        .data,
        0u64.to_le_bytes()
    );
}

fn domain_request(object: u32, command: u32, close: bool) -> Vec<u8> {
    let mut bytes = vec![0; 56];
    bytes[..4].copy_from_slice(&4u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&12u32.to_le_bytes());
    bytes[16] = if close { 2 } else { 1 };
    bytes[18..20].copy_from_slice(&(if close { 0u16 } else { 16u16 }).to_le_bytes());
    bytes[20..24].copy_from_slice(&object.to_le_bytes());
    bytes[32..36].copy_from_slice(b"SFCI");
    bytes[40..44].copy_from_slice(&command.to_le_bytes());
    bytes
}
#[test]
fn ssl_domain_creation_advances_count_before_reply_encoding() {
    let mut context = session();
    let mut host = Host::default();
    let root = u32::from_le_bytes(
        reply(call(&mut context, &mut host, &request(5, 0, &[], &[])))
            .data
            .try_into()
            .unwrap(),
    );
    let DispatchOutcome::Reply(response) =
        call(&mut context, &mut host, &domain_request(root, 2, false))
    else {
        panic!("domain connection creation must reply")
    };
    let child = response.domain_objects.as_ref().unwrap()[0];
    assert!(response.encode(&mut [0; 8], 0).is_err());
    assert_eq!(
        reply(call(
            &mut context,
            &mut host,
            &domain_request(root, 3, false)
        ))
        .data,
        1u32.to_le_bytes()
    );
    reply(call(
        &mut context,
        &mut host,
        &domain_request(child, 0, true),
    ));
    assert_eq!(
        reply(call(
            &mut context,
            &mut host,
            &domain_request(root, 3, false)
        ))
        .data,
        1u32.to_le_bytes()
    );
    assert!(host.sessions.is_empty());
}
