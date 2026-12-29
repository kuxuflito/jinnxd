#[path = "support/network_certificates.rs"]
mod fixture;
#[expect(
    dead_code,
    reason = "this test binary uses only part of the shared native receiver and BSD helpers"
)]
#[path = "support/network_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use fixture::{InstalledCertificates, store};
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, Protocol, RequestContext,
    ServiceFault, ServiceHost, ServiceProfile, ServiceReply, ServiceSession, SessionExport,
    sm::ServiceName,
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::{
    bsd_service::BsdRuntime,
    ssl_service::{SslCertificateStore, hle_factories},
};
use receiver_fixture::Receiver;
use std::sync::Arc;
struct Host {
    receiver: Receiver,
}
impl Default for Host {
    fn default() -> Self {
        Self {
            receiver: Receiver::new(),
        }
    }
}
impl ServiceHost for Host {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(&*self.receiver.server)
    }
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        self.receiver.read(address, output)
    }
    fn write(&mut self, _: u64, _: &[u8]) -> Result<(), u32> {
        panic!("certificate size query must not write memory")
    }
    fn export_session(&mut self, _: ServiceSession, _: SessionExport) -> Result<u32, ServiceFault> {
        panic!("certificate queries do not export sessions")
    }
}
fn certificates(installed: &InstalledCertificates) -> Arc<SslCertificateStore> {
    Arc::new(SslCertificateStore::from_content(&installed.content, &installed.root).unwrap())
}
fn session(certificates: Arc<SslCertificateStore>) -> (ServiceSession, Host) {
    let mut host = Host::default();
    let wire = request(0, None);
    let message = Message::decode(&wire).unwrap();
    let (_, factory) = hle_factories(Arc::new(BsdRuntime::default()), certificates)
        .into_iter()
        .find(|(name, _)| *name == ServiceName(*b"ssl\0\0\0\0\0"))
        .unwrap();
    let service = factory(&RequestContext {
        protocol: Protocol::Cmif,
        command_id: 0,
        data: &[],
        message: &message,
        objects: Vec::new(),
        buffers: Vec::new(),
        receive_buffers: Vec::new(),
        host: &mut host,
        publication: None,
    })
    .unwrap();
    (
        ServiceSession::new(
            service.object,
            ServiceProfile::Hle,
            BufferRange {
                address: 0,
                size: 0,
            },
            DomainPool::new(4, 1),
        ),
        host,
    )
}
fn request(id: u32, send: Option<(u64, u64)>) -> Vec<u8> {
    buffer_request(id, send, None)
}
fn buffer_request(id: u32, send: Option<(u64, u64)>, receive: Option<(u64, u64)>) -> Vec<u8> {
    let position = 8 + 12 * (usize::from(send.is_some()) + usize::from(receive.is_some()));
    let at = position.next_multiple_of(16);
    let mut bytes = vec![0; position + 32];
    bytes[..4].copy_from_slice(
        &(4u32 | (u32::from(send.is_some()) << 20) | (u32::from(receive.is_some()) << 24))
            .to_le_bytes(),
    );
    bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
    for (index, (address, size)) in send.into_iter().chain(receive).enumerate() {
        let offset = 8 + index * 12;
        bytes[offset..offset + 4].copy_from_slice(&(size as u32).to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&(address as u32).to_le_bytes());
        let high = (((address >> 32) as u32 & 15) << 28)
            | (((address >> 36) as u32 & 7) << 2)
            | (((size >> 32) as u32 & 15) << 24);
        bytes[offset + 8..offset + 12].copy_from_slice(&high.to_le_bytes());
    }
    bytes[at..at + 4].copy_from_slice(b"SFCI");
    bytes[at + 8..at + 12].copy_from_slice(&id.to_le_bytes());
    bytes
}
fn call(session: &mut ServiceSession, host: &mut Host, bytes: &[u8]) -> DispatchOutcome {
    session.dispatch(
        &Message::decode(bytes).unwrap(),
        CmifAlignment::MessageStart,
        host,
    )
}
fn query(
    session: &mut ServiceSession,
    host: &mut Host,
    ids: &[u32],
    suffix: &[u8],
) -> DispatchOutcome {
    let mut bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    bytes.extend(suffix);
    host.receiver
        .memory
        .write(host.receiver.heap, &bytes)
        .unwrap();
    let wire = request(3, Some((host.receiver.heap, bytes.len() as u64)));
    call(session, host, &wire)
}
fn result(outcome: DispatchOutcome) -> ServiceReply {
    let DispatchOutcome::Reply(reply) = outcome else {
        panic!("certificate query must reply")
    };
    assert_eq!(reply.reply.result, 0);
    reply.reply
}
fn size(outcome: DispatchOutcome) -> i32 {
    i32::from_le_bytes(result(outcome).data.try_into().unwrap())
}

#[test]
fn absent_archive_exports_the_bundled_certificate_inventory() {
    let installed = InstalledCertificates::new(None);
    let (mut service, mut host) = session(certificates(&installed));
    let length = size(query(&mut service, &mut host, &[u32::MAX], &[])) as usize;
    let output = host.receiver.heap + 0x1000;
    let wire = buffer_request(
        2,
        Some((host.receiver.heap, 4)),
        Some((output, length as u64)),
    );
    let reply = result(call(&mut service, &mut host, &wire));
    let count = u32::from_le_bytes(reply.data.try_into().unwrap()) as usize;
    assert_eq!(count, 63);
    let mut bytes = vec![0; length];
    host.receiver.memory.read(output, &mut bytes).unwrap();
    let mut roots = rustls::RootCertStore::empty();
    for (index, id) in [1u32, 2, 3].into_iter().chain(1000..1060).enumerate() {
        let info = &bytes[index * 24..(index + 1) * 24];
        assert_eq!(u32::from_le_bytes(info[..4].try_into().unwrap()), id);
        let status = u32::from_le_bytes(info[4..8].try_into().unwrap());
        assert_eq!(
            status,
            if matches!(id, 1017..=1020 | 1028..=1032) {
                2
            } else {
                1
            }
        );
        let size = u64::from_le_bytes(info[8..16].try_into().unwrap()) as usize;
        let offset = u64::from_le_bytes(info[16..24].try_into().unwrap()) as usize;
        assert!(offset >= (count + 1) * 24 && offset.is_multiple_of(4) && size != 0);
        let der = rustls::pki_types::CertificateDer::from(bytes[offset..offset + size].to_vec());
        roots.add(der).unwrap();
    }
    let terminal = &bytes[count * 24..(count + 1) * 24];
    assert_eq!(i32::from_le_bytes(terminal[..4].try_into().unwrap()), -1);
    assert_eq!(i32::from_le_bytes(terminal[4..8].try_into().unwrap()), -1);
    assert_eq!(u64::from_le_bytes(terminal[8..16].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(terminal[16..24].try_into().unwrap()), 0);
}

#[test]
fn unknown_certificate_ids_export_invalid_entries() {
    let bytes = store(&[(1, 1, &[1, 2, 3])]);
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &bytes)]));
    let (mut service, mut host) = session(certificates(&installed));
    let length = size(query(&mut service, &mut host, &[1, 999, 1], &[]));
    assert_eq!(length, 80);
    let output = host.receiver.heap + 0x100;
    host.receiver.memory.write(output, &[0xa5; 80]).unwrap();
    let wire = buffer_request(
        2,
        Some((host.receiver.heap, 12)),
        Some((output, length as u64)),
    );
    assert_eq!(
        result(call(&mut service, &mut host, &wire)).data,
        3u32.to_le_bytes()
    );
    let mut bytes = [0; 80];
    host.receiver.memory.read(output, &mut bytes).unwrap();
    for (index, (id, status, size, offset)) in [
        (1u32, 1u32, 3u64, 72u64),
        (999, u32::MAX, 0, 0),
        (1, 1, 3, 76),
    ]
    .into_iter()
    .enumerate()
    {
        let info = &bytes[index * 24..(index + 1) * 24];
        assert_eq!(u32::from_le_bytes(info[..4].try_into().unwrap()), id);
        assert_eq!(u32::from_le_bytes(info[4..8].try_into().unwrap()), status);
        assert_eq!(u64::from_le_bytes(info[8..16].try_into().unwrap()), size);
        assert_eq!(u64::from_le_bytes(info[16..24].try_into().unwrap()), offset);
    }
    assert_eq!(&bytes[72..], &[1, 2, 3, 0xa5, 1, 2, 3, 0xa5]);
}

#[test]
fn certificate_sizes_keep_duplicate_requests() {
    let bytes = store(&[(1, 1, &[1, 2, 3]), (2, 7, &[8, 9])]);
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &bytes)]));
    let (mut service, mut host) = session(certificates(&installed));
    assert_eq!(
        size(query(&mut service, &mut host, &[2, 1, 2], &[0xff])),
        84
    );
    assert_eq!(
        size(query(&mut service, &mut host, &[999, u32::MAX], &[])),
        80
    );
    assert_eq!(size(query(&mut service, &mut host, &[999], &[])), 24);
}
#[test]
fn certificate_loader_falls_back_only_if_primary_is_missing() {
    let bytes = store(&[(1, 1, &[7])]);
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.tcf", &bytes)]));
    let (mut service, mut host) = session(certificates(&installed));
    assert_eq!(size(query(&mut service, &mut host, &[1], &[])), 28);
    let invalid = [0; 8];
    let installed = InstalledCertificates::new(Some(&[
        ("ssl_TrustedCerts.bdf", &invalid),
        ("ssl_TrustedCerts.tcf", &bytes),
    ]));
    assert!(matches!(
        SslCertificateStore::from_content(&installed.content, &installed.root),
        Err(ServiceFault::Native(_))
    ));
}
#[test]
fn certificate_overrides_accept_enum_and_numeric_names() {
    let bytes = store(&[(1, 1, &[7]), (42, 3, &[8])]);
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &bytes)]));
    installed.override_certificate("NintendoCAG3", &[1, 2, 3, 4, 5]);
    installed.override_certificate("42", &[8, 9]);
    installed.override_certificate("AmazonRootCA1", &[0; 100]);
    let (mut service, mut host) = session(certificates(&installed));
    assert_eq!(size(query(&mut service, &mut host, &[1, 42], &[])), 60);
    assert_eq!(size(query(&mut service, &mut host, &[1000], &[])), 24);
}
#[test]
fn empty_certificate_input_does_not_access_guest_memory() {
    let installed = InstalledCertificates::new(None);
    let (mut service, mut host) = session(certificates(&installed));
    assert_eq!(
        size(call(
            &mut service,
            &mut host,
            &request(3, Some((u64::MAX, 0))),
        )),
        0
    );
    assert!(matches!(
        call(&mut service, &mut host, &request(3, Some((0xffff_ffff, 4)))),
        DispatchOutcome::Fault(ServiceFault::Host(code))
            if code == jinnxd_kernel::KernelError::InvalidMemoryState.result_code()
    ));
    let empty = store(&[]);
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &empty)]));
    let (mut service, mut host) = session(certificates(&installed));
    assert_eq!(
        size(call(
            &mut service,
            &mut host,
            &request(3, Some((u64::MAX, 0)))
        )),
        0
    );
    assert_eq!(size(query(&mut service, &mut host, &[u32::MAX], &[])), 24);
}
#[test]
fn certificate_duplicates_and_truncated_tables_fault() {
    let short_header = [0; 4];
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &short_header)]));
    assert!(matches!(
        SslCertificateStore::from_content(&installed.content, &installed.root),
        Err(ServiceFault::Native(_))
    ));
    let duplicate = store(&[(1, 1, &[1]), (1, 3, &[2])]);
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &duplicate)]));
    assert!(matches!(
        SslCertificateStore::from_content(&installed.content, &installed.root),
        Err(ServiceFault::Native(_))
    ));
    let truncated = &store(&[(1, 1, &[1])])[..8];
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", truncated)]));
    assert!(matches!(
        SslCertificateStore::from_content(&installed.content, &installed.root),
        Err(ServiceFault::Native(_))
    ));
}

#[test]
fn certificate_der_output_preserves_receiver_tail() {
    for staged in [false, true] {
        let bytes = store(&[(2, 7, &[8, 9]), (1, 1, &[1, 2, 3])]);
        let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &bytes)]));
        let (mut service, mut host) = session(certificates(&installed));
        let output = host.receiver.output(staged);
        host.receiver
            .memory
            .write(host.receiver.heap, &u32::MAX.to_le_bytes())
            .unwrap();
        host.receiver.memory.write(output, &[0xa5; 88]).unwrap();
        let wire = buffer_request(2, Some((host.receiver.heap, 4)), Some((output, 88)));
        assert_eq!(
            result(call(&mut service, &mut host, &wire)).data,
            2i32.to_le_bytes()
        );
        let mut bytes = [0; 88];
        host.receiver.memory.read(output, &mut bytes).unwrap();
        let mut expected = Vec::new();
        for (id, status, size, offset) in [
            (1u32, 1u32, 3u64, 72u64),
            (2, 7, 2, 76),
            (u32::MAX, u32::MAX, 0, 0),
        ] {
            expected.extend(id.to_le_bytes());
            expected.extend(status.to_le_bytes());
            expected.extend(size.to_le_bytes());
            expected.extend(offset.to_le_bytes());
        }
        expected.extend([1, 2, 3, 0xa5, 8, 9]);
        expected.extend([0xa5; 10]);
        assert_eq!(bytes.as_slice(), expected);
    }
}
#[test]
fn certificate_capacity_check_precedes_receive_translation() {
    let bytes = store(&[(1, 1, &[1, 2, 3])]);
    let installed = InstalledCertificates::new(Some(&[("ssl_TrustedCerts.bdf", &bytes)]));
    let (mut service, mut host) = session(certificates(&installed));
    host.receiver
        .memory
        .write(host.receiver.heap, &1u32.to_le_bytes())
        .unwrap();
    let wire = buffer_request(
        2,
        Some((host.receiver.heap, 4)),
        Some((0xffff_ffff, (1u64 << 32) + 27)),
    );
    let DispatchOutcome::Reply(reply) = call(&mut service, &mut host, &wire) else {
        panic!("capacity guard must reply before receiver translation")
    };
    assert_eq!(reply.reply.result, (112 << 9) | 123);
    let output = host.receiver.heap + 0x100;
    host.receiver.memory.write(output, &[0xa5; 28]).unwrap();
    let wire = buffer_request(
        2,
        Some((host.receiver.heap, 4)),
        Some((output, (1u64 << 32) + 28)),
    );
    assert_eq!(
        result(call(&mut service, &mut host, &wire)).data,
        1i32.to_le_bytes()
    );
    let mut bytes = [0; 28];
    host.receiver.memory.read(output, &mut bytes).unwrap();
    assert_eq!(&bytes[24..], &[1, 2, 3, 0xa5]);
}
