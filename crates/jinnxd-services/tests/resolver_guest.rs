#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use jinnxd_ipc::{CmifAlignment, Message, Service, ServiceFault, ServiceReply, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, SvcCall,
    service_host::{HostedRunError, HostedService},
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::{
    dns::{HostEntry, HostLookup, LookupFailure, Resolver},
    nsd::NsdState,
    resolver_service::ResolverService,
};
use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    sync::{Arc, Mutex, atomic::AtomicBool},
};
use support::GuestRuntime;

struct Lookup(Mutex<HostEntry>);
impl HostLookup for Lookup {
    fn by_name(&self, _: &str) -> Result<HostEntry, LookupFailure> {
        Ok(self.0.lock().unwrap().clone())
    }
    fn by_address(&self, _: IpAddr) -> Result<HostEntry, LookupFailure> {
        panic!("AddrInfo must use forward lookup");
    }
}
struct Audit {
    resolver: ResolverService,
    observed: Arc<Mutex<(bool, Vec<u8>)>>,
}
impl Service for Audit {
    fn command(&self, protocol: jinnxd_ipc::Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.resolver.command(protocol, id)
    }
    fn dispatch(&self, context: &mut jinnxd_ipc::RequestContext<'_>) -> ServiceReply {
        let output = context.output_buffer(0);
        context
            .host
            .write(output.address, &vec![0xa5; output.size as usize])
            .unwrap();
        let reply = self.resolver.dispatch(context);
        let mut bytes = vec![0; output.size as usize];
        context.host.read(output.address, &mut bytes).unwrap();
        let native = matches!(reply.fault, Some(ServiceFault::Native(_)));
        *self.observed.lock().unwrap() = (native, bytes);
        if reply.fault.is_some() {
            assert!(native, "serialization fault must retain the Native channel");
            // Only this test's transport acknowledgement changes; the original
            // dispatch fault and real receiver bytes were captured above.
            ServiceReply {
                data: vec![0; 16],
                ..Default::default()
            }
        } else {
            reply
        }
    }
}
fn request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    heap: u64,
    size: u32,
) -> Result<Vec<i32>, HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = [0; 0x100];
    bytes[..4].copy_from_slice(&(4u32 | 3 << 20 | 1 << 24).to_le_bytes());
    bytes[4..8].copy_from_slice(&16u32.to_le_bytes());
    for (index, (address, size)) in [
        (heap, 5),
        (heap + 0x100, 8),
        (heap + 0x200, 0),
        (heap + 0x300, size),
    ]
    .into_iter()
    .enumerate()
    {
        let offset = 8 + index * 12;
        bytes[offset..offset + 4].copy_from_slice(&size.to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&(address as u32).to_le_bytes());
        bytes[offset + 8..offset + 12].copy_from_slice(
            &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
                .to_le_bytes(),
        );
    }
    bytes[64..68].copy_from_slice(b"SFCI");
    bytes[72..76].copy_from_slice(&command.to_le_bytes());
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
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    let message = Message::decode(&bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    assert_eq!(&raw[..4], b"SFCO");
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
    Ok(raw[16..16 + if command == 12 { 16 } else { 12 }]
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        .collect())
}
#[test]
fn resolver_addrinfo_preserves_tail_and_disposes_faulted_output() {
    let runtime = GuestRuntime::new();
    let entry = HostEntry {
        name: "canon".into(),
        aliases: vec![],
        addresses: vec![
            Ipv4Addr::new(127, 0, 0, 1).into(),
            Ipv6Addr::LOCALHOST.into(),
        ],
    };
    let lookup = Arc::new(Lookup(Mutex::new(entry.clone())));
    let resolver = Arc::new(Resolver::new(lookup.clone()));
    let observed = Arc::new(Mutex::new((false, vec![])));
    let name = ServiceName(*b"sfdnsres");
    let nsd = Arc::new(NsdState::from_system_settings().unwrap());
    let output = observed.clone();
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target/resolver-guest-absent-sd");
    assert!(!path.exists());
    runtime
        .services
        .register_factory(
            name,
            Arc::new(move |_| {
                Ok(HostedService {
                    object: Arc::new(Audit {
                        resolver: ResolverService::new(
                            resolver.clone(),
                            nsd.clone(),
                            Arc::new(AtomicBool::new(true)),
                            &path,
                        )
                        .expect("controlled missing hosts file"),
                        observed: output.clone(),
                    }),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let heap = heap.outputs[0];
        let handle = sm.get_service(thread, name)?;
        let memory = thread.ipc_context().process.memory.clone();
        memory.write(heap, b"host\0").unwrap();
        for (command, port) in [(6, 80i32), (12, 65537)] {
            let text = format!("{port}\0");
            memory.write(heap + 0x100, &[0; 8]).unwrap();
            memory.write(heap + 0x100, text.as_bytes()).unwrap();
            // Wire fixture: big-endian addrinfo header, little-endian port,
            // reversed IPv4, padding, canonical ASCII name, sentinel.
            let mut expected = *b"\xbe\xef\xca\xfe\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0\0\0\0\0\x10\x04\x02\x50\0\x01\0\0\x7f\0\0\0\0\0\0\0\0canon\0\0\0\0\0";
            expected[26..28].copy_from_slice(&(port as i16).to_le_bytes());
            assert_eq!(
                request(thread, handle, command, heap, 64)?,
                if command == 6 {
                    vec![0, 0, expected.len() as i32]
                } else {
                    vec![expected.len() as i32, 0, 0, 0]
                }
            );
            let (fault, actual) = observed.lock().unwrap().clone();
            assert!(!fault);
            assert_eq!(&actual[..expected.len()], &expected);
            assert_eq!(&actual[expected.len()..], vec![0xa5; 64 - expected.len()]);
        }
        lookup.0.lock().unwrap().name = "caf\u{e9}\u{1f600}".into();
        assert_eq!(request(thread, handle, 6, heap, 64)?, [0, 0, 51]);
        let (fault, actual) = observed.lock().unwrap().clone();
        assert!(!fault);
        assert_eq!(&actual[40..47], b"caf???\0");
        assert_eq!(&actual[47..51], [0; 4]);
        assert_eq!(&actual[51..], [0xa5; 13]);
        // The header fits but the following 16-byte sockaddr does not.
        // Writeback preserves the already-written header on error.
        request(thread, handle, 6, heap, 26)?;
        let (fault, actual) = observed.lock().unwrap().clone();
        assert!(fault);
        assert_eq!(&actual[..24], b"\xbe\xef\xca\xfe\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0\0\0\0\0\x10");
        assert_eq!(&actual[24..], [0xa5; 2]);
        lookup.0.lock().unwrap().addresses = vec![Ipv6Addr::LOCALHOST.into()];
        assert_eq!(request(thread, handle, 12, heap, 8)?, [4, 0, 0, 0]);
        assert_eq!(
            *observed.lock().unwrap(),
            (false, vec![0, 0, 0, 0, 0xa5, 0xa5, 0xa5, 0xa5])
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
    });
}
