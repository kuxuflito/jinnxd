#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_ipc::sm::ServiceName;
use jinnxd_ipc::{CmifAlignment, Message, Protocol};
use jinnxd_kernel::{HostedThread, KernelError, SvcCall, service_host::HostedRunError};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::nifm::{self, NifmState};
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, Ordering},
};
use support::{GuestRuntime, request};
fn name(s: &str) -> ServiceName {
    ServiceName::decode(s.as_bytes()).unwrap()
}
fn raw(b: &[u8]) -> Vec<u8> {
    Message::decode(b)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec()
}
fn result(b: &[u8]) -> u32 {
    u32::from_le_bytes(raw(b)[8..12].try_into().unwrap())
}
fn handle(b: &[u8], copy: bool) -> u32 {
    assert_eq!(result(b), 0);
    let m = Message::decode(b).unwrap();
    if copy {
        m.copy_handles().next().unwrap()
    } else {
        m.move_handles().next().unwrap()
    }
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    let c = thread.ipc_context().clone();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&2u32.to_le_bytes());
    c.process.memory.write(c.tls_address, &wire).unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        u64::from(KernelError::PortRemoteClosed.result_code())
    );
    close_handle(thread, handle)
}
fn close_handle(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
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
fn wait(thread: &mut HostedThread, handle: u32) -> Result<u64, HostedRunError> {
    let c = thread.ipc_context().clone();
    let address = c.tls_address + 0x180;
    c.process
        .memory
        .write(address, &handle.to_le_bytes())
        .unwrap();
    Ok(thread
        .call(SvcCall::WaitSynchronization {
            handles_ptr: address,
            handles_count: 1,
            timeout: 0,
        })?
        .result)
}
struct Observed {
    inner: jinnxd_ipc::ServiceObject,
    sources: Arc<Mutex<Vec<(u64, u32)>>>,
}
impl jinnxd_ipc::Service for Observed {
    fn command(&self, p: Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.inner.command(p, id)
    }
    fn dispatch(&self, c: &mut jinnxd_ipc::RequestContext<'_>) -> jinnxd_ipc::ServiceReply {
        let mut reply = self.inner.dispatch(c);
        if !reply.copy_handles.is_empty() {
            let host = jinnxd_services::receiving_host(c.host).unwrap();
            self.sources
                .lock()
                .unwrap()
                .extend(reply.copy_handles.iter().map(|h| (host.process_id(), *h)));
        }
        for child in reply.objects.iter_mut().flatten() {
            *child = Arc::new(Observed {
                inner: child.clone(),
                sources: self.sources.clone(),
            });
        }
        reply
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.close()
    }
    fn destroy_at_exit(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.destroy_at_exit()
    }
}

#[test]
fn nifm_requests_sample_internet_and_cache_independent_events() {
    let runtime = Arc::new(GuestRuntime::new());
    let internet = Arc::new(AtomicBool::new(false));
    let state = Arc::new(NifmState::new(
        internet.clone(),
        Arc::new(RwLock::new("0".into())),
        Arc::new(AtomicBool::new(false)),
    ));
    let sources = Arc::new(Mutex::new(Vec::new()));
    for (name, factory) in nifm::hle_factories(state) {
        let sources = sources.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |c| {
                    let mut hosted = factory(c)?;
                    hosted.object = Arc::new(Observed {
                        inner: hosted.object,
                        sources: sources.clone(),
                    });
                    Ok(hosted)
                }),
            )
            .unwrap();
    }
    let receiver = runtime.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nifm:u"))?;
        let general = handle(&request(thread, root, 5, &[], false)?, false);
        let first = handle(
            &request(thread, general, 4, &3u32.to_le_bytes(), false)?,
            false,
        );
        let second = handle(
            &request(thread, general, 4, &0u32.to_le_bytes(), false)?,
            false,
        );
        assert_eq!(
            &raw(&request(thread, first, 0, &[], false)?)[16..20],
            &1u32.to_le_bytes()
        );
        internet.store(true, Ordering::SeqCst);
        assert_eq!(
            &raw(&request(thread, first, 0, &[], false)?)[16..20],
            &3u32.to_le_bytes()
        );
        assert_eq!(result(&request(thread, first, 1, &[], false)?), 0);
        let mut clients = Vec::new();
        for request_object in [first, first, second] {
            let reply = request(thread, request_object, 2, &[], false)?;
            assert_eq!(result(&reply), 0);
            let handles: Vec<_> = Message::decode(&reply).unwrap().copy_handles().collect();
            assert_eq!(handles.len(), 2);
            clients.extend(handles);
        }
        let source = sources.lock().unwrap().clone();
        assert_eq!(source.len(), 6);
        assert_eq!(&source[..2], &source[2..4]);
        assert_ne!(source[0], source[1]);
        assert_ne!(source[0], source[4]);
        assert_ne!(source[1], source[5]);
        for id in [3, 4, 11] {
            assert_eq!(result(&request(thread, first, id, &[], false)?), 0);
        }
        assert_eq!(
            result(&request(thread, first, 21, &1u32.to_le_bytes(), false)?),
            (180 << 9) | 110
        );
        let server = receiver.common_server();
        for &(pid, handle) in source.iter().take(2).chain(source.iter().skip(4)) {
            assert_eq!(pid, server.process_id());
            server.close_handle(handle).unwrap();
            assert!(server.readable_event_from_handle(handle).is_none());
        }
        close(thread, first)?;
        close(thread, second)?;
        close(thread, general)?;
        close(thread, root)?;
        for handle in clients {
            assert_eq!(
                wait(thread, handle)?,
                u64::from(KernelError::TimedOut.result_code())
            );
            close_handle(thread, handle)?;
        }
        for port in ["nifm:a", "nifm:s"] {
            let root = sm.get_service(thread, name(port))?;
            close(thread, root)?;
        }
        Ok(())
    });
}

fn descriptors(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    output: Option<(u64, u16)>,
    input: Option<(u64, u16)>,
    alias: Option<(u64, u32)>,
) -> Result<Vec<u8>, HostedRunError> {
    let mut wire = vec![0; 0x100];
    let header = 4 | (u32::from(input.is_some()) << 16) | (u32::from(alias.is_some()) << 24);
    wire[..4].copy_from_slice(&header.to_le_bytes());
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
    let end = start + 24;
    let raw_words = ((end - offset) / 4) as u32;
    wire[4..8]
        .copy_from_slice(&(raw_words | if output.is_some() { 3 << 10 } else { 0 }).to_le_bytes());
    wire[start..start + 4].copy_from_slice(b"SFCI");
    wire[start + 8..start + 12].copy_from_slice(&command.to_le_bytes());
    if let Some((address, size)) = output {
        wire[end - 4..end - 2].copy_from_slice(&size.to_le_bytes());
        wire[end..end + 8].copy_from_slice(&(address | (u64::from(size) << 48)).to_le_bytes());
    }
    let c = thread.ipc_context().clone();
    c.process.memory.write(c.tls_address, &wire).unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    c.process.memory.read(c.tls_address, &mut wire).unwrap();
    Ok(wire)
}
fn register(runtime: &GuestRuntime, state: Arc<NifmState>) {
    for (name, factory) in nifm::hle_factories(state) {
        runtime.services.register_factory(name, factory).unwrap();
    }
}
#[test]
fn nifm_client_id_and_acceptance_use_guest_descriptors() {
    let runtime = GuestRuntime::new();
    let disable = Arc::new(AtomicBool::new(false));
    register(
        &runtime,
        Arc::new(NifmState::new(
            Arc::new(AtomicBool::new(false)),
            Arc::new(RwLock::new("0".into())),
            disable.clone(),
        )),
    );
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nifm:u"))?;
        let first = handle(&request(thread, root, 4, &[], false)?, false);
        disable.store(true, Ordering::SeqCst);
        let second = handle(&request(thread, root, 5, &[], false)?, false);
        let c = thread.ipc_context().clone();
        let address = c.tls_address + 0x200;
        for (general, id, accepted) in [(first, 0i32, true), (second, 1, false)] {
            c.process.memory.write(address, &[0xa5; 16]).unwrap();
            let reply = descriptors(thread, general, 1, Some((address, 16)), None, None)?;
            assert_eq!(result(&reply), 0);
            assert_eq!(
                Message::decode(&reply)
                    .unwrap()
                    .pointers()
                    .next()
                    .unwrap()
                    .size,
                4
            );
            let mut bytes = [0; 16];
            c.process.memory.read(address, &mut bytes).unwrap();
            assert_eq!(&bytes[..4], &id.to_le_bytes());
            assert_eq!(&bytes[4..], &[0xa5; 12]);
            let reply = descriptors(thread, first, 21, None, Some((address, 4)), None)?;
            assert_eq!(result(&reply), 0);
            assert_eq!(raw(&reply)[16], u8::from(accepted));
        }
        close(thread, second)?;
        close(thread, first)?;
        close(thread, root)?;
        Ok(())
    });
}
#[cfg(target_os = "linux")]
#[test]
fn nifm_loopback_profile_matches_ip_config_and_keeps_tail() {
    let runtime = GuestRuntime::new();
    register(
        &runtime,
        Arc::new(NifmState::new(
            Arc::new(AtomicBool::new(false)),
            Arc::new(RwLock::new("lo".into())),
            Arc::new(AtomicBool::new(false)),
        )),
    );
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nifm:s"))?;
        let general = handle(&request(thread, root, 5, &[], false)?, false);
        let ip_reply = request(thread, general, 12, &[], false)?;
        assert_eq!(
            result(&ip_reply),
            0,
            "native host must have an up non-loopback adapter"
        );
        assert_eq!(&raw(&ip_reply)[16..20], &[127, 0, 0, 1]);
        let config = raw(&request(thread, general, 15, &[], false)?);
        assert_eq!(&config[17..25], &[127, 0, 0, 1, 255, 0, 0, 0]);
        let c = thread.ipc_context().clone();
        let address = c.tls_address + 0x200;
        c.process.memory.write(address, &[0xa5; 0x200]).unwrap();
        let reply = descriptors(thread, general, 5, Some((address, 0x200)), None, None)?;
        assert_eq!(result(&reply), 0);
        assert_eq!(
            Message::decode(&reply)
                .unwrap()
                .pointers()
                .next()
                .unwrap()
                .size,
            0x17c
        );
        let mut bytes = [0; 0x200];
        c.process.memory.read(address, &mut bytes).unwrap();
        assert_eq!(&bytes[..22], &config[16..38]);
        assert_eq!(&bytes[22..0xc2], &[0; 0xac]);
        assert_eq!(&bytes[0xd2..0xe0], b"jinnxd Network");
        assert_eq!(&bytes[0xe0..0x17c], &[0; 0x9c]);
        assert_eq!(&bytes[0x17c..], &[0xa5; 0x84]);
        let status = request(thread, general, 18, &[], false)?;
        assert_eq!(result(&status), 0);
        assert_eq!(&raw(&status)[16..19], &[1, 3, 4]);
        close(thread, general)?;
        close(thread, root)?;
        Ok(())
    });
}

#[derive(Default)]
struct ExhaustionRecords {
    faults: Vec<String>,
    retained_slot: Option<u32>,
    sources: Vec<Vec<u32>>,
}
struct Exhausted {
    inner: jinnxd_ipc::ServiceObject,
    depth: usize,
    attempt: Arc<std::sync::atomic::AtomicUsize>,
    records: Arc<Mutex<ExhaustionRecords>>,
}
impl jinnxd_ipc::Service for Exhausted {
    fn command(&self, p: Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.inner.command(p, id)
    }
    fn dispatch(&self, c: &mut jinnxd_ipc::RequestContext<'_>) -> jinnxd_ipc::ServiceReply {
        let receiver = jinnxd_services::receiving_host(c.host).unwrap();
        let mut fillers = Vec::new();
        let mut freed = None;
        if self.depth == 2 && c.command_id == 2 {
            let attempt = self.attempt.fetch_add(1, Ordering::SeqCst);
            if attempt < 2 {
                let (event, _) = jinnxd_kernel::event_pair(&receiver.scheduler_wake());
                for _ in 0..1024 {
                    match receiver.export_readable_event(&event) {
                        Ok(handle) => fillers.push(handle),
                        Err(KernelError::HandleTableFull) => break,
                        Err(error) => panic!("unexpected filler allocation failure: {error:?}"),
                    }
                }
                assert!(!fillers.is_empty());
                if attempt == 1 {
                    let handle = fillers.pop().unwrap();
                    receiver.close_handle(handle).unwrap();
                    freed = Some(handle);
                }
            }
        }
        let mut reply = self.inner.dispatch(c);
        let receiver = jinnxd_services::receiving_host(c.host).unwrap();
        if let Some(fault) = reply.fault.take() {
            assert!(
                matches!(fault, jinnxd_ipc::ServiceFault::Native(_)),
                "{fault:?}"
            );
            let mut records = self.records.lock().unwrap();
            records.faults.push(format!("{fault:?}"));
            if let Some(first) = freed {
                let (probe, _) = jinnxd_kernel::event_pair(&receiver.scheduler_wake());
                assert!(
                    matches!(
                        receiver.export_readable_event(&probe),
                        Err(KernelError::HandleTableFull)
                    ),
                    "the first allocation must occupy the single released slot"
                );
                records.retained_slot = Some(first & 0x7fff);
            }
            // Record the original native fault; keep Common alive for the actual retry.
            reply = jinnxd_ipc::ServiceReply::error(0xbeef);
        } else if !reply.copy_handles.is_empty() {
            self.records
                .lock()
                .unwrap()
                .sources
                .push(reply.copy_handles.clone());
        }
        for handle in fillers {
            receiver.close_handle(handle).unwrap();
        }
        for child in reply.objects.iter_mut().flatten() {
            *child = Arc::new(Exhausted {
                inner: child.clone(),
                depth: self.depth + 1,
                attempt: self.attempt.clone(),
                records: self.records.clone(),
            });
        }
        reply
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.close()
    }
    fn destroy_at_exit(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.destroy_at_exit()
    }
}
#[test]
fn nifm_event_retry_reuses_first_handle_and_completes_pair() {
    let runtime = Arc::new(GuestRuntime::new());
    let state = Arc::new(NifmState::new(
        Arc::new(AtomicBool::new(false)),
        Arc::new(RwLock::new("0".into())),
        Arc::new(AtomicBool::new(false)),
    ));
    let records = Arc::new(Mutex::new(ExhaustionRecords::default()));
    let attempt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for (name, factory) in nifm::hle_factories(state) {
        let records = records.clone();
        let attempt = attempt.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |c| {
                    let mut hosted = factory(c)?;
                    hosted.object = Arc::new(Exhausted {
                        inner: hosted.object,
                        depth: 0,
                        attempt: attempt.clone(),
                        records: records.clone(),
                    });
                    Ok(hosted)
                }),
            )
            .unwrap();
    }
    let observed = records.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nifm:a"))?;
        let general = handle(&request(thread, root, 4, &[], false)?, false);
        let pending = handle(
            &request(thread, general, 4, &0u32.to_le_bytes(), false)?,
            false,
        );
        for _ in 0..2 {
            let reply = request(thread, pending, 2, &[], false)?;
            assert_eq!(result(&reply), 0xbeef);
            assert_eq!(Message::decode(&reply).unwrap().copy_handles().len(), 0);
        }
        let mut copies = Vec::new();
        for _ in 0..2 {
            let reply = request(thread, pending, 2, &[], false)?;
            assert_eq!(result(&reply), 0);
            let handles: Vec<_> = Message::decode(&reply).unwrap().copy_handles().collect();
            assert_eq!(handles.len(), 2);
            copies.extend(handles);
        }
        let records = observed.lock().unwrap();
        assert_eq!(records.faults.len(), 2);
        assert!(
            records
                .faults
                .iter()
                .all(|fault| fault.contains("service handle allocation failed"))
        );
        assert_eq!(records.sources.len(), 2);
        assert_eq!(records.sources[0], records.sources[1]);
        assert_eq!(
            records.sources[0][0] & 0x7fff,
            records.retained_slot.unwrap()
        );
        assert_ne!(records.sources[0][0], records.sources[0][1]);
        drop(records);
        close(thread, pending)?;
        close(thread, general)?;
        close(thread, root)?;
        for copy in copies {
            assert_eq!(
                wait(thread, copy)?,
                u64::from(KernelError::TimedOut.result_code())
            );
            close_handle(thread, copy)?;
        }
        Ok(())
    });
    let receiver = runtime.common_server();
    let sources = records.lock().unwrap().sources[0].clone();
    for &source in &sources {
        assert!(receiver.readable_event_from_handle(source).is_some());
    }
    drop(runtime);
    for source in sources {
        assert!(receiver.readable_event_from_handle(source).is_none());
    }
}

struct FaultObserved {
    inner: jinnxd_ipc::ServiceObject,
    faults: Arc<Mutex<Vec<jinnxd_ipc::ServiceFault>>>,
}
impl jinnxd_ipc::Service for FaultObserved {
    fn command(&self, p: Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.inner.command(p, id)
    }
    fn dispatch(&self, c: &mut jinnxd_ipc::RequestContext<'_>) -> jinnxd_ipc::ServiceReply {
        let mut reply = self.inner.dispatch(c);
        if let Some(fault) = reply.fault.take() {
            self.faults.lock().unwrap().push(fault);
            reply = jinnxd_ipc::ServiceReply::error(0xbeef);
        }
        for child in reply.objects.iter_mut().flatten() {
            *child = Arc::new(FaultObserved {
                inner: child.clone(),
                faults: self.faults.clone(),
            });
        }
        reply
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.close()
    }
    fn destroy_at_exit(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.destroy_at_exit()
    }
}
#[test]
fn nifm_missing_descriptors_and_unknown_client_fault() {
    let runtime = GuestRuntime::new();
    let faults = Arc::new(Mutex::new(Vec::new()));
    let state = Arc::new(NifmState::new(
        Arc::new(AtomicBool::new(false)),
        Arc::new(RwLock::new("0".into())),
        Arc::new(AtomicBool::new(false)),
    ));
    for (name, factory) in nifm::hle_factories(state) {
        let faults = faults.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |c| {
                    let mut hosted = factory(c)?;
                    hosted.object = Arc::new(FaultObserved {
                        inner: hosted.object,
                        faults: faults.clone(),
                    });
                    Ok(hosted)
                }),
            )
            .unwrap();
    }
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nifm:u"))?;
        let general = handle(&request(thread, root, 4, &[], false)?, false);
        for command in [1, 5, 21] {
            assert_eq!(
                result(&descriptors(thread, general, command, None, None, None)?),
                0xbeef
            );
        }
        let c = thread.ipc_context().clone();
        let address = c.tls_address + 0x200;
        c.process
            .memory
            .write(address, &123i32.to_le_bytes())
            .unwrap();
        assert_eq!(
            result(&descriptors(
                thread,
                general,
                21,
                None,
                Some((address, 4)),
                None
            )?),
            0xbeef
        );
        c.process.memory.write(address, &[0xa5; 16]).unwrap();
        // Alias buffers need memory that can take part in IPC, which TLS cannot.
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let alias_address = heap.outputs[0];
        c.process.memory.write(alias_address, &[0x5a; 16]).unwrap();
        assert_eq!(
            result(&descriptors(
                thread,
                general,
                1,
                Some((address, 16)),
                None,
                Some((alias_address, 16))
            )?),
            0xbeef
        );
        let records = faults.lock().unwrap();
        assert_eq!(records.len(), 5);
        assert!(
            records[..4]
                .iter()
                .all(|fault| matches!(fault, jinnxd_ipc::ServiceFault::Native(_)))
        );
        assert!(matches!(
            records[4],
            jinnxd_ipc::ServiceFault::MissingReplyPointer(0)
        ));
        drop(records);
        let mut bytes = [0; 16];
        c.process.memory.read(address, &mut bytes).unwrap();
        assert_eq!(bytes, [0xa5; 16]);
        c.process.memory.read(alias_address, &mut bytes).unwrap();
        // Receive aliases start zeroed by the kernel; the handler leaves them untouched.
        assert_eq!(bytes, [0; 16]);
        close(thread, general)?;
        close(thread, root)?;
        Ok(())
    });
}
