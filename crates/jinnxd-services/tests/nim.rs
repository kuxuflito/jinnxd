#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_ipc::{
    CmifAlignment, Message, Protocol, RequestContext, Service, ServiceFault, ServiceHost,
    ServiceObject, ServiceReply, ServiceSession, SessionExport, sm::ServiceName,
};
use jinnxd_kernel::{HostedThread, KernelError, SvcCall, service_host::HostedRunError};
use jinnxd_memory::GuestMemory;
use jinnxd_services::{filesystem::LoadedPrograms, network::nim};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use support::{GuestRuntime, request};

fn name(s: &str) -> ServiceName {
    ServiceName::decode(s.as_bytes()).unwrap()
}
fn raw(bytes: &[u8]) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec()
}
fn moved(bytes: &[u8]) -> u32 {
    Message::decode(bytes)
        .unwrap()
        .move_handles()
        .next()
        .expect("published child session")
}
fn copied(bytes: &[u8]) -> u32 {
    Message::decode(bytes)
        .unwrap()
        .copy_handles()
        .next()
        .expect("accessor event copy")
}
fn exchange(thread: &mut HostedThread, handle: u32, wire: &mut [u8]) -> Result<(), HostedRunError> {
    let c = thread.ipc_context().clone();
    c.process.memory.write(c.tls_address, wire).unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    c.process.memory.read(c.tls_address, wire).unwrap();
    Ok(())
}
fn call(
    thread: &mut HostedThread,
    handle: u32,
    domain: Option<u32>,
    command: u32,
    copy: Option<u32>,
) -> Result<Vec<u8>, HostedRunError> {
    let mut wire = vec![0; 0x100];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    let descriptor_end: usize = if copy.is_some() { 16 } else { 8 };
    wire[4..8].copy_from_slice(&(12u32 | if copy.is_some() { 1 << 31 } else { 0 }).to_le_bytes());
    if let Some(copy) = copy {
        wire[8..12].copy_from_slice(&2u32.to_le_bytes());
        wire[12..16].copy_from_slice(&copy.to_le_bytes());
    }
    let mut start = descriptor_end.next_multiple_of(16);
    if let Some(id) = domain {
        wire[start] = 1;
        wire[start + 2..start + 4].copy_from_slice(&16u16.to_le_bytes());
        wire[start + 4..start + 8].copy_from_slice(&id.to_le_bytes());
        start += 16;
    }
    wire[start..start + 4].copy_from_slice(b"SFCI");
    wire[start + 8..start + 12].copy_from_slice(&command.to_le_bytes());
    exchange(thread, handle, &mut wire)?;
    Ok(wire)
}
fn domain_id(bytes: &[u8]) -> u32 {
    let r = raw(bytes);
    assert_eq!(
        u32::from_le_bytes(r[..4].try_into().unwrap()),
        1,
        "one returned domain object"
    );
    assert_eq!(&r[16..20], b"SFCO");
    u32::from_le_bytes(r[32..36].try_into().unwrap())
}
fn convert(thread: &mut HostedThread, handle: u32) -> Result<u32, HostedRunError> {
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&5u32.to_le_bytes());
    wire[4..8].copy_from_slice(&8u32.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    exchange(thread, handle, &mut wire)?;
    Ok(u32::from_le_bytes(raw(&wire)[16..20].try_into().unwrap()))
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
fn event(thread: &mut HostedThread) -> Result<u32, HostedRunError> {
    let reply = thread.call(SvcCall::CreateEvent {})?;
    assert_eq!(reply.result, 0);
    Ok(reply.outputs[1] as u32)
}
fn wait(thread: &mut HostedThread, event: u32) -> Result<u64, HostedRunError> {
    let c = thread.ipc_context().clone();
    let address = c.tls_address + 0x180;
    c.process
        .memory
        .write(address, &event.to_le_bytes())
        .unwrap();
    Ok(thread
        .call(SvcCall::WaitSynchronization {
            handles_ptr: address,
            handles_count: 1,
            timeout: 0,
        })?
        .result)
}

#[derive(Default)]
struct Observations {
    received_copies_closed: Vec<bool>,
    published_sessions: Vec<u32>,
    event_sources: Vec<u32>,
    faults: Vec<String>,
    session_prefixes: Vec<usize>,
}
struct Observed {
    inner: ServiceObject,
    depth: usize,
    observations: Arc<Mutex<Observations>>,
    exhaust: Arc<AtomicBool>,
    domain: bool,
}
struct RecordingHost<'a> {
    inner: &'a mut dyn ServiceHost,
    observations: Arc<Mutex<Observations>>,
}
impl ServiceHost for RecordingHost<'_> {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        self.inner.native_host()
    }
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        self.inner.read(address, output)
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        self.inner.write(address, input)
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        kind: SessionExport,
    ) -> Result<u32, ServiceFault> {
        let handle = self.inner.export_session(session, kind)?;
        self.observations
            .lock()
            .unwrap()
            .published_sessions
            .push(handle);
        Ok(handle)
    }
}
impl Service for Observed {
    fn command(&self, protocol: Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.inner.command(protocol, id)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        // The probe forwards real receiver authority and allocations. Only a
        // recorded native fault is turned into a reply to keep the guest live.
        let receiver = jinnxd_services::receiving_host(c.host).unwrap();
        let before = receiver.session_handles().len();
        let mut fillers = Vec::new();
        if self.depth == 2 && self.exhaust.swap(false, Ordering::SeqCst) {
            let (readable, _) = jinnxd_kernel::event_pair(&receiver.scheduler_wake());
            for _ in 0..1024 {
                match receiver.export_readable_event(&readable) {
                    Ok(h) => fillers.push(h),
                    Err(KernelError::HandleTableFull) => break,
                    Err(e) => panic!("unexpected allocation failure: {e:?}"),
                }
            }
            if !self.domain {
                for _ in 0..2 {
                    receiver.close_handle(fillers.pop().unwrap()).unwrap();
                }
            }
        }
        let received = if self.depth == 0 {
            c.message.copy_handles().next()
        } else {
            None
        };
        let mut host = RecordingHost {
            inner: c.host,
            observations: self.observations.clone(),
        };
        let mut forwarded = RequestContext {
            protocol: c.protocol,
            command_id: c.command_id,
            data: c.data,
            message: c.message,
            objects: std::mem::take(&mut c.objects),
            buffers: std::mem::take(&mut c.buffers),
            receive_buffers: std::mem::take(&mut c.receive_buffers),
            host: &mut host,
            publication: c.publication.take(),
        };
        let mut reply = self.inner.dispatch(&mut forwarded);
        let receiver = jinnxd_services::receiving_host(&host).unwrap();
        if let Some(handle) = received {
            self.observations
                .lock()
                .unwrap()
                .received_copies_closed
                .push(receiver.readable_event_from_handle(handle).is_none());
        }
        self.observations
            .lock()
            .unwrap()
            .event_sources
            .extend(&reply.copy_handles);
        if let Some(fault) = reply.fault.take() {
            assert!(
                matches!(fault, ServiceFault::Native(_)),
                "original native fault: {fault:?}"
            );
            let mut observations = self.observations.lock().unwrap();
            observations.faults.push(format!("{fault:?}"));
            observations
                .session_prefixes
                .push(receiver.session_handles().len() - before);
            reply = ServiceReply::error(0xbeef);
        }
        for handle in fillers {
            receiver.close_handle(handle).unwrap();
        }
        for object in reply.objects.iter_mut().flatten() {
            *object = Arc::new(Observed {
                inner: object.clone(),
                depth: self.depth + 1,
                observations: self.observations.clone(),
                exhaust: self.exhaust.clone(),
                domain: self.domain,
            });
        }
        reply
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.inner.close()
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        self.inner.destroy_at_exit()
    }
}
fn setup(
    domain: bool,
) -> (
    Arc<GuestRuntime>,
    Arc<LoadedPrograms>,
    Arc<Mutex<Observations>>,
    Arc<AtomicBool>,
) {
    let runtime = Arc::new(GuestRuntime::new());
    let programs = Arc::new(LoadedPrograms::new(
        runtime.processes.lock().unwrap().kernel.clone(),
    ));
    let observations = Arc::new(Mutex::new(Observations::default()));
    let exhaust = Arc::new(AtomicBool::new(false));
    for (name, factory) in nim::hle_factories(programs.clone()) {
        let observations = observations.clone();
        let exhaust = exhaust.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |c| {
                    let mut hosted = factory(c)?;
                    hosted.object = Arc::new(Observed {
                        inner: hosted.object,
                        depth: 0,
                        observations: observations.clone(),
                        exhaust: exhaust.clone(),
                        domain,
                    });
                    Ok(hosted)
                }),
            )
            .unwrap();
    }
    (runtime, programs, observations, exhaust)
}
fn register(programs: &LoadedPrograms, pid: u64) {
    programs.register(
        pid,
        Arc::new(jinnxd_catalog::LaunchContent {
            source: "nim.nro".into(),
            application_id: 0x010000000000abcd,
            program_id: 0x010000000000abcd,
            program_index: 0,
            metadata: jinnxd_catalog::ProgramMetadata::default(),
            control: jinnxd_content::nacp::Nacp::empty(),
            modules: Vec::new(),
            exefs: None,
            romfs: None,
            content_metadata: None,
            homebrew: true,
            program_name: "NIM sender".into(),
            display_version: String::new(),
            add_on_content: Default::default(),
        }),
        true,
    );
}

#[test]
fn nim_closes_copies_and_retains_overwritten_async_sessions() {
    let (runtime, programs, observations, _) = setup(false);
    let (client, thread) = runtime.client();
    register(&programs, client.identity().id);
    let receiver = runtime.clone();
    let observed = observations.clone();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nim:eca"))?;
        let host = receiver.common_server();
        assert_eq!(raw(&request(thread, root, 4, &[], true)?)[16], 0);
        assert_eq!(
            raw(&request(thread, root, 4, &[], false)?)[16],
            0,
            "active metadata fallback"
        );
        let transfer = event(thread)?;
        let server = moved(&call(thread, root, None, 5, Some(transfer))?);
        assert_eq!(observed.lock().unwrap().received_copies_closed, [true]);
        assert_eq!(
            wait(thread, transfer)?,
            u64::from(KernelError::TimedOut.result_code())
        );
        let accessor = moved(&call(thread, server, None, 0, None)?);
        let before = host.session_handles().len();
        let first = call(thread, accessor, None, 0, None)?;
        assert_eq!(Message::decode(&first).unwrap().move_handles().len(), 0);
        let first = copied(&first);
        let second = copied(&call(thread, accessor, None, 0, None)?);
        let records = observed.lock().unwrap();
        assert_eq!(
            records.published_sessions.len(),
            2,
            "two real receiver-owned async sessions"
        );
        assert_eq!(records.event_sources.len(), 2);
        assert_eq!(
            records.event_sources[0], records.event_sources[1],
            "cached source event handle"
        );
        drop(records);
        assert_eq!(host.session_handles().len(), before + 2);
        close(thread, accessor)?;
        close(thread, server)?;
        close(thread, root)?;
        for event in [first, second, transfer] {
            assert_eq!(
                wait(thread, event)?,
                u64::from(KernelError::TimedOut.result_code())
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
        Ok(())
    });
    let host = runtime.common_server();
    assert_eq!(
        host.session_handles().len(),
        2,
        "orphan source sessions survive client closes"
    );
    let source = observations.lock().unwrap().event_sources[0];
    assert!(host.readable_event_from_handle(source).is_some());
    drop(runtime);
    assert!(
        host.session_handles().is_empty(),
        "actual hosted shutdown removes orphan objects"
    );
    assert!(
        host.readable_event_from_handle(source).is_none(),
        "receiving process handle destruction"
    );
}

#[test]
fn nim_domain_returns_async_ids_with_cached_event_copies() {
    let (runtime, _, observations, _) = setup(true);
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nim:eca"))?;
        let root_id = convert(thread, root)?;
        let transfer = event(thread)?;
        let server = domain_id(&call(thread, root, Some(root_id), 0, Some(transfer))?);
        let accessor = domain_id(&call(thread, root, Some(server), 0, None)?);
        let first = call(thread, root, Some(accessor), 0, None)?;
        let second = call(thread, root, Some(accessor), 0, None)?;
        assert_eq!(domain_id(&first), 4);
        assert_eq!(domain_id(&second), 5);
        assert_eq!(observations.lock().unwrap().event_sources.len(), 2);
        assert!(observations.lock().unwrap().published_sessions.is_empty());
        for b in [&first, &second] {
            assert_eq!(
                wait(thread, copied(b))?,
                u64::from(KernelError::TimedOut.result_code())
            );
        }
        close(thread, root)?;
        Ok(())
    });
}

#[test]
fn nim_event_retry_retains_session_publication() {
    exhaustion(false);
}
#[test]
fn nim_event_retry_retains_domain_publication() {
    exhaustion(true);
}
fn exhaustion(domain: bool) {
    let (runtime, _, observations, exhaust) = setup(domain);
    let (client, thread) = runtime.client();
    let receiver = runtime.clone();
    let observed = observations.clone();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name("nim:eca"))?;
        let root_id = if domain {
            Some(convert(thread, root)?)
        } else {
            None
        };
        let transfer = event(thread)?;
        let server = call(thread, root, root_id, 0, Some(transfer))?;
        let server_id = if domain {
            domain_id(&server)
        } else {
            moved(&server)
        };
        let child = call(
            thread,
            if domain { root } else { server_id },
            if domain { Some(server_id) } else { None },
            0,
            None,
        )?;
        let accessor = if domain {
            domain_id(&child)
        } else {
            moved(&child)
        };
        exhaust.store(true, Ordering::SeqCst);
        call(
            thread,
            if domain { root } else { accessor },
            if domain { Some(accessor) } else { None },
            0,
            None,
        )?;
        {
            let records = observed.lock().unwrap();
            assert_eq!(
                records.faults.len(),
                1,
                "original event allocation must fail natively"
            );
            assert!(records.faults[0].contains("service handle allocation failed"));
            assert_eq!(records.session_prefixes, [usize::from(!domain)]);
            assert_eq!(records.published_sessions.len(), usize::from(!domain));
            assert!(records.event_sources.is_empty());
        }
        let retry = call(
            thread,
            if domain { root } else { accessor },
            if domain { Some(accessor) } else { None },
            0,
            None,
        )?;
        if domain {
            assert_eq!(domain_id(&retry), 5, "failed call retained domain ID4");
        }
        let event = copied(&retry);
        assert_eq!(
            wait(thread, event)?,
            u64::from(KernelError::TimedOut.result_code())
        );
        assert!(
            receiver
                .common_server()
                .readable_event_from_handle(observed.lock().unwrap().event_sources[0])
                .is_some()
        );
        if !domain {
            close(thread, accessor)?;
            close(thread, server_id)?;
        }
        close(thread, root)?;
        Ok(())
    });
    let host = runtime.common_server();
    let source = observations.lock().unwrap().event_sources[0];
    drop(runtime);
    assert!(host.session_handles().is_empty());
    assert!(host.readable_event_from_handle(source).is_none());
}

#[test]
fn nim_missing_copy_and_metadata_fault_before_child_publication() {
    let (runtime, _, observations, _) = setup(false);
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        for port in ["nim", "nim:ecas", "nim:shp"] {
            let empty = sm.get_service(thread, name(port))?;
            close(thread, empty)?;
        }
        let root = sm.get_service(thread, name("nim:eca"))?;
        call(thread, root, None, 0, None)?;
        call(thread, root, None, 4, None)?;
        let observed = observations.lock().unwrap();
        assert_eq!(observed.faults.len(), 2);
        assert_eq!(observed.session_prefixes, [0, 0]);
        assert!(observed.published_sessions.is_empty());
        drop(observed);
        close(thread, root)?;
        Ok(())
    });
}
