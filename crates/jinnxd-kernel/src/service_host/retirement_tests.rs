use super::*;
use crate::{
    CountedObject, HostedThread, ProcessMemoryInput, ProcessRegistry, SvcCall, ThreadSlot,
};
use jinnxd_ipc::{CommandSpec, RequestContext, Service, ServiceReply};
use std::time::{Duration, Instant};

struct MoveReply {
    handles: [u32; 2],
    caller: std::sync::mpsc::Sender<(RetirementContext, std::thread::ThreadId)>,
}
impl Service for MoveReply {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        Some(CommandSpec::default())
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        self.caller
            .send((
                crate::current_retirement_caller().unwrap().context(),
                std::thread::current().id(),
            ))
            .unwrap();
        ServiceReply {
            move_handles: self.handles.to_vec(),
            ..ServiceReply::default()
        }
    }
}

fn hosted(registry: &Arc<Mutex<ProcessRegistry>>, name: &[u8]) -> (Arc<Process>, HostedThread) {
    let input =
        ProcessMemoryInput::hosted_service(name, crate::PreparationOptions::default()).unwrap();
    let process = registry.lock().unwrap().create_hosted(input).unwrap();
    process.start_hosted().unwrap();
    let id = process.main_thread_id();
    let thread = HostedThread::attach(process.clone(), id).unwrap();
    (process, thread)
}

fn word(context: &IpcThreadContext, offset: u64) -> u32 {
    let mut bytes = [0; 4];
    context
        .process
        .memory
        .ipc_read(context.tls_address + offset, &mut bytes)
        .unwrap();
    u32::from_le_bytes(bytes)
}

#[test]
fn native_reply_waits_for_real_transferred_thread_retirement() {
    let registry = Arc::new(Mutex::new(
        crate::test_support::registry(0x1000000).unwrap(),
    ));
    let (target, mut target_thread) = hosted(&registry, b"retirement owner");
    let _target_callback = target_thread.enter_callback();
    let (server, mut server_thread) = hosted(&registry, b"native reply");
    let (client, mut client_thread) = hosted(&registry, b"reply client");

    // The actual self-Terminate branch decrements the process count while its
    // sole thread remains alive. A later child's destruction must wait for it.
    let self_handle = {
        let target = &target;
        target
            .handles
            .lock()
            .unwrap()
            .insert(target.identity())
            .unwrap()
    };
    assert_eq!(
        target_thread
            .call(SvcCall::TerminateProcess {
                handle: self_handle as i32
            })
            .unwrap()
            .result,
        0
    );
    assert_eq!(target.resources.thread_count(), 0);
    assert!(target_thread.running());
    let stack = crate::runtime::tests::host_context(&target_thread)
        .state
        .registers
        .sp;
    let created = target_thread
        .call(SvcCall::CreateThread {
            entrypoint: 0x8000000,
            args_ptr: 0,
            stack_top: stack,
            priority: 44,
            cpu_core: 3,
        })
        .unwrap();
    assert_eq!(created.result, 0);
    let original = created.outputs[0] as u32;
    let child = target
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(original)
        .unwrap();
    let (moved, later) = {
        let server = &server;
        let mut handles = server.handles.lock().unwrap();
        (
            handles.insert(child.clone()).unwrap(),
            handles.insert(Arc::new(0x1234u64)).unwrap(),
        )
    };
    assert_eq!(
        target_thread
            .call(SvcCall::CloseHandle {
                handle: original as i32
            })
            .unwrap()
            .result,
        0
    );
    assert_eq!(child.references().count(), 1);

    let server_id = server.identity.id;
    let server_slot = server
        .running
        .lock()
        .unwrap()
        .slots
        .values()
        .next()
        .unwrap()
        .clone();
    crate::runtime::tests::host_context(&server_thread)
        .state
        .registers
        .x[0] = 0x1234;
    let server_core = server_slot
        .identity
        .scheduling
        .current_core
        .load(Ordering::Acquire);
    let host = HostedServer::new(
        &server,
        server_slot.identity.id,
        HostedOptions {
            storage: ServiceStorage::Horizon {
                pointer_address: 0,
                pointer_size: 0,
                max_sessions: 2,
            },
            domain_entries: 8,
            max_domains: 2,
            ignore_missing: false,
        },
    )
    .unwrap();
    let (endpoint, client_endpoint) = session_pair(server.scheduler.wake(), None);
    let server_initial = KernelReference::initial(endpoint.clone());
    let client_initial = KernelReference::initial(client_endpoint.clone());
    client
        .handles
        .lock()
        .unwrap()
        .insert(client_endpoint.clone())
        .unwrap();
    let (source_caller, source_observation) = std::sync::mpsc::channel();
    let session_handle = host
        .add_session(
            endpoint,
            host.new_session(Arc::new(MoveReply {
                handles: [moved, later],
                caller: source_caller,
            })),
        )
        .unwrap();
    for initial in [server_initial, client_initial] {
        assert!(matches!(
            initial.release(&RetirementContext::native()).unwrap(),
            ()
        ));
    }
    let client_context = client_thread.ipc_context().clone();
    let mut request = [0; 40];
    request[..4].copy_from_slice(&4u32.to_le_bytes());
    request[4..8].copy_from_slice(&8u32.to_le_bytes());
    request[16..20].copy_from_slice(b"SFCI");
    request[12..16].copy_from_slice(&0xdeadbeefu32.to_le_bytes());
    client_context
        .process
        .memory
        .ipc_write(client_context.tls_address, &request)
        .unwrap();
    let ticket = {
        let mut scheduler = client.scheduler.lock().unwrap();
        crate::ipc::test_support::submit_sync(
            &mut scheduler,
            &client_endpoint,
            &client_context,
            CommandBuffer::tls(client_context.tls_address),
            crate::Scheduler::elapsed_ns,
        )
    };
    while client
        .handles
        .lock()
        .unwrap()
        .insert(Arc::new(1u64))
        .is_ok()
    {}
    let limit = registry.lock().unwrap().kernel.resource_limit.clone();
    let before = limit.values(Resource::Thread).current;
    let callback_host = host.clone();
    let (finished, completion) = std::sync::mpsc::channel();
    crate::spawn_hosted_callback(
        &registry,
        server_id,
        "suspended native reply".into(),
        move || {
            let _caller = server_thread.enter_callback();
            let outcome = callback_host.process_ready(session_handle)?;
            finished.send(outcome).unwrap();
            server_thread.finish()?;
            Ok(())
        },
    )
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(2);
    while target.resources.thread_count() != 0 && Instant::now() < deadline {
        std::thread::yield_now();
    }
    let reached_target = target.resources.thread_count() == 0;
    let early = completion.recv_timeout(Duration::from_millis(30));
    let returned_early = early.is_ok();
    let pending_count = child.references().count();
    let pending_charge = limit.values(Resource::Thread).current;
    let pending_ticket = ticket.result();
    let pending_slot = word(&client_context, 12);
    let pending_later = server.handles.lock().unwrap().get(later).is_some();
    let pending_wait = host
        .state
        .lock()
        .unwrap()
        .wait_order
        .contains(&session_handle);
    server.set_execution_paused(true).unwrap();
    server.wait_execution_quiescent().unwrap();
    let pending_register = crate::runtime::tests::thread_context(&server, &server_slot.thread)
        .unwrap()
        .state
        .registers
        .x[0];
    server.set_execution_paused(false).unwrap();
    let observed_caller = source_observation.recv_timeout(Duration::from_secs(2));
    let caller_matches = observed_caller.as_ref().is_ok_and(|(context, native)| {
        *native != std::thread::current().id()
            && context.caller().is_some_and(|caller| {
                Arc::ptr_eq(&caller.thread, &server_slot)
                    && caller.process.id == server_id
                    && caller.core == server_core
            })
    });
    let server_handles = server.handles.clone();
    let target_handles = target.handles.clone();
    let (looked_up, lookup) = std::sync::mpsc::channel();
    let lookup_worker = std::thread::spawn(move || {
        let server = server_handles.lock().unwrap().get(later).is_some();
        let target = target_handles.lock().unwrap().get(self_handle).is_some();
        looked_up.send((server, target)).unwrap();
    });
    let foreign_lookup = lookup.recv_timeout(Duration::from_secs(3));

    let target_finished = target_thread.finish();
    drop(_target_callback);
    let outcome = match early {
        Ok(outcome) => Ok(outcome),
        Err(_) => completion.recv_timeout(Duration::from_secs(2)),
    };
    if outcome.is_err() {
        registry
            .lock()
            .unwrap()
            .kernel
            .request_termination(server_id)
            .unwrap();
    }
    crate::join_hosted_callback(&registry, server_id).unwrap();
    lookup_worker.join().unwrap();
    let callback_result = registry
        .lock()
        .unwrap()
        .take_hosted_callback_result(server_id)
        .unwrap();

    {
        let _callback = client_thread.enter_callback();
        client_thread.finish().unwrap();
    }
    assert!(reached_target);
    assert!(!returned_early);
    assert_eq!(pending_count, 0);
    assert_eq!(pending_charge, before);
    assert_eq!(pending_ticket, None);
    assert_eq!(pending_slot, 0xdeadbeef);
    assert!(pending_later);
    assert!(!pending_wait);
    assert_eq!(pending_register, 0x1234);
    assert!(caller_matches);
    assert_eq!(foreign_lookup.unwrap(), (true, true));
    target_finished.unwrap();
    callback_result.unwrap().unwrap();
    assert!(matches!(outcome.unwrap(), HostedOutcome::Replied));
    assert_eq!(ticket.result(), Some(Err(KernelError::HandleTableFull)));
    assert_eq!(word(&client_context, 12), 0);
    assert!(server.handles.lock().unwrap().get(later).is_none());
    assert!(
        host.state
            .lock()
            .unwrap()
            .wait_order
            .contains(&session_handle)
    );
    assert_eq!(target.identity.status(), crate::ProcessStatus::Exited);
    assert!(server_slot.identity.exited().is_signaled());
    assert_eq!(server_slot.references().count(), 1);
    let main_handle = crate::runtime::tests::thread_context(&server, &server_slot.thread)
        .unwrap()
        .state
        .registers
        .x[1] as u32;
    assert!(Arc::ptr_eq(
        &server
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(main_handle)
            .unwrap(),
        &server_slot,
    ));
    assert_eq!(limit.values(Resource::Thread).current, before - 2);
}
