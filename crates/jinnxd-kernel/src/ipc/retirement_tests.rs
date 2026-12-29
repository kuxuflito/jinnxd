use super::*;
use crate::svc::SvcCall;
use crate::{CountedObject, Process, ProcessConfig, Resource, ThreadSlot};
use jinnxd_memory::GuestMemory;

fn main(process: &Process) -> Arc<ThreadSlot> {
    process
        .running
        .lock()
        .unwrap()
        .slots
        .values()
        .next()
        .unwrap()
        .clone()
}

fn context(process: &Process) -> IpcThreadContext {
    process.ipc_thread_context(&main(process).thread).unwrap()
}

fn dispatch(host: &mut crate::HostedThread, call: SvcCall) {
    host.call(call).unwrap();
}

fn words(context: &IpcThreadContext, values: &[u32]) {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
}

fn word(context: &IpcThreadContext, offset: u64) -> u32 {
    let mut bytes = [0; 4];
    context
        .process
        .memory
        .read(context.tls_address + offset, &mut bytes)
        .unwrap();
    u32::from_le_bytes(bytes)
}

fn create_child(process: &Process, stack: u64) -> (u32, Arc<ThreadSlot>) {
    let handle = process.create_thread(0x8500000, 0, stack, 44, 2).unwrap();
    let slot = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .unwrap();
    (handle, slot)
}

fn suspended_move(fault: bool) {
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let mut ids = Vec::new();
    let mut hosts = Vec::new();
    for _ in 0..3 {
        let memory = crate::runtime::tests::prepared_instructions(
            7,
            0x2000,
            44,
            2,
            &[7 | (63 << 4) | (3 << 24)],
            &[0xd503201f, 0xd40002c1, 0xd4000141],
        );
        let id = registry
            .create_application(
                memory,
                ProcessConfig {
                    process_id: 0x51,
                    main_thread_id: 0,
                    memory_limit: 0x400000,
                    thread_limit: 16,
                    tls_page_limit: 16,
                    check_kernel_version: false,
                    allow_code_memory_for_jit: false,
                },
            )
            .unwrap();
        registry.process(id).unwrap().start_hosted().unwrap();
        ids.push(id);
    }
    // The test thread stands in for three hosted threads, which only it can
    // serve during teardown. Attach them after every fallible setup step, so
    // a setup failure unwinds without a hosted thread left waiting on it.
    for &id in &ids {
        let process = registry.process(id).unwrap();
        hosts.push(crate::HostedThread::attach(process.clone(), process.main_thread_id()).unwrap());
    }
    let mut client_host = hosts.pop().unwrap();
    let mut server_host = hosts.pop().unwrap();
    let mut target_host = hosts.pop().unwrap();
    let _target_callback = target_host.enter_callback();
    let (target_id, server_id, client_id) = (ids[0], ids[1], ids[2]);
    let target = registry.process(target_id).unwrap();
    let identity = target.identity();
    let stack = crate::runtime::tests::host_context(&target_host)
        .state
        .registers
        .sp;
    let self_handle = target
        .handles
        .lock()
        .unwrap()
        .insert(identity.clone())
        .unwrap();
    dispatch(
        &mut target_host,
        SvcCall::TerminateProcess {
            handle: self_handle as i32,
        },
    );
    assert_eq!(identity.resources.thread_count(), 0);
    assert!(!main(&target).identity.exited().is_signaled());

    let mut retired_id = None;
    let keeper_handle = if fault {
        // Model a raw lookup retained across a foreign last-handle close, then
        // copied into another handle. The process-list node was already removed;
        // the later copy restores only the kernel reference.
        let (handle, retired) = create_child(&target, stack);
        let (keeper_handle, _) = create_child(&target, stack);
        dispatch(
            &mut target_host,
            SvcCall::CloseHandle {
                handle: handle as i32,
            },
        );
        assert_eq!(retired.references().count(), 0);
        retired_id = Some(retired.identity.id.0);
        target.handles.lock().unwrap().insert(retired).unwrap();
        Some(keeper_handle)
    } else {
        None
    };
    let (child_handle, child) = create_child(&target, stack);
    // The fault fixture's keeper leaves one extra kernel thread count. Retire it
    // before transferring the last child, while another child still exists.
    if let Some(handle) = keeper_handle {
        dispatch(
            &mut target_host,
            SvcCall::CloseHandle {
                handle: handle as i32,
            },
        );
    }
    let target_limit = identity.resources.resource_limit.clone();
    let server = registry.process(server_id).unwrap();
    let moved = server
        .handles
        .lock()
        .unwrap()
        .insert(child.clone())
        .unwrap();
    let later = server
        .handles
        .lock()
        .unwrap()
        .insert(Arc::new(0x1234u64))
        .unwrap();
    dispatch(
        &mut target_host,
        SvcCall::CloseHandle {
            handle: child_handle as i32,
        },
    );
    assert_eq!(identity.resources.thread_count(), 1);
    assert_eq!(child.references().count(), 1);

    let (server_session, client_session) = session_pair(registry.kernel.scheduler.wake(), None);
    let server_owner = OwnedObject::initial(server_session.clone());
    let client_owner = OwnedObject::initial(client_session.clone());
    let server = registry.process(server_id).unwrap();
    let session_handle = server
        .handles
        .lock()
        .unwrap()
        .insert(server_session.clone())
        .unwrap();
    // The handle owns the server after the ordinary constructor decrement.
    assert!(matches!(
        server_owner.release(&RetirementContext::native()).unwrap(),
        ()
    ));
    let server_context = context(&server);
    let client = registry.process(client_id).unwrap();
    let client_context = context(&client);
    words(&client_context, &[4, 0, 0]);
    let mut scheduler = client.scheduler.lock().unwrap();
    let admission = client_session
        .begin_sync(
            &client_context,
            CommandBuffer::tls(client_context.tls_address),
            false,
        )
        .unwrap();
    scheduler
        .wait_external(main(&client).identity.id, -1, &|| 0)
        .unwrap();
    let ticket = admission.publish(&mut scheduler);
    drop(scheduler);
    words(&server_context, &[4, 0, 0]);
    assert!(matches!(
        server_session
            .receive(
                &server_context,
                CommandBuffer::tls(server_context.tls_address)
            )
            .unwrap(),
        ()
    ));
    while client
        .handles
        .lock()
        .unwrap()
        .insert(Arc::new(1u64))
        .is_ok()
    {}
    words(&client_context, &[4, 0, 0, 0xdeadbeef, 0xcafef00d]);
    words(&server_context, &[4, 1 << 31, 2 << 5, moved, later]);
    let before = target_limit.values(Resource::Thread).current;
    let worker = std::thread::spawn(move || {
        let _callback = server_host.enter_callback();
        let result = server_host.call(SvcCall::ReplyAndReceive {
            handles_ptr: server_context.tls_address,
            handles_count: 0,
            reply_target_handle: session_handle as i32,
            timeout: 0,
        });
        (server_host, result)
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let terminating = loop {
        let terminating = target.status() == crate::ProcessStatus::Exiting;
        if terminating || std::time::Instant::now() >= deadline {
            break terminating;
        }
        std::thread::yield_now();
    };
    let waiting_count = child.references().count();
    let waiting_threads = identity.resources.thread_count();
    let waiting_charge = target_limit.values(Resource::Thread).current;
    let earlier_pending = ticket.result().is_none();
    let later_retained = server.handles.lock().unwrap().get(later).is_some();
    let reply_slots = (word(&client_context, 12), word(&client_context, 16));

    let (ready_peer, ready_client) = session_pair(registry.kernel.scheduler.wake(), None);
    let ready_handle = server
        .handles
        .lock()
        .unwrap()
        .insert(ready_client.clone())
        .unwrap();
    assert!(matches!(
        OwnedObject::initial(ready_client.clone())
            .release(&RetirementContext::native())
            .unwrap(),
        ()
    ));
    let ready_child_handle = server
        .create_thread(0x8500004, u64::from(ready_handle), 0, 44, 3)
        .unwrap();
    let other = server
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(ready_child_handle)
        .unwrap();
    server.start_thread(other.clone()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !crate::runtime::tests::native_thread_finished(&other)
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let ready_signaled = ready_peer.readiness().is_signaled();
    let ready_references = ready_client.references().count();
    let native_completed = crate::runtime::tests::native_thread_finished(&other);
    let target_finished = target_host.finish();
    drop(_target_callback);
    let (mut server_host, reply) = worker.join().unwrap();
    let server_finished = {
        let _callback = server_host.enter_callback();
        server_host.finish()
    };
    {
        let _callback = client_host.enter_callback();
        client_host.finish().unwrap();
    }
    assert!(matches!(
        OwnedObject::initial(ready_peer)
            .release(&RetirementContext::native())
            .unwrap(),
        ()
    ));
    assert!(
        terminating,
        "receiving native thread did not enter nested process termination: {:?}",
        server.halt()
    );
    assert_eq!(waiting_count, 0);
    assert_eq!(waiting_threads, 0);
    assert_eq!(waiting_charge, before);
    assert_eq!(reply_slots, (0xdeadbeef, 0xcafef00d));
    if fault {
        // The target's final scheduler leave can observe the fault published
        // by the receiving native thread before its facade returns.
        if let Err(error) = target_finished {
            let crate::HostedThreadError::Halted(owner) = error else {
                panic!("target exit returned an unrelated failure: {error:?}");
            };
            assert!(Arc::ptr_eq(&owner, &target));
            assert!(matches!(owner.halt().as_deref(),
                Some(crate::ProcessHalt::Retirement(KernelRetirementFault::ProcessListNode { thread_id }))
                    if Some(*thread_id) == retired_id));
        }
        assert!(reply.is_err());
        assert!(server_finished.is_err());
        let halt = server.halt();
        let Some(crate::ProcessHalt::Svc(crate::SvcFault::KernelRetirement(
            KernelRetirementFault::Process(crate::ProcessError::Termination(fault)),
        ))) = halt.as_deref()
        else {
            panic!(
                "expected nested process-list retirement fault: {:?}",
                server.halt()
            );
        };
        assert!(
            matches!(fault.as_ref(), crate::ProcessHalt::Retirement(KernelRetirementFault::ProcessListNode { thread_id })
            if Some(*thread_id) == retired_id)
        );
        assert!(server.handles.lock().unwrap().get(later).is_some());
        assert_eq!(ticket.result(), None);
        assert_eq!(word(&client_context, 12), 0xdeadbeef);
        assert_eq!(target_limit.values(Resource::Thread).current, before - 1);
    } else {
        target_finished.unwrap();
        assert!(server.halt().is_none());
        assert!(reply.is_ok());
        server_finished.unwrap();
        assert!(server.handles.lock().unwrap().get(later).is_none());
        assert_eq!(
            (word(&client_context, 12), word(&client_context, 16)),
            (0, 0)
        );
        assert_eq!(ticket.result(), Some(Err(KernelError::HandleTableFull)));
        assert_eq!(target_limit.values(Resource::Thread).current, before - 2);
    }
    client_owner.abandon();
    assert!(ready_signaled);
    assert_eq!(ready_references, 0);
    assert!(native_completed);
    assert!(earlier_pending);
    assert!(later_retained);
}

#[test]
fn transferred_child_waits_before_reply_slot_and_later_move() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    suspended_move(false);
}

#[test]
fn transferred_child_fault_keeps_reply_slot_and_later_move() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    suspended_move(true);
}
