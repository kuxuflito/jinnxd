use super::sdk_tests::{Runtime, horizon, unregister_client};
use super::*;
use crate::SvcCall;
use jinnxd_ipc::{CommandSpec, RequestContext, Service, ServiceReply, sm::ServiceName};
use std::time::{Duration, Instant};

struct Answer;
impl Service for Answer {
    fn command(&self, _: Protocol, id: u32) -> Option<CommandSpec> {
        (id == 0).then_some(CommandSpec {
            input_size: Some(0),
            ..CommandSpec::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            data: 42u32.to_le_bytes().to_vec(),
            ..ServiceReply::default()
        }
    }
}

fn collect(runtime: &Runtime, pid: u64) -> crate::HostedCallbackResult {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !runtime
        .registry
        .lock()
        .unwrap()
        .hosted_callback_returned(pid)
        && Instant::now() < deadline
    {
        std::thread::yield_now();
    }
    assert!(
        runtime
            .registry
            .lock()
            .unwrap()
            .hosted_callback_returned(pid),
        "Horizon callback did not return"
    );
    crate::join_hosted_callback(&runtime.registry, pid).unwrap();
    runtime
        .registry
        .lock()
        .unwrap()
        .take_hosted_callback_result(pid)
        .unwrap()
}

#[test]
fn horizon_worker_serves_sdk_lookup_and_relinks_then_stops() {
    let runtime = Runtime::new();
    let (process, mut thread) = runtime.client();
    let pid = process.identity.id;
    let callback_process = process.clone();
    let (send, receive) = std::sync::mpsc::channel();
    crate::spawn_hosted_callback(&runtime.registry, pid, "Horizon server".into(), move || {
        let _caller = thread.enter_callback();
        let host = horizon(&callback_process, &mut thread);
        let name = ServiceName(*b"horizon\0");
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let port = sm.register_service(&mut thread, name, 4, false)?;
        let thread = Arc::new(Mutex::new(thread));
        let sm = Arc::new(Mutex::new(sm));
        host.register_managed_port(
            port,
            name,
            Arc::new(|| Arc::new(Answer)),
            unregister_client(sm.clone(), thread.clone()),
        )
        .map_err(crate::HostedThreadError::Kernel)?;
        send.send((host.clone(), name)).unwrap();
        host.run_horizon(&mut thread.lock().unwrap())?;
        host.shutdown()?;
        sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
        thread.lock().unwrap().finish()?;
        Ok(())
    })
    .unwrap();
    let (host, name) = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread| {
        let mut sm = SmClient::new();
        sm.initialize(thread)?;
        let handle = sm.get_service(thread, name)?;
        let context = thread.ipc_context().clone();
        let mut bytes = [0; 0x100];
        bytes[..4].copy_from_slice(&4u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
        bytes[16..20].copy_from_slice(b"SFCI");
        context
            .process
            .memory
            .ipc_write(context.tls_address, &bytes)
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
            .ipc_read(context.tls_address, &mut bytes)
            .unwrap();
        let message = Message::decode(&bytes).unwrap();
        let cmif = message
            .cmif_data(CmifAlignment::AbsoluteAddress(context.tls_address))
            .unwrap();
        assert_eq!(&cmif[..4], b"SFCO");
        assert_eq!(u32::from_le_bytes(cmif[8..12].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(cmif[16..20].try_into().unwrap()), 42);
        thread.call(SvcCall::CloseHandle {
            handle: handle as i32,
        })?;
        sm.close(thread)?;
        Ok(())
    });
    host.request_stop_processing();
    collect(&runtime, pid).unwrap().unwrap();
    assert!(host.state.lock().unwrap().sessions.is_empty());
    assert!(host.state.lock().unwrap().ports.is_empty());
    runtime.stop_sm();
}

#[test]
fn horizon_cancel_before_admission_keeps_stop_after_resume() {
    let runtime = Runtime::new();
    let (process, thread) = runtime.client();
    let callback_process = process.clone();
    runtime
        .run_owned(&process, thread, move |mut thread| {
            let host = horizon(&callback_process, &mut thread);
            assert!(host.horizon_wait.lock().unwrap().link(&thread).is_none());
            host.request_stop_processing();
            host.resume_processing();
            let reply = thread.call(SvcCall::WaitSynchronization {
                handles_ptr: 0,
                handles_count: 0,
                timeout: -1,
            })?;
            assert_eq!(reply.result as u32, KernelError::Cancelled.result_code());
            let mut wait = host.horizon_wait.lock().unwrap();
            assert_eq!(wait.selected, Some(super::horizon::ManagedSelection::Stop));
            assert!(!wait.stop);
            wait.unlink();
            drop(wait);
            host.shutdown()?;
            thread.finish()?;
            Ok(())
        })
        .unwrap()
        .unwrap();
    runtime.stop_sm();
}

#[test]
fn horizon_presignalled_stop_precedes_ready_and_invalid_port() {
    let runtime = Runtime::new();
    let (process, mut thread) = runtime.client();
    let pid = process.identity.id;
    let callback_process = process.clone();
    let (send, receive) = std::sync::mpsc::channel();
    let (start, started) = std::sync::mpsc::channel();
    crate::spawn_hosted_callback(&runtime.registry, pid, "Horizon stop".into(), move || {
        let _caller = thread.enter_callback();
        let host = horizon(&callback_process, &mut thread);
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let name = ServiceName(*b"stop:one");
        let port = sm.register_service(&mut thread, name, 4, false)?;
        let invalid = sm.register_service(&mut thread, ServiceName(*b"stop:two"), 4, false)?;
        host.register_port(port, Arc::new(|| panic!("stop must precede accept")))
            .map_err(crate::HostedThreadError::Kernel)?;
        host.register_port(invalid, Arc::new(|| Arc::new(Answer)))
            .map_err(crate::HostedThreadError::Kernel)?;
        thread.call(SvcCall::CloseHandle {
            handle: invalid as i32,
        })?;
        send.send((host.clone(), name, port)).unwrap();
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        host.run_horizon(&mut thread)?;
        assert_eq!(host.state.lock().unwrap().wait_order, vec![port, invalid]);
        assert!(host.session_handles().is_empty());
        sm.unregister_service(&mut thread, name)?;
        sm.unregister_service(&mut thread, ServiceName(*b"stop:two"))?;
        host.shutdown()?;
        sm.close(&mut thread)?;
        thread.finish()?;
        Ok(())
    })
    .unwrap();
    let (host, name, port) = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread| {
        let mut sm = SmClient::new();
        sm.initialize(thread)?;
        let handle = sm.get_service(thread, name)?;
        thread.call(SvcCall::CloseHandle {
            handle: handle as i32,
        })?;
        sm.close(thread)?;
        Ok(())
    });
    assert!(
        host.state
            .lock()
            .unwrap()
            .ports
            .get(&port)
            .unwrap()
            .endpoint
            .readiness()
            .is_signaled()
    );
    host.request_stop_processing();
    start.send(()).unwrap();
    collect(&runtime, pid).unwrap().unwrap();
    runtime.stop_sm();
}

#[test]
fn horizon_wait_keeps_stop_selection_when_event_resumes() {
    let runtime = Runtime::new();
    let (process, mut thread) = runtime.client();
    let pid = process.identity.id;
    let id = ThreadId(thread.ipc_context().thread_id);
    let callback_process = process.clone();
    let (send, receive) = std::sync::mpsc::channel();
    crate::spawn_hosted_callback(
        &runtime.registry,
        pid,
        "Horizon cancellation".into(),
        move || {
            let _caller = thread.enter_callback();
            let host = horizon(&callback_process, &mut thread);
            send.send(host.clone()).unwrap();
            host.run_horizon(&mut thread)?;
            host.shutdown()?;
            thread.finish()?;
            Ok(())
        },
    )
    .unwrap();
    let host = receive.recv_timeout(Duration::from_secs(2)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    let admitted = loop {
        let waiting = runtime
            .registry
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .lock()
            .unwrap()
            .thread(id)
            .unwrap()
            .status
            == crate::ThreadStatus::Waiting;
        if waiting || Instant::now() >= deadline {
            break waiting;
        }
        std::thread::yield_now();
    };
    // Always release the deliberate wait before asserting admission. Signal and
    // clear under one event guard so the worker observes the retained selection.
    {
        let mut wait = host.horizon_wait.lock().unwrap();
        wait.signal(super::horizon::ManagedSelection::Stop);
        wait.stop = false;
    }
    let result = collect(&runtime, pid);
    assert!(admitted, "Horizon kernel wait was not admitted");
    result.unwrap().unwrap();
    assert!(!host.horizon_wait.lock().unwrap().stop);
    runtime.stop_sm();
}

#[test]
fn horizon_receive_termination_returns_before_next_wait() {
    let runtime = Runtime::new();
    let (process, thread) = runtime.client();
    let callback_process = process.clone();
    runtime
        .run_owned(&process, thread, move |mut thread| {
            let host = horizon(&callback_process, &mut thread);
            let created = thread.call(SvcCall::CreateSession {
                is_light: false,
                name_ptr: 0,
            })?;
            assert_eq!(created.result, 0);
            let initial_server = created.outputs[0] as u32;
            let endpoint = host
                .handles
                .lock()
                .unwrap()
                .get_typed::<ServerSession>(initial_server)
                .unwrap();
            let handle = host.add_session(endpoint, host.new_session(Arc::new(Answer)))?;
            thread.call(SvcCall::CloseHandle {
                handle: initial_server as i32,
            })?;
            callback_process
                .scheduler
                .lock()
                .unwrap()
                .request_termination(crate::ThreadId(host.thread.thread_id))
                .unwrap();
            let result = host.process_horizon_ready(&mut thread, handle)?;
            assert!(matches!(
                result,
                HostedOutcome::Rejected(result)
                    if result == KernelError::ThreadTerminating.result_code()
            ));
            assert!(thread.running());
            assert!(host.state.lock().unwrap().wait_order.is_empty());
            assert_eq!(host.session_handles(), vec![handle]);
            host.run_horizon(&mut thread)?;
            assert!(thread.running());
            host.shutdown()?;
            thread.finish()?;
            Ok(())
        })
        .unwrap()
        .unwrap();
    runtime.stop_sm();
}
