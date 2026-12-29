use super::*;
use crate::{HostedThread, ProcessMemoryInput, ProcessRegistry, SvcCall};
use jinnxd_ipc::sm::ServiceName;
use std::time::{Duration, Instant};

pub(super) struct Runtime {
    pub(super) registry: Arc<Mutex<ProcessRegistry>>,
    services: Arc<KernelSmRegistry>,
    sm: Arc<HleServerOwner>,
}
impl Runtime {
    pub(super) fn new() -> Self {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let services = Arc::new(KernelSmRegistry::new());
        let weak = Arc::downgrade(&registry);
        let create_common =
            Arc::new(move || start_hle(&weak.upgrade().unwrap(), b"Common", options(false), None));
        let sm = start_hle(
            &registry,
            b"SM",
            options(true),
            Some(HleSmStartup {
                registry: services.clone(),
                create_common,
            }),
        )
        .unwrap();
        let runtime = Self {
            registry,
            services,
            sm,
        };
        runtime.sm.wait_ready().unwrap();
        runtime
    }

    pub(super) fn client(&self) -> (Arc<Process>, HostedThread) {
        let input =
            ProcessMemoryInput::hosted_service(b"SDK client", crate::PreparationOptions::default())
                .unwrap();
        let process = self.registry.lock().unwrap().create_hosted(input).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id();
        let thread = HostedThread::attach(process.clone(), id).unwrap();
        (process, thread)
    }

    pub(super) fn execute(
        &self,
        process: &Arc<Process>,
        mut thread: HostedThread,
        body: impl FnOnce(&mut HostedThread) -> Result<(), HostedRunError> + Send + 'static,
    ) {
        let pid = process.identity.id;
        let (finished, completion) = std::sync::mpsc::channel();
        crate::spawn_hosted_callback(&self.registry, pid, "SDK client".into(), move || {
            let _caller = thread.enter_callback();
            body(&mut thread)?;
            thread.finish()?;
            finished.send(()).unwrap();
            Ok(())
        })
        .unwrap();
        let result = completion.recv_timeout(Duration::from_secs(2));
        assert!(
            !matches!(result, Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
            "SDK callback did not complete"
        );
        crate::join_hosted_callback(&self.registry, pid).unwrap();
        self.registry
            .lock()
            .unwrap()
            .take_hosted_callback_result(pid)
            .unwrap()
            .unwrap()
            .unwrap();
    }

    pub(super) fn run_owned(
        &self,
        process: &Arc<Process>,
        thread: HostedThread,
        body: impl FnOnce(HostedThread) -> Result<(), HostedRunError> + Send + 'static,
    ) -> crate::HostedCallbackResult {
        let pid = process.identity.id;
        crate::spawn_hosted_callback(&self.registry, pid, "SDK client".into(), move || {
            let _caller = thread.enter_callback();
            body(thread)
        })
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !self.registry.lock().unwrap().hosted_callback_returned(pid)
            && Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        assert!(
            self.registry.lock().unwrap().hosted_callback_returned(pid),
            "SDK client did not return"
        );
        crate::join_hosted_callback(&self.registry, pid).unwrap();
        self.registry
            .lock()
            .unwrap()
            .take_hosted_callback_result(pid)
            .unwrap()
    }

    pub(super) fn stop_sm(&self) {
        let pid = self.sm.process().unwrap().identity.id;
        crate::shutdown_hosted(&self.registry).unwrap();
        assert!(matches!(
            self.registry
                .lock()
                .unwrap()
                .take_hosted_callback_result(pid),
            Some(Ok(Ok(())))
        ));
        assert!(self.registry.lock().unwrap().hosted_process(pid).is_none());
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        let kernel = self.registry.lock().unwrap().kernel.clone();
        let ids = kernel.process_ids();
        for pid in &ids {
            let _ = kernel.request_termination(*pid);
        }
        for pid in ids {
            let _ = crate::join_hosted_callback(&self.registry, pid);
        }
    }
}

fn options(sm_server: bool) -> HostedOptions {
    HostedOptions {
        storage: ServiceStorage::Hle { sm_server },
        domain_entries: 8,
        max_domains: 2,
        ignore_missing: false,
    }
}

#[test]
fn sdk_sm_wire_uses_live_worker_and_registered_ordinary_queue() {
    let runtime = Runtime::new();
    let (process, thread) = runtime.client();
    let handles = process.handles.clone();
    let limit = runtime
        .registry
        .lock()
        .unwrap()
        .kernel
        .resource_limit
        .clone();
    let services = runtime.services.clone();
    runtime.execute(&process, thread, move |thread| {
        let name = ServiceName(*b"sdk:test");
        let mut sm = SmClient::new();
        sm.initialize(thread)?;
        let port = sm.register_service(thread, name, 0, false)?;
        assert!(services.is_registered(name));
        assert!(
            handles
                .lock()
                .unwrap()
                .get_typed::<ServerPort>(port)
                .is_some()
        );
        let before = limit.values(Resource::Session).current;
        let client = sm.get_service(thread, name)?;
        assert_eq!(limit.values(Resource::Session).current, before);
        let accepted = thread.call(SvcCall::AcceptSession {
            port_handle: port as i32,
        })?;
        assert_eq!(accepted.result, 0);
        let server = accepted.outputs[0] as u32;
        assert!(
            handles
                .lock()
                .unwrap()
                .get_typed::<ServerSession>(server)
                .is_some()
        );
        for handle in [client, server] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        assert_eq!(limit.values(Resource::Session).current, before - 1);
        sm.unregister_service(thread, name)?;
        assert!(!services.is_registered(name));
        assert!(matches!(
            sm.unregister_service(thread, name),
            Err(SmClientError::Result(
                jinnxd_ipc::result::sm::NOT_REGISTERED
            ))
        ));
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: port as i32
                })?
                .result,
            0
        );
        sm.close(thread)?;
        assert_eq!(sm.handle(), 0);
        Ok(())
    });
    // The actual SM wait reports the disconnected session index, then the
    // nonrequest branch closes that handle and restores automatic receive.
    let server = runtime.sm.server().unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let receiving = runtime
            .registry
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .lock()
            .unwrap()
            .thread(ThreadId(server.thread.thread_id))
            .unwrap()
            .status
            == crate::ThreadStatus::Waiting;
        if server.session_handles().is_empty() && receiving {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "SM did not resume receive after closing its session"
        );
        std::thread::yield_now();
    }
    let mut tls = [0; 0x100];
    server
        .thread
        .process
        .memory
        .ipc_read(server.thread.tls_address, &mut tls)
        .unwrap();
    let message = Message::decode(&tls).unwrap();
    assert_eq!(message.receive_mode(), jinnxd_ipc::ReceiveMode::Auto);
    assert_eq!(
        message
            .receive_list(jinnxd_ipc::ReceivePlacement::HeaderOffset)
            .unwrap()
            .count(),
        1
    );
    runtime.stop_sm();
}

pub(super) fn horizon(process: &Arc<Process>, thread: &mut HostedThread) -> Arc<HostedServer> {
    let heap = thread
        .call(SvcCall::SetHeapSize { size: 0x200000 })
        .unwrap();
    assert_eq!(heap.result, 0);
    HostedServer::new(
        process,
        ThreadId(thread.ipc_context().thread_id),
        HostedOptions {
            storage: ServiceStorage::Horizon {
                pointer_address: heap.outputs[0],
                pointer_size: 0x100,
                max_sessions: 4,
            },
            domain_entries: 8,
            max_domains: 2,
            ignore_missing: false,
        },
    )
    .unwrap()
}

pub(super) fn unregister_client(
    sm: Arc<Mutex<SmClient>>,
    thread: Arc<Mutex<HostedThread>>,
) -> ServiceUnregister {
    Arc::new(move |name| {
        sm.lock()
            .unwrap()
            .unregister_service(&mut thread.lock().unwrap(), name)
            .map(|()| 0)
    })
}

struct EmptyService;
impl jinnxd_ipc::Service for EmptyService {
    fn command(&self, _: Protocol, _: u32) -> Option<jinnxd_ipc::CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut jinnxd_ipc::RequestContext<'_>) -> jinnxd_ipc::ServiceReply {
        unreachable!()
    }
}
fn factory() -> SessionFactory {
    Arc::new(|| Arc::new(EmptyService))
}

#[test]
fn managed_shutdown_ignores_sm_result_and_closes_handles() {
    let runtime = Runtime::new();
    let (process, thread) = runtime.client();
    let callback_process = process.clone();
    let services = runtime.services.clone();
    let result = runtime.run_owned(&process, thread, move |mut thread| {
        let host = horizon(&callback_process, &mut thread);
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let first = ServiceName(*b"sdk:one\0");
        let second = ServiceName(*b"sdk:two\0");
        let first_handle = sm.register_service(&mut thread, first, 4, false)?;
        let second_handle = sm.register_service(&mut thread, second, 4, false)?;
        sm.unregister_service(&mut thread, first)?;
        let sm = Arc::new(Mutex::new(sm));
        let thread = Arc::new(Mutex::new(thread));
        let unregister = unregister_client(sm.clone(), thread.clone());
        host.register_managed_port(first_handle, first, factory(), unregister.clone())
            .map_err(crate::HostedThreadError::Kernel)?;
        host.register_managed_port(second_handle, second, factory(), unregister)
            .map_err(crate::HostedThreadError::Kernel)?;
        host.shutdown()?;
        assert!(host.state.lock().unwrap().ports.is_empty());
        assert!(host.state.lock().unwrap().wait_order.is_empty());
        assert!(host.handles.lock().unwrap().get(first_handle).is_none());
        assert!(host.handles.lock().unwrap().get(second_handle).is_none());
        assert!(!services.is_registered(first));
        assert!(!services.is_registered(second));
        sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
        thread.lock().unwrap().finish()?;
        Ok(())
    });
    result.unwrap().unwrap();
    runtime.stop_sm();
}

#[test]
fn managed_shutdown_keeps_sdk_exception_and_skips_cleanup_tail() {
    let runtime = Runtime::new();
    let (process, thread) = runtime.client();
    let callback_process = process.clone();
    let saved = Arc::new(Mutex::new(None));
    let callback_saved = saved.clone();
    let services = runtime.services.clone();
    let result = runtime.run_owned(&process, thread, move |mut thread| {
        let host = horizon(&callback_process, &mut thread);
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let first = ServiceName(*b"sdk:one\0");
        let second = ServiceName(*b"sdk:two\0");
        let first_handle = sm.register_service(&mut thread, first, 4, false)?;
        let second_handle = sm.register_service(&mut thread, second, 4, false)?;
        let sm = Arc::new(Mutex::new(sm));
        let thread = Arc::new(Mutex::new(thread));
        let unregister = unregister_client(sm, thread.clone());
        host.register_managed_port(first_handle, first, factory(), unregister.clone())
            .map_err(crate::HostedThreadError::Kernel)?;
        host.register_managed_port(second_handle, second, factory(), unregister)
            .map_err(crate::HostedThreadError::Kernel)?;
        let mut byte = [0];
        assert!(host.thread.process.memory.ipc_read(0, &mut byte).is_err());
        assert!(matches!(
            thread.lock().unwrap().call(SvcCall::OutputDebugString {
                str_ptr: 0,
                size: 1
            }),
            Err(crate::HostedThreadError::Halted(_))
        ));
        let error = host.shutdown().unwrap_err();
        *callback_saved.lock().unwrap() = Some((host, first_handle, second_handle));
        Err(error.into())
    });
    let retained = match result {
        Ok(Err(HostedRunError::Shutdown(HostedShutdownError::Sm(SmClientError::Host(
            crate::HostedThreadError::Halted(retained),
        ))))) => retained,
        result => panic!("lost actual SDK exception: {result:?}"),
    };
    assert!(Arc::ptr_eq(&retained, &process));
    assert!(matches!(
        retained.halt().as_deref(),
        Some(crate::ProcessHalt::Svc(crate::SvcFault::Memory(_)))
    ));
    let (host, first, second) = saved.lock().unwrap().take().unwrap();
    assert!(host.handles.lock().unwrap().get(first).is_some());
    assert!(host.handles.lock().unwrap().get(second).is_some());
    assert_eq!(host.state.lock().unwrap().port_order, vec![first, second]);
    assert_eq!(host.state.lock().unwrap().wait_order, vec![second]);
    assert!(services.is_registered(ServiceName(*b"sdk:one\0")));
    assert!(services.is_registered(ServiceName(*b"sdk:two\0")));
    assert!(
        runtime
            .registry
            .lock()
            .unwrap()
            .hosted_process(process.identity.id)
            .is_some()
    );
}
