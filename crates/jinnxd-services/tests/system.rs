#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
#[path = "../../jinnxd-kernel/tests/support/kernel.rs"]
mod test_kernel;
use jinnxd_ipc::{
    CmifAlignment, CommandSpec, Message, Protocol, RequestContext, Service, ServiceObject,
    ServiceReply, sm::ServiceName,
};
use jinnxd_kernel::{KernelError, SvcCall, service_host::HostedService};
use jinnxd_memory::GuestMemory;
use jinnxd_services::system::time::{
    StaticTimeService, SystemClockContext, SystemClockService, TimeState,
};
use std::sync::{Arc, Mutex};
use support::{GuestRuntime, request};
struct ObservedRoot {
    inner: Arc<StaticTimeService>,
    child: Arc<Mutex<Option<ServiceObject>>>,
    receivers: Arc<Mutex<Vec<u64>>>,
}
impl Service for ObservedRoot {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        self.inner.command(p, id)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.receivers.lock().unwrap().push(
            jinnxd_services::receiving_host(c.host)
                .unwrap()
                .process_id(),
        );
        let reply = self.inner.dispatch(c);
        if c.command_id == 1
            && let Some(Some(object)) = reply.objects.first()
        {
            *self.child.lock().unwrap() = Some(object.clone());
        }
        reply
    }
}
fn handle(bytes: &[u8], copy: bool) -> u32 {
    let message = Message::decode(bytes).unwrap();
    if copy {
        message.copy_handles().next().unwrap()
    } else {
        message.move_handles().next().unwrap()
    }
}
fn result(bytes: &[u8]) -> u32 {
    let message = Message::decode(bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    u32::from_le_bytes(raw[8..12].try_into().unwrap())
}
#[test]
fn native_time_keeps_boot_memory_and_cached_live_event() {
    let runtime = Arc::new(GuestRuntime::new());
    let memory = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .boot_memory
        .time
        .clone();
    let wake = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .scheduler
        .wake_handle();
    let time = Arc::new(TimeState::new(&wake, memory, Arc::new(|| (0, 1)), 100).unwrap());
    let root_service = Arc::new(StaticTimeService {
        time,
        timezone: timezone(),
        permissions: 4,
        glue: false,
        shared_handle: Mutex::new(None),
    });
    let child = Arc::new(Mutex::new(None));
    let receivers = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::new(ObservedRoot {
        inner: root_service.clone(),
        child: child.clone(),
        receivers: receivers.clone(),
    });
    runtime
        .services
        .register_factory(
            ServiceName(*b"time:s\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: observed.clone(),
                    server: None,
                })
            }),
        )
        .unwrap();
    let receiver = runtime.clone();
    let (client, thread) = runtime.client();
    let address = client.memory().unwrap().layout().code.start + 0x100000;
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"time:s\0\0"))?;
        let server = receiver.common_server();
        let shared = handle(&request(thread, root, 20, &[], false)?, true);
        assert_eq!(
            thread
                .call(SvcCall::MapSharedMemory {
                    handle: shared as i32,
                    address,
                    size: 0x1000,
                    permission: 1
                })?
                .result,
            0
        );
        let guest = thread.ipc_context().process.memory.clone();
        let mut clock = [0; 32];
        guest.read(address + 0xa8, &mut clock).unwrap();
        assert_eq!(SystemClockContext::decode(&clock).unwrap().offset, 100);
        let clock_handle = handle(&request(thread, root, 1, &[], false)?, false);
        let event1 = handle(&request(thread, clock_handle, 4, &[], false)?, true);
        let event2 = handle(&request(thread, clock_handle, 4, &[], false)?, true);
        assert_ne!(event1, event2);
        let source_shared = root_service.shared_handle.lock().unwrap().unwrap();
        assert!(
            receivers
                .lock()
                .unwrap()
                .iter()
                .all(|pid| *pid == server.process_id())
        );
        let clock_object = child.lock().unwrap().clone().unwrap();
        let clock_service = (clock_object.as_ref() as &dyn std::any::Any)
            .downcast_ref::<SystemClockService>()
            .unwrap();
        let source_event = clock_service.operation_handle.lock().unwrap().unwrap();
        server.close_handle(source_shared).unwrap();
        server.close_handle(source_event).unwrap();
        let scratch = thread.ipc_context().tls_address + 0x180;
        guest.write(scratch, &event1.to_le_bytes()).unwrap();
        assert_eq!(
            thread
                .call(SvcCall::WaitSynchronization {
                    handles_ptr: scratch,
                    handles_count: 1,
                    timeout: 0
                })?
                .result,
            u64::from(KernelError::TimedOut.result_code())
        );
        assert_eq!(
            result(&request(
                thread,
                clock_handle,
                1,
                &150i64.to_le_bytes(),
                false
            )?),
            0
        );
        guest.read(address + 0x88, &mut clock).unwrap();
        assert_eq!(SystemClockContext::decode(&clock).unwrap().offset, 150);
        assert_eq!(
            thread
                .call(SvcCall::WaitSynchronization {
                    handles_ptr: scratch,
                    handles_count: 1,
                    timeout: 0
                })?
                .result,
            0
        );
        guest.write(scratch, &event2.to_le_bytes()).unwrap();
        assert_eq!(
            thread
                .call(SvcCall::ResetSignal {
                    handle: event1 as i32
                })?
                .result,
            0
        );
        assert_eq!(
            thread
                .call(SvcCall::WaitSynchronization {
                    handles_ptr: scratch,
                    handles_count: 1,
                    timeout: 0
                })?
                .result,
            u64::from(KernelError::TimedOut.result_code())
        );
        assert_eq!(
            result(&request(
                thread,
                clock_handle,
                1,
                &151i64.to_le_bytes(),
                false
            )?),
            0
        );
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: clock_handle as i32
                })?
                .result,
            0
        );
        assert_eq!(
            thread
                .call(SvcCall::WaitSynchronization {
                    handles_ptr: scratch,
                    handles_count: 1,
                    timeout: 0
                })?
                .result,
            0
        );
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: shared as i32
                })?
                .result,
            0
        );
        guest.read(address + 0xa8, &mut clock).unwrap();
        assert_eq!(SystemClockContext::decode(&clock).unwrap().offset, 151);
        for handle in [event1, event2, root] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        Ok(())
    });
}

struct ObservedPsmRoot {
    handles: Arc<Mutex<Vec<(u64, u32)>>>,
}
impl Service for ObservedPsmRoot {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        jinnxd_services::system::adjunct::BatteryService.command(p, id)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = jinnxd_services::system::adjunct::BatteryService.dispatch(c);
        if let Some(Some(object)) = reply.objects.first_mut() {
            *object = Arc::new(ObservedPsmSession {
                inner: object.clone(),
                handles: self.handles.clone(),
            });
        }
        reply
    }
}
struct ObservedPsmSession {
    inner: ServiceObject,
    handles: Arc<Mutex<Vec<(u64, u32)>>>,
}
impl Service for ObservedPsmSession {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        self.inner.command(p, id)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let reply = self.inner.dispatch(c);
        if let Some(handle) = reply.copy_handles.first() {
            self.handles.lock().unwrap().push((
                jinnxd_services::receiving_host(c.host)
                    .unwrap()
                    .process_id(),
                *handle,
            ));
        }
        reply
    }
}
#[test]
fn psm_unbind_closes_source_but_keeps_client_event_waitable() {
    let runtime = Arc::new(GuestRuntime::new());
    let source_handles = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::new(ObservedPsmRoot {
        handles: source_handles.clone(),
    });
    runtime
        .services
        .register_factory(
            ServiceName(*b"psm\0\0\0\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: observed.clone(),
                    server: None,
                })
            }),
        )
        .unwrap();
    let receiver = runtime.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"psm\0\0\0\0\0"))?;
        let server = receiver.common_server();
        let session = handle(&request(thread, root, 7, &[], false)?, false);
        let event = handle(&request(thread, session, 0, &[], false)?, true);
        let (first_receiver, first_source) = source_handles.lock().unwrap()[0];
        assert_eq!(first_receiver, server.process_id());
        let first_event = server
            .readable_event_from_handle(first_source)
            .expect("Bind publishes receiver readable handle");
        assert_eq!(result(&request(thread, session, 1, &[], false)?), 0);
        assert!(
            server.readable_event_from_handle(first_source).is_none(),
            "Unbind closes the receiver source handle"
        );
        for command in 2..=4 {
            assert_eq!(result(&request(thread, session, command, &[1], false)?), 0);
        }
        let rebound = handle(&request(thread, session, 0, &[], false)?, true);
        let (second_receiver, second_source) = source_handles.lock().unwrap()[1];
        assert_eq!(second_receiver, first_receiver);
        let second_event = server
            .readable_event_from_handle(second_source)
            .expect("Rebind publishes receiver readable handle");
        assert_ne!(first_source, second_source);
        assert!(
            Arc::ptr_eq(&first_event.wait_source(), &second_event.wait_source()),
            "Rebind retains the session's original event pair"
        );
        drop(first_event);
        drop(second_event);
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: session as i32
                })?
                .result,
            0
        );
        let context = thread.ipc_context().clone();
        let scratch = context.tls_address + 0x180;
        for event in [event, rebound] {
            context
                .process
                .memory
                .write(scratch, &event.to_le_bytes())
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::WaitSynchronization {
                        handles_ptr: scratch,
                        handles_count: 1,
                        timeout: 0
                    })?
                    .result,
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
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: root as i32
                })?
                .result,
            0
        );
        Ok(())
    });
}

fn timezone() -> Arc<jinnxd_services::system::timezone_service::TimeZoneState> {
    let path = std::env::temp_dir().join("jinnxd-native-timezone-empty");
    let content = Arc::new(jinnxd_services::filesystem::ContentAccess::new(
        Arc::new(Mutex::new(
            jinnxd_catalog::InstalledCatalog::new(&path).unwrap(),
        )),
        Arc::new(std::sync::RwLock::new(
            jinnxd_content::keys::KeySet::default(),
        )),
        jinnxd_catalog::LaunchOptions::default(),
    ));
    let state =
        Arc::new(jinnxd_services::system::timezone_service::TimeZoneState::new(content).unwrap());
    state
        .initialize(
            "UTC",
            &TimeState::new(
                &test_kernel::wake(),
                Arc::new(jinnxd_kernel::SharedMemory::new(
                    jinnxd_kernel::MemoryPages::new(0x1000).unwrap(),
                    0,
                    jinnxd_kernel::Permission::None,
                    jinnxd_kernel::Permission::Read,
                )),
                Arc::new(|| (0, 1)),
                100,
            )
            .unwrap(),
        )
        .unwrap();
    state
}
fn native_timezone_child(name: ServiceName, permissions: u32, expected: u32) {
    let runtime = GuestRuntime::new();
    let memory = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .boot_memory
        .time
        .clone();
    let wake = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .scheduler
        .wake_handle();
    let time = Arc::new(TimeState::new(&wake, memory, Arc::new(|| (0, 1)), 100).unwrap());
    let object = Arc::new(StaticTimeService {
        time,
        timezone: timezone(),
        permissions,
        glue: true,
        shared_handle: Mutex::new(None),
    });
    runtime
        .services
        .register_factory(
            name,
            Arc::new(move |_| {
                Ok(HostedService {
                    object: object.clone(),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, name)?;
        let zone = handle(&request(thread, root, 3, &[], false)?, false);
        let location = request(thread, zone, 0, &[], false)?;
        let message = Message::decode(&location).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(&raw[16..20], b"UTC\0");
        assert_eq!(result(&request(thread, zone, 1, &[0], false)?), expected);
        let converted = request(thread, zone, 101, &0i64.to_le_bytes(), false)?;
        let message = Message::decode(&converted).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(&raw[16..23], &[0xb2, 7, 1, 1, 0, 0, 0]);
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: zone as i32
                })?
                .result,
            0
        );
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: root as i32
                })?
                .result,
            0
        );
        Ok(())
    });
}
#[test]
fn admin_timezone_child_reads_boot_rule_and_allows_setter() {
    native_timezone_child(ServiceName(*b"time:a\0\0"), 0xb, (989 << 9) | 116);
}
#[test]
fn user_timezone_child_reads_boot_rule_and_denies_setter() {
    native_timezone_child(ServiceName(*b"time:u\0\0"), 0, (1 << 9) | 116);
}

fn close_cmif_session(
    thread: &mut jinnxd_kernel::HostedThread,
    handle: u32,
) -> Result<(), jinnxd_kernel::service_host::HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut bytes = [0; 0x100];
    bytes[..4].copy_from_slice(&2u32.to_le_bytes());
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

#[test]
fn timezone_children_reopen_after_child_and_root_close() {
    let runtime = GuestRuntime::new();
    let memory = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .boot_memory
        .time
        .clone();
    let wake = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .scheduler
        .wake_handle();
    let time = Arc::new(TimeState::new(&wake, memory, Arc::new(|| (0, 1)), 100).unwrap());
    let timezone = timezone();
    for (name, permissions) in [
        (ServiceName(*b"time:a\0\0"), 0xb),
        (ServiceName(*b"time:u\0\0"), 0),
    ] {
        let object = Arc::new(StaticTimeService {
            time: time.clone(),
            timezone: timezone.clone(),
            permissions,
            glue: true,
            shared_handle: Mutex::new(None),
        });
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |_| {
                    Ok(HostedService {
                        object: object.clone(),
                        server: None,
                    })
                }),
            )
            .unwrap();
    }
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        for (name, expected) in [
            (ServiceName(*b"time:a\0\0"), (989 << 9) | 116),
            (ServiceName(*b"time:u\0\0"), (1 << 9) | 116),
        ] {
            let root = sm.get_service(thread, name)?;
            let zone = handle(&request(thread, root, 3, &[], false)?, false);
            let location = request(thread, zone, 0, &[], false)?;
            let message = Message::decode(&location).unwrap();
            let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
            assert_eq!(&raw[16..20], b"UTC\0");
            assert_eq!(result(&request(thread, zone, 1, &[0], false)?), expected);
            let calendar = request(thread, zone, 101, &0i64.to_le_bytes(), false)?;
            let message = Message::decode(&calendar).unwrap();
            let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
            assert_eq!(&raw[16..23], &[0xb2, 7, 1, 1, 0, 0, 0]);
            close_cmif_session(thread, zone)?;
            close_cmif_session(thread, root)?;
        }
        Ok(())
    });
    let common = runtime.common_server();
    runtime.await_session_retirement(&common);
    assert!(common.session_handles().is_empty());
}

#[test]
fn native_time_manager_children_use_distinct_permission_sets() {
    let runtime = GuestRuntime::new();
    let memory = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .boot_memory
        .time
        .clone();
    let wake = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .scheduler
        .wake_handle();
    let time = Arc::new(TimeState::new(&wake, memory, Arc::new(|| (0, 1)), 100).unwrap());
    let manager = Arc::new(jinnxd_services::system::time::TimeManagerService::new(
        time,
        timezone(),
    ));
    runtime
        .services
        .register_factory(
            ServiceName(*b"time:m\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: manager.clone(),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let manager = sm.get_service(thread, ServiceName(*b"time:m\0\0"))?;
        for (command, steady_expected, local_expected, user_expected) in [
            (0, (1 << 9) | 116, (1 << 9) | 116, (1 << 9) | 116),
            (5, (1 << 9) | 116, 0, (990 << 9) | 116),
            (6, 0, (1 << 9) | 116, (1 << 9) | 116),
            (9, 0, 0, (990 << 9) | 116),
        ] {
            let root = handle(&request(thread, manager, command, &[], false)?, false);
            let steady = handle(&request(thread, root, 2, &[], false)?, false);
            assert_eq!(
                result(&request(thread, steady, 3, &0i64.to_le_bytes(), false)?),
                steady_expected
            );
            close_cmif_session(thread, steady)?;
            let local = handle(&request(thread, root, 4, &[], false)?, false);
            assert_eq!(
                result(&request(thread, local, 1, &200i64.to_le_bytes(), false)?),
                local_expected
            );
            close_cmif_session(thread, local)?;
            let user = handle(&request(thread, root, 0, &[], false)?, false);
            assert_eq!(
                result(&request(thread, user, 1, &200i64.to_le_bytes(), false)?),
                user_expected
            );
            close_cmif_session(thread, user)?;
            close_cmif_session(thread, root)?;
        }
        close_cmif_session(thread, manager)?;
        Ok(())
    });
    let common = runtime.common_server();
    runtime.await_session_retirement(&common);
    assert!(common.session_handles().is_empty());
}
struct ObservedTimeManager {
    inner: jinnxd_services::system::time::TimeManagerService,
    events: Arc<Mutex<Vec<(u64, u32)>>>,
}
impl Service for ObservedTimeManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        self.inner.command(protocol, id)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let reply = self.inner.dispatch(c);
        if c.command_id == 60
            && let Some(handle) = reply.copy_handles.first()
        {
            self.events.lock().unwrap().push((
                jinnxd_services::receiving_host(c.host)
                    .unwrap()
                    .process_id(),
                *handle,
            ));
        }
        reply
    }
}
#[test]
fn time_manager_event_copies_survive_source_and_session_close() {
    let runtime = Arc::new(GuestRuntime::new());
    let memory = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .boot_memory
        .time
        .clone();
    let wake = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .scheduler
        .wake_handle();
    let time = Arc::new(TimeState::new(&wake, memory, Arc::new(|| (0, 1)), 100).unwrap());
    let events = Arc::new(Mutex::new(Vec::new()));
    let manager = Arc::new(ObservedTimeManager {
        inner: jinnxd_services::system::time::TimeManagerService::new(time, timezone()),
        events: events.clone(),
    });
    runtime
        .services
        .register_factory(
            ServiceName(*b"time:m\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: manager.clone(),
                    server: None,
                })
            }),
        )
        .unwrap();
    let receiver = runtime.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let manager = sm.get_service(thread, ServiceName(*b"time:m\0\0"))?;
        let a = handle(&request(thread, manager, 60, &[], false)?, true);
        let b = handle(&request(thread, manager, 60, &[], false)?, true);
        assert_ne!(a, b);
        let observed = events.lock().unwrap().clone();
        assert_eq!(observed.len(), 2);
        assert_eq!(observed[0], observed[1]);
        let server = receiver.common_server();
        assert_eq!(observed[0].0, server.process_id());
        let source = observed[0].1;
        assert!(server.readable_event_from_handle(source).is_some());
        server.close_handle(source).unwrap();
        assert!(server.readable_event_from_handle(source).is_none());
        let admin = handle(&request(thread, manager, 5, &[], false)?, false);
        close_cmif_session(thread, manager)?;
        let guest = thread.ipc_context().process.memory.clone();
        let scratch = thread.ipc_context().tls_address + 0x180;
        for event in [a, b] {
            guest.write(scratch, &event.to_le_bytes()).unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::WaitSynchronization {
                        handles_ptr: scratch,
                        handles_count: 1,
                        timeout: 0
                    })?
                    .result,
                u64::from(KernelError::TimedOut.result_code())
            );
        }
        assert_eq!(result(&request(thread, admin, 101, &[0], false)?), 0);
        close_cmif_session(thread, admin)?;
        for event in [a, b] {
            guest.write(scratch, &event.to_le_bytes()).unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::WaitSynchronization {
                        handles_ptr: scratch,
                        handles_count: 1,
                        timeout: 0
                    })?
                    .result,
                0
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
}

struct ObservedClockRateManager {
    inner: jinnxd_services::system::control::ClockRateManager,
    sources: Arc<Mutex<Vec<(u64, u32)>>>,
}
impl Service for ObservedClockRateManager {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        self.inner.command(p, id)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let reply = self.inner.dispatch(c);
        if c.command_id == 4
            && let Some(source) = reply.copy_handles.first()
        {
            self.sources.lock().unwrap().push((
                jinnxd_services::receiving_host(c.host)
                    .unwrap()
                    .process_id(),
                *source,
            ));
        }
        reply
    }
}
#[test]
fn clock_sessions_isolate_rates_and_reject_invalid_devices() {
    let runtime = GuestRuntime::new();
    runtime
        .services
        .register_factory(
            ServiceName(*b"clkrst\0\0"),
            Arc::new(|_| {
                Ok(HostedService {
                    object: Arc::new(jinnxd_services::system::control::ClockRateManager::default()),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"clkrst\0\0"))?;
        let mut input = 0x40000001u32.to_le_bytes().to_vec();
        input.extend(123u32.to_le_bytes());
        let a = handle(&request(thread, root, 0, &input, false)?, false);
        let b = handle(&request(thread, root, 0, &input, false)?, false);
        assert_eq!(
            result(&request(thread, a, 7, &333u32.to_le_bytes(), false)?),
            0
        );
        for (session, expected) in [(a, 333u32), (b, 0)] {
            let reply = request(thread, session, 8, &[], false)?;
            let message = Message::decode(&reply).unwrap();
            let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
            assert_eq!(&raw[16..20], &expected.to_le_bytes());
            close_cmif_session(thread, session)?;
        }
        input[..4].fill(0);
        let invalid = handle(&request(thread, root, 0, &input, false)?, false);
        assert_eq!(
            result(&request(thread, invalid, 8, &[], false)?),
            (5 << 9) | 30
        );
        close_cmif_session(thread, invalid)?;
        close_cmif_session(thread, root)?;
        Ok(())
    });
}
#[test]
fn clock_rate_table_copies_boot_infrared_backing() {
    let runtime = Arc::new(GuestRuntime::new());
    let infrared = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .boot_memory
        .infrared
        .clone();
    infrared.pages().write(0, &[7, 8, 9, 10]).unwrap();
    let sources = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::new(ObservedClockRateManager {
        inner: jinnxd_services::system::control::ClockRateManager::default(),
        sources: sources.clone(),
    });
    runtime
        .services
        .register_factory(
            ServiceName(*b"clkrst\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: observed.clone(),
                    server: None,
                })
            }),
        )
        .unwrap();
    let receiver = runtime.clone();
    let (client, thread) = runtime.client();
    let address = client.memory().unwrap().layout().code.start + 0x100000;
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"clkrst\0\0"))?;
        let a = handle(&request(thread, root, 4, &[], false)?, true);
        let b = handle(&request(thread, root, 4, &[], false)?, true);
        assert_ne!(a, b);
        let recorded = sources.lock().unwrap().clone();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0], recorded[1]);
        let server = receiver.common_server();
        assert_eq!(recorded[0].0, server.process_id());
        assert_eq!(
            thread
                .call(SvcCall::MapSharedMemory {
                    handle: a as i32,
                    address,
                    size: 0x8000,
                    permission: 1
                })?
                .result,
            0
        );
        let guest = thread.ipc_context().process.memory.clone();
        let mut bytes = [0; 4];
        guest.read(address, &mut bytes).unwrap();
        assert_eq!(bytes, [7, 8, 9, 10]);
        server.close_handle(recorded[0].1).unwrap();
        close_cmif_session(thread, root)?;
        for handle in [a, b] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: handle as i32
                    })?
                    .result,
                0
            );
        }
        infrared.pages().write(0, &[11, 12, 13, 14]).unwrap();
        guest.read(address, &mut bytes).unwrap();
        assert_eq!(bytes, [11, 12, 13, 14]);
        Ok(())
    });
}

#[test]
fn error_context_registrar_preserves_raw_bytes() {
    let runtime = GuestRuntime::new();
    let reports = Arc::new(Mutex::new(Vec::new()));
    let output = reports.clone();
    let sink: jinnxd_services::system::control::ContextSink =
        Arc::new(move |result, bytes| output.lock().unwrap().push((result, bytes.to_vec())));
    runtime
        .services
        .register_factory(
            ServiceName(*b"ectx:aw\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: Arc::new(jinnxd_services::system::control::ContextWriter::new(
                        sink.clone(),
                    )),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"ectx:aw\0"))?;
        let registrar = handle(&request(thread, root, 0, &[], false)?, false);
        let context = thread.ipc_context().clone();
        let address = context.tls_address + 0x180;
        context
            .process
            .memory
            .write(address, &[1, 0, 0xff, 2])
            .unwrap();
        let mut bytes = [0; 0x100];
        bytes[..4].copy_from_slice(&(4u32 | 1 << 20).to_le_bytes());
        bytes[4..8].copy_from_slice(&12u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&4u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&(address as u32).to_le_bytes());
        let high = ((address >> 32) as u32 & 15) << 28 | ((address >> 36) as u32 & 7) << 2;
        bytes[16..20].copy_from_slice(&high.to_le_bytes());
        bytes[32..36].copy_from_slice(b"SFCI");
        bytes[48..52].copy_from_slice(&(-17i32).to_le_bytes());
        context
            .process
            .memory
            .write(context.tls_address, &bytes)
            .unwrap();
        assert_eq!(
            thread
                .call(SvcCall::SendSyncRequest {
                    handle: registrar as i32
                })?
                .result,
            0
        );
        context
            .process
            .memory
            .read(context.tls_address, &mut bytes)
            .unwrap();
        assert_eq!(result(&bytes), 0);
        let message = Message::decode(&bytes).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(&raw[16..20], &0i32.to_le_bytes());
        close_cmif_session(thread, registrar)?;
        close_cmif_session(thread, root)?;
        Ok(())
    });
    assert_eq!(*reports.lock().unwrap(), vec![(-17, vec![1, 0, 0xff, 2])]);
}

struct ObservedBluetooth {
    inner: ServiceObject,
    copies: Arc<Mutex<Vec<(u64, u32)>>>,
}
impl Service for ObservedBluetooth {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        self.inner.command(p, id)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = self.inner.dispatch(c);
        if let Some(handle) = reply.copy_handles.first() {
            self.copies.lock().unwrap().push((
                jinnxd_services::receiving_host(c.host)
                    .unwrap()
                    .process_id(),
                *handle,
            ));
        }
        for child in reply.objects.iter_mut().flatten() {
            *child = Arc::new(ObservedBluetooth {
                inner: child.clone(),
                copies: self.copies.clone(),
            });
        }
        reply
    }
}
#[test]
fn bluetooth_driver_shares_lazy_events_and_zero_copy() {
    use jinnxd_services::system::bluetooth::{BluetoothDriver, BluetoothEvents, BluetoothUser};
    let runtime = Arc::new(GuestRuntime::new());
    let events = Arc::new(BluetoothEvents::default());
    let copies = Arc::new(Mutex::new(Vec::new()));
    for (name, driver) in [
        (ServiceName(*b"btdrv\0\0\0"), true),
        (ServiceName(*b"bt\0\0\0\0\0\0"), false),
    ] {
        let events = events.clone();
        let copies = copies.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |_| {
                    let object: ServiceObject = if driver {
                        Arc::new(BluetoothDriver::new(events.clone()))
                    } else {
                        Arc::new(BluetoothUser::new(events.clone()))
                    };
                    Ok(HostedService {
                        object: Arc::new(ObservedBluetooth {
                            inner: object,
                            copies: copies.clone(),
                        }),
                        server: None,
                    })
                }),
            )
            .unwrap();
    }
    let receiver = runtime.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let user = sm.get_service(thread, ServiceName(*b"bt\0\0\0\0\0\0"))?;
        assert_eq!(handle(&request(thread, user, 9, &[], false)?, true), 0);
        let driver = sm.get_service(thread, ServiceName(*b"btdrv\0\0\0"))?;
        let initialized = handle(&request(thread, driver, 46, &[], false)?, true);
        let registered = handle(&request(thread, user, 9, &[], false)?, true);
        assert_ne!(initialized, 0);
        assert_ne!(registered, 0);
        close_cmif_session(thread, driver)?;
        let driver = sm.get_service(thread, ServiceName(*b"btdrv\0\0\0"))?;
        let second = handle(&request(thread, driver, 46, &[], false)?, true);
        let recorded = copies.lock().unwrap().clone();
        assert_eq!(recorded.len(), 4);
        assert_eq!(recorded[0].1, 0);
        assert_eq!(recorded[1], recorded[3]);
        assert_ne!(recorded[1].1, recorded[2].1);
        let server = receiver.common_server();
        assert!(recorded.iter().all(|(pid, _)| *pid == server.process_id()));
        let scratch = thread.ipc_context().tls_address + 0x180;
        for event in [initialized, registered, second] {
            thread
                .ipc_context()
                .process
                .memory
                .write(scratch, &event.to_le_bytes())
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::WaitSynchronization {
                        handles_ptr: scratch,
                        handles_count: 1,
                        timeout: 0
                    })?
                    .result,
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
        close_cmif_session(thread, driver)?;
        close_cmif_session(thread, user)?;
        Ok(())
    });
}
#[test]
fn bluetooth_cores_cache_distinct_events_and_i32_success() {
    let runtime = GuestRuntime::new();
    let copies = Arc::new(Mutex::new(Vec::new()));
    let observed = copies.clone();
    runtime
        .services
        .register_factory(
            ServiceName(*b"btm:u\0\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: Arc::new(ObservedBluetooth {
                        inner: Arc::new(jinnxd_services::system::bluetooth::BluetoothManagerUser),
                        copies: observed.clone(),
                    }),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"btm:u\0\0\0"))?;
        let a = handle(&request(thread, root, 0, &[], false)?, false);
        let b = handle(&request(thread, root, 0, &[], false)?, false);
        for core in [a, b] {
            for command in [0, 17, 26, 33] {
                let response = request(thread, core, command, &[], false)?;
                let message = Message::decode(&response).unwrap();
                let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
                assert_eq!(&raw[16..20], &1i32.to_le_bytes());
                let event = handle(&response, true);
                let again = handle(&request(thread, core, command, &[], false)?, true);
                let recorded = copies.lock().unwrap().clone();
                assert_eq!(recorded[recorded.len() - 1], recorded[recorded.len() - 2]);
                for handle in [event, again] {
                    assert_eq!(
                        thread
                            .call(SvcCall::CloseHandle {
                                handle: handle as i32
                            })?
                            .result,
                        0
                    );
                }
            }
            close_cmif_session(thread, core)?;
        }
        let handles: std::collections::BTreeSet<_> =
            copies.lock().unwrap().iter().map(|(_, h)| *h).collect();
        assert_eq!(handles.len(), 8);
        close_cmif_session(thread, root)?;
        Ok(())
    });
}

#[test]
fn bluetooth_event_allocation_retries_after_handle_exhaustion() {
    let runtime = Arc::new(GuestRuntime::new());
    runtime
        .services
        .register_factory(
            ServiceName(*b"btm:u\0\0\0"),
            Arc::new(|_| {
                Ok(HostedService {
                    object: Arc::new(jinnxd_services::system::bluetooth::BluetoothManagerUser),
                    server: None,
                })
            }),
        )
        .unwrap();
    let receiver = runtime.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"btm:u\0\0\0"))?;
        let core = handle(&request(thread, root, 0, &[], false)?, false);
        let server = receiver.common_server();
        let (readable, _writable) = jinnxd_kernel::event_pair(&server.scheduler_wake());
        let mut occupied = Vec::new();
        let mut full = false;
        for _ in 0..0x10000 {
            match server.export_readable_event(&readable) {
                Ok(handle) => occupied.push(handle),
                Err(KernelError::HandleTableFull) => {
                    full = true;
                    break;
                }
                Err(error) => panic!("unexpected handle-table allocation error: {error:?}"),
            }
        }
        assert!(
            full,
            "receiving handle table did not reach its bounded capacity"
        );
        assert!(!occupied.is_empty());
        let response = request(thread, core, 0, &[], false)?;
        assert_eq!(result(&response), 0);
        assert_eq!(handle(&response, true), 0);
        let message = Message::decode(&response).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(&raw[16..20], &0i32.to_le_bytes());
        server.close_handle(occupied.pop().unwrap()).unwrap();
        let response = request(thread, core, 0, &[], false)?;
        assert_eq!(result(&response), 0);
        assert_ne!(handle(&response, true), 0);
        let message = Message::decode(&response).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(&raw[16..20], &1i32.to_le_bytes());
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: handle(&response, true) as i32
                })?
                .result,
            0
        );
        for handle in occupied {
            server.close_handle(handle).unwrap();
        }
        close_cmif_session(thread, core)?;
        close_cmif_session(thread, root)?;
        Ok(())
    });
}

#[test]
fn timezone_shift_preserves_rounding_and_rejects_wrap() {
    let runtime = GuestRuntime::new();
    let memory = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .boot_memory
        .time
        .clone();
    let wake = runtime
        .processes
        .lock()
        .unwrap()
        .kernel
        .scheduler
        .wake_handle();
    let time = Arc::new(TimeState::new(&wake, memory, Arc::new(|| (0, 1)), 100).unwrap());
    let zone = timezone();
    runtime
        .services
        .register_factory(
            ServiceName(*b"time:s\0\0"),
            Arc::new(move |_| {
                Ok(HostedService {
                    object: Arc::new(StaticTimeService {
                        time: time.clone(),
                        timezone: zone.clone(),
                        permissions: 4,
                        glue: false,
                        shared_handle: Mutex::new(None),
                    }),
                    server: None,
                })
            }),
        )
        .unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"time:s\0\0"))?;
        let zone = handle(&request(thread, root, 3, &[], false)?, false);
        let heap = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
        assert_eq!(heap.result, 0);
        let address = heap.outputs[0];
        let context = thread.ipc_context().clone();
        for (first, last, expected) in [
            (12_622_780_810i64, 0i64, 0u32),
            (i64::MAX, i64::MIN, 0x19074),
        ] {
            let mut rule = vec![0; 0x4000];
            rule[0..4].copy_from_slice(&2i32.to_le_bytes());
            rule[4..8].copy_from_slice(&1i32.to_le_bytes());
            rule[8..12].copy_from_slice(&1i32.to_le_bytes());
            rule[13] = 1;
            rule[16..24].copy_from_slice(&first.to_le_bytes());
            rule[24..32].copy_from_slice(&last.to_le_bytes());
            context.process.memory.write(address, &rule).unwrap();
            let mut wire = [0; 0x100];
            wire[..4].copy_from_slice(&(4u32 | 1 << 20).to_le_bytes());
            wire[4..8].copy_from_slice(&10u32.to_le_bytes());
            wire[8..12].copy_from_slice(&0x4000u32.to_le_bytes());
            wire[12..16].copy_from_slice(&(address as u32).to_le_bytes());
            wire[16..20].copy_from_slice(
                &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
                    .to_le_bytes(),
            );
            wire[32..36].copy_from_slice(b"SFCI");
            wire[40..44].copy_from_slice(&100u32.to_le_bytes());
            wire[48..56].copy_from_slice(&1i64.to_le_bytes());
            context
                .process
                .memory
                .write(context.tls_address, &wire)
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::SendSyncRequest {
                        handle: zone as i32
                    })?
                    .result,
                0
            );
            context
                .process
                .memory
                .read(context.tls_address, &mut wire)
                .unwrap();
            assert_eq!(result(&wire), expected);
            let message = Message::decode(&wire).unwrap();
            let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
            if expected == 0 {
                assert_eq!(&raw[16..23], &[0xb2, 7, 1, 1, 0, 0, 1]);
            } else {
                assert_eq!(message.header_words()[1] & 0x3ff, 8);
                assert!(raw[16..].iter().all(|byte| *byte == 0));
            }
        }
        close_cmif_session(thread, zone)?;
        close_cmif_session(thread, root)?;
        Ok(())
    });
}
