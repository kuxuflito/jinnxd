#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_ipc::{CmifAlignment, Message, Protocol, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, KernelError, SvcCall,
    service_host::{HostedRunError, ServiceStorage},
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::{
    network::{ntc, wlan},
    sdk::start_wlan,
};
use std::sync::{
    Arc, Mutex,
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
fn pointer_size(thread: &mut HostedThread, handle: u32) -> Result<u16, HostedRunError> {
    let c = thread.ipc_context().clone();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&5u32.to_le_bytes());
    wire[4..8].copy_from_slice(&8u32.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    wire[24..28].copy_from_slice(&3u32.to_le_bytes());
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
    assert_eq!(result(&wire), 0);
    Ok(u16::from_le_bytes(raw(&wire)[16..18].try_into().unwrap()))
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
fn ntc_tasks_signal_independent_events_and_keep_cancel_results() {
    let runtime = Arc::new(GuestRuntime::new());
    let internet = Arc::new(AtomicBool::new(false));
    use jinnxd_ipc::Service;
    assert!(
        ntc::NetworkClockService::new(internet.clone())
            .command(Protocol::Cmif, 0)
            .is_some()
    );
    let sources = Arc::new(Mutex::new(Vec::new()));
    for (name, factory) in ntc::hle_factories(internet.clone()) {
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
        let root = sm.get_service(thread, name("ntc"))?;
        let receiving = receiver.common_server();
        let task = handle(
            &request(thread, root, 0, &7u64.to_le_bytes(), false)?,
            false,
        );
        let other = handle(
            &request(thread, root, 0, &9u64.to_le_bytes(), false)?,
            false,
        );
        let first = handle(&request(thread, task, 1, &[], false)?, true);
        let second = handle(&request(thread, task, 1, &[], false)?, true);
        let other_event = handle(&request(thread, other, 1, &[], false)?, true);
        assert_ne!(first, second);
        let exports = sources.lock().unwrap().clone();
        assert_eq!(exports.len(), 3);
        assert_eq!(exports[0].0, receiving.process_id());
        assert_ne!(
            exports[0].1, exports[1].1,
            "NTC allocates a source handle each call"
        );
        assert!(receiving.readable_event_from_handle(exports[0].1).is_some());
        receiving.close_handle(exports[0].1).unwrap();
        assert!(receiving.readable_event_from_handle(exports[0].1).is_none());
        let timeout = u64::from(KernelError::TimedOut.result_code());
        assert_eq!(wait(thread, first)?, timeout);
        assert_eq!(
            result(&request(thread, task, 0, &[], false)?),
            (1000 << 9) | 116
        );
        assert_eq!(result(&request(thread, task, 2, &[], false)?), 0);
        assert_eq!(wait(thread, first)?, timeout);
        assert_eq!(result(&request(thread, task, 3, &[], false)?), 0);
        assert_eq!(wait(thread, first)?, 0);
        assert_eq!(wait(thread, second)?, 0);
        assert_eq!(wait(thread, other_event)?, timeout);
        assert_eq!(
            result(&request(thread, task, 2, &[], false)?),
            (1003 << 9) | 116
        );
        internet.store(true, Ordering::SeqCst);
        assert_eq!(result(&request(thread, task, 0, &[], false)?), 0);
        assert_eq!(
            result(&request(thread, task, 2, &[], false)?),
            (1003 << 9) | 116
        );
        assert_eq!(result(&request(thread, other, 0, &[], false)?), 0);
        assert_eq!(wait(thread, other_event)?, 0);
        close(thread, task)?;
        close(thread, other)?;
        close(thread, root)?;
        assert_eq!(wait(thread, first)?, 0);
        assert_eq!(wait(thread, other_event)?, 0);
        for h in [first, second, other_event] {
            close_handle(thread, h)?;
        }
        Ok(())
    });
}

const WLAN: [(&str, i32); 10] = [
    ("wlan", 30),
    ("wlan:dtc", 4),
    ("wlan:inf", 10),
    ("wlan:lcl", 10),
    ("wlan:lg", 10),
    ("wlan:lga", 10),
    ("wlan:nd", 5),
    ("wlan:p", 30),
    ("wlan:sg", 10),
    ("wlan:soc", 10),
];
#[test]
fn wlan_empty_roots_declare_session_domains() {
    let (options, ports) = wlan::registrations(0x123000);
    assert!(matches!(
        options.storage,
        ServiceStorage::Horizon {
            pointer_address: 0x123000,
            pointer_size: 0x1000,
            max_sessions: 129
        }
    ));
    assert_eq!(options.domain_entries, 10);
    assert_eq!(options.max_domains, 16);
    assert!(!options.ignore_missing);
    assert_eq!(ports.len(), 10);
    for ((actual, max, factory), (expected, count)) in ports.into_iter().zip(WLAN) {
        assert_eq!(actual, name(expected));
        assert_eq!(max, count);
        let first = factory();
        let second = factory();
        assert!(Arc::ptr_eq(&first, &second));
        for protocol in [Protocol::Cmif, Protocol::Tipc] {
            assert!(first.command(protocol, 0).is_none());
        }
    }
}
#[test]
fn wlan_sdk_owns_ten_ports_and_pointer_arenas_until_shutdown() {
    let runtime = GuestRuntime::new();
    let owner = start_wlan(&runtime.processes).unwrap();
    for (port, _) in WLAN {
        assert!(
            runtime.services.is_registered(name(port)),
            "WLAN SDK did not register {port}"
        );
    }
    let (client, thread) = runtime.client();
    assert_ne!(owner.server().process_id(), client.identity().id);
    runtime.execute(&client, thread, |thread, sm| {
        for (port, _) in WLAN {
            let session = sm.get_service(thread, name(port))?;
            assert_eq!(pointer_size(thread, session)?, 0x1000);
            close(thread, session)?;
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        for (port, _) in WLAN {
            let port = name(port);
            let h = sm.register_service(thread, port, 1, false)?;
            sm.unregister_service(thread, port)?;
            close_handle(thread, h)?;
        }
        Ok(())
    });
}
