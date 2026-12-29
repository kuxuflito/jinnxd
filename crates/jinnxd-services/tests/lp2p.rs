#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;

use jinnxd_ipc::{
    CmifAlignment, Message, Protocol, RequestContext, Service, ServiceObject, ServiceReply,
    sm::ServiceName,
};
use jinnxd_kernel::{HostedThread, KernelError, SvcCall, service_host::HostedRunError};
use jinnxd_memory::GuestMemory;
use jinnxd_services::network::lp2p;
use std::sync::{Arc, Mutex};
use support::{GuestRuntime, request};

#[derive(Default)]
struct Replies {
    initialized: Vec<Vec<u8>>,
    events: Vec<(u64, u32)>,
}
struct Observed {
    inner: ServiceObject,
    replies: Arc<Mutex<Replies>>,
    child: bool,
}
impl Service for Observed {
    fn command(&self, protocol: Protocol, id: u32) -> Option<jinnxd_ipc::CommandSpec> {
        self.inner.command(protocol, id)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = self.inner.dispatch(context);
        if self.child && context.command_id == 0 {
            self.replies
                .lock()
                .unwrap()
                .initialized
                .push(reply.data.clone());
        }
        if !reply.copy_handles.is_empty() {
            let pid = jinnxd_services::receiving_host(context.host)
                .unwrap()
                .process_id();
            self.replies
                .lock()
                .unwrap()
                .events
                .extend(reply.copy_handles.iter().map(|&h| (pid, h)));
        }
        for object in reply.objects.iter_mut().flatten() {
            *object = Arc::new(Observed {
                inner: object.clone(),
                replies: self.replies.clone(),
                child: true,
            });
        }
        reply
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.inner.close()
    }
}
fn runtime() -> (GuestRuntime, Arc<Mutex<Replies>>) {
    let runtime = GuestRuntime::new();
    let replies = Arc::new(Mutex::new(Replies::default()));
    for (name, factory) in lp2p::hle_factories() {
        let replies = replies.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |context| {
                    let mut service = factory(context)?;
                    service.object = Arc::new(Observed {
                        inner: service.object,
                        replies: replies.clone(),
                        child: false,
                    });
                    Ok(service)
                }),
            )
            .unwrap();
    }
    (runtime, replies)
}
fn raw(bytes: &[u8]) -> Vec<u8> {
    let message = Message::decode(bytes).unwrap();
    message
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec()
}
fn handle(bytes: &[u8], copy: bool) -> u32 {
    assert_eq!(u32::from_le_bytes(raw(bytes)[8..12].try_into().unwrap()), 0);
    let message = Message::decode(bytes).unwrap();
    if copy {
        message.copy_handles().next().unwrap()
    } else {
        message.move_handles().next().unwrap()
    }
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &wire)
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
fn lp2p_creator_ignores_inputs_and_initialize_returns_zero() {
    let (runtime, replies) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"lp2p:app"))?;
        for id in [0, 8] {
            let child = handle(&request(thread, root, id, &[], false)?, false);
            request(thread, child, 0, &[], false)?;
            close(thread, child)?;
        }
        close(thread, root)?;
        Ok(())
    });
    assert_eq!(
        replies.lock().unwrap().initialized,
        vec![0i32.to_le_bytes().to_vec(); 2]
    );
}
#[test]
fn lp2p_stub_commands_accept_missing_documented_inputs() {
    let (runtime, _) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"lp2p:app"))?;
        for (id, commands) in [(0, &[768, 776, 1536, 1544][..]), (8, &[288, 296, 312][..])] {
            let child = handle(&request(thread, root, id, &[], false)?, false);
            for &command in commands {
                // Bufferless requests reach each stub, because its
                // documented inputs/outputs are never read or written.
                let reply = request(thread, child, command, &[], false)?;
                assert_eq!(
                    u32::from_le_bytes(raw(&reply)[8..12].try_into().unwrap()),
                    0
                );
            }
            close(thread, child)?;
        }
        close(thread, root)?;
        Ok(())
    });
}
#[test]
fn lp2p_monitor_retains_each_source_event_on_close() {
    let (runtime, replies) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let root = sm.get_service(thread, ServiceName(*b"lp2p:app"))?;
        let monitor = handle(&request(thread, root, 8, &[], false)?, false);
        let mut handles = Vec::new();
        for id in [256, 256, 328, 328] {
            let response = request(thread, monitor, id, &[], false)?;
            let message = Message::decode(&response).unwrap();
            if let Some(event) = message.copy_handles().next() {
                assert!(!handles.contains(&event));
                handles.push(event);
            }
        }
        close(thread, monitor)?;
        for event in handles {
            let context = thread.ipc_context().clone();
            let address = context.tls_address + 0x180;
            context
                .process
                .memory
                .write(address, &event.to_le_bytes())
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::WaitSynchronization {
                        handles_ptr: address,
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
        close(thread, root)?;
        Ok(())
    });
    let server = runtime.common_server();
    let events = &replies.lock().unwrap().events;
    assert_eq!(events.len(), 4);
    for (i, &(pid, handle)) in events.iter().enumerate() {
        assert_eq!(pid, server.process_id());
        assert!(!events[..i].contains(&(pid, handle)));
        assert!(
            !server
                .readable_event_from_handle(handle)
                .unwrap()
                .is_signaled()
        );
        server.close_handle(handle).unwrap();
    }
}
#[test]
fn lp2p_factories_create_both_roots_and_children() {
    let (runtime, _) = runtime();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        for name in ["lp2p:app", "lp2p:sys"] {
            let root = sm.get_service(thread, ServiceName::decode(name.as_bytes()).unwrap())?;
            for command in [0, 8] {
                let child = handle(&request(thread, root, command, &[], false)?, false);
                request(thread, child, 0, &[], false)?;
                close(thread, child)?;
            }
            close(thread, root)?;
        }
        Ok(())
    });
}
