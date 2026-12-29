//! LP2P creators and their stub network/monitor command surface.
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply, sm::ServiceName,
};
use jinnxd_kernel::{
    ReadableEvent, event_pair,
    service_host::{HostedService, SmServiceFactory},
};
use std::sync::Arc;

pub fn hle_factories() -> Vec<(ServiceName, SmServiceFactory)> {
    ["lp2p:app", "lp2p:sys"]
        .into_iter()
        .map(|name| {
            let factory: SmServiceFactory = Arc::new(|_| {
                Ok(HostedService {
                    object: Arc::new(Creator),
                    server: None,
                })
            });
            (ServiceName::decode(name.as_bytes()).unwrap(), factory)
        })
        .collect()
}

pub struct Creator;
impl Service for Creator {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 8)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let object: jinnxd_ipc::ServiceObject = match context.command_id {
            0 => Arc::new(NetworkService),
            8 => {
                let host = match crate::receiving_host(context.host) {
                    Ok(host) => host,
                    Err(fault) => return crate::fault_reply(fault),
                };
                Arc::new(Monitor::new(&host.scheduler_wake()))
            }
            _ => unreachable!(),
        };
        ServiceReply {
            objects: vec![Some(object)],
            ..Default::default()
        }
    }
}
struct NetworkService;
impl Service for NetworkService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 768 | 776 | 1536 | 1544))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        match context.command_id {
            768 => crate::stub!(class "ServiceLdn", "CreateGroup"),
            776 => crate::stub!(class "ServiceLdn", "DestroyGroup"),
            1536 => crate::stub!(class "ServiceLdn", "SendToOtherGroup"),
            1544 => crate::stub!(class "ServiceLdn", "RecvFromOtherGroup"),
            _ => {}
        }
        ServiceReply {
            data: if context.command_id == 0 {
                0i32.to_le_bytes().to_vec()
            } else {
                Vec::new()
            },
            ..Default::default()
        }
    }
}
struct Monitor {
    state_change: ReadableEvent,
    join: ReadableEvent,
}
impl Monitor {
    fn new(wake: &jinnxd_kernel::SchedulerWake) -> Self {
        Self {
            state_change: event_pair(wake).0,
            join: event_pair(wake).0,
        }
    }
}
impl Service for Monitor {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 256 | 288 | 296 | 312 | 328))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        match context.command_id {
            0 => reply.data = 0i32.to_le_bytes().to_vec(),
            256 | 328 => {
                let event = if context.command_id == 256 {
                    &self.state_change
                } else {
                    &self.join
                };
                // Each attachment allocates another receiving-process handle. The
                // handles remain in the receiving process after the monitor session closes.
                match crate::receiving_host(context.host).and_then(|host| {
                    host.export_readable_event(event).map_err(|_| {
                        ServiceFault::Native(Box::new(std::io::Error::other(
                            "service handle allocation failed",
                        )))
                    })
                }) {
                    Ok(handle) => reply.copy_handles.push(handle),
                    Err(fault) => reply.fault = Some(fault),
                }
            }
            288 => crate::stub!(class "ServiceLdn", "GetGroupInfo"),
            296 => crate::stub!(class "ServiceLdn", "GetGroupInfo2"),
            312 => crate::stub!(class "ServiceLdn", "GetIpConfig"),
            _ => unreachable!(),
        }
        reply
    }
}
