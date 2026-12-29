//! Network-clock availability tasks expose completion events without setting the clock.
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply, sm::ServiceName,
};
use jinnxd_kernel::{
    ReadableEvent, WritableEvent,
    service_host::{HostedService, SmServiceFactory},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

pub fn hle_factories(internet: Arc<AtomicBool>) -> Vec<(ServiceName, SmServiceFactory)> {
    vec![(
        ServiceName(*b"ntc\0\0\0\0\0"),
        Arc::new(move |_| {
            Ok(HostedService {
                object: Arc::new(NetworkClockService::new(internet.clone())),
                server: None,
            })
        }),
    )]
}

pub struct NetworkClockService {
    internet: Arc<AtomicBool>,
}
impl NetworkClockService {
    pub fn new(internet: Arc<AtomicBool>) -> Self {
        Self { internet }
    }
}
impl Service for NetworkClockService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        if c.data.len() < 8 {
            return ServiceReply {
                fault: Some(ServiceFault::Native(Box::new(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "request ended early",
                )))),
                ..Default::default()
            };
        }
        let (readable, writable) = match crate::receiving_event_pair(c.host) {
            Ok(pair) => pair,
            Err(fault) => return crate::fault_reply(fault),
        };
        let unknown = u64::from_le_bytes(c.data[..8].try_into().unwrap());
        crate::stub!(class "ServiceNtc", "CreateAsyncInterface", "unknown" = unknown);
        ServiceReply {
            objects: vec![Some(Arc::new(NetworkClockTask {
                internet: self.internet.clone(),
                readable,
                writable,
                result: AtomicU32::new(0),
            }))],
            ..Default::default()
        }
    }
}
struct NetworkClockTask {
    internet: Arc<AtomicBool>,
    readable: ReadableEvent,
    writable: WritableEvent,
    result: AtomicU32,
}
impl Service for NetworkClockTask {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 3).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        match c.command_id {
            0 => {
                if !self.internet.load(Ordering::SeqCst) {
                    reply.result = (1000 << 9) | 116;
                } else {
                    self.writable.signal();
                    crate::stub!(class "ServiceNtc", "StartTask");
                }
            }
            1 => {
                match crate::receiving_host(c.host).and_then(|host| {
                    host.export_readable_event(&self.readable).map_err(|_| {
                        ServiceFault::Native(Box::new(std::io::Error::other(
                            "service handle allocation failed",
                        )))
                    })
                }) {
                    Ok(handle) => reply.copy_handles.push(handle),
                    Err(fault) => reply.fault = Some(fault),
                }
            }
            2 => reply.result = self.result.load(Ordering::SeqCst),
            3 => {
                self.writable.signal();
                self.result.store((1003 << 9) | 116, Ordering::SeqCst);
                crate::stub!(class "ServiceNtc", "Cancel");
            }
            _ => unreachable!(),
        }
        reply
    }
}
