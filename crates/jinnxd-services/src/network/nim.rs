//! Network installation and shop-access services.
use crate::filesystem::LoadedPrograms;
use jinnxd_ipc::{
    CommandSpec, Protocol, PublishedObject, RequestContext, Service, ServiceFault, ServiceReply,
    sm::ServiceName,
};
use jinnxd_kernel::{
    ReadableEvent,
    service_host::{HostedService, SmServiceFactory},
};
use std::sync::{Arc, Mutex};

pub fn hle_factories(programs: Arc<LoadedPrograms>) -> Vec<(ServiceName, SmServiceFactory)> {
    ["nim", "nim:eca", "nim:ecas", "nim:shp"]
        .into_iter()
        .map(|name| {
            let programs = programs.clone();
            let shop = name == "nim:eca";
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                Arc::new(move |_: &RequestContext<'_>| {
                    Ok(HostedService {
                        object: if shop {
                            Arc::new(ShopAccessService {
                                programs: programs.clone(),
                            })
                        } else {
                            Arc::new(EmptyService)
                        },
                        server: None,
                    })
                }) as SmServiceFactory,
            )
        })
        .collect()
}
struct EmptyService;
impl Service for EmptyService {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!()
    }
}
struct ShopAccessService {
    programs: Arc<LoadedPrograms>,
}
impl ShopAccessService {
    fn dispatch_inner(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            0 | 5 => {
                let handle = c.message.copy_handles().next().ok_or_else(|| {
                    ServiceFault::Native(Box::new(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "missing copied handle",
                    )))
                })?;
                crate::receiving_host(c.host)?.close_handle(handle)?;
                if c.command_id == 0 {
                    crate::stub!(class "ServiceNim", "CreateServerInterface");
                }
                Ok(ServiceReply {
                    objects: vec![Some(Arc::new(ShopServer))],
                    ..Default::default()
                })
            }
            4 => {
                let host = crate::receiving_host(c.host)?;
                let pid = c.message.pid().unwrap_or_else(|| host.process_id());
                self.programs.get(pid).ok_or_else(|| {
                    ServiceFault::Native(Box::new(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "application launch metadata unavailable",
                    )))
                })?;
                // Launch metadata reports built-in system storage.
                Ok(ServiceReply {
                    data: vec![0],
                    ..Default::default()
                })
            }
            _ => unreachable!(),
        }
    }
}
impl Service for ShopAccessService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0 | 4 | 5)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.dispatch_inner(c).unwrap_or_else(crate::fault_reply)
    }
}
struct ShopServer;
impl Service for ShopServer {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let (readable, _) = match crate::receiving_event_pair(c.host) {
            Ok(pair) => pair,
            Err(fault) => return crate::fault_reply(fault),
        };
        crate::stub!(class "ServiceNim", "CreateAccessorInterface");
        ServiceReply {
            objects: vec![Some(Arc::new(ShopAccessor {
                readable,
                event_handle: Mutex::new(0),
            }))],
            ..Default::default()
        }
    }
}
struct ShopAccessor {
    readable: ReadableEvent,
    event_handle: Mutex<u32>,
}
impl ShopAccessor {
    fn create_async(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let object = c.publish_hle_object(Arc::new(EmptyService))?;
        let mut event_handle = self.event_handle.lock().unwrap();
        if *event_handle == 0 {
            *event_handle = crate::receiving_host(c.host)?
                .export_readable_event(&self.readable)
                .map_err(|_| {
                    ServiceFault::Native(Box::new(std::io::Error::other(
                        "service handle allocation failed",
                    )))
                })?;
        }
        crate::stub!(class "ServiceNim", "CreateAsyncInterface");
        // The copied session descriptor replaces the moved descriptor. Its handle
        // stays owned by the receiver; a domain ID uses the separate object list.
        Ok(ServiceReply {
            copy_handles: vec![*event_handle],
            published_domain_objects: match object {
                PublishedObject::Domain(id) => vec![id],
                PublishedObject::Session(_) => Vec::new(),
            },
            ..Default::default()
        })
    }
}
impl Service for ShopAccessor {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match self.create_async(c) {
            Ok(reply) => reply,
            Err(fault) => ServiceReply {
                fault: Some(fault),
                ..Default::default()
            },
        }
    }
}
