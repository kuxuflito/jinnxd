//! Network roots that expose no command handlers.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply, sm::ServiceName};
use jinnxd_kernel::service_host::{HostedService, SmServiceFactory};
use std::sync::Arc;

struct EmptyService;
impl Service for EmptyService {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!("empty service has no handlers")
    }
}
pub fn empty_hle_factories() -> Vec<(ServiceName, SmServiceFactory)> {
    ["bsdcfg", "ethc:c", "ethc:i"]
        .into_iter()
        .map(|name| {
            let factory: SmServiceFactory = Arc::new(|_| {
                Ok(HostedService {
                    object: Arc::new(EmptyService),
                    server: None,
                })
            });
            (ServiceName::decode(name.as_bytes()).unwrap(), factory)
        })
        .collect()
}
