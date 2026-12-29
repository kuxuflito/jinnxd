use super::{
    FsServices, LocationResolverManager, RandomService, SplService,
    process_services::{ProcessServices, SERVICE_NAMES},
};
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceObject, ServiceReply,
    sm::{ServiceName, SmHostFault},
};
use jinnxd_kernel::service_host::{HostedServer, HostedService, SmServiceFactory};
use std::sync::Arc;

pub fn hle_factories(
    filesystem: Arc<FsServices>,
    fs_server: Arc<HostedServer>,
    spl: Arc<SplService>,
    processes: Arc<ProcessServices>,
) -> Vec<(ServiceName, SmServiceFactory)> {
    let proxy_owner = filesystem.clone();
    let proxy: SmServiceFactory = Arc::new(move |_| {
        // Each lookup captures the application client after launch.
        let object = proxy_owner.proxy().map_err(|fault| match fault {
            ServiceFault::Native(error) => SmHostFault::Native(error),
            _ => unreachable!("filesystem proxy creation only reports native failures"),
        })?;
        Ok(HostedService {
            object,
            server: Some(fs_server.clone()),
        })
    });
    let mut factories = vec![(name("fsp-srv"), proxy)];
    for service in ["fsp-ldr", "fsp-pr", "es", "ncm"] {
        factories.push((name(service), common(|| Arc::new(EmptyService))));
    }
    factories.push((name("csrng"), common(|| Arc::new(RandomService::new()))));
    factories.push((
        name("lr"),
        common(move || Arc::new(LocationResolverManager::new(filesystem.content_access()))),
    ));
    for service in ["spl:", "spl:es", "spl:fs", "spl:manu", "spl:mig", "spl:ssl"] {
        let spl = spl.clone();
        factories.push((name(service), common(move || spl.clone())));
    }
    for &service in SERVICE_NAMES {
        let processes = processes.clone();
        factories.push((
            name(service),
            common(move || processes.service(service).unwrap()),
        ));
    }
    factories
}

fn name(service: &str) -> ServiceName {
    ServiceName::decode(service.as_bytes()).unwrap()
}
fn common(make: impl Fn() -> ServiceObject + Send + Sync + 'static) -> SmServiceFactory {
    Arc::new(move |_| {
        Ok(HostedService {
            object: make(),
            server: None,
        })
    })
}
struct EmptyService;
impl Service for EmptyService {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!("empty service has no handlers")
    }
}
