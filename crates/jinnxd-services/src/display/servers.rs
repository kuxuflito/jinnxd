use super::DisplayManager;
use jinnxd_ipc::sm::{ServiceName, SmHostFault};
use jinnxd_kernel::{
    ProcessError, ProcessRegistry,
    service_host::{
        HleServerOwner, HostedOptions, HostedService, KernelSmRegistry, ServiceStorage,
        SmServiceFactory, start_hle,
    },
};
use std::sync::{Arc, Mutex};

impl DisplayManager {
    /// Horizon gives each VI root its own receiving process. Child sessions stay
    /// on that receiver through the existing HLE object-export path.
    /// On failure, the process registry still owns any started callbacks; the
    /// startup caller must run its existing `shutdown_hosted` cleanup path.
    pub fn start_servers(
        self: &Arc<Self>,
        processes: &Arc<Mutex<ProcessRegistry>>,
        services: &KernelSmRegistry,
        ignore_missing: bool,
    ) -> Result<[Arc<HleServerOwner>; 3], ProcessError> {
        let start = |name| {
            start_hle(
                processes,
                name,
                HostedOptions {
                    storage: ServiceStorage::Hle { sm_server: false },
                    domain_entries: 0,
                    max_domains: 0,
                    ignore_missing,
                },
                None,
            )
        };
        let owners = [start(b"Vi:u")?, start(b"Vi:m")?, start(b"Vi:s")?];
        for ((name, kind), owner) in [("vi:u", 0), ("vi:m", 1), ("vi:s", 2)]
            .into_iter()
            .zip(&owners)
        {
            let manager = self.clone();
            let owner = owner.clone();
            let factory: SmServiceFactory = Arc::new(move |_| {
                Ok(HostedService {
                    object: manager.root(kind),
                    server: Some(owner.server().ok_or(SmHostFault::MissingHost)?),
                })
            });
            services.register_factory(ServiceName::decode(name.as_bytes()).unwrap(), factory)?;
        }
        Ok(owners)
    }
}
