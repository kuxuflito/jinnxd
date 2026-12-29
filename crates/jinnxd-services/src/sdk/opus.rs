use super::{
    SdkServerOwner, allocate_pointer_arena, publish_ready, register_managed_port, start_process,
};
use crate::audio::opus::OpusManager;
use jinnxd_content::GuestTarget;
use jinnxd_ipc::sm::ServiceName;
use jinnxd_kernel::{
    ProcessRegistry,
    service_host::{HostedOptions, HostedServer, HostedShutdownError, ServiceStorage, SmClient},
};
use std::sync::{Arc, Mutex};

/// Hosts hwopus in a receiving process with a pointer arena and domain limits.
pub fn start_hwopus(
    processes: &Arc<Mutex<ProcessRegistry>>,
    target: GuestTarget,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(
        processes,
        b"Hwopus",
        move |process, id, mut thread, ready| {
            let mut sm = SmClient::new();
            sm.initialize(&mut thread)?;
            let pointer_address = allocate_pointer_arena(&mut thread, 0x1000, 25)?;
            let server = HostedServer::new(
                &process,
                id,
                HostedOptions {
                    storage: ServiceStorage::Horizon {
                        pointer_address,
                        pointer_size: 0x1000,
                        max_sessions: 25,
                    },
                    max_domains: 8,
                    domain_entries: 256,
                    ignore_missing: false,
                },
            )
            .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
            let manager = Arc::new(OpusManager::new(server.clone(), target));
            let thread = Arc::new(Mutex::new(thread));
            let sm = Arc::new(Mutex::new(sm));
            register_managed_port(
                &server,
                &thread,
                &sm,
                ServiceName(*b"hwopus\0\0"),
                25,
                Arc::new(move || manager.clone()),
            )?;
            publish_ready(&ready, &server)?;
            server.run_horizon(&mut thread.lock().unwrap())?;
            server.shutdown()?;
            sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
            thread.lock().unwrap().finish()?;
            Ok(())
        },
    )
}
