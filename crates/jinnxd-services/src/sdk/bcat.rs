use super::*;
use crate::network::bcat::BcatServices;

pub fn start_bcat(
    processes: &Arc<Mutex<ProcessRegistry>>,
    services: Arc<BcatServices>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(processes, b"Bcat", move |process, id, mut thread, ready| {
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let pointer_address = allocate_pointer_arena(&mut thread, 0x400, 32)?;
        let server = HostedServer::new(
            &process,
            id,
            HostedOptions {
                storage: ServiceStorage::Horizon {
                    pointer_address,
                    pointer_size: 0x400,
                    max_sessions: 32,
                },
                domain_entries: 64,
                max_domains: 64,
                ignore_missing: false,
            },
        )
        .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
        let thread = Arc::new(Mutex::new(thread));
        let sm = Arc::new(Mutex::new(sm));
        for (name, others) in [
            (ServiceName(*b"bcat:a\0\0"), true),
            (ServiceName(*b"bcat:m\0\0"), true),
            (ServiceName(*b"bcat:u\0\0"), false),
            (ServiceName(*b"bcat:s\0\0"), true),
        ] {
            let services = services.clone();
            register_managed_port(
                &server,
                &thread,
                &sm,
                name,
                8,
                Arc::new(move || services.creator(others)),
            )?;
        }
        publish_ready(&ready, &server)?;
        server.run_horizon(&mut thread.lock().unwrap())?;
        server.shutdown()?;
        sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
        thread.lock().unwrap().finish()?;
        Ok(())
    })
}
