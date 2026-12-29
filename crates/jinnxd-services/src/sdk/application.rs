use super::{
    SdkServerOwner, abort_result, allocate_pointer_arena, publish_ready, register_managed_port,
    start_process,
};
use crate::application::{
    AccountStore,
    arp::{ArpRegistry, ReaderService, WriterService},
    chat::ChatService,
    friends::{FriendsCreator, NotificationHub},
    streamplay::StreamPlayService,
};
use jinnxd_content::GuestTarget;
use jinnxd_ipc::sm::ServiceName;
use jinnxd_kernel::{
    ProcessRegistry, SvcCall,
    service_host::{HostedOptions, HostedServer, HostedShutdownError, ServiceStorage, SmClient},
};
use std::sync::{Arc, Mutex};

/// Hosts ARP's shared reader/writer and binds its startup event to the actual
/// receiving process. The registry also serves native metadata consumers.
pub fn start_arp(
    processes: &Arc<Mutex<ProcessRegistry>>,
    registry: Arc<ArpRegistry>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(processes, b"Arp", move |process, id, mut thread, ready| {
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let pointer_address = allocate_pointer_arena(&mut thread, 0x1000, 24)?;
        let server = HostedServer::new(
            &process,
            id,
            HostedOptions {
                storage: ServiceStorage::Horizon {
                    pointer_address,
                    pointer_size: 0x1000,
                    max_sessions: 24,
                },
                domain_entries: 32,
                max_domains: 24,
                ignore_missing: false,
            },
        )
        .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
        let event = thread.call(SvcCall::CreateEvent {})?;
        abort_result(event.result)?;
        registry.initialize_event(&server, event.outputs[0] as u32, event.outputs[1] as u32)?;
        let reader = Arc::new(ReaderService::new(registry.clone()));
        let writer = Arc::new(WriterService::new(registry.clone()));
        let thread = Arc::new(Mutex::new(thread));
        let sm = Arc::new(Mutex::new(sm));
        register_managed_port(
            &server,
            &thread,
            &sm,
            ServiceName(*b"arp:r\0\0\0"),
            16,
            Arc::new(move || reader.clone()),
        )?;
        register_managed_port(
            &server,
            &thread,
            &sm,
            ServiceName(*b"arp:w\0\0\0"),
            8,
            Arc::new(move || writer.clone()),
        )?;
        publish_ready(&ready, &server)?;
        server.run_horizon(&mut thread.lock().unwrap())?;
        // ARP releases its event before the server's ports and sessions.
        registry.shutdown();
        server.shutdown()?;
        sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
        thread.lock().unwrap().finish()?;
        Ok(())
    })
}

/// Each accepted Friends session owns a creator while the five ports share
/// the emulator account store and one notification registry. For a Switch 2
/// `target` the process also hosts GameChat's `chat:u` and StreamPlay's
/// `stpl:u`.
pub fn start_friends(
    processes: &Arc<Mutex<ProcessRegistry>>,
    accounts: Arc<AccountStore>,
    target: GuestTarget,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(
        processes,
        b"Friends",
        move |process, id, mut thread, ready| {
            let mut sm = SmClient::new();
            sm.initialize(&mut thread)?;
            let pointer_address = allocate_pointer_arena(&mut thread, 0xa00, 40)?;
            let server = HostedServer::new(
                &process,
                id,
                HostedOptions {
                    storage: ServiceStorage::Horizon {
                        pointer_address,
                        pointer_size: 0xa00,
                        max_sessions: 40,
                    },
                    domain_entries: 16,
                    max_domains: 64,
                    ignore_missing: false,
                },
            )
            .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
            let hub = Arc::new(NotificationHub::default());
            let thread = Arc::new(Mutex::new(thread));
            let sm = Arc::new(Mutex::new(sm));
            for (name, permission) in [
                (ServiceName(*b"friend:a"), u32::MAX),
                (ServiceName(*b"friend:u"), 1),
                (ServiceName(*b"friend:v"), 3),
                (ServiceName(*b"friend:m"), 7),
                (ServiceName(*b"friend:s"), 9),
            ] {
                let accounts = accounts.clone();
                let hub = hub.clone();
                register_managed_port(
                    &server,
                    &thread,
                    &sm,
                    name,
                    8,
                    Arc::new(move || {
                        Arc::new(FriendsCreator::new(
                            accounts.clone(),
                            hub.clone(),
                            permission,
                        ))
                    }),
                )?;
            }
            if target == GuestTarget::Nx2 {
                register_managed_port(
                    &server,
                    &thread,
                    &sm,
                    ServiceName(*b"chat:u\0\0"),
                    8,
                    Arc::new(|| Arc::new(ChatService)),
                )?;
                register_managed_port(
                    &server,
                    &thread,
                    &sm,
                    ServiceName(*b"stpl:u\0\0"),
                    8,
                    Arc::new(|| Arc::new(StreamPlayService)),
                )?;
            }
            publish_ready(&ready, &server)?;
            server.run_horizon(&mut thread.lock().unwrap())?;
            server.shutdown()?;
            sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
            thread.lock().unwrap().finish()?;
            Ok(())
        },
    )
}
