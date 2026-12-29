use super::{
    SdkServerOwner, allocate_pointer_arena, publish_ready, register_managed_port, start_process,
};
use crate::{
    application::arp::ArpRegistry,
    system::{prepo::PlayReportSink, registrations},
};
use jinnxd_kernel::{
    ProcessRegistry,
    service_host::{HostedServer, HostedShutdownError, SmClient},
};
use std::sync::{Arc, Mutex};

/// Hosts PREPO's six ports with a fresh report service per accepted session.
/// The shared ARP registry retains its own startup event and lifetime.
pub fn start_prepo(
    processes: &Arc<Mutex<ProcessRegistry>>,
    arp: Arc<ArpRegistry>,
    sink: PlayReportSink,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(
        processes,
        b"Prepo",
        move |process, id, mut thread, ready| {
            let mut sm = SmClient::new();
            sm.initialize(&mut thread)?;
            let pointer_address = allocate_pointer_arena(&mut thread, 0x80, 72)?;
            let (options, ports) = registrations::prepo_registrations(pointer_address, arp, sink);
            let server = HostedServer::new(&process, id, options)
                .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
            let thread = Arc::new(Mutex::new(thread));
            let sm = Arc::new(Mutex::new(sm));
            for (name, maximum, factory) in ports {
                register_managed_port(&server, &thread, &sm, name, maximum, factory)?;
            }
            publish_ready(&ready, &server)?;
            server.run_horizon(&mut thread.lock().unwrap())?;
            // The native registry has no separate lazy ARP IPC client to dispose.
            server.shutdown()?;
            sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
            thread.lock().unwrap().finish()?;
            Ok(())
        },
    )
}

/// Hosts the temperature stub and its session objects in a dedicated
/// SDK process. Its zero-sized pointer arena requires no heap allocation.
pub fn start_temperature(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(processes, b"Ts", move |process, id, mut thread, ready| {
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let (options, ports) = registrations::ts_registrations(0);
        let server = HostedServer::new(&process, id, options)
            .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
        let thread = Arc::new(Mutex::new(thread));
        let sm = Arc::new(Mutex::new(sm));
        for (name, maximum, factory) in ports {
            register_managed_port(&server, &thread, &sm, name, maximum, factory)?;
        }
        publish_ready(&ready, &server)?;
        server.run_horizon(&mut thread.lock().unwrap())?;
        server.shutdown()?;
        sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
        thread.lock().unwrap().finish()?;
        Ok(())
    })
}

pub fn start_log_manager(
    processes: &Arc<Mutex<ProcessRegistry>>,
    sink: crate::system::logging::LogSink,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Lm", move || {
        registrations::lm_registrations(0, sink)
    })
}

pub fn start_hshl(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Hshl", || registrations::hshl_registrations(0))
}
pub fn start_ins(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Ins", || registrations::ins_registrations(0))
}
pub fn start_ovln(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Ovln", || registrations::ovln_registrations(0))
}
pub fn start_psc(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Psc", || registrations::psc_registrations(0))
}
pub fn start_srepo(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Srepo", || {
        registrations::srepo_registrations(0)
    })
}
pub fn start_usb(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Usb", || registrations::usb_registrations(0))
}

pub(super) fn start_declared(
    processes: &Arc<Mutex<ProcessRegistry>>,
    name: &'static [u8],
    declarations: impl FnOnce() -> (
        jinnxd_kernel::service_host::HostedOptions,
        Vec<(
            jinnxd_ipc::sm::ServiceName,
            i32,
            jinnxd_kernel::service_host::SessionFactory,
        )>,
    ) + Send
    + 'static,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(processes, name, move |process, id, mut thread, ready| {
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let (mut options, ports) = declarations();
        if let jinnxd_kernel::service_host::ServiceStorage::Horizon {
            pointer_address,
            pointer_size,
            max_sessions,
        } = &mut options.storage
        {
            *pointer_address = if *pointer_size == 0 {
                0
            } else {
                allocate_pointer_arena(&mut thread, *pointer_size, *max_sessions)?
            };
        } else {
            unreachable!("system SDK declarations use Horizon storage")
        }
        let server = HostedServer::new(&process, id, options)
            .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
        let thread = Arc::new(Mutex::new(thread));
        let sm = Arc::new(Mutex::new(sm));
        for (name, maximum, factory) in ports {
            register_managed_port(&server, &thread, &sm, name, maximum, factory)?;
        }
        publish_ready(&ready, &server)?;
        server.run_horizon(&mut thread.lock().unwrap())?;
        server.shutdown()?;
        sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
        thread.lock().unwrap().finish()?;
        Ok(())
    })
}

pub fn start_wlan(
    processes: &Arc<Mutex<ProcessRegistry>>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_declared(processes, b"Wlan", || {
        crate::network::wlan::registrations(0)
    })
}
