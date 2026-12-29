//! SDK service processes with their own SM client and server lifetime.
use crate::{
    application::ngc::{NgcError, NgcService},
    filesystem::ContentAccess,
};
use jinnxd_ipc::{ServiceFault, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, PreparationOptions, Process, ProcessMemoryInput, ProcessRegistry, SvcCall,
    ThreadId,
    service_host::{
        HostedOptions, HostedRunError, HostedServer, HostedShutdownError, ServiceStorage,
        SessionFactory, SmClient, SmClientError,
    },
};
use std::sync::{Arc, Mutex, Weak, mpsc::Sender};

mod application;
mod display;
pub use display::{start_backlight, start_clock_requests};
mod audio;
pub use audio::{AudioSettings, AudioUserRoots, start_audio, start_audio_user};
mod bcat;
mod opus;
pub use bcat::start_bcat;
pub use opus::start_hwopus;
mod system;
pub use application::{start_arp, start_friends};
pub use system::{
    start_hshl, start_ins, start_log_manager, start_ovln, start_prepo, start_psc, start_srepo,
    start_temperature, start_usb, start_wlan,
};

pub struct SdkServerOwner {
    server: Arc<HostedServer>,
    process_id: u64,
    processes: Weak<Mutex<ProcessRegistry>>,
    guest: Option<Weak<Process>>,
}
impl SdkServerOwner {
    pub fn server(&self) -> Arc<HostedServer> {
        self.server.clone()
    }
    pub fn shutdown(&self) -> Result<(), HostedShutdownError> {
        let processes = self.processes.upgrade().ok_or_else(|| {
            HostedShutdownError::Thread(jinnxd_kernel::HostedThreadError::Terminated)
        })?;
        self.server.request_stop_processing();
        if let Some(process) = self.guest.as_ref().and_then(Weak::upgrade) {
            process.request_execution_stop();
        }
        callback_result(&processes, self.process_id)
    }
}

/// Selects the dictionary after SM, then hosts one Ngc object
/// shared by four SDK sessions in a dedicated receiving process.
pub fn start_ngc(
    processes: &Arc<Mutex<ProcessRegistry>>,
    content: Arc<ContentAccess>,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    start_process(processes, b"Ngc", move |process, id, mut thread, ready| {
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let service = Arc::new(
            NgcService::from_content(content).map_err(|error| match error {
                NgcError::Host(fault) => HostedRunError::Service(fault),
                NgcError::Result(code) => HostedRunError::Service(ServiceFault::Host(code)),
            })?,
        );
        let server = HostedServer::new(
            &process,
            id,
            HostedOptions {
                storage: ServiceStorage::Horizon {
                    pointer_address: 0,
                    pointer_size: 0,
                    max_sessions: 4,
                },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
        let thread = Arc::new(Mutex::new(thread));
        let sm = Arc::new(Mutex::new(sm));
        let factory_service = service.clone();
        register_managed_port(
            &server,
            &thread,
            &sm,
            ServiceName(*b"ngc:u\0\0\0"),
            4,
            Arc::new(move || factory_service.clone()),
        )?;
        ready.send(server.clone()).map_err(|_| {
            ServiceFault::Native(Box::new(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "SDK startup receiver closed",
            )))
        })?;
        server.run_horizon(&mut thread.lock().unwrap())?;
        // Ngc shuts down the manager before its dictionary mount and SM client.
        server.shutdown()?;
        drop(service);
        sm.lock().unwrap().close(&mut thread.lock().unwrap())?;
        thread.lock().unwrap().finish()?;
        Ok(())
    })
}

fn start_process(
    processes: &Arc<Mutex<ProcessRegistry>>,
    name: &'static [u8],
    run: impl FnOnce(
        Arc<Process>,
        ThreadId,
        HostedThread,
        Sender<Arc<HostedServer>>,
    ) -> Result<(), HostedRunError>
    + Send
    + 'static,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    let input = ProcessMemoryInput::hosted_service(name, PreparationOptions::default())
        .map_err(jinnxd_kernel::ProcessError::from)?;
    start_process_input(processes, name, input, |_| Ok(()), run)
}
pub(crate) fn start_process_input(
    processes: &Arc<Mutex<ProcessRegistry>>,
    name: &'static [u8],
    input: ProcessMemoryInput,
    initialize: impl FnOnce(&Arc<Process>) -> Result<(), HostedShutdownError>,
    run: impl FnOnce(
        Arc<Process>,
        ThreadId,
        HostedThread,
        Sender<Arc<HostedServer>>,
    ) -> Result<(), HostedRunError>
    + Send
    + 'static,
) -> Result<Arc<SdkServerOwner>, HostedShutdownError> {
    let process = processes.lock().unwrap().create_hosted(input)?;
    if let Err(error) = initialize(&process) {
        retire_unstarted(processes, process.identity().id)?;
        return Err(error);
    }
    let guest = process.cpu_engine().map(|_| Arc::downgrade(&process));
    let (id, process_id) = {
        if let Err(error) = process.start_hosted() {
            retire_unstarted(processes, process.identity().id)?;
            return Err(error.into());
        }
        (process.main_thread_id(), process.identity().id)
    };
    let (ready, receiving) = std::sync::mpsc::channel();
    let spawned = jinnxd_kernel::spawn_hosted_callback(
        processes,
        process_id,
        String::from_utf8_lossy(name).into_owned(),
        move || {
            let Some(thread) = HostedThread::attach_for_callback(process.clone(), id)
                .map_err(jinnxd_kernel::HostedThreadError::from)?
            else {
                return Ok(());
            };
            let _caller = thread.enter_callback();
            run(process, id, thread, ready)
        },
    );
    if let Err(error) = spawned {
        retire_unstarted(processes, process_id)?;
        return Err(error.into());
    }
    let server = match receiving.recv() {
        Ok(server) => server,
        Err(_) => {
            callback_result(processes, process_id)?;
            return Err(ServiceFault::Native(Box::new(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "SDK callback returned before startup",
            )))
            .into());
        }
    };
    Ok(Arc::new(SdkServerOwner {
        server,
        process_id,
        processes: Arc::downgrade(processes),
        guest,
    }))
}
fn retire_unstarted(
    processes: &Arc<Mutex<ProcessRegistry>>,
    process_id: u64,
) -> Result<(), HostedShutdownError> {
    let owner = processes
        .lock()
        .unwrap()
        .remove_hosted_without_callback(process_id)?;
    owner.shutdown()?;
    Ok(())
}

// These SDK initialization call sites ignore returned registration Results;
// failures in the native SM caller escape before readiness is published.
fn register_managed_port(
    server: &Arc<HostedServer>,
    thread: &Arc<Mutex<HostedThread>>,
    sm: &Arc<Mutex<SmClient>>,
    name: ServiceName,
    max_sessions: i32,
    factory: SessionFactory,
) -> Result<(), HostedRunError> {
    let registration =
        sm.lock()
            .unwrap()
            .register_service(&mut thread.lock().unwrap(), name, max_sessions, false);
    match registration {
        Ok(port) => {
            let unregister_sm = sm.clone();
            let unregister_thread = thread.clone();
            server
                .register_managed_port(
                    port,
                    name,
                    factory,
                    Arc::new(move |name| {
                        unregister_sm
                            .lock()
                            .unwrap()
                            .unregister_service(&mut unregister_thread.lock().unwrap(), name)
                            .map(|()| 0)
                    }),
                )
                .map_err(jinnxd_kernel::HostedThreadError::Kernel)?;
            Ok(())
        }
        Err(SmClientError::Result(_)) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn allocate_pointer_arena(
    thread: &mut HostedThread,
    pointer_size: u16,
    max_sessions: usize,
) -> Result<u64, HostedRunError> {
    // Managers without deferred messages allocate the pointer arena first.
    // The heap allocation expands to a 2 MiB boundary.
    let size = (u64::from(pointer_size) * max_sessions as u64).next_multiple_of(0x200000);
    let heap = thread.call(SvcCall::SetHeapSize { size })?;
    abort_result(heap.result)?;
    Ok(heap.outputs[0])
}
fn abort_result(result: u64) -> Result<(), ServiceFault> {
    if result == 0 {
        Ok(())
    } else {
        Err(ServiceFault::Host(result as u32))
    }
}
pub(crate) fn publish_ready(
    ready: &Sender<Arc<HostedServer>>,
    server: &Arc<HostedServer>,
) -> Result<(), ServiceFault> {
    ready.send(server.clone()).map_err(|_| {
        ServiceFault::Native(Box::new(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "SDK startup receiver closed",
        )))
    })
}

fn callback_result(
    processes: &Arc<Mutex<ProcessRegistry>>,
    process_id: u64,
) -> Result<(), HostedShutdownError> {
    jinnxd_kernel::join_hosted_callback(processes, process_id)?;
    let result = processes
        .lock()
        .unwrap()
        .take_hosted_callback_result(process_id)
        .ok_or(HostedShutdownError::CallbackResultTaken { process_id })?;
    match result {
        Ok(Ok(())) => Ok(()),
        result => Err(HostedShutdownError::Callback {
            process_id,
            result: Box::new(result),
        }),
    }
}
