use super::*;
use crate::{HostedThread, PreparationOptions, ProcessError, ProcessMemoryInput, ProcessRegistry};

/// The HLE server exists even when its ignored initialization or start result fails.
pub struct HleServerOwner {
    pub(super) startup: Arc<HleStartup>,
    pub(super) process: Option<Arc<Process>>,
    pub(super) server: Option<Arc<HostedServer>>,
    pub(super) registry: std::sync::Weak<Mutex<ProcessRegistry>>,
}
impl HleServerOwner {
    /// Startup can fail before the receiver publishes readiness.
    pub fn wait_ready(&self) -> Result<Arc<HostedServer>, ProcessError> {
        self.process.as_ref().ok_or(KernelError::InvalidState)?;
        let _registry = self.registry.upgrade().ok_or(KernelError::InvalidState)?;
        let mut readiness = self.startup.readiness.lock().unwrap();
        while *readiness == HleReadiness::Pending {
            readiness = self.startup.changed.wait(readiness).unwrap();
        }
        if *readiness == HleReadiness::Failed {
            return Err(KernelError::InvalidState.into());
        }
        self.server()
            .ok_or_else(|| KernelError::InvalidState.into())
    }
    pub fn process(&self) -> Option<Arc<Process>> {
        self.process.clone()
    }
    pub fn server(&self) -> Option<Arc<HostedServer>> {
        self.server.clone()
    }
    pub(super) fn wait_server(&self) -> Arc<HostedServer> {
        let mut readiness = self.startup.readiness.lock().unwrap();
        while *readiness != HleReadiness::Ready {
            readiness = self.startup.changed.wait(readiness).unwrap();
        }
        self.server.as_ref().unwrap().clone()
    }
    pub(super) fn shutdown_hle(&self) -> Result<(), ServiceFault> {
        // Shutdown ignores a server whose callback never recorded its own thread.
        if self.startup.callback_started.load(Ordering::Acquire)
            && let Some(server) = &self.server
        {
            if let Some(process) = &self.process {
                let pid = process.identity.id;
                let registry = self
                    .registry
                    .upgrade()
                    .ok_or(ServiceFault::Sm(jinnxd_ipc::sm::SmHostFault::MissingHost))?;
                crate::join_hosted_callback(&registry, pid)
                    .map_err(|error| ServiceFault::Native(Box::new(ProcessError::Kernel(error))))?;
            }
            server.shutdown_hle()?;
        }
        Ok(())
    }
}

struct HleStartupCompletion<'a>(&'a HleStartup);
impl Drop for HleStartupCompletion<'_> {
    fn drop(&mut self) {
        let mut readiness = self.0.readiness.lock().unwrap();
        if *readiness == HleReadiness::Pending {
            *readiness = HleReadiness::Failed;
            self.0.changed.notify_all();
        }
    }
}

pub struct HleSmStartup {
    pub registry: Arc<KernelSmRegistry>,
    pub create_common: CommonServerFactory,
}

/// Creates and publishes the real process before starting its native callback.
/// The caller joins the registry-owned callback outside registry/process guards.
pub fn start_hle(
    registry: &Arc<Mutex<ProcessRegistry>>,
    name: &[u8],
    options: HostedOptions,
    sm: Option<HleSmStartup>,
) -> Result<Arc<HleServerOwner>, ProcessError> {
    if !matches!(options.storage, ServiceStorage::Hle { sm_server } if sm_server == sm.is_some()) {
        return Err(KernelError::InvalidCombination.into());
    }
    let mut owner = HleServerOwner {
        startup: Arc::new(HleStartup::default()),
        process: None,
        server: None,
        registry: Arc::downgrade(registry),
    };
    let input = ProcessMemoryInput::hosted_service(name, PreparationOptions::default())?;
    let process = match registry.lock().unwrap().create_hosted(input) {
        Ok(process) => process,
        // The HLE server ignores the returned result of starting its process.
        Err(ProcessError::Kernel(_)) => return Ok(Arc::new(owner)),
        Err(error) => return Err(error),
    };
    owner.process = Some(process.clone());
    let (server, id, pid, named) = {
        match process.start_hosted() {
            Ok(()) => {}
            Err(ProcessError::Kernel(_)) => return Ok(Arc::new(owner)),
            Err(error) => return Err(error),
        }
        let id = process.main_thread_id();
        let server =
            HostedServer::new_with_startup(&process, id, options, Some(owner.startup.clone()))?;
        (
            server,
            id,
            process.identity.id,
            process.kernel.named_ports.clone(),
        )
    };
    owner.server = Some(server.clone());
    crate::spawn_hosted_callback(
        registry,
        pid,
        String::from_utf8_lossy(name).into_owned(),
        move || {
            let _completion = HleStartupCompletion(server.hle_startup.as_ref().unwrap());
            let Some(mut thread) = HostedThread::attach_for_callback(process, id)
                .map_err(crate::HostedThreadError::from)?
            else {
                return Ok(());
            };
            let _caller = thread.enter_callback();
            server
                .hle_startup
                .as_ref()
                .unwrap()
                .callback_started
                .store(true, Ordering::Release);
            if let Some(sm) = sm {
                SmKernelBackend::install_named_sm(&server, &named, sm.registry, sm.create_common)?;
            }
            server.run_hle(&mut thread)?;
            thread.finish()?;
            Ok(())
        },
    )?;
    Ok(Arc::new(owner))
}
