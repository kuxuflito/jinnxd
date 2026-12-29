use super::{Process, ProcessError, ProcessHalt, ProcessStatus};
use jinnxd_cpu::guest::SystemRegisterSource;
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

/// Set once the GPU thread has initialized the shader cache; a guest thread
/// waits for it before it runs guest code.
#[derive(Default)]
pub struct GpuReady {
    ready: Mutex<bool>,
    changed: Condvar,
}
impl GpuReady {
    pub fn set(&self) {
        *self.ready.lock().unwrap_or_else(|error| error.into_inner()) = true;
        self.changed.notify_all();
    }
    /// Waits until the GPU is ready. A thread whose process stops returns
    /// without the GPU, which then never runs its guest code.
    pub(crate) fn wait(&self, stopping: impl Fn() -> bool) {
        let mut ready = self.ready.lock().unwrap_or_else(|error| error.into_inner());
        while !*ready && !stopping() {
            ready = self
                .changed
                .wait_timeout(ready, Duration::from_millis(10))
                .unwrap_or_else(|error| error.into_inner())
                .0;
        }
    }
}

#[derive(Clone)]
pub enum ProcessNotification {
    InvalidAccess {
        snapshot: Arc<super::CpuFaultSnapshot>,
        memory: crate::RetainedProcessMemory,
    },
    DebugOutput {
        process_id: u64,
        text: String,
    },
    Halted {
        process_id: u64,
        halt: Arc<ProcessHalt>,
    },
    Exited {
        process_id: u64,
    },
}

/// Installed before Start; native threads retain these inputs through their tail.
pub struct ProcessExecutionEnvironment {
    pub system: Arc<dyn SystemRegisterSource + Send + Sync>,
    pub stop: Arc<AtomicBool>,
    pub notify: Option<Arc<dyn Fn(ProcessNotification) + Send + Sync>>,
    /// The GPU this process renders through, when it has one.
    pub gpu_ready: Option<Arc<GpuReady>>,
}
impl Process {
    pub fn configure_execution(
        &self,
        environment: ProcessExecutionEnvironment,
        defer_initial_admission: bool,
    ) -> Result<(), ProcessError> {
        let _admission = self.identity.lifecycle.lock().unwrap();
        if self.status() != ProcessStatus::Created || self.start_claimed.load(Ordering::Acquire) {
            return Err(crate::KernelError::InvalidState.into());
        }
        *self.environment.lock().unwrap() = Arc::new(environment);
        self.admission_open
            .store(!defer_initial_admission, Ordering::Release);
        Ok(())
    }
    pub fn request_execution_stop(&self) {
        self.stop_execution();
    }
    pub fn open_execution_admission(&self) {
        if self.execution_stopping() {
            return;
        }
        self.admission_open.store(true, Ordering::Release);
        let slots: Vec<_> = self
            .native_threads
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        for slot in slots {
            slot.identity.scheduling.make_ready();
        }
        self.scheduler.notify_idle_cores();
    }
    pub fn set_execution_paused(&self, paused: bool) -> Result<(), ProcessError> {
        let slots;
        let mut scheduler = self.scheduler.lock().unwrap();
        self.identity.paused.store(paused, Ordering::Release);
        slots = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>();
        for slot in &slots {
            let id = slot.identity.id;
            if scheduler
                .thread(id)
                .is_ok_and(|thread| thread.status != crate::ThreadStatus::Exited)
            {
                if paused {
                    scheduler.suspend(id, crate::PauseReason::Process)?;
                } else {
                    scheduler.resume(id, crate::PauseReason::Process)?;
                }
                slot.identity.control.request_interrupt();
            }
        }
        drop(scheduler);
        self.identity.event.notify();
        Ok(())
    }
    pub fn execution_quiescent(&self) -> bool {
        let slots: Vec<_> = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        slots.iter().all(|slot| {
            slot.identity.scheduling.is_halted()
                && (slot.hosted.load(Ordering::Acquire) || !slot.identity.scheduling.is_owned())
        })
    }
    pub fn wait_execution_quiescent(&self) -> Result<(), ProcessError> {
        let parker = Arc::new(crate::wake::Parker::default());
        let _observation = self.identity.event.watch(&parker);
        loop {
            let token = parker.token();
            if self.execution_stopping() {
                return Err(crate::KernelError::ThreadTerminating.into());
            }
            if !self.identity.paused.load(Ordering::Acquire) {
                return Err(crate::KernelError::InvalidState.into());
            }
            if self.execution_quiescent() {
                return Ok(());
            }
            parker.wait_after(token);
        }
    }
    pub(crate) fn execution_stopping(&self) -> bool {
        self.execution_stop.load(Ordering::Acquire)
            || super::current::stop_requested(self).unwrap_or_else(|| {
                self.environment
                    .lock()
                    .unwrap()
                    .stop
                    .load(Ordering::Acquire)
            })
    }
    pub(crate) fn publish_debug_output(&self, text: String) {
        let endpoint = self.environment.lock().unwrap().notify.clone();
        if let Some(endpoint) = endpoint {
            endpoint(ProcessNotification::DebugOutput {
                process_id: self.identity.id,
                text,
            });
        } else {
            log::warn!(target: "KernelSvc", "OutputDebugString: {text}");
        }
    }
    pub(crate) fn notify_execution(&self, notification: ProcessNotification) {
        let endpoint = self.environment.lock().unwrap().notify.clone();
        if let Some(endpoint) = endpoint {
            endpoint(notification);
        }
    }
}
