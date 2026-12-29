use super::*;
use std::ops::Deref;

pub(super) struct NativeTeardown {
    pub(super) owner: Option<std::thread::ThreadId>,
    pub(super) finished: bool,
    pub(super) failure: Option<Arc<ProcessHalt>>,
}
impl NativeTeardown {
    pub(super) fn new() -> Self {
        Self {
            owner: None,
            finished: false,
            failure: None,
        }
    }
}

/// Host lifecycle ownership is separate from backing retained by guest threads.
pub struct ProcessExecutionOwner {
    process: Arc<Process>,
}
impl ProcessExecutionOwner {
    pub(super) fn new(process: Process) -> Self {
        let process = Arc::new(process);
        assert!(
            process
                .identity
                .execution
                .set(Arc::downgrade(&process))
                .is_ok()
        );
        let weak = Arc::downgrade(&process);
        process
            .resources
            .memory
            .0
            .tracker
            .set_invalid_access_handler(Arc::new(move |address| {
                if let Some(process) = weak.upgrade() {
                    process.invalid_access(address);
                } else {
                    jinnxd_memory::log_invalid_access(address);
                }
            }));
        Self { process }
    }
    pub fn backing(&self) -> Arc<Process> {
        self.process.clone()
    }
    pub fn shutdown(&self) -> Result<(), ProcessError> {
        self.process.stop_execution();
        if self.process.on_own_native_thread() {
            return Err(ProcessError::WouldSelfJoin);
        }
        let id = std::thread::current().id();
        {
            let mut state = self.process.native_teardown.lock().unwrap();
            while let Some(owner) = state.owner {
                if owner == id {
                    return Err(ProcessError::WouldSelfJoin);
                }
                state = self.process.native_teardown_changed.wait(state).unwrap();
            }
            if state.finished {
                let failure = state.failure.clone();
                drop(state);
                return match failure {
                    Some(halt) => Err(ProcessError::Termination(halt)),
                    None => self.process.check_hosted_callback_liveness(),
                };
            }
            state.owner = Some(id);
        }
        struct Completion<'a>(&'a Process);
        impl Drop for Completion<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    *self.0.teardown_stopped.lock().unwrap() = true;
                    self.0
                        .halt
                        .select(Arc::new(ProcessHalt::NativeThreadPanicked));
                }
                let failure = self.0.halt.lock().unwrap().clone();
                let mut state = self.0.native_teardown.lock().unwrap();
                state.failure = failure;
                state.owner = None;
                state.finished = true;
                drop(state);
                self.0.native_teardown_changed.notify_all();
            }
        }
        let _completion = Completion(&self.process);
        if let Err(error) = self.process.join_execution() {
            log::error!("Guest native join failed: {error}");
            self.process
                .halt
                .select(Arc::new(ProcessHalt::NativeThreadPanicked));
        }
        self.process.shutdown_kernel();
        let halt = self.process.halt.lock().unwrap().clone();
        match halt {
            Some(halt) => Err(ProcessError::Termination(halt)),
            None => self.process.check_hosted_callback_liveness(),
        }
    }
}
impl Deref for ProcessExecutionOwner {
    type Target = Process;
    fn deref(&self) -> &Process {
        &self.process
    }
}
impl Drop for ProcessExecutionOwner {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            log::error!("Process native shutdown failed: {error}");
        }
    }
}

impl Process {
    pub(crate) fn stop_execution(&self) {
        self.execution_stop.store(true, Ordering::Release);
        let slots: Vec<_> = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        for slot in slots {
            slot.identity.request_termination();
            self.scheduler.wake().request_termination(slot.identity.id);
            slot.identity.scheduling.event.set();
        }
        self.identity.event.notify();
    }
    fn on_own_native_thread(&self) -> bool {
        if super::current::current().is_some_and(|current| std::ptr::eq(&*current.process, self)) {
            return true;
        }
        let id = std::thread::current().id();
        let slots: Vec<_> = self
            .native_threads
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        slots.iter().any(|slot| {
            slot.native
                .lock()
                .unwrap()
                .handle
                .as_ref()
                .is_some_and(|handle| handle.thread().id() == id)
        })
    }
    fn join_execution(&self) -> Result<(), ProcessError> {
        let _join = self.native_join.lock().unwrap();
        let slots: Vec<_> = {
            let _start = self.native_start.lock().unwrap();
            self.native_threads
                .lock()
                .unwrap()
                .values()
                .cloned()
                .collect()
        };
        let mut failed = false;
        for slot in slots {
            let handle = slot.native.lock().unwrap().handle.take();
            if let Some(handle) = handle {
                failed |= handle.join().is_err();
            }
        }
        let retired = std::mem::take(&mut *self.native_threads.lock().unwrap());
        drop(_join);
        drop(retired);
        if failed {
            Err(ProcessError::Host(std::io::Error::other(
                "guest native thread panicked",
            )))
        } else {
            Ok(())
        }
    }
}
