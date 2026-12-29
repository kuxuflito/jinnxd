//! Session debugger adapter. Register access requires native halt acknowledgement.
use crate::{SessionControl, SessionState};
use jinnxd_diagnostics::debugger::{
    DebugTarget, DebugThread, DebuggerOptions, GdbServer, Monitor, StopNotification, read_register,
    write_register,
};
use jinnxd_kernel::{Process, ThreadId};
use std::{
    io,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

pub(crate) struct RuntimeDebugger {
    server: GdbServer,
    target: Arc<Target>,
    pending_stops: Vec<StopNotification>,
}
struct Target {
    control: SessionControl,
    process_id: u64,
    is32: bool,
    monitor: Mutex<Monitor>,
}
impl RuntimeDebugger {
    pub(crate) fn start(
        control: SessionControl,
        process_id: u64,
        is32: bool,
        options: &DebuggerOptions,
    ) -> io::Result<Self> {
        let target = Arc::new(Target {
            control,
            process_id,
            is32,
            monitor: Mutex::new(Monitor::default()),
        });
        target.with_process(|process| process.enable_debugger().map_err(io::Error::other))?;
        let server = GdbServer::bind(options.address, target.clone())?;
        if options.suspend_on_start {
            target.stop()?;
        }
        Ok(Self {
            server,
            target,
            pending_stops: Vec::new(),
        })
    }
    pub(crate) fn poll(&mut self) -> io::Result<()> {
        let stops = self
            .target
            .with_process(|process| Ok(process.take_debug_stops()))?;
        self.pending_stops
            .extend(
                stops
                    .into_iter()
                    .filter(|stop| !stop.stepped)
                    .map(|stop| StopNotification {
                        thread: stop.thread.0,
                        signal: stop.signal,
                    }),
            );
        if self.pending_stops.is_empty() {
            return Ok(());
        }
        // Presentation keeps polling GPU work until native contexts halt and
        // the existing control owner has published the pause transition.
        if !self.target.control.pause_settled() {
            self.target.control.request_pause(true).map_err(error)?;
            return Ok(());
        }
        self.target
            .with_process(|process| process.debug_stop().map_err(error))?;
        for stop in self.pending_stops.drain(..) {
            self.server.notify_stop(stop)?;
        }
        Ok(())
    }
    pub(crate) fn shutdown(&mut self) -> io::Result<()> {
        self.server.shutdown()
    }
}
impl Target {
    fn with_process<T>(&self, operation: impl FnOnce(&Process) -> io::Result<T>) -> io::Result<T> {
        let registry = self
            .control
            .process_registry()
            .ok_or(io::ErrorKind::NotFound)?;
        let registry = registry.lock().unwrap();
        let process = registry
            .process(self.process_id)
            .ok_or(io::ErrorKind::NotFound)?;
        if process.status() == jinnxd_kernel::ProcessStatus::Created {
            // Startup and pre-start debugger access share this transaction.
            return operation(&process);
        }
        drop(registry);
        operation(&process)
    }
}
impl DebugTarget for Target {
    fn is_32_bit(&self) -> bool {
        self.is32
    }
    fn threads(&self) -> io::Result<Vec<DebugThread>> {
        self.with_process(|process| {
            Ok(process
                .debug_threads()
                .into_iter()
                .map(|thread| DebugThread {
                    id: thread.id.0,
                    name: thread.name,
                    paused: thread.paused,
                })
                .collect())
        })
    }
    fn stop(&self) -> io::Result<()> {
        self.control.pause().map_err(error)?;
        self.with_process(|process| process.debug_stop().map_err(error))
    }
    fn resume(&self, thread: Option<u64>) -> io::Result<()> {
        self.with_process(|process| process.debug_resume(thread.map(ThreadId)).map_err(error))?;
        self.control.resume().map_err(error)
    }
    fn step(&self, thread: u64) -> io::Result<()> {
        self.with_process(|process| process.debug_begin_step(ThreadId(thread)).map_err(error))?;
        self.control.resume().map_err(error)?;
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if self.with_process(|process| Ok(process.debug_step_finished(ThreadId(thread))))? {
                return self.control.pause().map_err(error);
            }
            let state = self.control.shared.state.lock().unwrap();
            if state.stop
                || matches!(
                    state.phase,
                    SessionState::Stopping | SessionState::Stopped | SessionState::Failed
                )
            {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "session stopped while stepping",
                ));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                drop(state);
                self.with_process(|process| {
                    process.debug_cancel_step(ThreadId(thread)).map_err(error)
                })?;
                self.control.pause().map_err(error)?;
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "guest debug step timed out",
                ));
            }
            // Native halt and stop/shutdown notifications wake this wait.
            drop(
                self.control
                    .shared
                    .changed
                    .wait_timeout(state, remaining.min(Duration::from_millis(20)))
                    .unwrap(),
            );
        }
    }
    fn read_register(&self, thread: u64, register: u32) -> io::Result<Vec<u8>> {
        self.with_process(|process| {
            read_register(
                &process
                    .debug_thread_state(ThreadId(thread))
                    .map_err(error)?,
                self.is32,
                register,
            )
        })
    }
    fn write_register(&self, thread: u64, register: u32, bytes: &[u8]) -> io::Result<()> {
        self.with_process(|process| {
            process
                .debug_update_thread(ThreadId(thread), |state| {
                    write_register(state, self.is32, register, bytes)
                })
                .map_err(error)?
        })
    }
    fn read_memory(&self, address: u64, bytes: &mut [u8]) -> io::Result<()> {
        self.with_process(|process| process.debug_read_memory(address, bytes).map_err(error))
    }
    fn write_memory(&self, address: u64, bytes: &[u8]) -> io::Result<()> {
        self.with_process(|process| process.debug_write_memory(address, bytes).map_err(error))
    }
    fn monitor(&self, command: &str, thread: Option<u64>) -> io::Result<String> {
        self.with_process(|process| {
            self.monitor
                .lock()
                .unwrap()
                .command(process, command, thread)
        })
    }
}
fn error(error: impl std::fmt::Debug) -> io::Error {
    io::Error::other(format!("{error:?}"))
}

#[cfg(test)]
#[path = "debugger_tests.rs"]
pub(crate) mod tests;
