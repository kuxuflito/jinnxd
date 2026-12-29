use crate::{Error, Result, SessionControl, SessionEvent};
use jinnxd_kernel::{GpuReady, Process, ProcessExecutionEnvironment, ProcessNotification};
use std::sync::Arc;

/// Session admission and observation; each guest KThread owns native execution.
pub(crate) struct GuestExecution {
    process: Arc<Process>,
}
impl GuestExecution {
    /// `gpu_ready` is the attached GPU's readiness, which the guest threads
    /// wait for before guest code runs.
    pub(crate) fn prepare(
        control: SessionControl,
        pid: u64,
        gpu_ready: Option<Arc<GpuReady>>,
    ) -> Result<Self> {
        let process = control
            .registry()?
            .lock()
            .unwrap()
            .process(pid)
            .ok_or_else(|| Error::new("CPU startup", "application process disappeared"))?;
        Self::configure(&control, &process, true, true, gpu_ready)?;
        Ok(Self { process })
    }
    pub(crate) fn configure_background(
        control: &SessionControl,
        process: &Arc<Process>,
    ) -> Result<()> {
        Self::configure(control, process, false, false, None)
    }
    fn configure(
        control: &SessionControl,
        process: &Arc<Process>,
        application: bool,
        defer: bool,
        gpu_ready: Option<Arc<GpuReady>>,
    ) -> Result<()> {
        let weak_control = Arc::downgrade(&control.shared);
        let weak_process = Arc::downgrade(process);
        process
            .configure_execution(
                ProcessExecutionEnvironment {
                    system: control.shared.clock.clone(),
                    stop: control.shared.execution_stop.clone(),
                    notify: Some(Arc::new(move |event| {
                        let event = match event {
                            ProcessNotification::InvalidAccess { snapshot, memory } => {
                                let (stack, registers) =
                                    jinnxd_diagnostics::debugger::format_guest_state(
                                        &snapshot,
                                        Some(&memory),
                                    );
                                log::info!(target: "Cpu", "{stack}");
                                log::info!(target: "Cpu", "{registers}");
                                return;
                            }
                            event => event,
                        };
                        let Some(shared) = weak_control.upgrade() else {
                            return;
                        };
                        let control = SessionControl { shared };
                        match event {
                            ProcessNotification::InvalidAccess { .. } => unreachable!(),
                            ProcessNotification::DebugOutput { text, .. } => {
                                control.emit(SessionEvent::DebugOutput(text))
                            }
                            ProcessNotification::Halted { halt, .. } => {
                                if let Some(_process) = weak_process.upgrade() {
                                    control.fail_process(halt);
                                }
                            }
                            ProcessNotification::Exited { process_id } => {
                                if application && control.stop_once() {
                                    control.emit(SessionEvent::ApplicationExited { process_id });
                                }
                            }
                        }
                    })),
                    gpu_ready,
                },
                defer,
            )
            .map_err(|error| Error::new("CPU startup", error))?;
        control.synchronize_execution_pause(process)?;
        Ok(())
    }
    pub(crate) fn open_admission(&self) {
        self.process.open_execution_admission();
    }
    pub(crate) fn shutdown(&mut self) -> Result<()> {
        self.process.request_execution_stop();
        Ok(())
    }
}
