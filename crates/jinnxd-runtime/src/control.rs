use crate::{ApplicationHooks, Error, Result};
use jinnxd_kernel::{ProcessRegistry, SchedulerWake};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionState {
    Preparing,
    Prepared,
    Running,
    Paused,
    Stopping,
    Stopped,
    Failed,
}
pub enum SessionEvent {
    StateChanged(SessionState),
    ApplicationLoaded {
        process_id: u64,
        program_id: u64,
        name: String,
    },
    ApplicationExited {
        process_id: u64,
    },
    DebugOutput(String),
    Failed(Error),
    ProgramRequested {
        kind: u32,
        value: u64,
    },
}
/// What the session's main loop applies, in the order it was asked.
pub(crate) enum Request {
    Host(jinnxd_host::HostAction),
    Setting(crate::SettingChange),
}
/// The most requests the main loop holds before refusing more.
const REQUEST_LIMIT: usize = 256;
/// The program a game asked to start after it.
pub struct ProgramRequest {
    pub kind: u32,
    pub value: u64,
    /// The users the game stored for that program, once the game has ended.
    pub(crate) opened_users: jinnxd_services::application::StoredOpenedUsers,
}
pub(crate) struct State {
    pub phase: SessionState,
    pub paused: bool,
    pause_published: bool,
    pause_publisher: Option<std::thread::ThreadId>,
    pause_error: Option<(u64, Error)>,
    pub stop: bool,
    pub failure: Option<Error>,
    failure_halt: Option<Weak<jinnxd_kernel::ProcessHalt>>,
    program_request: Option<ProgramRequest>,
    /// Processes that requested `ISelfController::Exit`; the main loop
    /// terminates them.
    exit_requests: Vec<u64>,
}
pub(crate) struct Shared {
    pub state: Mutex<State>,
    pub changed: Condvar,
    pub interrupt: AtomicBool,
    pub execution_stop: Arc<AtomicBool>,
    pub wake: SchedulerWake,
    pub processes: Weak<Mutex<ProcessRegistry>>,
    pub guest: jinnxd_host::GuestControl,
    pub audio: Arc<crate::audio::AudioControl>,
    pub clock: Arc<crate::clock::GuestClock>,
    /// Turbo runs the guest clock at the configured tick scalar.
    pub(crate) turbo: AtomicBool,
    pub(crate) requests: Mutex<VecDeque<Request>>,
    pause_transition: Mutex<()>,
    pause_revision: std::sync::atomic::AtomicU64,
    requested_pause: Mutex<Option<bool>>,
    hooks: Option<Arc<dyn ApplicationHooks>>,
    event_sink: Mutex<Option<crate::providers::EventSink>>,
    events_closed: AtomicBool,
}

thread_local! {
    static IN_EVENT_CALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Control survives teardown; blocking pause acknowledges actual native quiescence.
#[derive(Clone)]
pub struct SessionControl {
    pub(crate) shared: Arc<Shared>,
}
impl SessionControl {
    pub(crate) fn new(
        processes: Arc<Mutex<ProcessRegistry>>,
        hooks: Option<Arc<dyn ApplicationHooks>>,
        sink: Option<Arc<dyn Fn(SessionEvent) + Send + Sync>>,
        volume: f32,
        counter_frequency: u64,
    ) -> Self {
        let wake = processes
            .lock()
            .unwrap()
            .kernel
            .scheduler
            .lock()
            .unwrap()
            .wake_handle();
        let clock = Arc::new(crate::clock::GuestClock::new(counter_frequency));
        let guest_clock = clock.clone();
        processes
            .lock()
            .unwrap()
            .kernel
            .set_guest_counter(Some(Arc::new(move || {
                jinnxd_cpu::guest::SystemRegisterSource::counter(&*guest_clock)
            })));
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    phase: SessionState::Preparing,
                    paused: false,
                    pause_published: true,
                    pause_publisher: None,
                    pause_error: None,
                    stop: false,
                    failure: None,
                    failure_halt: None,
                    program_request: None,
                    exit_requests: Vec::new(),
                }),
                changed: Condvar::new(),
                interrupt: AtomicBool::new(false),
                execution_stop: Arc::new(AtomicBool::new(false)),
                wake,
                processes: Arc::downgrade(&processes),
                guest: jinnxd_host::GuestControl::default(),
                audio: crate::audio::AudioControl::new(volume),
                clock,
                turbo: AtomicBool::new(false),
                requests: Mutex::new(VecDeque::new()),
                pause_transition: Mutex::new(()),
                pause_revision: std::sync::atomic::AtomicU64::new(0),
                requested_pause: Mutex::new(None),
                hooks,
                event_sink: Mutex::new(sink),
                events_closed: AtomicBool::new(false),
            }),
        }
    }
    pub fn state(&self) -> SessionState {
        self.shared.state.lock().unwrap().phase
    }
    pub fn guest_control(&self) -> jinnxd_host::GuestControl {
        self.shared.guest.clone()
    }
    pub fn process_registry(&self) -> Option<Arc<Mutex<ProcessRegistry>>> {
        self.shared.processes.upgrade()
    }
    pub(crate) fn registry(&self) -> Result<Arc<Mutex<ProcessRegistry>>> {
        self.process_registry()
            .ok_or_else(|| Error::new("session", "session registry has stopped"))
    }
    pub fn is_paused(&self) -> bool {
        self.shared.state.lock().unwrap().paused
    }
    /// Changes the current launch's installed cheats before the caller saves
    /// its selection. Stop and failure admission share this lifecycle lock.
    pub fn set_enabled_cheats(&self, enabled: &[String]) -> bool {
        let processes = self.guest_processes();
        if !processes.iter().any(|process| {
            !matches!(
                process.status(),
                jinnxd_kernel::ProcessStatus::Exiting | jinnxd_kernel::ProcessStatus::Exited
            )
        }) {
            return false;
        }
        let state = self.shared.state.lock().unwrap();
        !state.stop
            && matches!(state.phase, SessionState::Running | SessionState::Paused)
            && self
                .shared
                .hooks
                .as_ref()
                .is_some_and(|hooks| hooks.set_enabled_cheats(enabled))
    }
    pub fn disabled_mod_paths(&self) -> Option<std::collections::BTreeSet<String>> {
        let state = self.shared.state.lock().unwrap();
        if state.stop || !matches!(state.phase, SessionState::Running | SessionState::Paused) {
            return None;
        }
        self.shared
            .hooks
            .as_ref()
            .map(|hooks| hooks.disabled_mod_paths())
    }
    pub(crate) fn pause_settled(&self) -> bool {
        let settled = {
            let state = self.shared.state.lock().unwrap();
            state.paused && state.pause_published && state.pause_publisher.is_none() && !state.stop
        };
        settled
            && self
                .guest_processes()
                .iter()
                .all(|process| process.execution_quiescent())
    }
    fn guest_processes(&self) -> Vec<Arc<jinnxd_kernel::Process>> {
        self.process_registry()
            .map(|registry| registry.lock().unwrap().guest_processes())
            .unwrap_or_default()
    }
    pub fn volume(&self) -> f32 {
        self.shared.audio.volume()
    }
    pub fn set_volume(&self, volume: f32) -> Result<()> {
        if !volume.is_finite() {
            return Err(Error::new("audio", "volume must be finite"));
        }
        self.shared.audio.set_volume(volume);
        Ok(())
    }
    pub fn capture(&self) {
        self.shared.guest.request_capture();
    }
    /// Host controls enqueue requests; the session's main loop applies them.
    pub fn action_sink(&self) -> jinnxd_host::ActionSink {
        let control = self.clone();
        Arc::new(move |action| control.request(Request::Host(action)))
    }
    /// Queues a saved setting for the running game; the session's main loop
    /// applies it.
    pub fn apply_setting(&self, change: crate::SettingChange) -> std::result::Result<(), String> {
        self.request(Request::Setting(change))
    }
    fn request(&self, request: Request) -> std::result::Result<(), String> {
        if matches!(
            self.state(),
            SessionState::Stopping | SessionState::Stopped | SessionState::Failed
        ) {
            return Err("session has stopped".into());
        }
        let mut requests = self.shared.requests.lock().unwrap();
        if requests.len() == REQUEST_LIMIT {
            return Err("runtime request queue is full".into());
        }
        requests.push_back(request);
        Ok(())
    }
    /// The processes that requested `ISelfController::Exit` since the last call.
    pub(crate) fn take_exit_requests(&self) -> Vec<u64> {
        std::mem::take(&mut self.shared.state.lock().unwrap().exit_requests)
    }
    /// Gives the users an ended game stored to the program it asked for, or
    /// drops them if it asked for none.
    pub(crate) fn pass_opened_users(&self, users: jinnxd_services::application::StoredOpenedUsers) {
        if let Some(request) = &mut self.shared.state.lock().unwrap().program_request {
            request.opened_users = users;
        }
    }
    pub fn take_program_request(&self) -> Option<ProgramRequest> {
        self.shared.state.lock().unwrap().program_request.take()
    }
    pub fn pause(&self) -> Result<()> {
        if IN_EVENT_CALLBACK.get() {
            let mut error = Error::new(
                "pause",
                "blocking pause from an event callback requires request_pause(true)",
            );
            error.kind = crate::ErrorKind::BlockingPauseFromEventCallback;
            return Err(error);
        }
        self.settle_pause(true)
    }
    pub fn resume(&self) -> Result<()> {
        self.settle_pause(false)
    }
    fn settle_pause(&self, paused: bool) -> Result<()> {
        let operation = if paused { "pause" } else { "resume" };
        if self.shared.state.lock().unwrap().pause_publisher == Some(std::thread::current().id()) {
            return Err(Error::new(
                "pause",
                format!(
                    "blocking {operation} from its application hook requires request_pause({paused})"
                ),
            ));
        }
        let revision = self.request_pause_revision(paused)?;
        loop {
            // No transition/state/registry guard is held during acknowledgement.
            if paused {
                for process in self.guest_processes() {
                    process
                        .wait_execution_quiescent()
                        .map_err(|error| Error::new("pause", error))?;
                }
            }
            let transition = self.shared.pause_transition.lock().unwrap();
            self.finish_pause(transition)?;
            let mut state = self.shared.state.lock().unwrap();
            if state.stop
                || state.paused != paused
                || self.shared.pause_revision.load(Ordering::Acquire) != revision
            {
                return Err(Error::new("pause", format!("{operation} was superseded")));
            }
            if let Some((failed, error)) = &state.pause_error
                && *failed == revision
            {
                return Err(error.clone());
            }
            if state.pause_publisher.is_none() && state.pause_published {
                return Ok(());
            }
            if state.pause_publisher.is_some() {
                state = self.shared.changed.wait(state).unwrap();
            }
            drop(state);
        }
    }
    /// Suspend admission immediately; the lifecycle owner settles controls
    /// before acknowledging pause or admitting a requested resume.
    pub fn request_pause(&self, paused: bool) -> Result<()> {
        self.request_pause_revision(paused).map(|_| ())
    }
    fn request_pause_revision(&self, paused: bool) -> Result<u64> {
        let _transition = self.shared.pause_transition.lock().unwrap();
        {
            let mut state = self.shared.state.lock().unwrap();
            if state.stop || matches!(state.phase, SessionState::Stopped | SessionState::Failed) {
                return Err(Error::new("pause", "session has stopped"));
            }
            if state.paused == paused {
                if let Some((_, error)) = &state.pause_error {
                    return Err(error.clone());
                }
                return Ok(self.shared.pause_revision.load(Ordering::Acquire));
            }
            state.paused = paused;
            state.pause_published = false;
            state.pause_error = None;
        }
        let revision = self.shared.pause_revision.fetch_add(1, Ordering::AcqRel) + 1;
        *self.shared.requested_pause.lock().unwrap() = Some(paused);
        if paused {
            for process in self.guest_processes() {
                if let Err(error) = process.set_execution_paused(true) {
                    let error = Error::new("pause", error);
                    self.shared.state.lock().unwrap().pause_error = Some((revision, error.clone()));
                    self.shared.changed.notify_all();
                    return Err(error);
                }
            }
        }
        self.shared.interrupt.store(paused, Ordering::Release);
        self.shared.changed.notify_all();
        Ok(revision)
    }
    pub(crate) fn poll_pause(&self) -> Result<()> {
        let Ok(transition) = self.shared.pause_transition.try_lock() else {
            return Ok(());
        };
        self.finish_pause(transition)
    }
    fn finish_pause(&self, transition: std::sync::MutexGuard<'_, ()>) -> Result<()> {
        let revision = self.shared.pause_revision.load(Ordering::Acquire);
        {
            let mut state = self.shared.state.lock().unwrap();
            if let Some((failed, error)) = &state.pause_error
                && *failed == revision
            {
                return Err(error.clone());
            }
            if state.pause_publisher.is_some() {
                return Ok(());
            }
            state.pause_publisher = Some(std::thread::current().id());
        }
        struct Publishing<'a> {
            shared: &'a Shared,
            revision: u64,
        }
        impl Drop for Publishing<'_> {
            fn drop(&mut self) {
                let mut state = self.shared.state.lock().unwrap();
                state.pause_publisher = None;
                if std::thread::panicking()
                    && self.shared.pause_revision.load(Ordering::Acquire) == self.revision
                {
                    state.pause_error = Some((
                        self.revision,
                        Error::new("pause", "application pause publication panicked"),
                    ));
                }
                self.shared.changed.notify_all();
            }
        }
        let publishing = Publishing {
            shared: &self.shared,
            revision,
        };
        let result = self.publish_pause(transition, revision);
        if let Err(error) = &result {
            let mut state = self.shared.state.lock().unwrap();
            if self.shared.pause_revision.load(Ordering::Acquire) == revision {
                state.pause_error = Some((revision, error.clone()));
            }
        }
        drop(publishing);
        if let Some(event) = result? {
            self.emit(event);
        }
        Ok(())
    }
    fn publish_pause(
        &self,
        transition: std::sync::MutexGuard<'_, ()>,
        revision: u64,
    ) -> Result<Option<SessionEvent>> {
        let request = *self.shared.requested_pause.lock().unwrap();
        let Some(paused) = request else {
            return Ok(None);
        };
        if paused
            && !self
                .guest_processes()
                .iter()
                .all(|process| process.execution_quiescent())
        {
            return Ok(None);
        }
        if self.shared.state.lock().unwrap().stop {
            return Err(Error::new("pause", "session has stopped"));
        }
        self.shared.guest.set_paused(paused);
        self.shared.audio.set_paused(paused);
        self.shared.clock.set_paused(paused);
        drop(transition);
        if let Some(hooks) = &self.shared.hooks {
            hooks.pause(paused)?;
        }
        let _transition = self.shared.pause_transition.lock().unwrap();
        if self.shared.pause_revision.load(Ordering::Acquire) != revision {
            return Ok(None);
        }
        if self.shared.state.lock().unwrap().stop {
            return Err(Error::new("pause", "session has stopped"));
        }
        if !paused {
            for process in self.guest_processes() {
                process
                    .set_execution_paused(false)
                    .map_err(|error| Error::new("pause", error))?;
            }
        }
        let running = {
            let mut state = self.shared.state.lock().unwrap();
            if state.stop {
                return Err(Error::new("pause", "session has stopped"));
            }
            let running = matches!(state.phase, SessionState::Running | SessionState::Paused);
            if running {
                state.phase = if paused {
                    SessionState::Paused
                } else {
                    SessionState::Running
                };
            }
            state.pause_published = true;
            running
        };
        self.shared.requested_pause.lock().unwrap().take();
        self.shared.changed.notify_all();
        drop(_transition);
        Ok(running.then_some(SessionEvent::StateChanged(if paused {
            SessionState::Paused
        } else {
            SessionState::Running
        })))
    }
    pub(crate) fn synchronize_execution_pause(
        &self,
        process: &jinnxd_kernel::Process,
    ) -> Result<()> {
        let _transition = self.shared.pause_transition.lock().unwrap();
        process
            .set_execution_paused(self.is_paused())
            .map_err(|error| Error::new("CPU startup", error))
    }
    pub fn stop(&self) {
        self.stop_once();
    }
    pub(crate) fn stop_once(&self) -> bool {
        let mut state = self.shared.state.lock().unwrap();
        if state.stop || state.phase == SessionState::Stopped {
            return false;
        }
        state.stop = true;
        if state.phase != SessionState::Failed {
            state.phase = SessionState::Stopping;
        }
        self.signal_execution_stop(state);
        let pause_error = self.publish_terminal_pause();
        if let Some(error) = pause_error {
            self.fail(error);
        } else {
            self.emit(SessionEvent::StateChanged(SessionState::Stopping));
        }
        true
    }
    fn signal_execution_stop(&self, state: MutexGuard<'_, State>) {
        self.shared.pause_revision.fetch_add(1, Ordering::AcqRel);
        self.shared.execution_stop.store(true, Ordering::Release);
        self.shared.interrupt.store(true, Ordering::Release);
        drop(state);
        self.shared.changed.notify_all();
        self.shared.wake.interrupt_all();
        self.shared.wake.notify_idle_cores();
        for process in self.guest_processes() {
            process.request_execution_stop();
        }
    }
    fn publish_terminal_pause(&self) -> Option<Error> {
        let _transition = self.shared.pause_transition.lock().unwrap();
        self.shared.requested_pause.lock().unwrap().take();
        self.shared.guest.set_paused(true);
        // The audio renderer's pause event changes only with a user pause and
        // at shutdown, so a failure cannot reset it once shutdown has set it.
        self.shared.audio.set_outputs_paused(true);
        self.shared.clock.set_paused(true);
        drop(_transition);
        self.shared
            .hooks
            .as_ref()
            .and_then(|hooks| hooks.pause(true).err())
    }
    /// Sets the audio renderer's pause event under the pause transition: a
    /// pause publication past its stop check finishes first, and any later one
    /// sees the stop.
    pub(crate) fn unpause_audio_renderer(&self) {
        let _transition = self.shared.pause_transition.lock().unwrap();
        self.shared.audio.renderer.set_paused(false);
    }
    pub(crate) fn emit(&self, event: SessionEvent) {
        if self.shared.events_closed.load(Ordering::Acquire)
            && !matches!(
                &event,
                SessionEvent::Failed(_) | SessionEvent::StateChanged(SessionState::Failed)
            )
        {
            return;
        }
        let sink = self.shared.event_sink.lock().unwrap().clone();
        let Some(sink) = sink else { return };
        struct CallbackScope(bool);
        impl Drop for CallbackScope {
            fn drop(&mut self) {
                IN_EVENT_CALLBACK.set(self.0);
            }
        }
        let result = {
            let _scope = CallbackScope(IN_EVENT_CALLBACK.replace(true));
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink(event)))
        };
        if result.is_err() {
            let disabled = self.shared.event_sink.lock().unwrap().take();
            drop(disabled);
            let mut error = Error::new("event callback", "session event callback panicked");
            error.kind = crate::ErrorKind::EventCallbackPanicked;
            self.fail(error);
        }
    }
    pub(crate) fn close_event_sink(&self) {
        self.shared.events_closed.store(true, Ordering::Release);
        let sink = self.shared.event_sink.lock().unwrap().take();
        drop(sink);
    }

    pub(crate) fn transition(&self, phase: SessionState) {
        self.shared.state.lock().unwrap().phase = phase;
        self.emit(SessionEvent::StateChanged(phase));
    }
    pub(crate) fn fail_process(&self, halt: Arc<jinnxd_kernel::ProcessHalt>) {
        let error = match halt.as_ref() {
            jinnxd_kernel::ProcessHalt::Cpu(
                jinnxd_cpu::dispatch::lifecycle::ExecutionExit::Fault(
                    jinnxd_cpu::guest::SemanticFault::HostFunction {
                        name,
                        facility: Some(jinnxd_cpu::guest::HostFunctionFacility::HostDriver),
                        cause,
                        ..
                    },
                ),
            ) => match cause {
                Some(cause) => Error::host_driver(cause),
                None => Error::host_driver(format_args!("{name} could not complete")),
            },
            _ => Error::service("guest execution", &halt),
        };
        self.fail_with_halt(error, Some(Arc::downgrade(&halt)));
    }
    pub(crate) fn reported_process_halt(&self, halt: &Arc<jinnxd_kernel::ProcessHalt>) -> bool {
        self.shared
            .state
            .lock()
            .unwrap()
            .failure_halt
            .as_ref()
            .is_some_and(|reported| reported.ptr_eq(&Arc::downgrade(halt)))
    }
    pub(crate) fn fail(&self, error: Error) {
        self.fail_with_halt(error, None);
    }
    fn fail_with_halt(&self, error: Error, halt: Option<Weak<jinnxd_kernel::ProcessHalt>>) {
        let mut state = self.shared.state.lock().unwrap();
        if state.failure.is_some() {
            return;
        }
        state.failure = Some(error.clone());
        state.failure_halt = halt;
        state.stop = true;
        state.phase = SessionState::Failed;
        self.signal_execution_stop(state);
        // The selected halt remains the session failure; report cleanup separately.
        if let Some(cleanup) = self.publish_terminal_pause() {
            log::error!(target: "Cpu", "Terminal pause failed while reporting {error}: {cleanup}");
        }
        self.emit(SessionEvent::Failed(error));
        self.emit(SessionEvent::StateChanged(SessionState::Failed));
    }
}
impl jinnxd_services::applet::seams::ProgramTransition for SessionControl {
    fn execute_program(
        &self,
        kind: u32,
        value: u64,
    ) -> std::result::Result<(), jinnxd_ipc::ServiceFault> {
        if kind != 0 && kind != RESTART_PROGRAM {
            return Err(jinnxd_ipc::ServiceFault::Native(Box::new(
                jinnxd_services::applet::functions::UnsupportedProgramKind(kind),
            )));
        }
        self.request_program(kind, value);
        Ok(())
    }
}
impl jinnxd_services::applet::seams::ApplicationExit for SessionControl {
    /// Records the request; the main loop terminates the process on its next
    /// update, outside the Exit request.
    fn exit(&self, pid: u64) -> std::result::Result<(), jinnxd_ipc::ServiceFault> {
        self.shared.state.lock().unwrap().exit_requests.push(pid);
        Ok(())
    }
}
/// `ProgramSpecifyKind::RestartProgram`: the running program starts again.
const RESTART_PROGRAM: u32 = 2;
impl SessionControl {
    /// Stops the session with a program transition its host carries out.
    fn request_program(&self, kind: u32, value: u64) {
        self.shared.state.lock().unwrap().program_request = Some(ProgramRequest {
            kind,
            value,
            opened_users: Default::default(),
        });
        self.emit(SessionEvent::ProgramRequested { kind, value });
        self.stop();
    }
}

impl jinnxd_host::frontend::ShellGuestControl for SessionControl {
    fn request_pause(&self, paused: bool) -> jinnxd_vulkan::Result<()> {
        SessionControl::request_pause(self, paused)
            .map_err(|error| jinnxd_vulkan::Error::Message(error.to_string()))
    }
    fn request_stop(&self) {
        self.stop();
    }
    fn request_restart(&self) {
        self.request_program(RESTART_PROGRAM, 0);
    }
    fn turbo(&self) -> bool {
        self.shared.turbo.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod event_tests {
    use super::*;

    #[test]
    fn foreign_event_runs_on_its_producer_before_emit_returns() {
        let registry = Arc::new(Mutex::new(crate::test_registry::create(0x1000000).unwrap()));
        let (sent, received) = std::sync::mpsc::channel();
        let control = SessionControl::new(
            registry.clone(),
            None,
            Some(Arc::new(move |event| {
                assert!(sent.send((std::thread::current().id(), event)).is_ok());
            })),
            1.0,
            19_200_000,
        );
        let producer = std::thread::spawn(move || {
            control.emit(SessionEvent::DebugOutput("from guest".into()));
            (std::thread::current().id(), received.try_recv())
        });
        let (producer_id, delivered) = producer.join().unwrap();
        let (thread, event) = delivered.unwrap();
        assert_eq!(thread, producer_id);
        assert!(matches!(event, SessionEvent::DebugOutput(text) if text == "from guest"));
    }

    #[test]
    fn direct_event_can_stop_and_deliver_its_nested_event() {
        let registry = Arc::new(Mutex::new(crate::test_registry::create(0x1000000).unwrap()));
        let callback_control = Arc::new(Mutex::new(None::<SessionControl>));
        let events = Arc::new(Mutex::new(Vec::new()));
        let control = SessionControl::new(
            registry.clone(),
            None,
            Some(Arc::new({
                let callback_control = callback_control.clone();
                let events = events.clone();
                move |event| {
                    let stopping = matches!(event, SessionEvent::DebugOutput(_));
                    events
                        .lock()
                        .unwrap()
                        .push((std::thread::current().id(), event));
                    if stopping {
                        let control = callback_control.lock().unwrap().clone().unwrap();
                        let rejected = control.pause().unwrap_err();
                        assert_eq!(
                            rejected.kind,
                            crate::ErrorKind::BlockingPauseFromEventCallback
                        );
                        control.stop();
                    }
                }
            })),
            1.0,
            19_200_000,
        );
        *callback_control.lock().unwrap() = Some(control.clone());
        control.emit(SessionEvent::DebugOutput("stop".into()));
        let phase = control.state();
        let observed = events.lock().unwrap();
        callback_control.lock().unwrap().take();
        assert_eq!(phase, SessionState::Stopping);
        assert_eq!(observed.len(), 2);
        assert!(
            observed
                .iter()
                .all(|(thread, _)| *thread == std::thread::current().id())
        );
        assert!(matches!(&observed[0].1, SessionEvent::DebugOutput(text) if text == "stop"));
        assert!(matches!(
            observed[1].1,
            SessionEvent::StateChanged(SessionState::Stopping)
        ));
    }
}
