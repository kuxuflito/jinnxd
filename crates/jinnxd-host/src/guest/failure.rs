//! What fails a session, and the one place a session thread catches its
//! panics.
use std::{
    any::Any,
    cell::Cell,
    error::Error,
    fmt,
    panic::{self, AssertUnwindSafe},
    sync::{
        Once,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

/// Formats a host-driver cause and restart advice, without a diagnostic phase prefix.
#[cfg(feature = "rmlui")]
fn host_driver_failure_message(cause: impl fmt::Display) -> String {
    format!("{cause}. Choose Emulated GPU in Game settings and start the game again.")
}

#[cfg(feature = "rmlui")]
pub(crate) const HOST_DRIVER_FAILURE_PREFIX: &str = "Host driver: ";

/// The threads whose failure fails a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SessionThread {
    /// Prepares a frontend's game before it is attached.
    #[cfg(feature = "rmlui")]
    Preparation,
    /// Starts, updates and shuts down the runtime session.
    MainLoop,
    /// Decodes the guest's GPU commands and runs its macros.
    GpuMain,
    /// Runs the engine work of the guest's GPU commands and presents its
    /// frames.
    GpuBack,
    /// The window's presentation, while it releases the guest's frames.
    Presentation,
}
impl SessionThread {
    /// The thread's name, as the system and the logs show it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "rmlui")]
            Self::Preparation => "Preparation",
            Self::MainLoop => "MainLoop",
            Self::GpuMain => "GPU.MainThread",
            Self::GpuBack => "GPU.Back",
            Self::Presentation => "Presentation",
        }
    }
}

/// What a session thread was doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ThreadStage {
    #[cfg(feature = "rmlui")]
    Preparing,
    Starting,
    Running,
    ShuttingDown,
    ReleasingFrames,
    ReleasingGpuResources,
    DroppingSession,
}
impl ThreadStage {
    fn describe(self) -> &'static str {
        match self {
            #[cfg(feature = "rmlui")]
            Self::Preparing => "preparing the game",
            Self::Starting => "starting",
            Self::Running => "running",
            Self::ShuttingDown => "shutting down the session",
            Self::ReleasingFrames => "releasing the game's frames",
            Self::ReleasingGpuResources => "releasing GPU resources",
            Self::DroppingSession => "dropping the session",
        }
    }
}

/// The error a session thread's stage returned.
pub(super) type StageError = Box<dyn Error + Send + Sync>;

/// Why a session thread failed.
#[derive(Debug)]
enum FailureCause {
    /// The thread panicked with this message.
    Panic(String),
    /// The stage returned this error.
    Error(StageError),
    /// The thread ended without reporting how, outside its stages.
    EndedUnreported,
    /// The teardown gave up waiting for the thread after this long.
    TimedOut(Duration),
}

#[cfg(feature = "rmlui")]
enum UserCause<'a> {
    /// The executor's failure or a guest thread's failed host-driver call.
    HostDriver(&'a dyn fmt::Display),
    MissingMii(&'a jinnxd_services::filesystem::MissingMiiModel),
    /// The memory the game needed did not fit under the kernel driver's limit on the
    /// processor's memory the GPU maps (`Device::take_mapped_memory_shortfall`).
    MappedMemory(jinnxd_vulkan::MappedMemoryShortfall),
}

/// A session thread's failure, which ends the session.
#[derive(Debug)]
pub(crate) struct SessionFailure {
    pub(crate) thread: SessionThread,
    pub(crate) stage: ThreadStage,
    cause: FailureCause,
    /// When the failure happened, in the order of all panics and failures.
    order: u64,
}
impl SessionFailure {
    pub(super) fn error(
        thread: SessionThread,
        stage: ThreadStage,
        error: impl Into<StageError>,
    ) -> Self {
        Self::new(thread, stage, FailureCause::Error(error.into()))
    }
    pub(crate) fn timed_out(thread: SessionThread, stage: ThreadStage, limit: Duration) -> Self {
        Self::new(thread, stage, FailureCause::TimedOut(limit))
    }
    /// The thread ended outside its stages: `panic` is the payload of a
    /// panic there, or `None` when it ended without one.
    pub(super) fn ended(
        thread: SessionThread,
        stage: ThreadStage,
        panic: Option<&(dyn Any + Send)>,
    ) -> Self {
        let cause = panic.map_or(FailureCause::EndedUnreported, |payload| {
            FailureCause::Panic(panic_message(payload))
        });
        Self::new(thread, stage, cause)
    }
    fn new(thread: SessionThread, stage: ThreadStage, cause: FailureCause) -> Self {
        Self {
            thread,
            stage,
            cause,
            order: next_order(),
        }
    }
    /// Whether the thread panicked, which leaves the state it worked on
    /// unfit for further work.
    pub(crate) fn is_panic(&self) -> bool {
        matches!(self.cause, FailureCause::Panic(_))
    }
    /// Shows an actionable cause without the session's diagnostic context.
    #[cfg(feature = "rmlui")]
    fn user_message(&self, cause: Option<&UserCause<'_>>) -> String {
        match cause {
            Some(UserCause::HostDriver(driver)) => {
                format!(
                    "{HOST_DRIVER_FAILURE_PREFIX}{}",
                    host_driver_failure_message(driver)
                )
            }
            Some(UserCause::MissingMii(missing)) => missing.to_string(),
            Some(UserCause::MappedMemory(shortfall)) => shortfall.to_string(),
            None => self.to_string(),
        }
    }
    /// The cause the frontend shows. A session without the frontend logs only the failure; a
    /// refusal of mapped memory that caused it is in the log before it, under the `Gpu` target.
    #[cfg(feature = "rmlui")]
    fn user_cause(&self, device: &jinnxd_vulkan::Device) -> Option<UserCause<'_>> {
        if let Some(shortfall) = device.take_mapped_memory_shortfall(self) {
            return Some(UserCause::MappedMemory(shortfall));
        }
        let source = self.source()?;
        if let Some(cause) = jinnxd_gpu::host_driver_cause(source) {
            return Some(UserCause::HostDriver(cause));
        }
        std::iter::successors(Some(source), |&error| error.source())
            .find_map(|error| error.downcast_ref::<jinnxd_services::filesystem::MissingMiiModel>())
            .map(UserCause::MissingMii)
    }
    /// Carries the host-driver cause separately from the ordinary failure notice. A shortfall
    /// of `device`'s mapped memory comes first: a failure it causes may show only as the device
    /// lost, as a host-driver failure, or on another thread than the one that found it.
    #[cfg(feature = "rmlui")]
    pub(crate) fn frontend_update(
        &self,
        device: &jinnxd_vulkan::Device,
    ) -> crate::ui::FrontendUpdate {
        let cause = self.user_cause(device);
        let message = self.user_message(cause.as_ref());
        let host_driver = match cause {
            Some(UserCause::HostDriver(driver)) => Some(driver.to_string()),
            _ => None,
        };
        crate::ui::FrontendUpdate::GameFailed {
            message,
            host_driver,
        }
    }
    /// Keeps the earlier of `first` and `failure`: a panic that poisons a
    /// lock comes before the panics the poisoning causes.
    pub(super) fn keep_first(first: &mut Option<Self>, failure: Self) {
        match first {
            Some(kept) if kept.order <= failure.order => {}
            _ => *first = Some(failure),
        }
    }
}
impl fmt::Display for SessionFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let thread = self.thread.name();
        let stage = self.stage.describe();
        match &self.cause {
            FailureCause::Panic(message) => write!(f, "{thread} panicked while {stage}: {message}"),
            FailureCause::Error(error) => write!(f, "{thread} failed while {stage}: {error}"),
            FailureCause::EndedUnreported => {
                write!(f, "{thread} ended unexpectedly while {stage}")
            }
            FailureCause::TimedOut(limit) => write!(
                f,
                "{thread} didn't respond within {} seconds while {stage}",
                limit.as_secs()
            ),
        }
    }
}

impl Error for SessionFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.cause {
            FailureCause::Error(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

/// Numbers panics and failures in the order they happen.
static ORDER: AtomicU64 = AtomicU64::new(1);
thread_local! {
    /// The number the panic hook gave this thread's latest panic.
    static PANIC_ORDER: Cell<u64> = const { Cell::new(0) };
}
fn next_order() -> u64 {
    // A panic's number is taken before it unwinds and releases its locks, so
    // the panics that a poisoned lock causes later take higher numbers.
    ORDER.fetch_add(1, Ordering::Relaxed)
}
/// Numbers each panic when it starts, before it unwinds, then runs the
/// previous hook. The owners of session threads install it before they start
/// any. A hook set after it replaces it, and `run_stage` then numbers a panic
/// only once it is caught, so set any process hook before the first session.
pub(crate) fn install_panic_order() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let order = next_order();
            // A thread whose locals are being destroyed has no slot left.
            let (Ok(()) | Err(_)) = PANIC_ORDER.try_with(|slot| slot.set(order));
            previous(info);
        }));
    });
}

/// Runs one stage of a session thread. A panic or an error fails the session
/// with the thread and the stage; the thread then goes on with its teardown.
pub(crate) fn run_stage<T, E: Into<StageError>>(
    thread: SessionThread,
    stage: ThreadStage,
    work: impl FnOnce() -> Result<T, E>,
) -> Result<T, SessionFailure> {
    // Each caller decides what a panic leaves fit to use: `GPU.MainThread`
    // and `GPU.Back` leak the half of the executor they worked on, and
    // `MainLoop` uses the session again only for its shutdown, which alone
    // stops the guest's threads.
    let result = match panic::catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(value)) => return Ok(value),
        Ok(Err(error)) => SessionFailure::error(thread, stage, error),
        Err(payload) => {
            let order = PANIC_ORDER
                .try_with(|slot| slot.replace(0))
                .ok()
                .filter(|order| *order != 0)
                .unwrap_or_else(next_order);
            SessionFailure {
                thread,
                stage,
                cause: FailureCause::Panic(panic_message(payload.as_ref())),
                order,
            }
        }
    };
    log::error!(target: "Application", "Session failed: {result}");
    Err(result)
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "the panic carried no message".into())
}
