//! Guest controls, and the session threads that run a guest, with the owner
//! that stops them.
pub(crate) mod failure;
pub(crate) mod teardown;
mod threads;
use crate::{ConfirmedLaunch, LaunchedGame};
use jinnxd_gpu::{DisplayFrameSource, GpuBack, GpuFront, NativeEngineExecutor};
use jinnxd_vulkan::{Error, PresentationSettings, Result};
use std::sync::{Arc, Mutex};

/// Native owners created once by the host and moved into guest execution.
pub struct GuestNative {
    pub renderer: jinnxd_vulkan::gal::GalProducer,
    pub compiler: Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    pub control: GuestControl,
}

#[derive(Default)]
struct Requests {
    paused: bool,
    capture: bool,
    settings: Option<PresentationSettings>,
    vsync: Option<bool>,
    status_bar: Option<crate::frontend::StatusBarChoice>,
    /// Shader preparation progress and outcome, for a frontend to show.
    preparation: Option<ShaderProgress>,
    preparation_result: Option<std::result::Result<String, String>>,
    load: Option<LoadStage>,
    modes: Option<GameModes>,
    pending_launch: Option<LaunchedGame>,
    confirmed_launch: Option<ConfirmedLaunch>,
}
/// The running game's GPU path, console mode, frame pacing and resolution scale as
/// the runtime applies them, for a frontend to show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GameModes {
    pub gpu_path: ActiveGpuPath,
    /// Docked, or handheld when false.
    pub docked: bool,
    pub pacing: FramePacing,
    /// The factor the game's render targets are scaled by.
    pub resolution_scale: f32,
}
/// The path running the game's graphics after driver binding at startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveGpuPath {
    Emulated,
    Host,
}
/// How the game's frames are paced: the VSync setting, or Turbo while it
/// is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FramePacing {
    /// The console's 60 Hz.
    Switch,
    /// As fast as the game runs.
    Unbounded,
    /// The custom frame limit, in frames per second.
    Custom(u32),
    /// Turbo, at this percentage of the console's speed.
    Turbo(u32),
}
/// The shader preparation's progress: `done` of the `total` shader pairs are
/// read; `total` is 0 until the pairs are known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderProgress {
    pub done: u64,
    pub total: u64,
}
/// What a starting game does before its first frame, for a frontend to
/// show. The counts are those the stage knows; `total` is never 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStage {
    /// The game's NSZ or XCZ content is decompressed before the game starts:
    /// `done` of `total` bytes.
    Decompressing { done: u64, total: u64 },
    /// The CPU code cache translates its profiled functions: `done` of
    /// `total`.
    TranslatedCode { done: u64, total: u64 },
    /// The shader cache creates its programs again: `done` of `total`.
    Shaders { done: u64, total: u64 },
    /// The game's code runs and has not drawn yet.
    Starting,
}
#[cfg(feature = "rmlui")]
impl LoadStage {
    /// What is done and what there is to do.
    fn progress(self) -> Option<(u64, u64)> {
        match self {
            Self::Decompressing { done, total }
            | Self::TranslatedCode { done, total }
            | Self::Shaders { done, total } => Some((done, total)),
            Self::Starting => None,
        }
    }
    /// The share that is done, from 0 to 1.
    pub(crate) fn share(self) -> Option<f32> {
        self.progress()
            .map(|(done, total)| (done as f64 / total as f64).clamp(0., 1.) as f32)
    }
    /// The progress in words.
    pub(crate) fn count(self) -> Option<String> {
        const BYTES_PER_MIB: u64 = 1 << 20;
        let (done, total) = self.progress()?;
        Some(match self {
            Self::Decompressing { .. } => format!(
                "{} / {} MiB",
                grouped(done / BYTES_PER_MIB),
                grouped(total / BYTES_PER_MIB)
            ),
            _ => format!("{} / {}", grouped(done), grouped(total)),
        })
    }
}
/// `value` with its thousands separated by commas.
#[cfg(feature = "rmlui")]
fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut text = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}
/// Thread-safe requests do not submit GPU work or block the service caller.
#[derive(Clone, Default)]
pub struct GuestControl {
    requests: Arc<Mutex<Requests>>,
    capture_sink: Arc<Mutex<Option<CaptureSink>>>,
    owned_capture_sink: Arc<Mutex<Option<OwnedCaptureSink>>>,
    waker: Arc<Mutex<Option<Waker>>>,
}
type CaptureSink = Arc<dyn Fn(&jinnxd_vulkan::GameCapture) + Send + Sync>;
type OwnedCaptureSink = Arc<dyn Fn(jinnxd_vulkan::GameCapture, CaptureSaved) + Send + Sync>;
/// Learns once where an owned capture was saved, or `None` when it was not.
pub(crate) type CaptureSaved = Box<dyn FnOnce(Option<std::path::PathBuf>) + Send>;
/// Wakes a host or GPU loop.
pub(crate) type Waker = Arc<dyn Fn() + Send + Sync>;
impl GuestControl {
    pub(crate) fn paused(&self) -> bool {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .paused
    }

    pub fn set_preparation_progress(&self, progress: ShaderProgress) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .preparation = Some(progress);
    }
    #[cfg(feature = "rmlui")]
    pub(crate) fn take_preparation_progress(&self) -> Option<ShaderProgress> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .preparation
            .take()
    }
    /// Records the starting game's stage; the latest one wins.
    pub fn set_load_stage(&self, stage: LoadStage) {
        self.requests.lock().unwrap_or_else(|e| e.into_inner()).load = Some(stage);
    }
    #[cfg(feature = "rmlui")]
    pub(crate) fn take_load_stage(&self) -> Option<LoadStage> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .load
            .take()
    }
    pub fn set_preparation_result(&self, result: std::result::Result<String, String>) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .preparation_result = Some(result);
    }
    #[cfg(feature = "rmlui")]
    pub(crate) fn take_preparation_result(&self) -> Option<std::result::Result<String, String>> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .preparation_result
            .take()
    }
    pub fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.requests, &other.requests)
    }
    pub(crate) fn set_waker(&self, waker: Option<Waker>) {
        *self.waker.lock().unwrap_or_else(|e| e.into_inner()) = waker;
    }
    fn wake(&self) {
        let waker = self.waker.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(waker) = waker {
            waker();
        }
    }
    /// Records the modes the runtime applies; the latest ones win.
    pub fn set_game_modes(&self, modes: GameModes) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .modes = Some(modes);
    }
    /// Arms the launch record before the game can present.
    pub fn expect_first_frame(&self, game: LaunchedGame) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_launch = Some(game);
    }
    pub(crate) fn confirm_first_frame(&self) -> Option<ConfirmedLaunch> {
        let mut requests = self.requests.lock().unwrap_or_else(|e| e.into_inner());
        let launch = ConfirmedLaunch {
            gpu_path: requests.modes?.gpu_path,
            game: requests.pending_launch.take()?,
        };
        requests.confirmed_launch = Some(launch.clone());
        Some(launch)
    }
    /// Delivers a presentation confirmation once to the game session owner.
    pub fn take_confirmed_launch(&self) -> Option<ConfirmedLaunch> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .confirmed_launch
            .take()
    }
    #[cfg(feature = "rmlui")]
    pub(crate) fn game_modes(&self) -> Option<GameModes> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .modes
    }
    pub fn set_vsync(&self, vsync: bool) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .vsync = Some(vsync);
        self.wake();
    }
    pub(crate) fn take_vsync(&self) -> Option<bool> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .vsync
            .take()
    }
    /// Shows or hides the status bar of the frontend's running game.
    pub fn set_status_bar(&self, choice: crate::frontend::StatusBarChoice) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .status_bar = Some(choice);
        self.wake();
    }
    #[cfg(feature = "rmlui")]
    pub(crate) fn take_status_bar(&self) -> Option<crate::frontend::StatusBarChoice> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .status_bar
            .take()
    }
    /// Supply this adapter to the applet capture interface during startup.
    pub fn capture_adapter(&self) -> Arc<dyn jinnxd_services::applet::seams::Capture> {
        Arc::new(self.clone())
    }
    pub fn set_paused(&self, paused: bool) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .paused = paused;
        self.wake();
    }
    pub fn set_capture_sink(&self, sink: Option<CaptureSink>) {
        *self.capture_sink.lock().unwrap_or_else(|e| e.into_inner()) = sink;
    }
    /// Transfer completed pixels and their retained-copy reservation to a worker.
    pub fn set_owned_capture_sink(&self, sink: Option<OwnedCaptureSink>) {
        *self
            .owned_capture_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = sink;
    }
    pub(crate) fn deliver_owned_capture(
        &self,
        capture: jinnxd_vulkan::GameCapture,
        saved: CaptureSaved,
    ) {
        let sink = self
            .owned_capture_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        match sink {
            Some(sink) => sink(capture, saved),
            None => saved(None),
        }
    }
    pub(crate) fn deliver_capture(&self, capture: &jinnxd_vulkan::GameCapture) {
        let sink = self
            .capture_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(sink) = sink {
            sink(capture);
        }
    }
    pub fn request_capture(&self) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capture = true;
        self.wake();
    }
    pub fn set_settings(&self, settings: PresentationSettings) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .settings = Some(settings);
        self.wake();
    }
    pub(crate) fn take(&self) -> (bool, bool, Option<PresentationSettings>) {
        let mut requests = self.requests.lock().unwrap_or_else(|e| e.into_inner());
        (
            requests.paused,
            std::mem::take(&mut requests.capture),
            requests.settings.take(),
        )
    }
}

impl jinnxd_services::applet::seams::Capture for GuestControl {
    fn take_screenshot(&self) -> std::result::Result<(), jinnxd_ipc::ServiceFault> {
        self.request_capture();
        Ok(())
    }
}

/// Session lifecycle work run on a separate thread beside the GPU loop.
pub trait GuestLifecycle: Send {
    fn start(&mut self) -> Result<()>;
    /// Session work performed once per main-loop pass.
    /// `true` ends the session after a stop request or guest exit.
    fn update(&mut self) -> Result<bool>;
    /// Shuts down the session after the GPU loop ends.
    fn shutdown(&mut self) -> Result<()>;
    /// What gives the session's guest memory back, for the owner to release
    /// after the session's end and the GPU's work on the memory. A session
    /// dropped without this call releases the memory itself.
    fn take_guest_memory_release(&mut self) -> Option<jinnxd_kernel::GuestMemoryRelease> {
        None
    }
}
pub struct GuestRuntime {
    pub executor: NativeEngineExecutor,
    pub frames: Box<dyn DisplayFrameSource>,
    /// The display's statistics, so that game frames are counted as the game
    /// queues or presents them.
    pub statistics: Arc<jinnxd_common::statistics::PerformanceStatistics>,
    pub control: GuestControl,
    pub lifecycle: Option<Box<dyn GuestLifecycle>>,
    /// The installed firmware's version; none when no firmware is
    /// installed, and the runtime gives the game its compatibility baseline.
    pub firmware: Option<String>,
}
impl GuestRuntime {
    pub fn capture_adapter(&self) -> Arc<dyn jinnxd_services::applet::seams::Capture> {
        self.control.capture_adapter()
    }
}

/// Why a prepared session has no guest runtime.
pub struct AttachFailure {
    pub error: Error,
    /// What gives the dropped session's guest memory back once the renderer
    /// has completed the commands the attachment queued.
    pub guest_memory: Option<jinnxd_kernel::GuestMemoryRelease>,
}
/// A prepared session's guest runtime.
pub type AttachResult = std::result::Result<GuestRuntime, Box<AttachFailure>>;

fn host_error(error: impl std::error::Error) -> Error {
    Error::Message(error.to_string())
}
fn display_error(error: jinnxd_gpu::DisplayError) -> Error {
    Error::Message(error.to_string())
}
