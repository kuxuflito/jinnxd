//! Shared guest attachment and optional persistent frontend contracts.
pub mod applets;
pub mod editor;
#[cfg(feature = "rmlui")]
pub mod services;
use crate::native_input::InputConfiguration;
#[cfg(feature = "rmlui")]
use crate::{AttachResult, GuestControl, GuestNative};
use jinnxd_vulkan::Result;
use std::sync::Arc;

pub struct GuestInput {
    pub sink: Arc<dyn jinnxd_common::input::InputSink>,
    pub config: InputConfiguration,
}
/// The frontend's handle on a running guest. The frontend combines its own
/// pause reasons (menu, focus, manual) into one request; requests never wait
/// for CPU or GPU work.
pub trait ShellGuestControl: Send + Sync {
    fn amiibo(&self) -> Option<Arc<jinnxd_services::nfc::NfcState>> {
        None
    }
    fn request_pause(&self, paused: bool) -> Result<()>;
    fn request_stop(&self);
    /// Stops the guest so that its exit starts the same program again, as a
    /// guest's own restart request does.
    fn request_restart(&self);
    /// Whether turbo runs the guest clock at its configured speed.
    fn turbo(&self) -> bool;
}

/// A preparation job. It reports its progress through the status, and stops
/// early when the status says the launch was cancelled.
#[cfg(feature = "rmlui")]
pub type GuestPreparation = Box<
    dyn FnOnce(Arc<PreparationStatus>) -> std::result::Result<PreparedGuest, LaunchError> + Send,
>;
/// What a running preparation job shares with the frontend, which shows its
/// load stage while the game is opened and cancels it when the user cancels
/// the launch. The job runs on its own thread.
#[cfg(feature = "rmlui")]
#[derive(Debug, Default)]
pub struct PreparationStatus {
    stage: std::sync::Mutex<Option<crate::LoadStage>>,
    cancelled: std::sync::atomic::AtomicBool,
}
#[cfg(feature = "rmlui")]
impl PreparationStatus {
    /// Records the stage to show; the latest one wins.
    pub fn set_load_stage(&self, stage: crate::LoadStage) {
        *self.stage.lock().unwrap_or_else(|e| e.into_inner()) = Some(stage);
    }
    /// Shows the preparation without a stage again.
    pub fn clear_load_stage(&self) {
        *self.stage.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::Acquire)
    }
    pub(crate) fn load_stage(&self) -> Option<crate::LoadStage> {
        *self.stage.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub(crate) fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
}
/// Why a game could not be prepared to start, with the reason to show.
#[cfg(feature = "rmlui")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchError {
    /// The content needs a key the installed keys lack: the frontend offers
    /// to install keys.
    MissingKey(String),
    StopTheGameFirst,
    Failed(String),
}
#[cfg(feature = "rmlui")]
impl From<String> for LaunchError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}
#[cfg(feature = "rmlui")]
impl From<&str> for LaunchError {
    fn from(message: &str) -> Self {
        Self::Failed(message.into())
    }
}
#[cfg(feature = "rmlui")]
pub type GuestAttacher = Box<dyn FnOnce(GuestNative) -> AttachResult + Send>;
#[cfg(feature = "rmlui")]
pub struct Frontend {
    /// The services start a game at once and answer it with
    /// [`services::Event::Start`]; the frontend shows that start, not the
    /// library, until the event or [`services::Event::StartFailed`] arrives.
    pub starting: bool,
    pub assets: std::path::PathBuf,
    pub library: crate::ui::Library,
    pub input: InputConfiguration,
    pub services: Option<services::Services>,
    pub applets: Option<Arc<applets::InteractiveApplets>>,
    /// Constructs a preparation job, executed off both owners. The optional
    /// application selector belongs to this startup request; `Some(0)` keeps
    /// automatic application selection. Menu launches supply `None`.
    pub launch: Arc<dyn Fn(crate::ui::Entry, Option<u64>) -> GuestPreparation + Send + Sync>,
    pub prepare_shaders:
        Option<Arc<dyn Fn(services::ShaderPart) -> GuestPreparation + Send + Sync>>,
}
/// Whether the status bar shows with a running game, chosen apart for a
/// window and for full screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatusBarChoice {
    pub window: bool,
    pub fullscreen: bool,
}
impl StatusBarChoice {
    /// Whether the bar shows in full screen when `fullscreen`, else in a
    /// window.
    #[cfg(feature = "rmlui")]
    pub(crate) fn shown(self, fullscreen: bool) -> bool {
        if fullscreen {
            self.fullscreen
        } else {
            self.window
        }
    }
    /// The choice with the bar shown or hidden the other way in full screen
    /// when `fullscreen`, else in a window.
    #[cfg(feature = "rmlui")]
    pub(crate) fn toggled(mut self, fullscreen: bool) -> Self {
        let shown = if fullscreen {
            &mut self.fullscreen
        } else {
            &mut self.window
        };
        *shown = !*shown;
        self
    }
}
#[cfg(feature = "rmlui")]
pub struct GuestPresentation {
    pub postprocessing: jinnxd_vulkan::PresentationSettings,
    pub vsync: bool,
    pub color_space_passthrough: bool,
    /// Where the status bar shows with the game as it starts; the pause menu
    /// and Settings change it while the game runs.
    pub status_bar: StatusBarChoice,
}
#[cfg(feature = "rmlui")]
pub struct PreparedGuest {
    pub entry: crate::ui::Entry,
    pub title: String,
    pub input: GuestInput,
    pub control: Arc<dyn ShellGuestControl>,
    pub native_control: GuestControl,
    pub actions: crate::ActionSink,
    /// The guest clock's speed while turbo is on, in percent.
    pub turbo_percent: u32,
    pub pause_state: Arc<dyn Fn() -> bool + Send + Sync>,
    pub mute_state: Arc<dyn Fn() -> bool + Send + Sync>,
    pub attach: GuestAttacher,
    pub presentation: Option<GuestPresentation>,
    /// Called after natural exit and retirement, never after explicit Stop.
    pub next_launch:
        Box<dyn FnOnce() -> std::result::Result<Option<GuestPreparation>, String> + Send>,
}

/// Whether a native failure requires closing the persistent frontend device.
#[cfg(feature = "rmlui")]
pub(crate) fn is_device_lost(error: &jinnxd_vulkan::Error) -> bool {
    match error {
        jinnxd_vulkan::Error::Vulkan(result) => *result == ash::vk::Result::ERROR_DEVICE_LOST,
        jinnxd_vulkan::Error::Shared(error) => is_device_lost(error),
        _ => false,
    }
}
