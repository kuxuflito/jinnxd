//! Native window and input coordination for a shared Vulkan backend.
#[cfg(feature = "rmlui")]
mod burning_tile;
pub mod input;
pub mod input_adapter;
#[cfg(feature = "rmlui")]
mod intro;
#[cfg(feature = "rmlui")]
mod mist;
pub mod native_input;
#[cfg(feature = "rmlui")]
pub mod ui;
mod window_policy;
pub(crate) use window_policy::CursorMode;
pub use window_policy::{
    ActionSink, FocusLostAction, HostAction, Hotkey, HotkeyBindings, StartFullscreen, WindowPolicy,
};
mod platform;
#[cfg(feature = "rmlui")]
mod power;
mod surface;
pub use jinnxd_vulkan::graphics::{AllocationSettings, UmaVramCap};
pub use surface::WindowSurface;
mod session;
pub use session::{
    Options, WindowSession, run, run_guest, run_guest_with_delivery, run_with_input,
};

pub mod compute_probe;
mod ctrl_c;
mod exit;
pub use ctrl_c::{CtrlC, ctrl_c_pressed};
#[cfg(feature = "test-support")]
pub use session::test_support;

// The application configures the native presentation owner through host Options.
pub use jinnxd_vulkan::graphics::SmaaQuality;
pub use jinnxd_vulkan::{
    AntiAliasing, GpuAccuracy, PresentationSettings, ScalingFilter, ShadingRate,
};

pub mod frontend;
#[cfg(feature = "rmlui")]
pub use session::run_frontend;
pub mod frame_events;
mod guest;
pub use frontend::{GuestInput, ShellGuestControl};
pub use guest::{
    ActiveGpuPath, AttachFailure, AttachResult, FramePacing, GameModes, GuestControl,
    GuestLifecycle, GuestNative, GuestRuntime, LoadStage, ShaderProgress,
};
mod launch_history;
pub use launch_history::{ConfirmedLaunch, LaunchHistory, LaunchedGame};

#[cfg(test)]
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
