//! CLI-independent guest sessions composed over the existing native owners.
pub mod application_state;
mod audio;
mod cache_activity;
mod clock;
mod control;
mod cpu;
mod debugger;
mod error;
mod input;
mod launch_history;
mod preparation;
mod preparation_progress;
pub mod prepared_files;
mod providers;
mod save_data;
mod services;
mod session;
pub mod settings;
mod system_content;

pub use application_state::{ApplicationState, ApplicationStateOptions};
pub use cache_activity::{CacheActivity, CacheActivitySink, TargetedShaderActivity};
pub use control::{ProgramRequest, SessionControl, SessionEvent, SessionState};
pub use error::{Error, ErrorKind, Result};
pub use jinnxd_gpu::{GpuTime, LargeLevelConversion, host_driver_cause};
pub use jinnxd_nvn::{GpuPath, TaskStage};
pub use jinnxd_vulkan::{DeviceSettings, carried_shortfall};
pub use launch_history::load_launch_history;
pub use providers::{ApplicationHooks, EventSink, RuntimeProviders, application_state_options};
pub use session::{
    LaunchMode, LaunchRequest, Session, ShaderValidation, host_supports, launch_target,
};
pub use settings::*;

#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod test_registry;
