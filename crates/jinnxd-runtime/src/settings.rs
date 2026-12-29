//! Effective launch policy, independent of command-line or file formats.
use jinnxd_content::nca::IntegrityPolicy;
use jinnxd_cpu::dispatch::lifecycle::CpuOptions;
use jinnxd_diagnostics::debugger::DebuggerOptions;
use jinnxd_gpu::NativeEngineSettings;
use jinnxd_host::native_input::InputConfiguration;
use jinnxd_kernel::KernelMemoryConfiguration;
use jinnxd_services::{applet::configured::AppletAnswers, network::ldn::LocalWirelessConfig};
use std::path::PathBuf;

pub struct RuntimeOptions {
    pub data_directory: PathBuf,
    pub keys_file: Option<PathBuf>,
    pub profile_name: Option<String>,
    pub system: SystemOptions,
    pub cpu: CpuSettings,
    pub gpu: GpuSettings,
    pub input: InputConfiguration,
    pub audio: AudioOptions,
    pub network: NetworkOptions,
    pub applet_answers: AppletAnswers,
    pub debugger: DebuggerOptions,
}
impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            data_directory: default_data_directory(),
            keys_file: None,
            profile_name: None,
            system: SystemOptions::default(),
            cpu: CpuSettings::default(),
            gpu: GpuSettings::default(),
            input: InputConfiguration::default(),
            audio: AudioOptions::default(),
            network: NetworkOptions::default(),
            applet_answers: AppletAnswers::default(),
            debugger: DebuggerOptions::default(),
        }
    }
}
pub fn default_data_directory() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")));
    // Keep the fallback out of the caller's working directory.
    base.unwrap_or_else(std::env::temp_dir).join("jinnxd")
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VsyncMode {
    #[default]
    Switch,
    Unbounded,
    Custom,
}
/// A saved setting a running game takes at once, applied by the session's
/// main loop in order with the host's actions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SettingChange {
    /// Volume from 0 to 1; a muted game keeps it for when it unmutes.
    Volume(f32),
    ResolutionScale(f32),
    Vsync {
        mode: VsyncMode,
        /// Whether presentation waits for the display: off with Unbounded
        /// or when the host's VSync is off.
        host_vsync: bool,
    },
    /// The frame rate VSync Custom paces at.
    CustomRefreshRate(u32),
}
/// The date and time the guest clock reads at boot. It advances in real time
/// from there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockStart {
    /// The host clock moved by `offset_seconds`, keeping the host clock's hour
    /// across a daylight saving change.
    Host { offset_seconds: i64 },
    /// The same instant on every boot, as Unix seconds.
    Fixed { unix_seconds: i64 },
}
impl Default for ClockStart {
    fn default() -> Self {
        Self::Host { offset_seconds: 0 }
    }
}
#[derive(Clone, Debug)]
pub struct SystemOptions {
    pub language_index: u32,
    pub region: u32,
    pub timezone: String,
    pub clock_start: ClockStart,
    pub docked: bool,
    pub memory: KernelMemoryConfiguration,
    pub integrity: IntegrityPolicy,
    pub fs_access_log_mode: u32,
    pub ignore_missing_services: bool,
    pub vsync_mode: VsyncMode,
    pub custom_refresh_rate: u32,
    pub enable_custom_vsync_interval: bool,
    pub tick_scalar: u32,
    pub xc2_menu_softlock_fix: bool,
    pub nifm_disable_any_request: bool,
}
impl Default for SystemOptions {
    fn default() -> Self {
        Self {
            language_index: 1,
            region: 1,
            timezone: "UTC".into(),
            clock_start: ClockStart::default(),
            docked: true,
            memory: KernelMemoryConfiguration::default(),
            integrity: IntegrityPolicy::Verify,
            fs_access_log_mode: 0,
            ignore_missing_services: false,
            vsync_mode: VsyncMode::Switch,
            custom_refresh_rate: 120,
            enable_custom_vsync_interval: false,
            tick_scalar: 200,
            xc2_menu_softlock_fix: false,
            nifm_disable_any_request: false,
        }
    }
}
#[derive(Clone, Debug)]
pub struct CpuSettings {
    pub execution: CpuOptions,
    pub persistent_cache: bool,
    pub low_power_cache: bool,
    /// Whether call boundaries proven not to need the guest condition flags skip
    /// preserving them, applied at each title start.
    pub call_flag_elision: bool,
}
impl Default for CpuSettings {
    fn default() -> Self {
        Self {
            execution: CpuOptions::default(),
            persistent_cache: true,
            low_power_cache: false,
            call_flag_elision: true,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AspectRatio {
    Fixed4x3,
    #[default]
    Fixed16x9,
    Fixed16x10,
    Fixed21x9,
    Fixed32x9,
    Stretched,
}
impl AspectRatio {
    pub fn ratio(self) -> Option<f32> {
        match self {
            Self::Fixed4x3 => Some(4.0 / 3.0),
            Self::Fixed16x9 => Some(16.0 / 9.0),
            Self::Fixed16x10 => Some(16.0 / 10.0),
            Self::Fixed21x9 => Some(21.0 / 9.0),
            Self::Fixed32x9 => Some(32.0 / 9.0),
            Self::Stretched => None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct GpuSettings {
    pub engine: NativeEngineSettings,
    pub resolution_scale: f32,
    pub max_anisotropy: f32,
    pub aspect_ratio: AspectRatio,
    pub shader_cache: bool,
    pub shader_dump_directory: Option<PathBuf>,
    pub device: jinnxd_vulkan::DeviceSettings,
    pub gpu_path: jinnxd_nvn::GpuPath,
    pub task_stage: jinnxd_nvn::TaskStage,
    pub gpu_time: jinnxd_gpu::GpuTime,
    pub large_level_conversion: jinnxd_gpu::LargeLevelConversion,
}
impl Default for GpuSettings {
    fn default() -> Self {
        Self {
            engine: NativeEngineSettings::default(),
            resolution_scale: 1.0,
            max_anisotropy: -1.0,
            aspect_ratio: AspectRatio::default(),
            shader_cache: true,
            shader_dump_directory: None,
            device: jinnxd_vulkan::DeviceSettings::default(),
            gpu_path: jinnxd_nvn::GpuPath::default(),
            task_stage: jinnxd_nvn::TaskStage::default(),
            gpu_time: jinnxd_gpu::GpuTime::default(),
            large_level_conversion: jinnxd_gpu::LargeLevelConversion::default(),
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioBackend {
    #[default]
    Native,
    Dummy,
}
#[derive(Clone, Copy, Debug)]
pub struct AudioOptions {
    pub backend: AudioBackend,
    pub volume: f32,
}
impl Default for AudioOptions {
    fn default() -> Self {
        Self {
            backend: AudioBackend::Native,
            volume: 1.0,
        }
    }
}
#[derive(Default)]
pub struct NetworkOptions {
    pub internet_access: bool,
    pub local_wireless: LocalWirelessConfig,
}
