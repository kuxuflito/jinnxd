use super::Config;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Paths {
    pub data_directory: Option<PathBuf>,
    pub keys_file: Option<PathBuf>,
    pub mods_directory: Option<PathBuf>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Launch {
    pub path: Option<PathBuf>,
    pub application_id: u64,
    pub program_index: u8,
    pub profile: Option<String>,
    pub arguments: Option<String>,
    pub romfs: Option<PathBuf>,
    pub update: Option<PathBuf>,
    #[serde(skip)]
    pub update_version: Option<u32>,
    pub use_saved_update: bool,
    pub dlc: Option<Vec<Dlc>>,
    pub mods: Option<Vec<Mod>>,
    pub enabled_cheats: Option<Vec<String>>,
    #[serde(skip)]
    pub server_release: Option<jinnxd_local::ObjectId>,
}
impl Default for Launch {
    fn default() -> Self {
        Self {
            path: None,
            application_id: 0,
            program_index: 0,
            profile: None,
            arguments: None,
            romfs: None,
            update: None,
            update_version: None,
            use_saved_update: true,
            dlc: None,
            mods: None,
            enabled_cheats: None,
            server_release: None,
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Dlc {
    pub container: PathBuf,
    pub path: String,
    pub title_id: u64,
    #[serde(default = "yes")]
    pub enabled: bool,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Mod {
    pub path: PathBuf,
    pub enabled: bool,
}
fn yes() -> bool {
    true
}
/// The mod repository the Mods menu reads by default.
pub(crate) const DEFAULT_MOD_REPOSITORY: &str =
    "https://raw.githubusercontent.com/kuxuflito/jinnxd-mods/main";
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Mods {
    /// Where the Mods menu reads the mod repository: a base URL (`https://` or `http://`) or a
    /// local folder. None turns the repository off.
    pub repository: Option<String>,
}
impl Default for Mods {
    fn default() -> Self {
        Self {
            repository: Some(DEFAULT_MOD_REPOSITORY.into()),
        }
    }
}
/// Whether `text` names a mod repository: a URL with an HTTP or HTTPS scheme and a host, or an
/// absolute folder path.
pub(crate) fn valid_mod_repository(text: &str) -> bool {
    if text.contains('\0') || text.trim() != text || text.is_empty() {
        return false;
    }
    if text.starts_with("http://") || text.starts_with("https://") {
        return url::Url::parse(text).is_ok_and(|url| url.has_host());
    }
    Path::new(text).is_absolute()
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DramSize {
    #[default]
    GiB4,
    GiB4AppletDev,
    GiB4SystemDev,
    GiB6,
    GiB6AppletDev,
    GiB8,
    GiB12,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Vsync {
    #[default]
    Switch,
    Unbounded,
    Custom,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct System {
    pub language: String,
    pub region: Region,
    pub timezone: String,
    pub time_offset_seconds: i64,
    pub match_host_time: bool,
    /// The date and time the guest clock starts at on every launch. It takes
    /// precedence over `time_offset_seconds` and `match_host_time`.
    pub fixed_start_time: Option<chrono::DateTime<chrono::Utc>>,
    pub docked: bool,
    pub dram_size: DramSize,
    pub integrity_checks: bool,
    pub fs_access_log_mode: u32,
    pub ignore_missing_services: bool,
    pub vsync: Vsync,
    pub custom_refresh_rate: u32,
    pub custom_vsync_enabled: bool,
    pub tick_scalar: u32,
    pub xc2_menu_softlock_fix: bool,
    pub nifm_disable_any_request: bool,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Region {
    Japan,
    #[default]
    Usa,
    Europe,
    Australia,
    China,
    Korea,
    Taiwan,
}
impl Region {
    pub(super) fn index(self) -> u32 {
        match self {
            Self::Japan => 0,
            Self::Usa => 1,
            Self::Europe => 2,
            Self::Australia => 3,
            Self::China => 4,
            Self::Korea => 5,
            Self::Taiwan => 6,
        }
    }
}
impl Default for System {
    fn default() -> Self {
        Self {
            language: "en-US".into(),
            region: Region::Usa,
            timezone: "UTC".into(),
            time_offset_seconds: 0,
            match_host_time: false,
            fixed_start_time: None,
            docked: true,
            dram_size: DramSize::GiB4,
            integrity_checks: true,
            fs_access_log_mode: 0,
            ignore_missing_services: false,
            vsync: Vsync::Switch,
            custom_refresh_rate: 120,
            custom_vsync_enabled: false,
            tick_scalar: 200,
            xc2_menu_softlock_fix: false,
            nifm_disable_any_request: false,
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Cpu {
    pub persistent_cache: bool,
    pub low_power_cache: bool,
    pub call_flag_elision: bool,
}
impl Default for Cpu {
    fn default() -> Self {
        Self {
            persistent_cache: true,
            low_power_cache: false,
            call_flag_elision: true,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AspectRatio {
    Fixed4x3,
    #[default]
    Fixed16x9,
    Fixed16x10,
    Fixed21x9,
    Fixed32x9,
    Stretched,
}
/// How closely GPU emulation reproduces the console's output where doing so
/// costs host GPU time.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum GpuAccuracy {
    #[default]
    Accurate,
    Fast,
}
/// Which shading rates the host driver renders with: the game's, or one
/// fragment shader invocation per pixel everywhere.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ShadingRate {
    #[default]
    Game,
    Full,
}
/// Which path runs a game's graphics: the host driver or the emulated GPU.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum GpuPath {
    #[default]
    Automatic,
    Emulated,
    Host,
}
/// How the host driver runs the game's task programs: in the GPU's task stage, or as a compute
/// dispatch before a draw without one.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TaskStage {
    #[default]
    Native,
    Compute,
}
/// The rate of the GPU time a game reads back: a 256th of the console's, or the host GPU's real
/// time, by which a game that sizes its rendering by GPU time adapts to the host GPU.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum GpuTime {
    #[default]
    Fast,
    Real,
}
/// When a loaded texture's large levels convert: over the following frames, so that a game
/// loading many textures at once does not hold its frames behind their conversion, or with the
/// load.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LargeLevelConversion {
    #[default]
    OverFrames,
    AtLoad,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Graphics {
    pub resolution_scale: f32,
    pub max_anisotropy: f32,
    pub aspect_ratio: AspectRatio,
    pub gpu_accuracy: GpuAccuracy,
    pub shading_rate: ShadingRate,
    pub gpu_path: GpuPath,
    pub task_stage: TaskStage,
    pub gpu_time: GpuTime,
    pub large_level_conversion: LargeLevelConversion,
    pub shader_cache: bool,
    pub texture_recompression: bool,
    pub gpu_astc_conversion: bool,
    pub macro_hle: bool,
    pub shader_dump_directory: Option<PathBuf>,
    pub preferred_gpu: Option<String>,
    pub validation: bool,
}
impl Default for Graphics {
    fn default() -> Self {
        Self {
            resolution_scale: 1.0,
            max_anisotropy: -1.0,
            aspect_ratio: AspectRatio::Fixed16x9,
            gpu_accuracy: GpuAccuracy::Accurate,
            shading_rate: ShadingRate::Game,
            gpu_path: GpuPath::Automatic,
            task_stage: TaskStage::Native,
            gpu_time: GpuTime::Fast,
            large_level_conversion: LargeLevelConversion::OverFrames,
            shader_cache: true,
            texture_recompression: false,
            gpu_astc_conversion: true,
            macro_hle: true,
            shader_dump_directory: None,
            preferred_gpu: None,
            validation: false,
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Input {
    pub enable_keyboard: bool,
    pub enable_mouse: bool,
    pub profiles_directory: Option<PathBuf>,
    pub mapping_database: Option<PathBuf>,
    pub primary: Option<Vec<PrimaryInput>>,
    pub profiles: Option<Vec<serde_json::Value>>,
    pub assignments: Vec<serde_json::Value>,
    /// The frontend's controller setups, one per controller identity
    /// (`{"identity", "config"}`); `None` until the per-player profiles are
    /// converted.
    pub controller_setups: Option<Vec<serde_json::Value>>,
    /// The frontend's player order: controller identities, Player 1 first.
    pub controller_order: Option<Vec<String>>,
    pub allow_duplicate_devices: bool,
    pub disable_when_unfocused: bool,
    pub rainbow_speed: f32,
}
impl Default for Input {
    fn default() -> Self {
        Self {
            enable_keyboard: false,
            enable_mouse: false,
            profiles_directory: None,
            mapping_database: None,
            primary: None,
            profiles: None,
            assignments: Vec::new(),
            controller_setups: None,
            controller_order: None,
            allow_duplicate_devices: false,
            disable_when_unfocused: false,
            rainbow_speed: 1.0,
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PrimaryInput {
    pub player: u32,
    pub id: Option<String>,
    pub profile: Option<String>,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AudioBackend {
    #[default]
    Native,
    Dummy,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Audio {
    pub backend: AudioBackend,
    pub volume: f32,
}
impl Default for Audio {
    fn default() -> Self {
        Self {
            backend: AudioBackend::Native,
            volume: 1.0,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Multiplayer {
    #[default]
    Disabled,
    LdnRyu,
    LdnMitm,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Network {
    pub online_amiibo: bool,
    pub internet_access: bool,
    pub multiplayer: Multiplayer,
    pub lan_interface: String,
    pub disable_p2p: bool,
    pub passphrase: Option<String>,
    pub server: Option<String>,
}
impl Default for Network {
    fn default() -> Self {
        Self {
            online_amiibo: true,
            internet_access: false,
            multiplayer: Multiplayer::Disabled,
            lan_interface: "0".into(),
            disable_p2p: false,
            passphrase: None,
            server: None,
        }
    }
}
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Applets {
    pub error_details: bool,
    pub amiibo_nickname: Option<String>,
    pub keyboard: Vec<KeyboardAnswer>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct KeyboardAnswer {
    pub header: Option<String>,
    pub text: String,
}

/// The console's languages in its order: the settings' code and the
/// language's name, which the Settings screen shows in words.
pub(crate) const LANGUAGES: [(&str, &str); 20] = [
    ("ja", "Japanese"),
    ("en-US", "AmericanEnglish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("es", "Spanish"),
    ("zh-CN", "Chinese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("zh-TW", "Taiwanese"),
    ("en-GB", "BritishEnglish"),
    ("fr-CA", "CanadianFrench"),
    ("es-419", "LatinAmericanSpanish"),
    ("zh-Hans", "SimplifiedChinese"),
    ("zh-Hant", "TraditionalChinese"),
    ("pt-BR", "BrazilianPortuguese"),
    ("pl", "Polish"),
    ("th", "Thai"),
];
/// The log classes the settings can filter. Log targets are identified by
/// their class names.
pub(crate) const LOG_CLASSES: &[&str] = &[
    "Application",
    "Audio",
    "AudioRenderer",
    "Configuration",
    "Cpu",
    "Emulation",
    "FFmpeg",
    "GdbStub",
    "Font",
    "Gpu",
    "Hid",
    "Host1x",
    "Kernel",
    "KernelIpc",
    "KernelScheduler",
    "KernelSvc",
    "Loader",
    "ModLoader",
    "Nvdec",
    "Ptc",
    "Service",
    "ServiceAcc",
    "ServiceAm",
    "ServiceApm",
    "ServiceAudio",
    "ServiceBcat",
    "ServiceBsd",
    "ServiceBtm",
    "ServiceCaps",
    "ServiceEctx",
    "ServiceFatal",
    "ServiceFriend",
    "ServiceFs",
    "ServiceHid",
    "ServiceIrs",
    "ServiceLdn",
    "ServiceLdr",
    "ServiceLm",
    "ServiceMii",
    "ServiceMm",
    "ServiceMnpp",
    "ServiceNfc",
    "ServiceNfp",
    "ServiceNgct",
    "ServiceNifm",
    "ServiceNim",
    "ServiceNotification",
    "ServiceNs",
    "ServiceNsd",
    "ServiceNtc",
    "ServiceNv",
    "ServiceOlsc",
    "ServicePctl",
    "ServicePcv",
    "ServicePl",
    "ServicePrepo",
    "ServicePsm",
    "ServicePtm",
    "ServiceSet",
    "ServiceSfdnsres",
    "ServiceSm",
    "ServiceSsl",
    "ServiceSss",
    "ServiceTime",
    "ServiceVi",
    "SurfaceFlinger",
    "TamperMachine",
    "UI",
    "Vic",
    "XCIFileTrimmer",
];
impl Config {
    pub(crate) fn language_index(&self) -> Result<u32, String> {
        LANGUAGES
            .iter()
            .position(|(code, _)| *code == self.system.language)
            .map(|index| index as u32)
            .ok_or_else(|| format!("unsupported system language: {}", self.system.language))
    }
    pub(super) fn validate_launch_settings(&self) -> Result<(), String> {
        if !(1..=16384).contains(&self.window.policy.exclusive_width)
            || !(1..=16384).contains(&self.window.policy.exclusive_height)
        {
            return Err("exclusive fullscreen dimensions must be between 1 and 16384".into());
        }
        if self.debugger.enabled && self.debugger.address.port() == 0 {
            return Err("debugger port must be greater than zero".into());
        }
        self.language_index()?;
        if !self.launch.use_saved_update && self.launch.update.is_some() {
            return Err("an explicit update cannot be combined with use_saved_update=false".into());
        }
        if self.system.timezone.is_empty()
            || self.system.timezone.len() > 36
            || self.system.timezone.contains('\0')
        {
            return Err("timezone must be a nonempty location name of at most 36 bytes".into());
        }
        if self.system.fs_access_log_mode > 3 {
            return Err("filesystem access log mode must be between 0 and 3".into());
        }
        if self.system.custom_refresh_rate == 0 || self.system.custom_refresh_rate > 1000 {
            return Err("custom refresh rate must be between 1 and 1000".into());
        }
        if self.system.tick_scalar == 0 {
            return Err("tick scalar must be greater than zero".into());
        }
        if !self.graphics.resolution_scale.is_finite()
            || !(0.1..=16.0).contains(&self.graphics.resolution_scale)
        {
            return Err("resolution scale must be between 0.1 and 16".into());
        }
        if !self.graphics.max_anisotropy.is_finite()
            || (self.graphics.max_anisotropy != -1.0
                && !(0.0..=16.0).contains(&self.graphics.max_anisotropy))
        {
            return Err("maximum anisotropy must be -1 or between 0 and 16".into());
        }
        if !self.audio.volume.is_finite() || !(0.0..=1.0).contains(&self.audio.volume) {
            return Err("audio volume must be between 0 and 1".into());
        }
        if self.launch.program_index > 15 {
            return Err("program index must be between 0 and 15".into());
        }
        if self.input.primary.as_ref().is_some_and(|primary| {
            primary.len() > 9 || primary.iter().any(|selection| selection.player > 8)
        }) {
            return Err(
                "input selections must use players 0 through 8, at most nine entries".into(),
            );
        }
        if self.input.primary.as_ref().is_some_and(|primary| {
            primary.iter().enumerate().any(|(index, selection)| {
                primary[..index]
                    .iter()
                    .any(|other| other.player == selection.player)
            })
        }) {
            return Err("each player may have one primary input selection".into());
        }
        if self
            .input
            .profiles
            .as_ref()
            .is_some_and(|profiles| profiles.len() > 9)
            || self.input.assignments.len() > 9
        {
            return Err("at most nine input profiles and assignments are supported".into());
        }
        if !self.input.rainbow_speed.is_finite() || self.input.rainbow_speed < 0.0 {
            return Err("rainbow speed must be finite and nonnegative".into());
        }
        for (name, text) in [
            ("profile", self.launch.profile.as_deref()),
            ("arguments", self.launch.arguments.as_deref()),
            ("amiibo nickname", self.applets.amiibo_nickname.as_deref()),
            ("network server", self.network.server.as_deref()),
            ("network passphrase", self.network.passphrase.as_deref()),
        ] {
            if text.is_some_and(|text| text.contains('\0')) {
                return Err(format!("{name} contains a NUL byte"));
            }
        }
        for answer in &self.applets.keyboard {
            if answer.text.contains('\0')
                || answer
                    .header
                    .as_ref()
                    .is_some_and(|header| header.contains('\0'))
            {
                return Err("keyboard answer contains a NUL byte".into());
            }
        }
        for (name, path) in self.paths() {
            if path.as_os_str().is_empty() {
                return Err(format!("{name} path is empty"));
            }
        }
        Ok(())
    }
    fn paths(&self) -> Vec<(&str, &Path)> {
        let mut paths = Vec::new();
        for (name, path) in [
            ("data directory", &self.paths.data_directory),
            ("keys", &self.paths.keys_file),
            ("mods directory", &self.paths.mods_directory),
            ("application", &self.launch.path),
            ("RomFS", &self.launch.romfs),
            ("update", &self.launch.update),
            ("shader dump", &self.graphics.shader_dump_directory),
            ("input profiles", &self.input.profiles_directory),
            ("mapping database", &self.input.mapping_database),
            ("title directory", &self.title_directory),
            ("log directory", &self.logging.file_directory),
            (
                "preallocation profile",
                &self.allocation.preallocation_profile,
            ),
        ] {
            if let Some(path) = path {
                paths.push((name, path.as_path()));
            }
        }
        if let Some(dlc) = &self.launch.dlc {
            for entry in dlc {
                paths.push(("DLC container", entry.container.as_path()));
            }
        }
        if let Some(mods) = &self.launch.mods {
            for entry in mods {
                paths.push(("mod", entry.path.as_path()));
            }
        }
        paths
    }
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let mut config = Self::parse(
            &std::fs::read_to_string(path)
                .map_err(|error| format!("configuration {}: {error}", path.display()))?,
        )?;
        if config.version >= 2 {
            config.resolve_paths(path.parent().unwrap_or_else(|| Path::new(".")));
        }
        Ok(config)
    }
    pub(crate) fn resolve_paths(&mut self, base: &Path) {
        let resolve = |path: &mut Option<PathBuf>| {
            if let Some(path) = path
                && path.is_relative()
            {
                *path = base.join(&*path);
            }
        };
        for path in [
            &mut self.paths.data_directory,
            &mut self.paths.keys_file,
            &mut self.paths.mods_directory,
            &mut self.launch.path,
            &mut self.launch.romfs,
            &mut self.launch.update,
            &mut self.graphics.shader_dump_directory,
            &mut self.input.profiles_directory,
            &mut self.input.mapping_database,
            &mut self.title_directory,
            &mut self.allocation.preallocation_profile,
        ] {
            resolve(path);
        }
        resolve(&mut self.logging.file_directory);
        resolve(&mut self.logging.redact_home);
        if let Some(dlc) = &mut self.launch.dlc {
            for entry in dlc {
                if entry.container.is_relative() {
                    entry.container = base.join(&entry.container);
                }
            }
        }
        if let Some(mods) = &mut self.launch.mods {
            for entry in mods {
                if entry.path.is_relative() {
                    entry.path = base.join(&entry.path);
                }
            }
        }
    }
    pub(crate) fn validate_launch_paths(&self) -> Result<(), String> {
        self.validate_paths(true)
    }
    pub(crate) fn validate_paths(&self, require_application: bool) -> Result<(), String> {
        self.validate()?;
        if require_application && self.launch.path.is_none() {
            return Err("no application path was supplied".into());
        }
        if let Some(path) = &self.launch.path
            && !path.is_file()
            && !path.is_dir()
        {
            return Err(format!(
                "application path does not exist: {}",
                path.display()
            ));
        }
        if let Some(path) = self.launch.romfs.as_deref()
            && !path.is_file()
            && !path.is_dir()
        {
            return Err(format!("RomFS path does not exist: {}", path.display()));
        }
        for (name, path) in [
            ("keys", self.paths.keys_file.as_deref()),
            ("update", self.launch.update.as_deref()),
            ("mapping database", self.input.mapping_database.as_deref()),
        ] {
            if let Some(path) = path
                && !path.is_file()
            {
                return Err(format!("{name} file does not exist: {}", path.display()));
            }
        }
        for (name, path) in [
            ("data directory", self.paths.data_directory.as_deref()),
            ("mods directory", self.paths.mods_directory.as_deref()),
            ("input profiles", self.input.profiles_directory.as_deref()),
        ] {
            if let Some(path) = path
                && path.exists()
                && !path.is_dir()
            {
                return Err(format!("{name} is not a directory: {}", path.display()));
            }
        }
        if let Some(dlc) = &self.launch.dlc {
            for entry in dlc {
                if !entry.container.is_file() {
                    return Err(format!(
                        "DLC container does not exist: {}",
                        entry.container.display()
                    ));
                }
            }
        }
        if let Some(mods) = &self.launch.mods {
            for entry in mods {
                if entry.enabled && !entry.path.exists() {
                    return Err(format!(
                        "enabled mod does not exist: {}",
                        entry.path.display()
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_settings_validate_and_preserve_selections() {
        let config=Config::parse(r#"{"version":2,"system":{"language":"es-419","region":"europe","dram_size":"gi_b6","vsync":"custom","custom_refresh_rate":90},"cpu":{"persistent_cache":false},"audio":{"volume":0.25},"launch":{"profile":"Luigi","program_index":3},"applets":{"keyboard":[{"header":null,"text":"Player"}]}}"#).unwrap();
        config.validate().unwrap();
        assert_eq!(config.language_index().unwrap(), 14);
        assert_eq!(config.system.region.index(), 2);
        assert_eq!(config.system.dram_size, DramSize::GiB6);
        assert_eq!(config.launch.profile.as_deref(), Some("Luigi"));
        assert!(!config.cpu.persistent_cache);
    }
    #[test]
    fn rejects_invalid_launch_policy_and_v1_new_fields() {
        for json in [
            r#"{"version":1,"system":{}}"#,
            r#"{"version":2,"system":{"language":"unsupported"}}"#,
            r#"{"version":2,"audio":{"volume":2}}"#,
            r#"{"version":2,"system":{"fs_access_log_mode":4}}"#,
            r#"{"version":2,"graphics":{"max_anisotropy":-2}}"#,
            r#"{"version":2,"input":{"primary":[{"player":0,"id":null,"profile":null},{"player":0,"id":null,"profile":null}]}}"#,
        ] {
            assert!(
                Config::parse(json)
                    .and_then(|config| config.validate())
                    .is_err(),
                "accepted {json}"
            );
        }
    }
    #[test]
    fn relative_config_paths_resolve_before_command_line_override() {
        let mut config=Config::parse(r#"{"version":2,"paths":{"keys_file":"system/prod.keys"},"launch":{"path":"game.nro","update":"update.nsp"}}"#).unwrap();
        config.resolve_paths(Path::new("settings"));
        assert_eq!(
            config.paths.keys_file,
            Some(PathBuf::from("settings/system/prod.keys"))
        );
        assert_eq!(config.launch.path, Some(PathBuf::from("settings/game.nro")));
        config.launch.path = Some(PathBuf::from("override.nro"));
        assert_eq!(config.launch.path, Some(PathBuf::from("override.nro")));
        assert!(
            config
                .validate_launch_paths()
                .unwrap_err()
                .contains("override.nro")
        );
    }
}
