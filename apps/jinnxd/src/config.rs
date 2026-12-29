use jinnxd_content::GuestTarget;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
mod launch;
mod native;
pub(crate) use launch::*;

/// The settings file version this build writes; it reads every version
/// from 1 on.
pub(crate) const VERSION: u32 = 4;
/// The version up to which files hold `graphics.gpu_astc_conversion: false`
/// as the default every complete file was written with, not as a choice.
const GPU_ASTC_CONVERSION_OFF_BY_DEFAULT: u64 = 2;

/// Settings that files may hold but no build reads: the host's capabilities
/// choose how matrix multiply-adds run, and a game's mods replace its
/// programs.
const UNREAD_GRAPHICS_SETTINGS: [&str; 2] = ["matrix_multiply_accuracy", "game_networks"];

/// The first settings file version that holds console defaults.
const FIRST_VERSION_WITH_CONSOLE_DEFAULTS: u64 = 4;

fn migrate_section(document: &mut serde_json::Value, old: bool) {
    let Some(graphics) = document
        .get_mut("graphics")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return;
    };
    if old && graphics.get("gpu_astc_conversion") == Some(&false.into()) {
        graphics.remove("gpu_astc_conversion");
    }
    for setting in UNREAD_GRAPHICS_SETTINGS {
        graphics.remove(setting);
    }
}

/// Brings the settings document of an older version to this one: GPU ASTC
/// conversion left off by the old default takes the current default, and
/// settings no build reads are dropped.
pub(crate) fn migrate(document: &mut serde_json::Value) {
    let old = document["version"]
        .as_u64()
        .is_some_and(|version| version <= GPU_ASTC_CONVERSION_OFF_BY_DEFAULT);
    migrate_section(document, old);
    for target in GuestTarget::ALL {
        if let Some(defaults) = document.get_mut(target.key()) {
            migrate_section(defaults, old);
        }
    }
}

/// Settings only Switch games read: Switch 2 games run with the console's
/// fixed memory size, have no macro programs and come in plaintext packages
/// without NCA integrity data.
const SWITCH_ONLY_SETTINGS: [&str; 3] = [
    "system.dram_size",
    "system.integrity_checks",
    "graphics.macro_hle",
];

/// Whether games of `target` read the setting `key`.
pub(crate) fn read_by(key: &str, target: GuestTarget) -> bool {
    target == GuestTarget::Nx1 || !SWITCH_ONLY_SETTINGS.contains(&key)
}

pub(crate) const TIME_OFFSET: &str = "system.time_offset_seconds";
pub(crate) const MATCH_HOST_TIME: &str = "system.match_host_time";
pub(crate) const FIXED_START_TIME: &str = "system.fixed_start_time";
/// The clock settings: set in all games only, overriding copies in a game's
/// file.
pub(crate) const CLOCK_SETTINGS: [&str; 3] = [TIME_OFFSET, MATCH_HOST_TIME, FIXED_START_TIME];

/// Whether a game can have its own value of the setting `key`.
pub(crate) fn title_setting(key: &str) -> bool {
    (key.starts_with("graphics.")
        || key.starts_with("presentation.")
        || key.starts_with("audio.")
        || key.starts_with("cpu.")
        || key.starts_with("system.")
        || key.starts_with("network.")
        || key.starts_with("logging.")
        || key.starts_with("launch."))
        && !CLOCK_SETTINGS.contains(&key)
        && !matches!(
            key,
            "graphics.preferred_gpu"
                | "graphics.gpu_accuracy"
                | "graphics.shading_rate"
                | "graphics.validation"
                | "launch.path"
                | "launch.application_id"
                | "network.online_amiibo"
        )
}

/// Whether the defaults of `target` can hold the setting `key`: a setting
/// games of `target` read and can have their own of, other than what to
/// launch and how.
pub(crate) fn console_setting(key: &str, target: GuestTarget) -> bool {
    title_setting(key) && !key.starts_with("launch.") && read_by(key, target)
}

/// Lays the console defaults `document` holds for `target` over its settings
/// for all games, and removes every console's defaults from it. Only the
/// settings a game can have its own of, and that games of `target` read, take
/// the console's value.
pub(crate) fn apply_console_defaults(document: &mut serde_json::Value, target: GuestTarget) {
    let Some(object) = document.as_object_mut() else {
        return;
    };
    let mut defaults = None;
    for console in GuestTarget::ALL {
        let removed = object.remove(console.key());
        if console == target {
            defaults = removed;
        }
    }
    if let Some(defaults) = defaults {
        merge_settings(document, &defaults, "", &|key| console_setting(key, target));
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Amiibo {
    pub random_id: bool,
    pub last_figure: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    #[serde(default)]
    pub amiibo: Amiibo,
    pub version: u32,
    #[serde(default)]
    pub window: Window,
    #[serde(default)]
    pub presentation: Presentation,
    #[serde(default)]
    pub allocation: Allocation,
    #[serde(default)]
    pub title_directory: Option<PathBuf>,
    /// The game folders the library scans, in the order they were added.
    #[serde(default)]
    pub game_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub paths: Paths,
    #[serde(default)]
    pub mods: Mods,
    #[serde(default)]
    pub launch: Launch,
    #[serde(default)]
    pub system: System,
    #[serde(default)]
    pub cpu: Cpu,
    #[serde(default)]
    pub graphics: Graphics,
    #[serde(default)]
    pub input: Input,
    #[serde(default)]
    pub audio: Audio,
    #[serde(default)]
    pub network: Network,
    #[serde(default)]
    pub applets: Applets,
    #[serde(default)]
    pub logging: jinnxd_diagnostics::logging::LogOptions,
    #[serde(default)]
    pub debugger: jinnxd_diagnostics::debugger::DebuggerOptions,
    /// The defaults of Switch games that differ from the settings for all
    /// games, as a sparse settings document.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub switch: serde_json::Map<String, serde_json::Value>,
    /// The defaults of Switch 2 games, as [`Self::switch`] holds Switch ones.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub switch2: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Allocation {
    pub min_block_bytes: u64,
    pub keep_empty_blocks: usize,
    pub preallocation: Option<bool>,
    pub spare_blocks: usize,
    pub preallocation_profile: Option<PathBuf>,
    /// None leaves the cap to the device (`UmaVramCap::FromReserved`).
    pub uma_vram_cap: Option<VramCap>,
    pub uma_cap_max_redirect: Option<u64>,
}
/// Numeric byte limits include zero; the single string "off" disables the cap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum VramCap {
    Off,
    Bytes(u64),
}
impl Serialize for VramCap {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Off => serializer.serialize_str("off"),
            Self::Bytes(bytes) => serializer.serialize_u64(*bytes),
        }
    }
}
impl<'de> Deserialize<'de> for VramCap {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = VramCap;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a nonnegative byte limit or the string off")
            }
            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(VramCap::Bytes(value))
            }
            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Self::Value, E> {
                u64::try_from(value)
                    .map(VramCap::Bytes)
                    .map_err(|_| E::invalid_value(serde::de::Unexpected::Signed(value), &self))
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                if value == "off" {
                    Ok(VramCap::Off)
                } else {
                    Err(E::invalid_value(serde::de::Unexpected::Str(value), &self))
                }
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}
impl Default for Allocation {
    fn default() -> Self {
        let settings = jinnxd_host::AllocationSettings::default();
        Self {
            min_block_bytes: settings.min_block_bytes,
            keep_empty_blocks: settings.keep_empty_blocks,
            preallocation: settings.preallocation,
            spare_blocks: settings.spare_blocks,
            preallocation_profile: settings.preallocation_profile,
            uma_vram_cap: match settings.uma_vram_cap {
                jinnxd_host::UmaVramCap::FromReserved => None,
                jinnxd_host::UmaVramCap::Off => Some(VramCap::Off),
                jinnxd_host::UmaVramCap::Bytes(bytes) => Some(VramCap::Bytes(bytes)),
            },
            uma_cap_max_redirect: settings.uma_cap_max_redirect,
        }
    }
}
impl Allocation {
    pub(crate) fn native_settings(&self) -> jinnxd_host::AllocationSettings {
        jinnxd_host::AllocationSettings {
            min_block_bytes: self.min_block_bytes,
            keep_empty_blocks: self.keep_empty_blocks,
            preallocation: self.preallocation,
            spare_blocks: self.spare_blocks,
            preallocation_profile: self.preallocation_profile.clone(),
            uma_vram_cap: match self.uma_vram_cap {
                None => jinnxd_host::UmaVramCap::FromReserved,
                Some(VramCap::Off) => jinnxd_host::UmaVramCap::Off,
                Some(VramCap::Bytes(bytes)) => jinnxd_host::UmaVramCap::Bytes(bytes),
            },
            uma_cap_max_redirect: self.uma_cap_max_redirect,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Window {
    pub width: u32,
    pub height: u32,
    /// Whether jinnxd opens in full screen.
    pub fullscreen: jinnxd_host::StartFullscreen,
    /// The frontend opens without its boot intro.
    pub skip_intro: bool,
    /// The frontend's decorations do not move.
    pub reduce_motion: bool,
    /// A running game in a window shows the status bar under it.
    pub status_bar: bool,
    /// A running game in full screen shows the status bar over its bottom.
    pub status_bar_fullscreen: bool,
    pub policy: jinnxd_host::WindowPolicy,
    pub hotkeys: jinnxd_host::HotkeyBindings,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Presentation {
    pub vsync: bool,
    pub color_space_passthrough: bool,
    pub anti_aliasing: AntiAliasing,
    pub scaling_filter: ScalingFilter,
    pub scaling_level: f32,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AntiAliasing {
    #[default]
    None,
    Fxaa,
    SmaaLow,
    SmaaMedium,
    SmaaHigh,
    SmaaUltra,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ScalingFilter {
    Nearest,
    #[default]
    Bilinear,
    Area,
    Fsr,
}
impl Presentation {
    pub(crate) fn native_settings(&self) -> jinnxd_host::PresentationSettings {
        use jinnxd_host::{AntiAliasing as NativeAa, ScalingFilter as NativeScale, SmaaQuality};
        jinnxd_host::PresentationSettings {
            anti_aliasing: match self.anti_aliasing {
                AntiAliasing::None => NativeAa::None,
                AntiAliasing::Fxaa => NativeAa::Fxaa,
                AntiAliasing::SmaaLow => NativeAa::Smaa(SmaaQuality::Low),
                AntiAliasing::SmaaMedium => NativeAa::Smaa(SmaaQuality::Medium),
                AntiAliasing::SmaaHigh => NativeAa::Smaa(SmaaQuality::High),
                AntiAliasing::SmaaUltra => NativeAa::Smaa(SmaaQuality::Ultra),
            },
            scaling_filter: match self.scaling_filter {
                ScalingFilter::Nearest => NativeScale::Nearest,
                ScalingFilter::Bilinear => NativeScale::Bilinear,
                ScalingFilter::Area => NativeScale::Area,
                ScalingFilter::Fsr => NativeScale::Fsr,
            },
            scaling_level: self.scaling_level,
        }
    }
}

impl Default for Window {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fullscreen: jinnxd_host::StartFullscreen::Automatic,
            skip_intro: false,
            reduce_motion: false,
            status_bar: true,
            status_bar_fullscreen: false,
            policy: jinnxd_host::WindowPolicy::default(),
            hotkeys: jinnxd_host::HotkeyBindings::default(),
        }
    }
}
impl Window {
    /// Where a running game shows the status bar.
    pub(crate) fn status_bar_choice(&self) -> jinnxd_host::frontend::StatusBarChoice {
        jinnxd_host::frontend::StatusBarChoice {
            window: self.status_bar,
            fullscreen: self.status_bar_fullscreen,
        }
    }
}
impl Default for Presentation {
    fn default() -> Self {
        Self {
            vsync: true,
            color_space_passthrough: false,
            anti_aliasing: AntiAliasing::None,
            scaling_filter: ScalingFilter::Bilinear,
            scaling_level: 80.0,
        }
    }
}
impl Default for Config {
    fn default() -> Self {
        Self {
            amiibo: Amiibo::default(),
            version: VERSION,
            window: Window::default(),
            presentation: Presentation::default(),
            allocation: Allocation::default(),
            title_directory: None,
            game_dirs: Vec::new(),
            paths: Paths::default(),
            launch: Launch::default(),
            system: System::default(),
            cpu: Cpu::default(),
            graphics: Graphics::default(),
            input: Input::default(),
            audio: Audio::default(),
            network: Network::default(),
            mods: Mods::default(),
            applets: Applets::default(),
            logging: jinnxd_diagnostics::logging::LogOptions::default(),
            debugger: jinnxd_diagnostics::debugger::DebuggerOptions::default(),
            switch: serde_json::Map::new(),
            switch2: serde_json::Map::new(),
        }
    }
}
impl Config {
    fn console_defaults(&self, target: GuestTarget) -> &serde_json::Map<String, serde_json::Value> {
        match target {
            GuestTarget::Nx1 => &self.switch,
            GuestTarget::Nx2 => &self.switch2,
        }
    }
    /// The settings games of `target` run with: these settings with the
    /// console's defaults laid over them, as [`apply_console_defaults`] lays
    /// them.
    pub(crate) fn for_console(&self, target: GuestTarget) -> Result<Self, String> {
        let mut document = serde_json::to_value(self).map_err(|error| error.to_string())?;
        apply_console_defaults(&mut document, target);
        serde_json::from_value(document)
            .map_err(|error| format!("invalid {} settings: {error}", target.key()))
    }
    pub(crate) fn parse(json: &str) -> Result<Self, String> {
        let mut value: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("invalid configuration: {e}"))?;
        if value.get("version").and_then(serde_json::Value::as_u64) == Some(1) {
            for field in [
                "paths", "launch", "system", "cpu", "graphics", "input", "audio", "network",
                "applets", "logging", "debugger",
            ] {
                if value.get(field).is_some() {
                    return Err(format!("{field} requires configuration version 2"));
                }
            }
        }
        if let Some(version) = value.get("version").and_then(serde_json::Value::as_u64)
            && version < FIRST_VERSION_WITH_CONSOLE_DEFAULTS
        {
            for target in GuestTarget::ALL {
                if value.get(target.key()).is_some() {
                    return Err(format!(
                        "{} requires configuration version {FIRST_VERSION_WITH_CONSOLE_DEFAULTS}",
                        target.key()
                    ));
                }
            }
        }
        migrate(&mut value);
        let config: Self =
            serde_json::from_value(value).map_err(|e| format!("invalid configuration: {e}"))?;

        Ok(config)
    }
    pub(crate) fn validate(&self) -> Result<(), String> {
        let config = self;
        if !(1..=VERSION).contains(&config.version) {
            return Err(format!(
                "unsupported configuration version {}",
                config.version
            ));
        }
        if !(1..=16384).contains(&config.window.width)
            || !(1..=16384).contains(&config.window.height)
        {
            return Err("window dimensions must be between 1 and 16384".into());
        }
        if !config.presentation.scaling_level.is_finite() {
            return Err("presentation scaling level must be finite".into());
        }
        if config
            .mods
            .repository
            .as_deref()
            .is_some_and(|repository| !valid_mod_repository(repository))
        {
            return Err(
                "the mod repository must be an http or https URL or an absolute folder".into(),
            );
        }
        if !(0.0..=100.0).contains(&config.presentation.scaling_level) {
            return Err("presentation scaling level must be between 0 and 100".into());
        }
        self.validate_launch_settings()?;
        for target in GuestTarget::ALL {
            let defaults = self.console_defaults(target);
            if defaults.is_empty() {
                continue;
            }
            if let Some(key) = first_setting(defaults, "", &|key| !console_setting(key, target)) {
                return Err(format!(
                    "{}.{key} is not a setting {target} defaults can hold",
                    target.key()
                ));
            }
            self.for_console(target)?.validate()?;
        }
        Ok(())
    }
}

/// The dotted name of the first setting in `settings` that `matches` accepts.
fn first_setting(
    settings: &serde_json::Map<String, serde_json::Value>,
    prefix: &str,
    matches: &dyn Fn(&str) -> bool,
) -> Option<String> {
    settings.iter().find_map(|(key, value)| {
        let name = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match value.as_object() {
            Some(group) => first_setting(group, &name, matches),
            None => matches(&name).then_some(name),
        }
    })
}

/// Lays the settings of `source` over `document`, keeping those of `document`
/// that `source` leaves out.
pub(crate) fn merge(document: &mut serde_json::Value, source: &serde_json::Value) {
    merge_settings(document, source, "", &|_| true);
}

/// As [`merge`], taking only the settings of `source` whose dotted name
/// `take` accepts.
fn merge_settings(
    document: &mut serde_json::Value,
    source: &serde_json::Value,
    prefix: &str,
    take: &dyn Fn(&str) -> bool,
) {
    let (Some(document), Some(source)) = (document.as_object_mut(), source.as_object()) else {
        if take(prefix) {
            *document = source.clone();
        }
        return;
    };
    for (key, value) in source {
        let name = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        if value.is_object() {
            merge_settings(
                document.entry(key).or_insert_with(|| serde_json::json!({})),
                value,
                &name,
                take,
            );
        } else if take(&name) {
            document.insert(key.clone(), value.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guest_logging_defaults_yield_to_explicit_filters() {
        use jinnxd_diagnostics::logging::Level;
        let explicit = Config::parse(r#"{"version":2,"logging":{"enabled_levels":["Info"],"filtered_classes":["ServiceFs"]}}"#).unwrap();
        assert_eq!(explicit.logging.enabled_levels, [Level::Info].into());
        assert_eq!(
            explicit.logging.filtered_classes,
            ["ServiceFs".into()].into()
        );
        let empty = Config::parse(r#"{"version":2,"logging":{"enabled_levels":[]}}"#).unwrap();
        assert!(empty.logging.enabled_levels.is_empty());
        let defaults = [
            Config::default(),
            Config::parse(r#"{"version":1}"#).unwrap(),
            Config::parse(r#"{"version":2}"#).unwrap(),
            Config::parse(r#"{"version":2,"logging":{}}"#).unwrap(),
            Config::parse(r#"{"version":2,"logging":{"console":false}}"#).unwrap(),
        ];
        for config in defaults {
            assert_eq!(
                config.logging.enabled_levels,
                [
                    Level::Info,
                    Level::Warning,
                    Level::Error,
                    Level::Guest,
                    Level::Stub
                ]
                .into()
            );
            assert!(config.logging.filtered_classes.is_empty());
        }
    }
    #[test]
    fn omitted_scaling_is_bilinear_and_explicit_nearest_survives() {
        use jinnxd_host::ScalingFilter as NativeFilter;
        for config in [
            Config::default(),
            Config {
                presentation: Presentation {
                    scaling_filter: ScalingFilter::default(),
                    ..Default::default()
                },
                ..Default::default()
            },
            Config::parse(r#"{"version":1}"#).unwrap(),
            Config::parse(r#"{"version":1,"presentation":{"vsync":false}}"#).unwrap(),
        ] {
            assert_eq!(
                config.host_options().presentation.scaling_filter,
                NativeFilter::Bilinear
            );
        }
        let explicit =
            Config::parse(r#"{"version":1,"presentation":{"scaling_filter":"nearest"}}"#).unwrap();
        assert_eq!(
            explicit.host_options().presentation.scaling_filter,
            NativeFilter::Nearest
        );
    }
    /// Settings files written while Start in full screen was a flag keep its
    /// meaning, and a file without it starts with Automatic.
    #[test]
    fn start_fullscreen_reads_flags_and_absence() {
        use jinnxd_host::StartFullscreen;
        for (window, start) in [
            (r#"{"fullscreen":false}"#, StartFullscreen::Off),
            (r#"{"fullscreen":true}"#, StartFullscreen::On),
            ("{}", StartFullscreen::Automatic),
        ] {
            let text = format!(r#"{{"version":2,"window":{window}}}"#);
            assert_eq!(
                Config::parse(&text).unwrap().window.fullscreen,
                start,
                "{window}"
            );
        }
    }
    #[test]
    fn file_settings_override_only_supplied_defaults() {
        let c = Config::parse(r#"{"version":1,"window":{"width":640,"fullscreen":true},"presentation":{"vsync":false}}"#).unwrap();
        assert_eq!(
            c.window,
            Window {
                width: 640,
                height: 720,
                fullscreen: jinnxd_host::StartFullscreen::On,
                ..Window::default()
            }
        );
        assert!(!c.presentation.vsync);
        assert_eq!(
            Config::parse(r#"{"version":1}"#).unwrap(),
            Config {
                version: 1,
                ..Config::default()
            }
        );
    }
    #[test]
    fn rejects_inert_fields_versions_and_unsafe_window_dimensions() {
        for json in [
            r#"{"version":5}"#,
            r#"{"version":1,"switch2":{"graphics":{"resolution_scale":2.0}}}"#,
            r#"{"version":3,"switch2":{"graphics":{"resolution_scale":2.0}}}"#,
            r#"{"version":1,"game":"x.nro"}"#,
            r#"{"version":1,"window":{"width":0}}"#,
            r#"{"version":1,"window":{"height":65536}}"#,
            r#"{"version":1,"presentation":{"fps":60}}"#,
            r#"{"window":{}}"#,
            r#"{"version":1,"window":{"width":-1}}"#,
        ] {
            assert!(
                Config::parse(json).and_then(|c| c.validate()).is_err(),
                "accepted {json}"
            );
        }
    }
    #[test]
    fn console_defaults_apply_to_their_console_only() {
        let json = r#"{
            "version": 4,
            "graphics": { "resolution_scale": 1.0 },
            "switch": { "graphics": { "resolution_scale": 2.0 } },
            "switch2": { "graphics": { "resolution_scale": 1.5 } }
        }"#;
        let config = Config::parse(json).unwrap();
        config.validate().unwrap();
        let switch = config.for_console(GuestTarget::Nx1).unwrap();
        let switch2 = config.for_console(GuestTarget::Nx2).unwrap();
        assert_eq!(switch.graphics.resolution_scale, 2.0);
        assert_eq!(switch2.graphics.resolution_scale, 1.5);
        assert!(switch2.switch.is_empty() && switch2.switch2.is_empty());
        for invalid in [
            r#"{"version":4,"switch2":{"graphics":{"resolution_scale":0.0}}}"#,
            r#"{"version":4,"switch2":{"system":{"dram_size":"gi_b8"}}}"#,
            r#"{"version":4,"switch":{"launch":{"arguments":"-x"}}}"#,
            r#"{"version":4,"switch":{"window":{"width":640}}}"#,
        ] {
            assert!(
                Config::parse(invalid).and_then(|c| c.validate()).is_err(),
                "accepted {invalid}"
            );
        }
    }
    #[test]
    fn presentation_effect_settings_are_accepted_and_validated() {
        for anti_aliasing in [
            "none",
            "fxaa",
            "smaa_low",
            "smaa_medium",
            "smaa_high",
            "smaa_ultra",
        ] {
            for scaling_filter in ["nearest", "bilinear", "area", "fsr"] {
                let json = format!(
                    r#"{{"version":1,"presentation":{{"anti_aliasing":"{anti_aliasing}","scaling_filter":"{scaling_filter}","scaling_level":50.0}}}}"#
                );
                assert!(
                    Config::parse(&json)
                        .and_then(|config| config.validate())
                        .is_ok(),
                    "rejected {json}"
                );
            }
        }
        for json in [
            r#"{"version":1,"presentation":{"anti_aliasing":"invalid"}}"#,
            r#"{"version":1,"presentation":{"scaling_filter":"invalid"}}"#,
            r#"{"version":1,"presentation":{"scaling_level":1e100}}"#,
        ] {
            assert!(
                Config::parse(json)
                    .and_then(|config| config.validate())
                    .is_err()
            );
        }
    }
}
