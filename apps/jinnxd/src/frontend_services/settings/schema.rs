//! The Settings fields: each field's category, label, help and the setting it
//! edits, how it shows and how a new value is read.
use super::{
    super::store::{self, Result, lookup},
    GPU_PATH, STATUS_BAR, STATUS_BAR_FULLSCREEN, clock,
};
use crate::config::{FIXED_START_TIME, LANGUAGES, LOG_CLASSES, MATCH_HOST_TIME, TIME_OFFSET};
use jinnxd_content::GuestTarget;
use jinnxd_host::frontend::services::{
    Choice, SWITCH2_CPU_REQUIRED, SettingApplies, SettingEditor, SettingField, SettingValue,
    SettingsScope, TextField,
};
use serde_json::{Value as Json, json};

pub(super) struct Field {
    /// The field's identifier, which the Settings screen sends back with each
    /// edit.
    pub key: &'static str,
    pub category: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    /// When a saved change applies; none for a fact shown read only.
    pub applies: Option<Applies>,
}

/// When a saved change of a field's setting applies.
#[derive(Clone, Copy)]
pub(super) enum Applies {
    /// The setting is read each time it is used.
    Saved,
    /// A running game takes the saved value through this change.
    RunningGame(Live),
    GameStart,
    JinnxdStart,
}
/// How a running game takes a saved value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Live {
    Volume,
    ResolutionScale,
    Vsync,
    /// The frame rate VSync Custom paces at.
    CustomRefreshRate,
    /// The scaling filter, its sharpness and anti-aliasing.
    Presentation,
    /// The status bar in a window and in full screen.
    StatusBar,
}
impl Applies {
    pub(super) fn shown(self) -> SettingApplies {
        match self {
            Self::Saved => SettingApplies::Saved,
            Self::RunningGame(_) => SettingApplies::RunningGame,
            Self::GameStart => SettingApplies::GameStart,
            Self::JinnxdStart => SettingApplies::JinnxdStart,
        }
    }
}

/// An option's stored value.
#[derive(Clone, Copy)]
pub(super) enum Literal {
    Name(&'static str),
    Whole(u64),
    Real(f64),
    Flag(bool),
    /// No value: the setting's default where that is none.
    Unset,
}
impl Literal {
    fn json(self) -> Json {
        match self {
            Self::Name(name) => name.into(),
            Self::Whole(value) => value.into(),
            Self::Real(value) => json!(value),
            Self::Flag(value) => value.into(),
            Self::Unset => Json::Null,
        }
    }
}
type Options = &'static [(&'static str, Literal)];

pub(super) enum Kind {
    /// One of `options` at `path`.
    Choices {
        path: &'static str,
        options: Options,
    },
    /// A number at `path`, shown multiplied by `scale` and followed by `suffix`.
    Number {
        path: &'static str,
        minimum: f64,
        maximum: f64,
        whole: bool,
        scale: f64,
        suffix: &'static str,
    },
    /// Text at `path`; empty text stores none.
    Text {
        path: &'static str,
        maximum: usize,
        valid: fn(&str) -> bool,
        invalid: &'static str,
        password: bool,
        generate: Option<fn() -> String>,
    },
    /// 1× to 4× of `graphics.resolution_scale`, or Custom, which keeps it.
    ResolutionScale,
    Language,
    /// The level is among `logging.enabled_levels`.
    LogLevel(&'static str),
    LogClasses,
    /// Logs are written to the `logs` folder, or not at all.
    FileLog,
    /// Use system time: listed in a game's settings, set in all games.
    FollowHostClock,
    /// Fixed start time: on stores the date and time shown, off clears it.
    FixedClock,
    Clock,
    TimeZone,
    LanInterface,
    /// The Keys and firmware page, all games only.
    SystemFiles,
    /// Whether this computer's CPU runs Switch 2 games; shown read only for
    /// Switch 2 games.
    Switch2Cpu,
    /// The memory every Switch 2 game runs with; shown read only for Switch 2
    /// games.
    Switch2Memory,
}

/// What a field's options come from beyond the schema.
pub(super) struct Catalogs {
    /// Available time zones, sorted; `UTC` if the list could not be read.
    pub zones: Vec<String>,
    /// The LAN interface options after Default: the adapter's label and ID.
    pub adapters: Vec<(String, String)>,
}
/// What a field is described against.
pub(super) struct Context<'a> {
    pub catalogs: &'a Catalogs,
    pub scope: SettingsScope,
    /// The date and time Set clock staged, as Unix seconds.
    pub clock_target: Option<i64>,
    pub now: i64,
}

const ON_OFF: Options = &[("On", Literal::Flag(true)), ("Off", Literal::Flag(false))];
const FILE_LOG: &str = "logging.file_directory";
const LOG_LEVELS: &str = "logging.enabled_levels";
const LOG_FOLDER: &str = "logs";
const RESOLUTION: &str = "graphics.resolution_scale";
const CUSTOM: &str = "-1";
/// The most characters a number's keyboard accepts.
const NUMBER_LENGTH: usize = 32;

/// A field whose saved changes apply as `$applies`; without it, a fact shown
/// read only.
macro_rules! field {
    ($key:literal, $category:literal, $label:literal, $help:literal, $kind:expr) => {
        Field {
            key: $key,
            category: $category,
            label: $label,
            help: $help,
            kind: $kind,
            applies: None,
        }
    };
    ($key:literal, $category:literal, $label:literal, $help:literal, $kind:expr, $applies:expr) => {
        Field {
            key: $key,
            category: $category,
            label: $label,
            help: $help,
            kind: $kind,
            applies: Some($applies),
        }
    };
}
use Applies::{GameStart, JinnxdStart, RunningGame, Saved};
const fn toggle(path: &'static str) -> Kind {
    Kind::Choices {
        path,
        options: ON_OFF,
    }
}
const fn whole(path: &'static str, minimum: f64, maximum: f64) -> Kind {
    Kind::Number {
        path,
        minimum,
        maximum,
        whole: true,
        scale: 1.0,
        suffix: "",
    }
}

/// Every field in screen order: categories in their first field's order.
pub(super) const FIELDS: &[Field] = &[
    field!(
        "ResScale",
        "Graphics",
        "Game resolution",
        "Renders the game at a higher resolution. Emulated GPU only.",
        Kind::ResolutionScale,
        RunningGame(Live::ResolutionScale)
    ),
    field!(
        "ResScaleCustom",
        "Graphics",
        "Custom resolution",
        "Scale for Custom resolution.",
        Kind::Number {
            path: RESOLUTION,
            minimum: 0.1,
            maximum: 16.0,
            whole: false,
            scale: 1.0,
            suffix: "×",
        },
        RunningGame(Live::ResolutionScale)
    ),
    field!(
        "AspectRatio",
        "Graphics",
        "Aspect ratio",
        "How the game fits the screen.",
        Kind::Choices {
            path: "graphics.aspect_ratio",
            options: &[
                ("4:3", Literal::Name("fixed4x3")),
                ("16:9", Literal::Name("fixed16x9")),
                ("16:10", Literal::Name("fixed16x10")),
                ("21:9", Literal::Name("fixed21x9")),
                ("32:9", Literal::Name("fixed32x9")),
                ("Stretch", Literal::Name("stretched")),
            ],
        },
        GameStart
    ),
    field!(
        "ScalingFilter",
        "Graphics",
        "Scaling filter",
        "How the game is upscaled to the screen.",
        Kind::Choices {
            path: "presentation.scaling_filter",
            options: &[
                ("Bilinear", Literal::Name("bilinear")),
                ("Nearest", Literal::Name("nearest")),
                ("Fsr", Literal::Name("fsr")),
                ("Area", Literal::Name("area")),
            ],
        },
        RunningGame(Live::Presentation)
    ),
    field!(
        "ScalingFilterLevel",
        "Graphics",
        "Filter sharpness",
        "FSR sharpness, from 0 to 100.",
        whole("presentation.scaling_level", 0.0, 100.0),
        RunningGame(Live::Presentation)
    ),
    field!(
        "AntiAliasing",
        "Graphics",
        "Anti-aliasing",
        "Smooths edges in the game output.",
        Kind::Choices {
            path: "presentation.anti_aliasing",
            options: &[
                ("None", Literal::Name("none")),
                ("Fxaa", Literal::Name("fxaa")),
                ("Smaa Low", Literal::Name("smaa_low")),
                ("Smaa Medium", Literal::Name("smaa_medium")),
                ("Smaa High", Literal::Name("smaa_high")),
                ("Smaa Ultra", Literal::Name("smaa_ultra")),
            ],
        },
        RunningGame(Live::Presentation)
    ),
    field!(
        "MaxAnisotropy",
        "Graphics",
        "Texture filtering",
        "Improves texture detail at an angle.",
        Kind::Choices {
            path: "graphics.max_anisotropy",
            options: &[
                ("Auto", Literal::Real(-1.0)),
                ("2×", Literal::Real(2.0)),
                ("4×", Literal::Real(4.0)),
                ("8×", Literal::Real(8.0)),
                ("16×", Literal::Real(16.0)),
            ],
        },
        GameStart
    ),
    field!(
        "VSyncMode",
        "Graphics",
        "VSync",
        "Limit or unlock frame rate.",
        Kind::Choices {
            path: "system.vsync",
            options: &[
                ("Console", Literal::Name("switch")),
                ("Unbounded", Literal::Name("unbounded")),
                ("Custom", Literal::Name("custom")),
            ],
        },
        RunningGame(Live::Vsync)
    ),
    field!(
        "CustomVSyncInterval",
        "Graphics",
        "Custom frame limit",
        "Frames per second when VSync is Custom.",
        whole("system.custom_refresh_rate", 1.0, 1000.0),
        RunningGame(Live::CustomRefreshRate)
    ),
    field!(
        "GpuPath",
        "Graphics",
        "GPU path",
        "Host driver uses this GPU directly; Emulated GPU emulates the console's GPU. Automatic uses Host driver for games it can serve.",
        Kind::Choices {
            path: GPU_PATH,
            options: &[
                ("Automatic", Literal::Name("automatic")),
                ("Emulated GPU", Literal::Name("emulated")),
                ("Host driver", Literal::Name("host")),
            ],
        },
        GameStart
    ),
    field!(
        "GpuAccuracy",
        "Graphics",
        "GPU accuracy",
        "Fast skips the console's color rounding on non-NVIDIA GPUs.",
        Kind::Choices {
            path: "graphics.gpu_accuracy",
            options: &[
                ("Accurate", Literal::Name("accurate")),
                ("Fast", Literal::Name("fast")),
            ],
        },
        JinnxdStart
    ),
    field!(
        "ShadingRate",
        "Graphics",
        "Shading rate",
        "Full shades every pixel where the game shades some regions coarsely: more fragment shading work and no shading rate images to convert, and the picture can differ from the console's in those regions. Host driver only.",
        Kind::Choices {
            path: "graphics.shading_rate",
            options: &[
                ("Game", Literal::Name("game")),
                ("Full", Literal::Name("full")),
            ],
        },
        JinnxdStart
    ),
    field!(
        "TaskStage",
        "Graphics",
        "Task stage",
        "Compute runs a game's task shaders as compute work before each draw, which avoids the GPU's task stage at the cost of an extra pass per draw. Host driver only.",
        Kind::Choices {
            path: "graphics.task_stage",
            options: &[
                ("Native", Literal::Name("native")),
                ("Compute", Literal::Name("compute")),
            ],
        },
        GameStart
    ),
    field!(
        "GpuTime",
        "Graphics",
        "GPU time",
        "Real reports the host GPU's real time to the game, as the console does: a game that sizes its picture by GPU time then lowers its resolution on a slower GPU to keep its frame rate. Fast reports a fraction of it, which keeps such a game at its largest size.",
        Kind::Choices {
            path: "graphics.gpu_time",
            options: &[
                ("Fast", Literal::Name("fast")),
                ("Real", Literal::Name("real")),
            ],
        },
        GameStart
    ),
    field!(
        "LargeLevelConversion",
        "Graphics",
        "Large texture levels",
        "Over frames converts the large mipmap levels of the ASTC textures a game loads over the following frames, so a game that loads many textures at once keeps its frame rate; until then those textures show at lower detail. At load converts each texture whole when it loads, as do devices that cannot limit the levels a texture is sampled from. Host driver only.",
        Kind::Choices {
            path: "graphics.large_level_conversion",
            options: &[
                ("Over frames", Literal::Name("over_frames")),
                ("At load", Literal::Name("at_load")),
            ],
        },
        GameStart
    ),
    field!(
        "EnableShaderCache",
        "Graphics",
        "Shader cache",
        "Reduces stutter.",
        toggle("graphics.shader_cache"),
        GameStart
    ),
    field!(
        "EnableTextureRecompression",
        "Graphics",
        "Texture recompression",
        "Reduces texture memory use; may affect image quality.",
        toggle("graphics.texture_recompression"),
        GameStart
    ),
    field!(
        "EnableGpuAstcConversion",
        "Graphics",
        "GPU texture conversion",
        "Converts ASTC textures on the GPU where it can.",
        toggle("graphics.gpu_astc_conversion"),
        GameStart
    ),
    field!(
        "EnableMacroHLE",
        "Graphics",
        "Graphics macro acceleration",
        "Faster GPU emulation. Turn off if graphics break.",
        toggle("graphics.macro_hle"),
        GameStart
    ),
    field!(
        "AudioVolume",
        "Audio",
        "Volume",
        "",
        Kind::Number {
            path: "audio.volume",
            minimum: 0.0,
            maximum: 100.0,
            whole: false,
            scale: 100.0,
            suffix: "%",
        },
        RunningGame(Live::Volume)
    ),
    field!(
        "AudioBackend",
        "Audio",
        "Audio output",
        "",
        Kind::Choices {
            path: "audio.backend",
            options: &[
                ("Native", Literal::Name("native")),
                ("No audio", Literal::Name("dummy"))
            ],
        },
        GameStart
    ),
    field!(
        "EnablePtc",
        "CPU",
        "Translation cache",
        "Faster game startup.",
        toggle("cpu.persistent_cache"),
        GameStart
    ),
    field!(
        "EnableLowPowerPtc",
        "CPU",
        "Low-power cache loading",
        "Slower load, lower CPU use.",
        toggle("cpu.low_power_cache"),
        GameStart
    ),
    field!(
        "TickScalar",
        "CPU",
        "Turbo speed",
        "Speed while Turbo is on.",
        whole("system.tick_scalar", 50.0, 1000.0),
        GameStart
    ),
    field!(
        "DramSize",
        "CPU",
        "Emulated memory",
        "Memory available to Switch games. Most games expect 4 GiB.",
        Kind::Choices {
            path: "system.dram_size",
            options: &[
                ("4 GiB", Literal::Name("gi_b4")),
                ("6 GiB", Literal::Name("gi_b6")),
                ("8 GiB", Literal::Name("gi_b8")),
                ("12 GiB", Literal::Name("gi_b12")),
            ],
        },
        GameStart
    ),
    field!(
        "Switch2Memory",
        "CPU",
        "Emulated memory",
        "",
        Kind::Switch2Memory
    ),
    field!(
        "KeysAndFirmware",
        "System",
        "Keys and firmware",
        "Install keys for encrypted Switch games. Firmware is optional.",
        Kind::SystemFiles,
        GameStart
    ),
    field!(
        "DockedMode",
        "System",
        "Console mode",
        "Switch it for a running game in Game controls.",
        Kind::Choices {
            path: "system.docked",
            options: &[
                ("Docked", Literal::Flag(true)),
                ("Handheld", Literal::Flag(false))
            ],
        },
        GameStart
    ),
    field!(
        "SystemLanguage",
        "System",
        "Game language",
        "Language requested from games that support it.",
        Kind::Language,
        GameStart
    ),
    field!(
        "SystemRegion",
        "System",
        "Region",
        "Region reported to the game.",
        Kind::Choices {
            path: "system.region",
            options: &[
                ("Japan", Literal::Name("japan")),
                ("USA", Literal::Name("usa")),
                ("Europe", Literal::Name("europe")),
                ("Australia", Literal::Name("australia")),
                ("China", Literal::Name("china")),
                ("Korea", Literal::Name("korea")),
                ("Taiwan", Literal::Name("taiwan")),
            ],
        },
        GameStart
    ),
    field!("Switch2Cpu", "System", "CPU", "", Kind::Switch2Cpu),
    field!(
        "EnableFsIntegrityChecks",
        "System",
        "File integrity checks",
        "Checks Switch NSP, XCI and NCA game data while reading it.",
        toggle("system.integrity_checks"),
        GameStart
    ),
    field!(
        "IgnoreMissingServices",
        "System",
        "Ignore missing services",
        "May help games that crash. Can cause bugs.",
        toggle("system.ignore_missing_services"),
        GameStart
    ),
    field!(
        "MatchSystemTime",
        "System",
        "Use system time",
        "Match this computer's clock.",
        Kind::FollowHostClock,
        GameStart
    ),
    field!(
        "FixedStartTime",
        "System",
        "Fixed start time",
        "Every launch starts at the same date and time.",
        Kind::FixedClock,
        GameStart
    ),
    field!(
        "SystemTimeOffset",
        "System",
        "Date and time",
        "",
        Kind::Clock,
        GameStart
    ),
    field!(
        "SystemTimeZone",
        "System",
        "Time zone",
        "",
        Kind::TimeZone,
        GameStart
    ),
    field!(
        "SkipIntro",
        "System",
        "Skip intro",
        "Starts jinnxd without the intro.",
        toggle("window.skip_intro"),
        JinnxdStart
    ),
    field!(
        "ReduceMotion",
        "System",
        "Reduce motion",
        "Keeps the library still: the mist doesn't drift, the games don't slide and a starting game doesn't burn.",
        toggle("window.reduce_motion"),
        JinnxdStart
    ),
    field!(
        "Fullscreen",
        "System",
        "Start in full screen",
        "Automatic opens jinnxd in full screen inside gamescope, such as Steam's game mode, and in a window elsewhere. The Full screen shortcut switches at any time.",
        Kind::Choices {
            path: "window.fullscreen",
            options: &[
                ("Automatic", Literal::Unset),
                ("On", Literal::Flag(true)),
                ("Off", Literal::Flag(false)),
            ],
        },
        JinnxdStart
    ),
    field!(
        "StatusBar",
        "System",
        "Status bar in a window",
        "Shows the frame rate, the game's resolution and other details under a game running in a window. The pause menu shows or hides it at once.",
        toggle(STATUS_BAR),
        RunningGame(Live::StatusBar)
    ),
    field!(
        "StatusBarFullscreen",
        "System",
        "Status bar in full screen",
        "Shows the status bar over the bottom of a game running in full screen, so the game keeps its size. The pause menu shows or hides it at once.",
        toggle(STATUS_BAR_FULLSCREEN),
        RunningGame(Live::StatusBar)
    ),
    field!(
        "FsGlobalAccessLogMode",
        "Diagnostics",
        "Filesystem access log",
        "Where the game's file access records go.",
        Kind::Choices {
            path: "system.fs_access_log_mode",
            options: &[
                ("None", Literal::Whole(0)),
                ("Console", Literal::Whole(1)),
                ("SD card", Literal::Whole(2)),
                ("Console and SD card", Literal::Whole(3)),
            ],
        },
        GameStart
    ),
    field!(
        "LoggingEnableInfo",
        "Diagnostics",
        "Information messages",
        "General activity.",
        Kind::LogLevel("Info"),
        GameStart
    ),
    field!(
        "LoggingEnableWarn",
        "Diagnostics",
        "Warning messages",
        "Possible problems.",
        Kind::LogLevel("Warning"),
        GameStart
    ),
    field!(
        "LoggingEnableError",
        "Diagnostics",
        "Error messages",
        "Errors in the log.",
        Kind::LogLevel("Error"),
        GameStart
    ),
    field!(
        "LoggingEnableGuest",
        "Diagnostics",
        "Game messages",
        "Messages produced by the game.",
        Kind::LogLevel("Guest"),
        GameStart
    ),
    field!(
        "LoggingEnableStub",
        "Diagnostics",
        "Stub messages",
        "Unfinished features the game used.",
        Kind::LogLevel("Stub"),
        GameStart
    ),
    field!(
        "LoggingEnableDebug",
        "Diagnostics",
        "Debug messages",
        "Detailed diagnostics. Can reduce performance.",
        Kind::LogLevel("Debug"),
        GameStart
    ),
    field!(
        "LoggingEnableTrace",
        "Diagnostics",
        "Trace messages",
        "Very detailed. Can reduce performance.",
        Kind::LogLevel("Trace"),
        GameStart
    ),
    field!(
        "LoggingEnableFsAccessLog",
        "Diagnostics",
        "Filesystem access messages",
        "File access in the log.",
        Kind::LogLevel("AccessLog"),
        GameStart
    ),
    field!(
        "LoggingEnableNetLog",
        "Diagnostics",
        "Network messages",
        "Network activity in the log.",
        Kind::LogLevel("NetLog"),
        GameStart
    ),
    field!(
        "LoggingFilteredClasses",
        "Diagnostics",
        "Log classes",
        "Choose specific classes, or All classes.",
        Kind::LogClasses,
        GameStart
    ),
    field!(
        "EnableFileLog",
        "Diagnostics",
        "Save log to file",
        "Writes diagnostic records to the Logs folder.",
        Kind::FileLog,
        GameStart
    ),
    field!(
        "EnableInternetAccess",
        "Network",
        "Internet access",
        "Lets games go online.",
        toggle("network.internet_access"),
        GameStart
    ),
    field!(
        "MultiplayerMode",
        "Network",
        "Multiplayer",
        "How to find other players.",
        Kind::Choices {
            path: "network.multiplayer",
            options: &[
                ("Off", Literal::Name("disabled")),
                ("Online (RyuLDN)", Literal::Name("ldn_ryu")),
                ("Local network", Literal::Name("ldn_mitm")),
            ],
        },
        GameStart
    ),
    field!(
        "MultiplayerDisableP2p",
        "Network",
        "Disable peer-to-peer",
        "",
        toggle("network.disable_p2p"),
        GameStart
    ),
    field!(
        "MultiplayerLanInterfaceId",
        "Network",
        "LAN interface",
        "Network adapter for local play.",
        Kind::LanInterface,
        GameStart
    ),
    field!(
        "MultiplayerLdnPassphrase",
        "Network",
        "Private network code",
        "Share a code to play privately.",
        Kind::Text {
            path: "network.passphrase",
            maximum: PRIVATE_NETWORK_PREFIX.len() + CODE_DIGITS,
            valid: valid_code,
            invalid: "Invalid code. Use Generate code.",
            password: true,
            generate: Some(generate_code),
        },
        GameStart
    ),
    field!(
        "LdnServer",
        "Network",
        "RyuLDN server",
        "Server address, e.g. ldn.example.org",
        Kind::Text {
            path: "network.server",
            maximum: 254,
            valid: valid_server,
            invalid: "Enter a server name or IP address only.",
            password: false,
            generate: None,
        },
        GameStart
    ),
    field!(
        "ModRepository",
        "Network",
        "Mod repository",
        "Where the Mods menu finds mods to install: a web address or a folder. Empty shows installed mods only.",
        Kind::Text {
            path: "mods.repository",
            maximum: 2048,
            valid: valid_repository,
            invalid: "Enter an http or https address or a full folder path.",
            password: false,
            generate: None,
        },
        Saved
    ),
    field!(
        "EnableOnlineAmiibo",
        "Network",
        "Online Amiibo catalogue",
        "Downloads the Amiibo catalogue and pictures for Scan Amiibo.",
        toggle("network.online_amiibo"),
        Saved
    ),
];

pub(super) fn field(key: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|field| field.key == key)
}

/// The label of the field that edits the setting at `path`, and `value` as the field shows it;
/// none for a setting no field edits.
pub(in crate::frontend_services) fn shown(
    path: &str,
    value: &Json,
) -> Option<(&'static str, String)> {
    let field = FIELDS
        .iter()
        .find(|field| field.kind.path() == Some(path))?;
    let text = match &field.kind {
        Kind::Choices { options, .. } => options
            .iter()
            .find(|(_, literal)| literal.json() == *value)
            .map(|(label, _)| (*label).to_owned()),
        Kind::Number { scale, suffix, .. } => value
            .as_f64()
            .map(|number| format!("{}{suffix}", number * scale)),
        _ => None,
    };
    let text = text.unwrap_or_else(|| match value {
        Json::String(text) => text.clone(),
        other => other.to_string(),
    });
    Some((field.label, text))
}

impl Kind {
    /// The setting the field edits.
    pub(super) fn path(&self) -> Option<&'static str> {
        Some(match self {
            Self::Choices { path, .. } | Self::Number { path, .. } | Self::Text { path, .. } => {
                path
            }
            Self::ResolutionScale => RESOLUTION,
            Self::Language => "system.language",
            Self::LogLevel(_) => LOG_LEVELS,
            Self::LogClasses => "logging.filtered_classes",
            Self::FileLog => FILE_LOG,
            Self::FollowHostClock => MATCH_HOST_TIME,
            Self::FixedClock => FIXED_START_TIME,
            Self::Clock => TIME_OFFSET,
            Self::TimeZone => "system.timezone",
            Self::LanInterface => "network.lan_interface",
            Self::SystemFiles | Self::Switch2Cpu | Self::Switch2Memory => return None,
        })
    }
}
impl Field {
    /// Whether `scope` lists the field: the fields it can set, and in a
    /// game's settings also the clock, which is set in All games.
    pub(super) fn listed_for(&self, scope: SettingsScope) -> bool {
        if matches!(self.kind, Kind::Switch2Cpu | Kind::Switch2Memory) {
            return scope.target() == Some(GuestTarget::Nx2);
        }
        match (scope, &self.kind) {
            (SettingsScope::AllGames, _) => true,
            (
                SettingsScope::Game { .. },
                Kind::FollowHostClock | Kind::FixedClock | Kind::Clock,
            ) => true,
            _ => self.settable(scope).is_ok(),
        }
    }
    /// Whether `scope` can set the field, or why not. Keys and firmware
    /// belong to All games; the Switch 2 facts are read only everywhere.
    fn settable(&self, scope: SettingsScope) -> Result<()> {
        match self.kind.path() {
            Some(path) => store::settable(scope, path),
            None if matches!(self.kind, Kind::SystemFiles) && scope != SettingsScope::AllGames => {
                Err(store::SET_IN_ALL_GAMES.into())
            }
            None => Ok(()),
        }
    }

    pub(super) fn describe(&'static self, values: &Json, context: &Context) -> SettingField {
        let stored = self.kind.path().and_then(|path| lookup(values, path));
        let mut help = self.help.to_owned();
        let (value, display, editor) = match &self.kind {
            Kind::Choices { options, .. } => {
                let options = options
                    .iter()
                    .map(|&(label, value)| (label.to_owned(), value.json()));
                choices(options.collect(), stored)
            }
            Kind::ResolutionScale => {
                let custom = (String::from("Custom"), Json::from(-1));
                let mut options: Vec<_> = (1..=4)
                    .map(|scale| (format!("{scale}×"), Json::from(scale)))
                    .collect();
                options.push(custom);
                let integral = stored
                    .and_then(Json::as_f64)
                    .filter(|scale| [1.0, 2.0, 3.0, 4.0].contains(scale));
                choices(options, Some(&integral.map_or(Json::from(-1), Json::from)))
            }
            Kind::Language => choices(
                LANGUAGES
                    .iter()
                    .map(|(code, name)| (humanize(name), Json::from(*code)))
                    .collect(),
                stored,
            ),
            Kind::TimeZone => {
                let (parts, zone_help) = time_zone(stored, context.catalogs);
                help = zone_help.into();
                parts
            }
            Kind::LanInterface => {
                let mut options = vec![(String::from("Default"), Json::from("0"))];
                options.extend(
                    context
                        .catalogs
                        .adapters
                        .iter()
                        .map(|(label, id)| (label.clone(), Json::from(id.as_str()))),
                );
                choices(options, stored)
            }
            Kind::LogLevel(level) => {
                let enabled = stored
                    .and_then(Json::as_array)
                    .is_some_and(|levels| levels.iter().any(|value| value == level));
                choices(on_off(), Some(&Json::Bool(enabled)))
            }
            Kind::FileLog => {
                let enabled = stored.is_some_and(|folder| !folder.is_null());
                choices(on_off(), Some(&Json::Bool(enabled)))
            }
            Kind::FollowHostClock => {
                if clock::fixed_start(values) != clock::FixedStart::Off {
                    help = "Not used while Fixed start time is on.".into();
                }
                choices(on_off(), stored)
            }
            Kind::FixedClock => {
                let fixed = clock::fixed_start(values) != clock::FixedStart::Off;
                choices(on_off(), Some(&Json::Bool(fixed)))
            }
            Kind::Number {
                minimum,
                maximum,
                whole,
                scale,
                suffix,
                ..
            } => {
                let (parts, invalid) = number(stored, *minimum, *maximum, *whole, *scale, suffix);
                if self.key == "TickScalar" && invalid {
                    help = format!("Invalid value. Choose {minimum}–{maximum}.");
                }
                parts
            }
            Kind::Text {
                maximum,
                password,
                generate,
                ..
            } => text(stored, *maximum, *password, generate.is_some()),
            Kind::LogClasses => {
                let (parts, unrecognized) = log_classes(stored);
                if unrecognized {
                    help = "Some saved entries aren't recognized.".into();
                }
                parts
            }
            Kind::Clock => {
                let described = clock::describe(
                    values,
                    context.scope == SettingsScope::AllGames,
                    context.clock_target,
                    context.now,
                );
                help = described.help.into();
                (described.value, described.display, described.editor)
            }
            Kind::SystemFiles => (String::new(), String::new(), SettingEditor::SystemFiles),
            Kind::Switch2Cpu => {
                help = SWITCH2_CPU_REQUIRED.into();
                let support = if jinnxd_runtime::host_supports(GuestTarget::Nx2) {
                    "AVX2 supported"
                } else {
                    "No AVX2"
                };
                (support.into(), support.into(), SettingEditor::Fixed)
            }
            Kind::Switch2Memory => {
                let memory = jinnxd_kernel::KernelMemoryConfiguration::default()
                    .for_target(GuestTarget::Nx2)
                    .size
                    .bytes()
                    >> 30;
                help = format!("Switch 2 games always use {memory} GiB of memory.");
                let display = format!("{memory} GiB");
                (display.clone(), display, SettingEditor::Fixed)
            }
        };
        let mut field = SettingField {
            key: self.key,
            category: self.category,
            label: self.label,
            value,
            display,
            help,
            editor,
            applies: self.applies.map(Applies::shown),
        };
        if let Err(reason) = self.settable(context.scope) {
            field.editor = SettingEditor::Fixed;
            field.help = reason;
            field.applies = None;
        }
        field
    }

    /// The value `value` stores at the field's setting; `None` changes nothing.
    pub(super) fn parse(
        &'static self,
        value: &SettingValue,
        context: &Context,
    ) -> Result<Option<Json>> {
        let text = match value {
            SettingValue::Text(text) => text.as_str(),
            SettingValue::Selection(selection) => {
                return match self.kind {
                    Kind::LogClasses => parse_classes(selection).map(Some),
                    _ => Err("Choose one of the available values.".into()),
                };
            }
        };
        match &self.kind {
            Kind::Number {
                minimum,
                maximum,
                whole,
                scale,
                ..
            } => parse_number(text, *minimum, *maximum, *whole, *scale).map(Some),
            Kind::Text {
                maximum,
                valid,
                invalid,
                ..
            } => {
                if text.encode_utf16().count() > *maximum || text.chars().any(char::is_control) {
                    return Err(format!("Enter text up to {maximum} characters."));
                }
                if !valid(text) {
                    return Err((*invalid).into());
                }
                Ok(Some(if text.is_empty() {
                    Json::Null
                } else {
                    text.into()
                }))
            }
            Kind::ResolutionScale if text == CUSTOM => Ok(None),
            Kind::LogClasses
            | Kind::Clock
            | Kind::SystemFiles
            | Kind::Switch2Cpu
            | Kind::Switch2Memory => Err("This setting is not available.".into()),
            _ => {
                let unavailable = "Choose one of the available values.";
                let wanted: Json = serde_json::from_str(text).map_err(|_| unavailable)?;
                let option = self
                    .options(context)
                    .into_iter()
                    .find(|(_, option)| *option == wanted)
                    .ok_or(unavailable)?;
                Ok(Some(option.1))
            }
        }
    }
    /// The options of a field that has them, as label and stored value.
    fn options(&'static self, context: &Context) -> Vec<(String, Json)> {
        match self.describe(&Json::Null, context).editor {
            SettingEditor::Choices { options, .. } => options
                .into_iter()
                .filter_map(|choice| {
                    serde_json::from_str(&choice.value)
                        .ok()
                        .map(|value| (choice.label, value))
                })
                .collect(),
            _ => Vec::new(),
        }
    }
    /// The value a field stores for `value` given what is stored now, for
    /// fields that keep their setting in a shared one or derive it.
    pub(super) fn stored(&self, value: Json, values: &Json, context: &Context) -> Json {
        match self.kind {
            Kind::LogLevel(level) => {
                let mut levels: Vec<Json> = lookup(values, LOG_LEVELS)
                    .and_then(Json::as_array)
                    .cloned()
                    .unwrap_or_default();
                levels.retain(|stored| stored != level);
                if value == Json::Bool(true) {
                    levels.push(level.into());
                }
                Json::Array(levels)
            }
            Kind::FixedClock if value == Json::Bool(true) => {
                let shown = clock::shown_instant(values, context.clock_target, context.now);
                clock::fixed_value(shown.unwrap_or(context.now))
            }
            Kind::FileLog if value == Json::Bool(true) => lookup(values, FILE_LOG)
                .filter(|folder| !folder.is_null())
                .cloned()
                .unwrap_or_else(|| LOG_FOLDER.into()),
            Kind::FileLog | Kind::FixedClock => Json::Null,
            _ => value,
        }
    }
    /// A new value, for a field that offers one.
    pub(super) fn generate(&self) -> Result<Json> {
        match self.kind {
            Kind::Text {
                generate: Some(generate),
                ..
            } => Ok(generate().into()),
            _ => Err("This setting cannot generate a value.".into()),
        }
    }
}

/// A field's value, display and editor.
type Parts = (String, String, SettingEditor);

fn time_zone(stored: Option<&Json>, catalogs: &Catalogs) -> (Parts, &'static str) {
    let zones = catalogs
        .zones
        .iter()
        .map(|zone| (zone.clone(), Json::from(zone.as_str())))
        .collect();
    let (value, display, mut editor) = choices(zones, stored);
    if let SettingEditor::Choices { searchable, .. } = &mut editor {
        *searchable = true;
    }
    ((value, display, editor), "Time zone reported to games.")
}
/// A number shown times `scale` with `suffix`, and whether the stored value
/// is outside the field's range.
fn number(
    stored: Option<&Json>,
    minimum: f64,
    maximum: f64,
    whole: bool,
    scale: f64,
    suffix: &str,
) -> (Parts, bool) {
    let number = stored.and_then(Json::as_f64);
    let text = number.map_or_else(
        || stored.map_or_else(String::new, plain),
        |number| number_text(shown_number(number, stored), scale),
    );
    let invalid = number.is_none_or(|number| {
        let number = shown_number(number, stored) * scale;
        number < minimum || number > maximum || (whole && number.fract() != 0.0)
    });
    let display = format!("{text}{suffix}");
    let editor = SettingEditor::Text(TextField {
        maximum: NUMBER_LENGTH,
        numeric: true,
        password: false,
        generates: false,
    });
    ((text, display, editor), invalid)
}
/// Text, masked when it is a password; empty text shows what it means.
fn text(stored: Option<&Json>, maximum: usize, password: bool, generates: bool) -> Parts {
    let text = stored.and_then(Json::as_str).unwrap_or_default().to_owned();
    let display = match (text.is_empty(), password) {
        (true, true) => "Public",
        (true, false) => "Not configured",
        (false, true) => "••••••••",
        (false, false) => &text,
    }
    .to_owned();
    let editor = SettingEditor::Text(TextField {
        maximum,
        numeric: false,
        password,
        generates,
    });
    (text, display, editor)
}
/// The chosen log classes, and whether some stored entries are no class.
fn log_classes(stored: Option<&Json>) -> (Parts, bool) {
    let selected: Vec<String> = stored
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
        .filter_map(|class| class.as_str().map(str::to_owned))
        .collect();
    let unknown: Vec<&str> = selected
        .iter()
        .map(String::as_str)
        .filter(|class| !LOG_CLASSES.contains(class))
        .collect();
    let display = if !unknown.is_empty() {
        format!(
            "Unrecognized: {}",
            unknown[..unknown.len().min(3)].join(", ")
        )
    } else if selected.is_empty() {
        "All classes".into()
    } else {
        format!("{} selected", selected.len())
    };
    let options = LOG_CLASSES
        .iter()
        .map(|class| Choice {
            value: (*class).into(),
            label: humanize(class),
        })
        .collect();
    let unrecognized = !unknown.is_empty();
    let value = Json::from(selected.clone()).to_string();
    let editor = SettingEditor::Multiple { options, selected };
    ((value, display, editor), unrecognized)
}
/// The value, display and editor of a choice of `options` with `stored`.
fn choices(options: Vec<(String, Json)>, stored: Option<&Json>) -> (String, String, SettingEditor) {
    let chosen = stored.and_then(|stored| options.iter().find(|(_, value)| same(value, stored)));
    let (value, display) = match (chosen, stored) {
        (Some((label, value)), _) => (value.to_string(), label.clone()),
        (None, Some(stored)) => (stored.to_string(), plain(stored)),
        (None, None) => (String::new(), "Not configured".into()),
    };
    let options = options
        .into_iter()
        .map(|(label, value)| Choice {
            value: value.to_string(),
            label,
        })
        .collect();
    let editor = SettingEditor::Choices {
        options,
        searchable: false,
    };
    (value, display, editor)
}
fn on_off() -> Vec<(String, Json)> {
    ON_OFF
        .iter()
        .map(|&(label, value)| (label.to_owned(), value.json()))
        .collect()
}
/// Numbers compare by value, so a stored `2.0` is the option `2`.
fn same(left: &Json, right: &Json) -> bool {
    match (left.as_f64(), right.as_f64()) {
        (Some(left), Some(right)) => left == right,
        _ => left == right,
    }
}
/// A stored value as text: a string without its quotes.
fn plain(value: &Json) -> String {
    match value {
        Json::String(text) => text.clone(),
        Json::Null => "Not configured".into(),
        value => value.to_string(),
    }
}
/// A float setting holds a single-precision value; it shows as written.
fn shown_number(number: f64, stored: Option<&Json>) -> f64 {
    if stored.is_some_and(Json::is_f64) {
        (number as f32).to_string().parse().unwrap_or(number)
    } else {
        number
    }
}
/// `number` times `scale` to nine significant digits.
fn number_text(number: f64, scale: f64) -> String {
    let scaled = number * scale;
    let rounded: f64 = format!("{scaled:.8e}").parse().unwrap_or(scaled);
    rounded.to_string()
}
fn parse_number(text: &str, minimum: f64, maximum: f64, whole: bool, scale: f64) -> Result<Json> {
    let number = text.trim().parse::<f64>().ok().filter(|number| {
        number.is_finite()
            && (minimum..=maximum).contains(number)
            && (!whole || number.fract() == 0.0)
    });
    let Some(number) = number else {
        let kind = if whole { "a whole number" } else { "a number" };
        return Err(format!("Enter {kind} from {minimum} to {maximum}."));
    };
    Ok(if whole && scale == 1.0 {
        Json::from(number as u64)
    } else {
        json!(number / scale)
    })
}
fn parse_classes(selection: &[String]) -> Result<Json> {
    let invalid = || "Invalid selection.".to_owned();
    if selection.len() > LOG_CLASSES.len() {
        return Err(invalid());
    }
    for (index, class) in selection.iter().enumerate() {
        if !LOG_CLASSES.contains(&class.as_str()) || selection[..index].contains(class) {
            return Err(invalid());
        }
    }
    Ok(Json::from(selection.to_vec()))
}
/// A name with a space between a lower-case letter and the capital after it.
fn humanize(name: &str) -> String {
    let mut text = String::with_capacity(name.len() + 4);
    let mut previous_lower = false;
    for character in name.chars() {
        if previous_lower && character.is_ascii_uppercase() {
            text.push(' ');
        }
        previous_lower = character.is_ascii_lowercase();
        text.push(character);
    }
    text
}
/// The prefix of every private network code. Players of other emulators on
/// the same network server use this spelling too, and only equal codes share a
/// private network, so it stays as it is.
const PRIVATE_NETWORK_PREFIX: &str = "Ryujinx-";
/// The lower-case hexadecimal digits after the prefix.
const CODE_DIGITS: usize = 8;
/// A private network code: empty for the public network, or
/// [`PRIVATE_NETWORK_PREFIX`] and [`CODE_DIGITS`] lower-case hexadecimal
/// digits.
fn valid_code(code: &str) -> bool {
    code.is_empty()
        || code.len() == PRIVATE_NETWORK_PREFIX.len() + CODE_DIGITS
            && code
                .strip_prefix(PRIVATE_NETWORK_PREFIX)
                .is_some_and(|digits| {
                    digits
                        .bytes()
                        .all(|digit| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit))
                })
}
fn generate_code() -> String {
    let mut bytes = [0; CODE_DIGITS / 2];
    // Without the system's random source the code is the time's low bits,
    // which still tells one private network from another.
    if getrandom::getrandom(&mut bytes).is_err() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |time| time.subsec_nanos());
        bytes = nanos.to_le_bytes();
    }
    let digits: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("{PRIVATE_NETWORK_PREFIX}{digits}")
}
/// A mod repository, or empty for none.
fn valid_repository(text: &str) -> bool {
    text.is_empty() || crate::config::valid_mod_repository(text)
}
/// A server: empty, an IP address, or a DNS host name.
fn valid_server(server: &str) -> bool {
    if server.is_empty() || server.parse::<std::net::IpAddr>().is_ok() {
        return true;
    }
    let name = server.strip_suffix('.').unwrap_or(server);
    !name.is_empty()
        && name.len() <= 253
        && name.split('.').all(|label| {
            (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        })
}
