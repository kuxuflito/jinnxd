//! A game's precompile record and the state it gives. The record,
//! `games/<id>/cache/prepared.json`, keeps each part's last result and the
//! facts it ran with: the game version, its mods, the settings, the
//! emulator's cache formats, the CPU and the GPU. Fields it does not know are
//! kept when a part is written.
use super::super::store::{Result, durable_json, read_json};
use jinnxd_content::GuestTarget;
use jinnxd_host::frontend::services::{GpuIdentity, PrecompileParts, PrecompileState, StaleReason};
use jinnxd_runtime::prepared_files;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

const VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum PartResult {
    Complete,
    /// Stopped before the part finished; its work so far is kept.
    Stopped,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CpuRecord {
    result: PartResult,
    format_version: u32,
    cpu_features: String,
    platform: String,
    call_flags: bool,
    game_version: String,
    mods_fingerprint: String,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ShadersRecord {
    result: PartResult,
    /// The GPU the part ran on; absent when it was not known.
    #[serde(flatten)]
    gpu: Option<RecordedGpu>,
    code_gen_version: u32,
    game_version: String,
    mods_fingerprint: String,
    /// `prepared_files::shader_settings` when the part ran; empty in records written before
    /// it was kept, which do not say which GPU path the shaders were prepared for.
    #[serde(default)]
    shader_settings: String,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RecordedGpu {
    driver_key: String,
    driver_name: String,
    #[serde(default)]
    driver_version: String,
}
/// The shaders part's GPU fields, dropped when a part runs on an unknown GPU.
const GPU_FIELDS: [&str; 3] = ["driverKey", "driverName", "driverVersion"];
#[derive(Default, Deserialize)]
struct Record {
    #[serde(default)]
    version: u32,
    cpu: Option<CpuRecord>,
    shaders: Option<ShadersRecord>,
}

/// This machine and emulator, as precompiled parts depend on them.
#[derive(Clone, Debug)]
pub(super) struct Machine {
    pub cpu_format: u32,
    pub cpu_features: String,
    pub platform: String,
    pub shader_code: u32,
    /// The frontend's GPU; `None` until the frontend has sent it, when the
    /// shaders' GPU and driver are not compared.
    pub gpu: Option<GpuIdentity>,
}
impl Machine {
    pub(super) fn current() -> Self {
        Self {
            cpu_format: prepared_files::CPU_CACHE_FORMAT,
            cpu_features: prepared_files::cpu_features(),
            platform: prepared_files::cpu_platform().into(),
            shader_code: prepared_files::SHADER_CODE_VERSION,
            gpu: None,
        }
    }
}
/// A game's current facts.
#[derive(Clone, Debug)]
pub(super) struct GameFacts {
    pub version: String,
    pub mods: String,
    pub call_flags: bool,
    /// `prepared_files::shader_settings` of the game's settings.
    pub shader_settings: String,
    pub cpu_cache: bool,
    pub shader_store: bool,
    pub target: GuestTarget,
}

/// What a game's record and files say, before the queue adds its own state.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Status {
    /// `None`, `Partial`, `Prepared` or `Stale`.
    pub state: PrecompileState,
    pub reason: Option<StaleReason>,
    pub reason_detail: Option<(String, String)>,
    /// The parts a new job runs.
    pub parts: PrecompileParts,
}

fn record_path(games: &Path, title: u64) -> PathBuf {
    games.join(format!("{title:016x}/cache/prepared.json"))
}

/// Records how a part of `title`'s job ended, with the facts it ran with.
pub(super) fn write_part(
    games: &Path,
    title: u64,
    machine: &Machine,
    game: &GameFacts,
    cpu: bool,
    result: PartResult,
) -> Result<()> {
    let path = record_path(games, title);
    let mut record = match read_json(&path) {
        Ok(Some(Value::Object(record))) => record,
        Ok(_) => Map::new(),
        // An unreadable record is replaced.
        Err(error) => {
            log::warn!(target: super::LOG, "Replacing the precompile record of {title:016x}: {error}");
            Map::new()
        }
    };
    record.insert("version".into(), VERSION.into());
    let (key, part) = if cpu {
        let part = CpuRecord {
            result,
            format_version: machine.cpu_format,
            cpu_features: machine.cpu_features.clone(),
            platform: machine.platform.clone(),
            call_flags: game.call_flags,
            game_version: game.version.clone(),
            mods_fingerprint: game.mods.clone(),
        };
        ("cpu", serde_json::to_value(part))
    } else {
        let part = ShadersRecord {
            result,
            gpu: machine.gpu.as_ref().map(|gpu| RecordedGpu {
                driver_key: gpu.key.clone(),
                driver_name: gpu.driver.clone(),
                driver_version: gpu.driver_version.clone(),
            }),
            code_gen_version: machine.shader_code,
            game_version: game.version.clone(),
            mods_fingerprint: game.mods.clone(),
            shader_settings: game.shader_settings.clone(),
        };
        ("shaders", serde_json::to_value(part))
    };
    let Value::Object(fields) = part.map_err(|error| error.to_string())? else {
        unreachable!("a part record is an object");
    };
    let mut merged = match record.remove(key) {
        Some(Value::Object(existing)) => existing,
        _ => Map::new(),
    };
    if !cpu && machine.gpu.is_none() {
        for field in GPU_FIELDS {
            merged.remove(field);
        }
    }
    merged.extend(fields);
    record.insert(key.into(), Value::Object(merged));
    Ok(durable_json(&path, &record)?)
}

/// Drops a part whose cache was cleared, so the game reads as not having
/// run it. A record that is missing or unreadable is left as it is.
pub(super) fn remove_part(games: &Path, title: u64, cpu: bool) -> Result<()> {
    let path = record_path(games, title);
    let Ok(Some(Value::Object(mut record))) = read_json(&path) else {
        return Ok(());
    };
    if record.remove(if cpu { "cpu" } else { "shaders" }).is_none() {
        return Ok(());
    }
    Ok(durable_json(&path, &record)?)
}

/// The GPU part of a driver key: all before its last `:`.
fn device(key: &str) -> &str {
    key.rfind(':').map_or("", |end| &key[..end])
}

/// The game's state from its record and facts, checked in a fixed order: the
/// first change found is the reason, and every part with a change runs again.
pub(super) fn evaluate(games: &Path, title: u64, machine: &Machine, game: &GameFacts) -> Status {
    let record = read_json(&record_path(games, title))
        .ok()
        .flatten()
        .and_then(|value| serde_json::from_value::<Record>(value).ok())
        .filter(|record| record.version <= VERSION)
        .unwrap_or_default();
    let supported = PrecompileParts::supported(game.target);
    let cpu = record.cpu.as_ref();
    let shaders = record.shaders.as_ref().filter(|_| supported.shaders);
    if cpu.is_none() && shaders.is_none() {
        return Status {
            state: PrecompileState::None,
            reason: None,
            reason_detail: None,
            parts: supported,
        };
    }
    let mut parts = PrecompileParts {
        cpu: cpu.is_none_or(|part| part.result != PartResult::Complete),
        shaders: supported.shaders
            && shaders.is_none_or(|part| part.result != PartResult::Complete),
    };
    let mut reason = None;
    let mut hit = |cpu: bool, found: StaleReason, detail: Option<(String, String)>| {
        if cpu {
            parts.cpu = true;
        } else {
            parts.shaders = true;
        }
        reason.get_or_insert((found, detail));
    };
    let changed = |before: &str, after: &str| Some((before.to_owned(), after.to_owned()));
    // A part recorded without its GPU is compared on everything else.
    if let (Some(recorded), Some(gpu)) = (shaders.and_then(|part| part.gpu.as_ref()), &machine.gpu)
    {
        if device(&recorded.driver_key) != device(&gpu.key) {
            hit(false, StaleReason::GpuChanged, None);
        } else if recorded.driver_key != gpu.key {
            let versions = !recorded.driver_version.is_empty()
                && !gpu.driver_version.is_empty()
                && recorded.driver_version != gpu.driver_version;
            let detail = if versions {
                changed(&recorded.driver_version, &gpu.driver_version)
            } else {
                changed(&recorded.driver_name, &gpu.driver)
            };
            hit(false, StaleReason::DriverChanged, detail);
        }
    }
    if let Some(cpu) = cpu
        && cpu.game_version != game.version
    {
        hit(
            true,
            StaleReason::GameUpdated,
            changed(&cpu.game_version, &game.version),
        );
    }
    if let Some(shaders) = shaders
        && shaders.game_version != game.version
    {
        let detail = changed(&shaders.game_version, &game.version);
        hit(false, StaleReason::GameUpdated, detail);
    }
    if cpu.is_some_and(|cpu| cpu.mods_fingerprint != game.mods) {
        hit(true, StaleReason::ModsChanged, None);
    }
    if shaders.is_some_and(|shaders| shaders.mods_fingerprint != game.mods) {
        hit(false, StaleReason::ModsChanged, None);
    }
    if cpu.is_some_and(|cpu| cpu.format_version != machine.cpu_format) {
        hit(true, StaleReason::EmulatorUpdated, None);
    }
    if shaders.is_some_and(|shaders| shaders.code_gen_version != machine.shader_code) {
        hit(false, StaleReason::EmulatorUpdated, None);
    }
    if cpu.is_some_and(|cpu| {
        cpu.cpu_features != machine.cpu_features || cpu.platform != machine.platform
    }) {
        hit(true, StaleReason::CpuChanged, None);
    }
    if cpu.is_some_and(|cpu| cpu.call_flags != game.call_flags) {
        hit(true, StaleReason::SettingsChanged, None);
    }
    if shaders.is_some_and(|shaders| shaders.shader_settings != game.shader_settings) {
        hit(false, StaleReason::SettingsChanged, None);
    }
    // Only a recorded part can be missing: one without a record is not
    // finished.
    if cpu.is_some() && !game.cpu_cache {
        hit(true, StaleReason::CacheMissing, None);
    }
    if shaders.is_some() && !game.shader_store {
        hit(false, StaleReason::CacheMissing, None);
    }
    let (state, reason, reason_detail) = match reason {
        Some((reason, detail)) => (PrecompileState::Stale, Some(reason), detail),
        None if parts.any() => (PrecompileState::Partial, None, None),
        None => (PrecompileState::Prepared, None, None),
    };
    Status {
        state,
        reason,
        reason_detail,
        parts,
    }
}
