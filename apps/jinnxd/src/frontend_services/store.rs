use crate::config::{self, CLOCK_SETTINGS, Config};
use jinnxd_content::GuestTarget;
use jinnxd_host::frontend::services::SettingsScope;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
const MAX_DOCUMENT: u64 = 4 << 20;
static SERIAL: AtomicU64 = AtomicU64::new(0);
pub(crate) type Result<T> = std::result::Result<T, String>;

/// The settings file version this frontend writes; older versions read.
pub(crate) const SETTINGS_VERSION: u64 = crate::config::VERSION as u64;
const CHANGED: &str = "Settings changed. Reopen and try again.";
pub(crate) const SET_IN_ALL_GAMES: &str = "Set in All games.";
const SWITCH_ONLY: &str = "Only applies to Switch games.";
/// Settings only all games have besides the clock: folders, window, input,
/// debugger and the mod repository.
const ALL_GAMES_ONLY: [&str; 8] = [
    "paths",
    "window",
    "input",
    "debugger",
    "allocation",
    "title_directory",
    "game_dirs",
    "mods",
];

#[derive(Clone)]
pub(crate) struct ConfigStore {
    pub global: PathBuf,
    pub data: PathBuf,
    pub overrides: Vec<(String, Value)>,
    /// Serializes reads and writes, and holds the recovered global settings.
    transaction: Arc<Mutex<Option<Recovered>>>,
}
/// Global settings the frontend runs on instead of its settings file, as
/// startup recovery decided.
pub(crate) struct Recovered {
    pub document: Value,
    /// The file is kept as it is and nothing is saved.
    pub read_only: Option<ReadOnly>,
}
/// Why settings changes are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadOnly {
    /// The settings file is from a newer version.
    Newer,
    /// The settings file could not be read nor set aside.
    Unreadable,
}
impl ReadOnly {
    fn reason(self) -> &'static str {
        match self {
            Self::Newer => "Couldn't save changes. These settings are from a newer version.",
            Self::Unreadable => "Couldn't save changes. The settings file couldn't be read.",
        }
    }
}
pub(crate) struct Draft {
    pub scope: SettingsScope,
    baseline: Value,
    original: Value,
    pub values: Value,
    pub changes: BTreeMap<String, Value>,
    /// The consoles whose defaults hold settings of their own, as the draft
    /// read them.
    pub custom_consoles: Vec<GuestTarget>,
}
impl ConfigStore {
    pub(crate) fn new(global: PathBuf, data: PathBuf, overrides: Vec<(String, Value)>) -> Self {
        Self {
            global,
            data,
            overrides,
            transaction: Arc::new(Mutex::new(None)),
        }
    }
    /// Runs on `recovered` instead of the global settings file, or on the
    /// file again with `None`.
    pub(crate) fn recover(&self, recovered: Option<Recovered>) {
        *self.transaction.lock().unwrap() = recovered;
    }
    /// The settings file is kept as it is, so every commit is refused.
    pub(crate) fn read_only(&self) -> bool {
        self.transaction
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|recovered| recovered.read_only.is_some())
    }
    /// The global settings document loads: a version this frontend reads,
    /// whose settings decode and validate.
    pub(crate) fn readable(document: &Value) -> bool {
        let mut values = serde_json::to_value(Config::default()).unwrap();
        config::merge(&mut values, document);
        document.is_object()
            && document["version"]
                .as_u64()
                .is_some_and(|version| (1..=SETTINGS_VERSION).contains(&version))
            && decode(&values).and_then(|config| config.validate()).is_ok()
    }
    fn path(&self, title: Option<u64>) -> PathBuf {
        title.map_or_else(
            || self.global.clone(),
            |id| self.data.join(format!("games/{id:016x}/frontend.json")),
        )
    }
    /// The settings document of `title`, or the global one, brought to this
    /// version.
    fn source(&self, recovered: &Option<Recovered>, title: Option<u64>) -> Result<Value> {
        let mut document = self.stored(recovered, title)?;
        crate::config::migrate(&mut document);
        Ok(document)
    }
    fn stored(&self, recovered: &Option<Recovered>, title: Option<u64>) -> Result<Value> {
        if let (None, Some(recovered)) = (title, recovered) {
            return Ok(recovered.document.clone());
        }
        let path = self.path(title);
        match read_json(&path)? {
            Some(value) => match value.is_object().then(|| value["version"].as_u64()) {
                Some(Some(version)) if version > SETTINGS_VERSION => {
                    Err("These settings were saved by a newer version.".into())
                }
                Some(Some(1..)) => Ok(value),
                _ => Err("Settings file is damaged.".into()),
            },
            None => Ok(json!({"version": SETTINGS_VERSION})),
        }
    }
    /// Begins editing the settings of all games.
    pub(crate) fn begin(&self) -> Result<Draft> {
        self.begin_scope(SettingsScope::AllGames)
    }
    pub(crate) fn begin_scope(&self, scope: SettingsScope) -> Result<Draft> {
        let recovered = self.transaction.lock().unwrap();
        self.begin_unlocked(&recovered, scope)
    }
    fn begin_unlocked(&self, recovered: &Option<Recovered>, scope: SettingsScope) -> Result<Draft> {
        let global = self.source(recovered, None)?;
        let baseline = match scope {
            SettingsScope::AllGames => global.clone(),
            SettingsScope::Console(target) => console_defaults(&global, target),
            SettingsScope::Game { title, .. } => self.source(recovered, Some(title))?,
        };
        let values = merged(scope, &global, &baseline)?;
        decode(&values)?;
        let custom_consoles = GuestTarget::ALL
            .into_iter()
            .filter(|target| {
                global
                    .get(target.key())
                    .and_then(Value::as_object)
                    .is_some_and(has_setting)
            })
            .collect();
        Ok(Draft {
            scope,
            baseline,
            original: values.clone(),
            values,
            changes: BTreeMap::new(),
            custom_consoles,
        })
    }
    pub(crate) fn edit(&self, draft: &mut Draft, key: &str, value: Value) -> Result<()> {
        if self.overrides.iter().any(|(field, _)| overlaps(field, key)) {
            return Err("Set on the command line.".into());
        }
        settable(draft.scope, key)?;
        if key == "version"
            || lookup(&serde_json::to_value(Config::default()).unwrap(), key).is_none()
        {
            return Err("This setting is not available.".into());
        }
        let mut candidate = draft.values.clone();
        put(&mut candidate, key, value.clone())?;
        let config = decode(&candidate)?;
        config.validate()?;
        config.runtime_options()?;
        draft.values = candidate;
        if lookup(&draft.original, key) == Some(&value) {
            draft.changes.remove(key);
        } else {
            draft.changes.insert(key.into(), value);
        }
        Ok(())
    }
    pub(crate) fn commit(&self, draft: &Draft) -> Result<Draft> {
        self.try_commit(draft).map_err(String::from)
    }
    /// As [`Self::commit`], keeping a failed write's error.
    pub(crate) fn try_commit(&self, draft: &Draft) -> std::result::Result<Draft, CommitError> {
        let recovered = self.transaction.lock().unwrap();
        refuse_read_only(&recovered)?;
        let global = self.source(&recovered, None)?;
        match draft.scope {
            SettingsScope::Console(target) => self.commit_console(global, draft, target)?,
            SettingsScope::AllGames | SettingsScope::Game { .. } => {
                self.commit_document(&recovered, &global, draft)?;
            }
        }
        Ok(self.begin_unlocked(&recovered, draft.scope)?)
    }
    /// Saves the draft's changes to the global settings file, or to its
    /// game's.
    fn commit_document(
        &self,
        recovered: &Option<Recovered>,
        global: &Value,
        draft: &Draft,
    ) -> std::result::Result<(), CommitError> {
        let title = draft.scope.title();
        let mut latest = match title {
            Some(_) => self.source(recovered, title)?,
            None => global.clone(),
        };
        let effective = merged(draft.scope, global, &latest)?;
        apply_changes(draft, &mut latest, &effective)?;
        if draft.scope == SettingsScope::AllGames {
            leave_out_default_nones(draft, &mut latest)?;
        }
        validated(draft.scope, global, &latest)?;
        if !draft.changes.is_empty() {
            latest["version"] = SETTINGS_VERSION.into();
            durable_json(&self.path(title), &latest)?;
        }
        Ok(())
    }
    /// Saves the draft's changes to the defaults of `target` in the global
    /// settings file.
    fn commit_console(
        &self,
        mut global: Value,
        draft: &Draft,
        target: GuestTarget,
    ) -> std::result::Result<(), CommitError> {
        let mut latest = console_defaults(&global, target);
        let effective = merged(draft.scope, &global, &latest)?;
        apply_changes(draft, &mut latest, &effective)?;
        validated(draft.scope, &global, &latest)?;
        if !draft.changes.is_empty() {
            global["version"] = SETTINGS_VERSION.into();
            global
                .as_object_mut()
                .ok_or("Invalid settings object.")?
                .insert(target.key().into(), latest);
            durable_json(&self.path(None), &global)?;
        }
        Ok(())
    }
    pub(crate) fn reset(&self, draft: &Draft) -> Result<Draft> {
        let recovered = self.transaction.lock().unwrap();
        refuse_read_only(&recovered)?;
        let mut global = self.source(&recovered, None)?;
        match draft.scope {
            SettingsScope::AllGames => {
                return Err("Only a console's or a game's settings can be reset.".into());
            }
            SettingsScope::Console(target) => {
                if console_defaults(&global, target) != draft.baseline {
                    return Err(CHANGED.into());
                }
                if let Some(object) = global.as_object_mut()
                    && object.remove(target.key()).is_some()
                {
                    global["version"] = SETTINGS_VERSION.into();
                    decode(&merged(SettingsScope::AllGames, &global, &global)?)?.validate()?;
                    durable_json(&self.path(None), &global)?;
                }
            }
            SettingsScope::Game { title, .. } => {
                if self.source(&recovered, Some(title))? != draft.baseline {
                    return Err(CHANGED.into());
                }
                decode(&merged(SettingsScope::AllGames, &global, &global)?)?.validate()?;
                let path = self.path(Some(title));
                if path.exists() {
                    let backup = path.with_extension(format!(
                        "reset-{}.bak",
                        SERIAL.fetch_add(1, Ordering::Relaxed)
                    ));
                    fs::rename(&path, backup).map_err(|e| e.to_string())?;
                }
            }
        }
        self.begin_unlocked(&recovered, draft.scope)
    }
    /// The game has a settings file of its own.
    pub(crate) fn has_title_settings(&self, title: u64) -> bool {
        self.path(Some(title)).is_file()
    }
    /// The draft's console or game has settings of its own.
    pub(crate) fn has_own_settings(&self, draft: &Draft) -> bool {
        match draft.scope {
            SettingsScope::AllGames => false,
            SettingsScope::Console(target) => draft.custom_consoles.contains(&target),
            SettingsScope::Game { title, .. } => self.has_title_settings(title),
        }
    }
    /// The settings of all games, as the application runs with them.
    pub(crate) fn effective(&self) -> Result<Config> {
        self.effective_scope(SettingsScope::AllGames)
    }
    /// The settings a launch in `scope` runs with.
    pub(crate) fn effective_scope(&self, scope: SettingsScope) -> Result<Config> {
        let recovered = self.transaction.lock().unwrap();
        let mut config = decode(&self.begin_unlocked(&recovered, scope)?.values)?;
        config.resolve_paths(self.global.parent().unwrap_or(Path::new(".")));
        for (key, value) in &self.overrides {
            crate::cli::apply_override(&mut config, key, value.clone())?;
        }
        config.validate()?;
        Ok(config)
    }
}
/// The settings `scope` has when its own document is `source`, with the
/// global settings document `global`; for All games, `source` is the global
/// document.
fn merged(scope: SettingsScope, global: &Value, source: &Value) -> Result<Value> {
    let mut all_games = serde_json::to_value(Config::default()).map_err(|e| e.to_string())?;
    let mut values = match scope {
        SettingsScope::AllGames => {
            config::merge(&mut all_games, source);
            all_games
        }
        SettingsScope::Console(target) => {
            config::merge(&mut all_games, global);
            all_games[target.key()] = source.clone();
            config::apply_console_defaults(&mut all_games, target);
            all_games
        }
        SettingsScope::Game { target, .. } => {
            config::merge(&mut all_games, global);
            let mut values = all_games.clone();
            config::apply_console_defaults(&mut values, target);
            config::merge(&mut values, source);
            // Settings only all games have override older game files that
            // hold copies of them.
            for key in CLOCK_SETTINGS.into_iter().chain(ALL_GAMES_ONLY) {
                if let Some(value) = lookup(&all_games, key) {
                    put(&mut values, key, value.clone())?;
                }
            }
            values
        }
    };
    values["version"] = SETTINGS_VERSION.into();
    Ok(values)
}
/// Checks the settings `scope` has with its own document `source` as a
/// launch reads them; see [`merged`].
fn validated(scope: SettingsScope, global: &Value, source: &Value) -> Result<()> {
    decode(&merged(scope, global, source)?)?.runtime_options()?;
    Ok(())
}
/// The defaults of `target` that the global settings document holds.
fn console_defaults(global: &Value, target: GuestTarget) -> Value {
    global
        .get(target.key())
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}))
}
/// Whether `scope` can hold its own value of the setting `key`, or why not.
pub(crate) fn settable(scope: SettingsScope, key: &str) -> Result<()> {
    match scope {
        SettingsScope::AllGames => Ok(()),
        SettingsScope::Console(target) | SettingsScope::Game { target, .. }
            if config::title_setting(key) && !config::read_by(key, target) =>
        {
            Err(SWITCH_ONLY.into())
        }
        SettingsScope::Console(target) if config::console_setting(key, target) => Ok(()),
        SettingsScope::Game { .. } if config::title_setting(key) => Ok(()),
        SettingsScope::Console(_) | SettingsScope::Game { .. } => Err(SET_IN_ALL_GAMES.into()),
    }
}
/// Why a commit did not save.
#[derive(Debug)]
pub(crate) enum CommitError {
    /// Refused or not valid; the message says why.
    Refused(String),
    /// The settings file could not be written.
    Save(SaveError),
}
impl From<String> for CommitError {
    fn from(message: String) -> Self {
        Self::Refused(message)
    }
}
impl From<&str> for CommitError {
    fn from(message: &str) -> Self {
        Self::Refused(message.into())
    }
}
impl From<SaveError> for CommitError {
    fn from(error: SaveError) -> Self {
        Self::Save(error)
    }
}
impl From<CommitError> for String {
    fn from(error: CommitError) -> Self {
        match error {
            CommitError::Refused(message) => message,
            CommitError::Save(error) => error.to_string(),
        }
    }
}
/// While a kept settings file is in use, every settings change is refused,
/// a game's included.
fn refuse_read_only(recovered: &Option<Recovered>) -> Result<()> {
    match recovered.as_ref().and_then(|recovered| recovered.read_only) {
        Some(read_only) => Err(read_only.reason().into()),
        None => Ok(()),
    }
}
pub(crate) fn overlaps(left: &str, right: &str) -> bool {
    left == right
        || left.starts_with(&format!("{right}."))
        || right.starts_with(&format!("{left}."))
}
pub(crate) fn lookup<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    key.split('.')
        .try_fold(value, |value, part| value.get(part))
}
pub(crate) fn put(value: &mut Value, key: &str, replacement: Value) -> Result<()> {
    let mut target = value;
    let mut parts = key.split('.').peekable();
    while let Some(part) = parts.next() {
        let object = target.as_object_mut().ok_or("Invalid settings object.")?;
        if parts.peek().is_none() {
            object.insert(part.into(), replacement);
            return Ok(());
        }
        target = object.entry(part).or_insert_with(|| json!({}));
    }
    Err("Invalid setting name.".into())
}
/// Leaves the draft's changed settings that are none, as their default is,
/// out of `latest`, the global settings file, where a missing setting takes
/// its default: an older jinnxd may not read none where it read a value,
/// such as Automatic for Start in full screen.
fn leave_out_default_nones(draft: &Draft, latest: &mut Value) -> Result<()> {
    let defaults = serde_json::to_value(Config::default()).map_err(|error| error.to_string())?;
    for key in draft.changes.keys() {
        if lookup(latest, key) == Some(&Value::Null) && lookup(&defaults, key) == Some(&Value::Null)
        {
            remove(latest, key);
        }
    }
    Ok(())
}
/// Removes the setting `key` from `value`, if it is there.
fn remove(value: &mut Value, key: &str) {
    let (section, name) = match key.rsplit_once('.') {
        Some((section, name)) => (lookup_mut(value, section), name),
        None => (Some(value), key),
    };
    if let Some(Value::Object(section)) = section {
        section.remove(name);
    }
}
fn lookup_mut<'a>(value: &'a mut Value, key: &str) -> Option<&'a mut Value> {
    key.split('.')
        .try_fold(value, |value, part| value.get_mut(part))
}
/// Lays the draft's changes over `latest`, the document as saved now, unless
/// a change of the same setting was saved since the draft began; `effective`
/// is what `latest` gives the draft's scope.
fn apply_changes(
    draft: &Draft,
    latest: &mut Value,
    effective: &Value,
) -> std::result::Result<(), CommitError> {
    for (key, value) in &draft.changes {
        if (lookup(latest, key) != lookup(&draft.baseline, key)
            || lookup(effective, key) != lookup(&draft.original, key))
            && lookup(effective, key) != Some(value)
        {
            return Err(CHANGED.into());
        }
        put(latest, key, value.clone())?;
    }
    Ok(())
}
/// The settings of `values` that differ from `defaults`, as a settings
/// document that [`config::merge`] lays over the defaults to give `values` back.
pub(crate) fn differences(values: &Value, defaults: &Value) -> Value {
    match (values.as_object(), defaults.as_object()) {
        (Some(values), Some(defaults)) => Value::Object(
            values
                .iter()
                .filter_map(|(key, value)| match defaults.get(key) {
                    Some(default) if default == value => None,
                    Some(default) if value.is_object() => {
                        Some((key.clone(), differences(value, default)))
                    }
                    _ => Some((key.clone(), value.clone())),
                })
                .collect(),
        ),
        _ => values.clone(),
    }
}
/// Whether `map` holds a setting, rather than only empty sections.
fn has_setting(map: &serde_json::Map<String, Value>) -> bool {
    map.values().any(|value| match value {
        Value::Object(nested) => has_setting(nested),
        _ => true,
    })
}
fn known(value: &Value, template: &Value) -> Value {
    if let (Some(value), Some(template)) = (value.as_object(), template.as_object()) {
        Value::Object(
            value
                .iter()
                .filter_map(|(key, value)| {
                    template
                        .get(key)
                        .map(|shape| (key.clone(), known(value, shape)))
                })
                .collect(),
        )
    } else {
        value.clone()
    }
}
/// The settings of `value` this build reads, the console defaults included.
pub(crate) fn decode(value: &Value) -> Result<Config> {
    let defaults = serde_json::to_value(Config::default()).unwrap();
    let mut settings = known(value, &defaults);
    for target in GuestTarget::ALL {
        if let Some(console) = value.get(target.key()) {
            settings[target.key()] = known(console, &defaults);
        }
    }
    serde_json::from_value(settings).map_err(|e| format!("Invalid settings: {e}"))
}
pub(crate) fn read_json(path: &Path) -> Result<Option<Value>> {
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let mut bytes = Vec::new();
    file.take(MAX_DOCUMENT + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_DOCUMENT {
        return Err("Settings file is too large.".into());
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|e| format!("Couldn't read {}: {e}", path.display()))
}
/// A file the frontend could not save.
#[derive(Debug)]
pub(crate) enum SaveError {
    Encode(serde_json::Error),
    Write {
        path: PathBuf,
        error: std::io::Error,
    },
}
impl SaveError {
    /// The disk is full.
    pub(crate) fn disk_full(&self) -> bool {
        matches!(self, Self::Write { error, .. } if error.kind() == std::io::ErrorKind::StorageFull)
    }
}
impl std::fmt::Display for SaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Encode(error) => error.fmt(f),
            Self::Write { path, error } => write!(f, "Couldn't save {}: {error}", path.display()),
        }
    }
}
impl From<SaveError> for String {
    fn from(error: SaveError) -> Self {
        error.to_string()
    }
}
pub(crate) fn durable_json(
    path: &Path,
    value: &impl serde::Serialize,
) -> std::result::Result<(), SaveError> {
    durable_bytes(
        path,
        &serde_json::to_vec_pretty(value).map_err(SaveError::Encode)?,
    )
}
pub(crate) fn durable_bytes(path: &Path, bytes: &[u8]) -> std::result::Result<(), SaveError> {
    let write = |error| SaveError::Write {
        path: path.to_owned(),
        error,
    };
    let parent = path.parent().ok_or_else(|| {
        write(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing destination folder",
        ))
    })?;
    fs::create_dir_all(parent).map_err(write)?;
    let temporary = parent.join(format!(
        ".jinnxd-{}-{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?;
        if let Ok(metadata) = fs::metadata(path) {
            fs::set_permissions(&temporary, metadata.permissions())?;
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        // Replacement is committed. A directory-sync failure cannot truthfully
        // be reported as a failed write that left the old file unchanged.
        #[cfg(unix)]
        drop(fs::File::open(parent).and_then(|directory| directory.sync_all()));
        Ok::<_, std::io::Error>(())
    })();
    // The rename consumed the temporary file on success; after a failure,
    // removing it is best effort and the write error is what gets reported.
    drop(fs::remove_file(&temporary));
    result.map_err(write)
}

#[cfg(test)]
mod tests {
    use super::*;
    pub fn root() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "frontend-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }
    /// A file of an older version that holds GPU ASTC conversion off, as
    /// complete files were written by default, loads with the current
    /// default; a current file keeps the setting off.
    #[test]
    fn older_files_take_the_gpu_astc_conversion_default() {
        let root = root();
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        for (version, expected) in [(2, true), (SETTINGS_VERSION, false)] {
            let document = json!({"version": version, "graphics": {"gpu_astc_conversion": false}});
            durable_json(&store.global, &document).unwrap();
            let loaded = Config::load(&store.global).unwrap();
            let effective = store.effective().unwrap();
            for config in [loaded, effective] {
                assert_eq!(config.graphics.gpu_astc_conversion, expected, "{version}");
            }
        }
    }
    /// An explicit integrated GPU memory cap reaches the settings a launch
    /// runs with: a setting the default document lacks would be dropped as
    /// unknown.
    #[test]
    fn explicit_uma_vram_cap_reaches_effective_settings() {
        let root = root();
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        let document = json!({"version": SETTINGS_VERSION, "allocation": {"uma_vram_cap": 1024}});
        durable_json(&store.global, &document).unwrap();
        assert_eq!(
            store.effective().unwrap().allocation.uma_vram_cap,
            Some(crate::config::VramCap::Bytes(1024))
        );
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn title_commits_keep_unknown_fields_and_merge_unrelated_edits() {
        let root = root();
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        durable_json(
            &store.global,
            &json!({"version":2,"future":{"keep":true},"audio":{"volume":0.5,"future":7}}),
        )
        .unwrap();
        let mut draft = store.begin().unwrap();
        store.edit(&mut draft, "audio.volume", json!(0.7)).unwrap();
        let mut latest = read_json(&store.global).unwrap().unwrap();
        latest["system"] = json!({"docked":false});
        durable_json(&store.global, &latest).unwrap();
        store.commit(&draft).unwrap();
        let saved = read_json(&store.global).unwrap().unwrap();
        assert_eq!(saved["future"]["keep"], true);
        assert_eq!(saved["audio"]["future"], 7);
        assert!(!store.effective().unwrap().system.docked);
        let mut game = store
            .begin_scope(SettingsScope::Game {
                title: 9,
                target: GuestTarget::Nx1,
            })
            .unwrap();
        store.edit(&mut game, "audio.volume", json!(0.2)).unwrap();
        let game = store.commit(&game).unwrap();
        assert_eq!(
            store
                .effective_scope(SettingsScope::Game {
                    title: 9,
                    target: GuestTarget::Nx1
                })
                .unwrap()
                .audio
                .volume,
            0.2
        );
        store.reset(&game).unwrap();
        assert_eq!(
            store
                .effective_scope(SettingsScope::Game {
                    title: 9,
                    target: GuestTarget::Nx1
                })
                .unwrap()
                .audio
                .volume,
            0.7
        );
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn conflicts_and_write_failures_preserve_file_and_live_settings() {
        let root = root();
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        let mut draft = store.begin().unwrap();
        store.edit(&mut draft, "audio.volume", json!(0.3)).unwrap();
        durable_json(&store.global, &json!({"version":2,"audio":{"volume":0.8}})).unwrap();
        assert!(store.commit(&draft).is_err());
        assert_eq!(store.effective().unwrap().audio.volume, 0.8);
        let broken = ConfigStore::new(root.join("file/settings.json"), root.clone(), vec![]);
        fs::write(root.join("file"), b"keep").unwrap();
        assert!(broken.begin().is_err());
        assert_eq!(fs::read(root.join("file")).unwrap(), b"keep");
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn cli_values_are_read_only_and_override_future_launches() {
        let root = root();
        let store = ConfigStore::new(
            root.join("settings.json"),
            root.clone(),
            vec![("audio.volume".into(), json!(0.4))],
        );
        let mut draft = store.begin().unwrap();
        assert!(store.edit(&mut draft, "audio.volume", json!(0.9)).is_err());
        assert_eq!(
            store
                .effective_scope(SettingsScope::Game {
                    title: 4,
                    target: GuestTarget::Nx1
                })
                .unwrap()
                .audio
                .volume,
            0.4
        );
        for text in ["bad", "{\"version\":9}"] {
            fs::write(&store.global, text).unwrap();
            assert!(store.begin().is_err());
            assert_eq!(fs::read_to_string(&store.global).unwrap(), text);
        }
        fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod concurrency_tests {
    use super::*;
    #[test]
    fn cloned_stores_serialize_commits_and_keep_unrelated_fields() {
        let root = super::tests::root();
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        let mut audio = store.begin().unwrap();
        let mut docked = store.begin().unwrap();
        store.edit(&mut audio, "audio.volume", json!(0.4)).unwrap();
        store
            .edit(&mut docked, "system.docked", json!(false))
            .unwrap();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let other = store.clone();
        let wait = barrier.clone();
        let thread = std::thread::spawn(move || {
            wait.wait();
            other.commit(&docked).unwrap();
        });
        barrier.wait();
        store.commit(&audio).unwrap();
        thread.join().unwrap();
        let effective = store.effective().unwrap();
        assert_eq!(effective.audio.volume, 0.4);
        assert!(!effective.system.docked);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn inherited_dirty_field_conflicts_with_later_global_edit() {
        let root = super::tests::root();
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        let mut title = store
            .begin_scope(SettingsScope::Game {
                title: 7,
                target: GuestTarget::Nx1,
            })
            .unwrap();
        store.edit(&mut title, "audio.volume", json!(0.2)).unwrap();
        let mut global = store.begin().unwrap();
        store.edit(&mut global, "audio.volume", json!(0.8)).unwrap();
        store.commit(&global).unwrap();
        assert!(store.commit(&title).is_err());
        assert_eq!(
            store
                .effective_scope(SettingsScope::Game {
                    title: 7,
                    target: GuestTarget::Nx1
                })
                .unwrap()
                .audio
                .volume,
            0.8
        );
        fs::remove_dir_all(root).unwrap();
    }
    #[cfg(unix)]
    #[test]
    fn failed_replacement_keeps_original_and_effective_values() {
        use std::os::unix::fs::PermissionsExt;
        let root = super::tests::root();
        let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
        durable_json(&store.global, &json!({"version":2,"audio":{"volume":0.8}})).unwrap();
        let mut draft = store.begin().unwrap();
        store.edit(&mut draft, "audio.volume", json!(0.2)).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o500)).unwrap();
        let result = store.commit(&draft);
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(result.is_err());
        assert_eq!(store.effective().unwrap().audio.volume, 0.8);
        fs::remove_dir_all(root).unwrap();
    }
}
