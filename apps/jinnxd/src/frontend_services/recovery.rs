//! The global settings file at startup, with a last good copy beside it
//! (`settings.json.good`), and the first run.
//!
//! - A file that loads is copied, as its exact bytes, to the last good copy.
//!   Nothing else writes the copy, and a copy from a newer version or one
//!   that cannot be read is never written over.
//! - A file that cannot be read is set aside as
//!   `settings.json.<yyyy-MM-dd_HH-mm-ss>.invalid`, and the last good copy,
//!   or else the defaults, are written in its place. When it cannot be set
//!   aside or replaced it stays, and the frontend runs on defaults and saves
//!   nothing.
//! - A newer version's file is never renamed or written over: the frontend
//!   runs on the last good copy or the defaults and saves nothing.
//! - A missing file is a first run on defaults, even beside a last good copy.
//!   A marker beside the file (`settings.json.setup-pending`) keeps it a
//!   first run until setup ends.
//!
//! [`Recovery::read`] decides without writing, so the frontend can start on
//! the result while the data folder cannot be written; [`Recovery::persist`]
//! writes it once the folder can be.
use super::store::{self, ConfigStore, ReadOnly, Recovered, SETTINGS_VERSION};
use jinnxd_host::frontend::services::SettingsNotice;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

const LOG: &str = "Application";

/// A last good copy that loads.
struct GoodCopy {
    document: Value,
    bytes: Vec<u8>,
    modified: SystemTime,
}

/// What the settings file held at startup.
enum Found {
    Missing,
    /// The file loads; its bytes become the last good copy.
    Loaded(Vec<u8>),
    Damaged(Option<GoodCopy>),
    Newer(Option<GoodCopy>),
}

/// How a settings document reads.
enum Read {
    Loads(Value, Vec<u8>),
    Damaged,
    Newer,
    /// The file could not be read at all: what it holds is unknown.
    Unavailable,
}

pub(super) struct Recovery {
    path: PathBuf,
    found: Found,
    /// A setup started earlier has not ended.
    setup_pending: bool,
}
impl Recovery {
    /// Reads the global settings file and its last good copy, and lets
    /// `store` run on what they decide. Writes nothing.
    pub(super) fn read(store: &ConfigStore) -> Self {
        let path = store.global.clone();
        let found = read(&path);
        match found {
            Some(_) => log::info!(target: LOG, "Loading configuration from: {}", path.display()),
            None => {
                log::info!(target: LOG, "No configuration file found. Saving default configuration to: {}", path.display())
            }
        }
        let found = match found {
            Some(Read::Loads(_, bytes)) => Found::Loaded(bytes),
            None => Found::Missing,
            Some(Read::Newer) => Found::Newer(good_copy(&path)),
            Some(Read::Damaged | Read::Unavailable) => Found::Damaged(good_copy(&path)),
        };
        let recovered = match &found {
            Found::Missing | Found::Loaded(_) => None,
            Found::Damaged(copy) => Some(Recovered {
                document: copy_or_defaults(copy.as_ref()),
                read_only: None,
            }),
            Found::Newer(copy) => Some(Recovered {
                document: copy_or_defaults(copy.as_ref()),
                read_only: Some(ReadOnly::Newer),
            }),
        };
        store.recover(recovered);
        Self {
            setup_pending: marker(&path).is_file(),
            path,
            found,
        }
    }
    /// Setup shows: no settings file was found, or a setup started earlier
    /// has not ended.
    pub(super) fn first_run(&self) -> bool {
        matches!(self.found, Found::Missing) || self.setup_pending
    }
    /// Writes what `read` decided and tells how the settings were loaded,
    /// when that is anything but the file itself.
    pub(super) fn persist(self, store: &ConfigStore) -> Option<SettingsNotice> {
        match self.found {
            Found::Missing => {
                if let Err(error) = fs::write(marker(&self.path), []) {
                    log::warn!(target: LOG, "Couldn't record that setup is pending beside {}: {error}", self.path.display());
                }
                if let Err(error) = store::durable_json(&self.path, &defaults()) {
                    log::error!(target: LOG, "Couldn't write the default settings: {error}");
                }
                None
            }
            Found::Loaded(bytes) => {
                write_good_copy(&self.path, &bytes);
                None
            }
            Found::Newer(_) => {
                log::warn!(target: LOG, "The settings file {} is from a newer version. It is kept; changes won't be saved.", self.path.display());
                Some(SettingsNotice::Newer)
            }
            Found::Damaged(copy) => Some(replace_damaged(&self.path, copy, store)),
        }
    }
}

/// Marks setup as ended: it does not show again.
pub(super) fn setup_done(store: &ConfigStore) {
    match fs::remove_file(marker(&store.global)) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            log::warn!(target: LOG, "Couldn't record that setup is done beside {}: {error}", store.global.display());
        }
        _ => {}
    }
}

fn marker(path: &Path) -> PathBuf {
    beside(path, "setup-pending")
}

fn good_copy_path(path: &Path) -> PathBuf {
    beside(path, "good")
}

/// `<file name>.<suffix>` in the file's folder.
fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(".");
    name.push(suffix);
    path.with_file_name(name)
}

fn defaults() -> Value {
    json!({ "version": SETTINGS_VERSION })
}

fn copy_or_defaults(copy: Option<&GoodCopy>) -> Value {
    copy.map_or_else(defaults, |copy| copy.document.clone())
}

/// `None` when the file does not exist.
fn read(path: &Path) -> Option<Read> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            log::warn!(target: LOG, "Couldn't read {}: {error}", path.display());
            return Some(Read::Unavailable);
        }
    };
    let Ok(document) = serde_json::from_slice::<Value>(&bytes) else {
        return Some(Read::Damaged);
    };
    if document["version"]
        .as_u64()
        .is_some_and(|version| version > SETTINGS_VERSION)
    {
        return Some(Read::Newer);
    }
    Some(if ConfigStore::readable(&document) {
        Read::Loads(document, bytes)
    } else {
        Read::Damaged
    })
}

fn good_copy(path: &Path) -> Option<GoodCopy> {
    let copy = good_copy_path(path);
    let Some(Read::Loads(document, bytes)) = read(&copy) else {
        return None;
    };
    let modified = fs::metadata(&copy)
        .and_then(|metadata| metadata.modified())
        .ok()?;
    Some(GoodCopy {
        document,
        bytes,
        modified,
    })
}

fn write_good_copy(path: &Path, bytes: &[u8]) {
    let copy = good_copy_path(path);
    // A newer version's copy is never written over, nor one that cannot be
    // read at all: it may be a newer version's.
    if let Some(kept @ (Read::Newer | Read::Unavailable)) = read(&copy) {
        let why = if matches!(kept, Read::Newer) {
            "is from a newer version"
        } else {
            "couldn't be read"
        };
        log::warn!(target: LOG, "The last good copy of the settings {} {why}. It is kept.", copy.display());
        return;
    }
    if let Err(error) = store::durable_bytes(&copy, bytes) {
        log::warn!(target: LOG, "Couldn't write the last good copy of the settings: {error}");
    }
}

/// Sets the damaged file aside and writes the last good copy or the defaults
/// in its place. A file that cannot be set aside or replaced stays, and the
/// store runs on defaults without saving.
fn replace_damaged(path: &Path, copy: Option<GoodCopy>, store: &ConfigStore) -> SettingsNotice {
    match &copy {
        Some(_) => {
            log::warn!(target: LOG, "The settings file {} couldn't be read. Restoring the last good copy.", path.display())
        }
        None => {
            log::warn!(target: LOG, "The settings file {} couldn't be read, nor a last good copy. Using defaults.", path.display())
        }
    }
    let unreadable = || {
        log::warn!(target: LOG, "The settings file {} stays as it is. Defaults are in use; changes won't be saved.", path.display());
        store.recover(Some(Recovered {
            document: defaults(),
            read_only: Some(ReadOnly::Unreadable),
        }));
        SettingsNotice::Unreadable
    };
    let Some(aside) = set_aside(path) else {
        return unreadable();
    };
    let written = match &copy {
        Some(copy) => store::durable_bytes(path, &copy.bytes),
        None => store::durable_json(path, &defaults()),
    };
    if let Err(error) = written {
        log::error!(target: LOG, "{error}");
        // Without a file the next start would be a first run: the damaged
        // file goes back in place.
        if let Err(error) = fs::rename(&aside, path) {
            log::error!(target: LOG, "Couldn't put the settings file back from {}: {error}", aside.display());
        }
        return unreadable();
    }
    store.recover(None);
    match copy {
        Some(copy) => SettingsNotice::Restored(copy.modified),
        None => SettingsNotice::Defaults,
    }
}

/// `<file>.<timestamp>.invalid`, or `<file>.<timestamp>-<n>.invalid` when a
/// file set aside in the same second has that name. Only a file is set aside:
/// a folder, or anything else at the path, stays where it is.
fn set_aside(path: &Path) -> Option<PathBuf> {
    if !fs::metadata(path).is_ok_and(|metadata| metadata.is_file()) {
        log::error!(target: LOG, "Couldn't set the settings file {} aside: it is not a file", path.display());
        return None;
    }
    let stamp = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
    for attempt in 1..=9 {
        let suffix = if attempt == 1 {
            format!("{stamp}.invalid")
        } else {
            format!("{stamp}-{attempt}.invalid")
        };
        let aside = beside(path, &suffix);
        if aside.exists() {
            continue;
        }
        match fs::rename(path, &aside) {
            Ok(()) => return Some(aside),
            Err(error) => {
                log::error!(target: LOG, "Couldn't set the settings file {} aside: {error}", path.display());
                return None;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_content::GuestTarget;
    use jinnxd_host::frontend::services::SettingsScope;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    fn store() -> (ConfigStore, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "settings-recovery-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        (
            ConfigStore::new(root.join("settings.json"), root.clone(), vec![]),
            root,
        )
    }
    fn start(store: &ConfigStore) -> (bool, Option<SettingsNotice>) {
        let recovery = Recovery::read(store);
        let first_run = recovery.first_run();
        (first_run, recovery.persist(store))
    }
    fn volume(store: &ConfigStore) -> f32 {
        store.effective().unwrap().audio.volume
    }
    #[test]
    fn a_damaged_file_is_set_aside_and_the_last_good_copy_restored() {
        let (store, root) = store();
        assert!(
            matches!(start(&store), (true, None)),
            "a missing file is a first run"
        );
        recovery_marker_cleared(&store);
        let good = br#"{"version":2,"audio":{"volume":0.3}}"#;
        fs::write(&store.global, good).unwrap();
        assert!(matches!(start(&store), (false, None)));
        assert_eq!(fs::read(good_copy_path(&store.global)).unwrap(), good);
        fs::write(&store.global, b"{damaged").unwrap();
        let (_, notice) = start(&store);
        assert!(matches!(notice, Some(SettingsNotice::Restored(_))));
        assert_eq!(fs::read(&store.global).unwrap(), good);
        assert_eq!(volume(&store), 0.3);
        let aside: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.ends_with(".invalid"))
            .collect();
        assert_eq!(aside.len(), 1);
        assert_eq!(fs::read(root.join(&aside[0])).unwrap(), b"{damaged");
        fs::remove_file(good_copy_path(&store.global)).unwrap();
        fs::write(&store.global, br#"{"version":0}"#).unwrap();
        assert!(matches!(
            start(&store),
            (false, Some(SettingsNotice::Defaults))
        ));
        assert_eq!(
            volume(&store),
            crate::config::Config::default().audio.volume
        );
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn a_folder_at_the_settings_path_is_never_moved() {
        let (store, root) = store();
        fs::create_dir(&store.global).unwrap();
        fs::write(store.global.join("kept"), b"user data").unwrap();
        assert!(matches!(
            start(&store),
            (false, Some(SettingsNotice::Unreadable))
        ));
        assert_eq!(fs::read(store.global.join("kept")).unwrap(), b"user data");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }
    fn recovery_marker_cleared(store: &ConfigStore) {
        assert!(
            Recovery::read(store).first_run(),
            "the marker keeps setup pending"
        );
        setup_done(store);
        assert!(!Recovery::read(store).first_run());
    }
    #[test]
    fn a_newer_file_is_kept_and_changes_are_refused() {
        let (store, root) = store();
        let good = br#"{"version":2,"audio":{"volume":0.3}}"#;
        fs::write(good_copy_path(&store.global), good).unwrap();
        let newer = br#"{"version":9,"audio":{"volume":0.9}}"#;
        fs::write(&store.global, newer).unwrap();
        assert!(matches!(
            start(&store),
            (false, Some(SettingsNotice::Newer))
        ));
        assert_eq!(volume(&store), 0.3, "the last good copy is in use");
        let mut draft = store.begin().unwrap();
        store.edit(&mut draft, "audio.volume", json!(0.5)).unwrap();
        assert!(store.commit(&draft).is_err());
        let mut game = store
            .begin_scope(SettingsScope::Game {
                title: 7,
                target: GuestTarget::Nx1,
            })
            .unwrap();
        store.edit(&mut game, "audio.volume", json!(0.5)).unwrap();
        assert!(
            store.commit(&game).is_err(),
            "game settings are refused too"
        );
        assert_eq!(fs::read(&store.global).unwrap(), newer);
        assert_eq!(fs::read(good_copy_path(&store.global)).unwrap(), good);
        fs::remove_dir_all(root).unwrap();
    }
    #[cfg(unix)]
    #[test]
    fn failed_damage_recovery_preserves_the_file_without_saving() {
        use std::os::unix::fs::PermissionsExt;
        let (store, root) = store();
        fs::write(&store.global, b"{damaged").unwrap();
        let recovery = Recovery::read(&store);
        fs::set_permissions(&root, fs::Permissions::from_mode(0o500)).unwrap();
        let notice = recovery.persist(&store);
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(matches!(notice, Some(SettingsNotice::Unreadable)));
        assert_eq!(fs::read(&store.global).unwrap(), b"{damaged");
        assert!(store.commit(&store.begin().unwrap()).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
