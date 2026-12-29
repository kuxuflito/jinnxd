//! Backups and exports.
//!
//! A backup is `<data>/backups/saves/<title id>/user-<user id>-<stamp>[-n][-auto].zip`
//! or `device-<stamp>[-n][-auto].zip`, with the UTC stamp `yyyyMMdd-HHmmss`,
//! `-2`, `-3`… for a second backup in the same second and `-auto` for one made
//! before a restore or import. It holds `manifest.json` (title ID, kind, user
//! ID, creation time, emulator version, files with sizes), a `save/` folder
//! entry and the save's folders and files under `save/`. An export is a byte
//! copy of a backup, so both read as the same source on import.
use super::{
    Fault, Job, LOG, Located, SaveError, SaveKey, SaveManager, USER_SPACE,
    mounted::{self, CHUNK},
    source::SaveSource,
};
use chrono::{DateTime, Local, NaiveDate, SubsecRound, Utc};
use jinnxd_filesystem::FileSystem;
use jinnxd_services::application::UserId;
use serde::Serialize;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};
use tempfile::NamedTempFile;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_segmentation::UnicodeSegmentation;

pub(super) const MANIFEST: &str = "manifest.json";
pub(super) const SAVE_FOLDER: &str = "save";
const AUTOMATIC_SUFFIX: &str = "-auto";
const TEMPORARY_PREFIX: &str = ".tmp-";
const ZIP: &str = ".zip";
const STAMP: &str = "%Y%m%d-%H%M%S";
/// Automatic backups kept per save; manual backups are never removed.
const AUTOMATIC_BACKUPS_KEPT: usize = 5;
/// Temporary files younger than this may belong to a backup in progress.
const LEFTOVER_AGE: Duration = Duration::from_secs(60 * 60);
const MAX_EXPORT_NAME_BYTES: usize = 200;
const RESERVED_STEMS: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// One backup of a save.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackupRecord {
    /// The file name, which names the backup in commands.
    pub name: String,
    pub created: SystemTime,
    pub size: u64,
    /// Made before a restore or import.
    pub automatic: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BackupKind {
    Manual,
    Automatic,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ManifestFile<'a> {
    title_id: String,
    kind: &'static str,
    user_id: Option<String>,
    created: String,
    emulator_version: Option<&'static str>,
    files: Vec<ManifestEntry<'a>>,
}
#[derive(Serialize)]
struct ManifestEntry<'a> {
    path: &'a str,
    size: u64,
}

fn kind_name(user: Option<UserId>) -> &'static str {
    if user.is_some() { "User" } else { "Device" }
}

/// `user-<user id>-` or `device-`.
fn prefix(user: Option<UserId>) -> String {
    user.map_or_else(|| "device-".into(), |user| format!("user-{user}-"))
}

fn is_automatic(path: &Path) -> bool {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .is_some_and(|stem| stem.ends_with(AUTOMATIC_SUFFIX))
}

/// The backup's creation time from its name (UTC), else its file time.
pub(super) fn created(path: &Path) -> SystemTime {
    let named = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .and_then(|stem| {
            let stem = stem.strip_suffix(AUTOMATIC_SUFFIX).unwrap_or(stem);
            let parts = stem.split('-').collect::<Vec<_>>();
            // user-<id>-<yyyyMMdd>-<HHmmss>[-<n>] or device-<yyyyMMdd>-<HHmmss>[-<n>]
            parts
                .windows(2)
                .skip(1)
                .find_map(|pair| parse_stamp(pair[0], pair[1]))
        });
    named
        .or_else(|| fs::metadata(path).and_then(|m| m.modified()).ok())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn parse_stamp(date: &str, time: &str) -> Option<SystemTime> {
    let digits = |text: &str, length: usize| {
        text.len() == length && text.bytes().all(|byte| byte.is_ascii_digit())
    };
    if !digits(date, 8) || !digits(time, 6) {
        return None;
    }
    let number = |text: &str| text.parse::<u32>().ok();
    let day = NaiveDate::from_ymd_opt(
        number(&date[..4])? as i32,
        number(&date[4..6])?,
        number(&date[6..])?,
    )?;
    let moment = day.and_hms_opt(
        number(&time[..2])?,
        number(&time[2..4])?,
        number(&time[4..])?,
    )?;
    Some(moment.and_utc().into())
}

impl SaveManager {
    fn backup_dir(&self, title: u64) -> PathBuf {
        self.backups.join(format!("{title:016x}"))
    }

    /// The backup files of one save, unsorted.
    pub(super) fn backup_files(&self, save: SaveKey) -> Vec<PathBuf> {
        let prefix = prefix(save.user);
        self.zips(save.title)
            .into_iter()
            .filter(|(name, _)| name.starts_with(&prefix))
            .map(|(_, path)| path)
            .collect()
    }

    /// The zips in a game's backup folder, by file name.
    fn zips(&self, title: u64) -> Vec<(String, PathBuf)> {
        let dir = self.backup_dir(title);
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Vec::new(),
            Err(error) => {
                log::warn!(target: LOG, "Couldn't list the backups in \"{}\": {error}", dir.display());
                return Vec::new();
            }
        };
        entries
            .filter_map(Result::ok)
            .filter_map(|entry| Some((entry.file_name().into_string().ok()?, entry.path())))
            .filter(|(name, path)| name.ends_with(ZIP) && path.is_file())
            .collect()
    }

    /// The owners named by a game's backup files: `device-…`, or
    /// `user-<32 hex digits>-…`.
    pub(super) fn backup_owners(&self, title: u64) -> BTreeSet<Option<UserId>> {
        self.zips(title)
            .into_iter()
            .filter_map(|(name, _)| {
                if name.starts_with(&prefix(None)) {
                    return Some(None);
                }
                let id = name.strip_prefix("user-")?.get(..33)?.strip_suffix('-')?;
                parse_user(id).map(Some)
            })
            .collect()
    }

    /// The backups of a save, newest first.
    pub fn backups(&self, save: SaveKey) -> Vec<BackupRecord> {
        let mut backups = self
            .backup_files(save)
            .into_iter()
            .map(|path| BackupRecord {
                name: path.file_name().unwrap().to_string_lossy().into_owned(),
                created: SaveSource::read_manifest(&path)
                    .and_then(|manifest| manifest.created)
                    .unwrap_or_else(|| created(&path)),
                size: fs::metadata(&path).map_or(0, |metadata| metadata.len()),
                automatic: is_automatic(&path),
            })
            .collect::<Vec<_>>();
        backups.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.name.cmp(&a.name)));
        backups
    }

    /// The path of the backup `name` of a save: a zip directly in its game's
    /// backup folder whose name belongs to that save.
    pub(super) fn own_backup(&self, save: SaveKey, name: &str) -> Option<PathBuf> {
        let plain = !name.contains(['/', '\\']) && !name.starts_with('.');
        let path = self.backup_dir(save.title).join(name);
        (plain && name.starts_with(&prefix(save.user)) && name.ends_with(ZIP) && path.is_file())
            .then_some(path)
    }

    /// Backs up a save into the app's data folder; never removed by the manager.
    pub fn back_up(&mut self, key: SaveKey, job: &mut Job<'_>) -> Result<PathBuf, SaveError> {
        let _access = self.tools_access(key, SaveError::BackupFailed)?;
        let save = self
            .find_save(key)
            .map_err(|fault| {
                log::error!(target: LOG, "Couldn't find the save to back up: {fault}");
                SaveError::BackupFailed
            })?
            .ok_or(SaveError::BackupFailed)?;
        let path = self
            .write_backup(&save, BackupKind::Manual, job, (0, 100))
            .map_err(|fault| {
                log::error!(target: LOG, "Couldn't back up save {:016x}: {fault}", save.id);
                fault.report(SaveError::BackupFailed)
            })?;
        log::info!(target: LOG, "Backed up save {:016x} of {:016x} to \"{}\"", save.id, key.title, path.display());
        Ok(path)
    }

    /// Zips the save to a temporary file beside the backups, flushes and
    /// checks it, then moves it into place. Its bytes are the percent `range`
    /// of `job`.
    pub(super) fn write_backup(
        &mut self,
        save: &Located,
        kind: BackupKind,
        job: &mut Job<'_>,
        range: (u8, u8),
    ) -> Result<PathBuf, Fault> {
        let SaveKey { title, user } = save.key();
        let dir = self.backup_dir(title);
        self.sweep_leftovers();
        fs::create_dir_all(&dir)?;
        let created = Utc::now().trunc_subsecs(0);
        let mut temporary = tempfile::Builder::new()
            .prefix(TEMPORARY_PREFIX)
            .suffix(ZIP)
            .tempfile_in(&dir)?;
        let mounted = self.repository.open(USER_SPACE, &save.attribute, true)?;
        let entries = write_zip(
            temporary.as_file_mut(),
            &mounted,
            save.key(),
            created,
            job,
            range,
        )?;
        drop(mounted);
        // Flushed through the OS cache before a restore overwrites the save it holds.
        temporary.as_file().sync_all()?;
        check_zip(temporary.path(), entries)?;
        let suffix = if kind == BackupKind::Automatic {
            AUTOMATIC_SUFFIX
        } else {
            ""
        };
        let stem = format!("{}{}", prefix(user), created.format(STAMP));
        persist_unique(temporary, |number| {
            let numbered = if number == 1 {
                String::new()
            } else {
                format!("-{number}")
            };
            dir.join(format!("{stem}{numbered}{suffix}{ZIP}"))
        })
    }

    /// Keeps the newest automatic backups of a save; `keep` (the one just made,
    /// the one restored) are never removed and count among the kept.
    pub(super) fn prune(&self, save: SaveKey, keep: &[&Path]) {
        let (kept, mut others): (Vec<_>, Vec<_>) = self
            .backup_files(save)
            .into_iter()
            .filter(|path| is_automatic(path))
            .partition(|path| keep.contains(&path.as_path()));
        others.sort_by(|a, b| {
            created(b)
                .cmp(&created(a))
                .then_with(|| b.file_name().cmp(&a.file_name()))
        });
        let room = AUTOMATIC_BACKUPS_KEPT.saturating_sub(kept.len());
        for path in others.into_iter().skip(room) {
            match fs::remove_file(&path) {
                Ok(()) => {
                    log::info!(target: LOG, "Removed the old automatic backup \"{}\"", path.display())
                }
                Err(error) => {
                    log::warn!(target: LOG, "Couldn't delete \"{}\": {error}", path.display())
                }
            }
        }
    }

    /// Deletes one of a save's backups; nothing else.
    pub fn delete_backup(&self, save: SaveKey, name: &str) -> Result<(), SaveError> {
        let path = self.own_backup(save, name).ok_or_else(|| {
            log::warn!(target: LOG, "Refused to delete \"{name}\": not a backup of this save");
            SaveError::DeleteBackupFailed
        })?;
        fs::remove_file(&path).map_err(|error| {
            log::error!(target: LOG, "Couldn't delete the backup \"{}\": {error}", path.display());
            SaveError::DeleteBackupFailed
        })?;
        log::info!(target: LOG, "Deleted the backup \"{}\"", path.display());
        Ok(())
    }

    /// Copies the newest backup of a save into `folder` as
    /// `<game> - <User|Device> - <local yyyy-MM-dd>.zip`, with ` (2)`, ` (3)`…
    /// on a name clash. Written to a temporary file there, then moved. Only
    /// copies a finished backup, so it is allowed while the game runs.
    pub fn export(
        &mut self,
        save: SaveKey,
        folder: &Path,
        game: &str,
        job: &mut Job<'_>,
    ) -> Result<PathBuf, SaveError> {
        self.sweep_leftovers();
        let newest = self.backups(save).into_iter().next();
        let source = newest
            .as_ref()
            .and_then(|backup| self.own_backup(save, &backup.name));
        let (Some(newest), Some(source)) = (newest, source) else {
            return Err(SaveError::ExportFailed);
        };
        if !folder.is_absolute() || !folder.is_dir() {
            return Err(SaveError::ExportFailed);
        }
        let game = export_name(game).unwrap_or_else(|| format!("{:016x}", save.title));
        let date = DateTime::<Local>::from(newest.created).format("%Y-%m-%d");
        let stem = format!("{game} - {} - {date}", kind_name(save.user));
        let result = (|| {
            let mut temporary = tempfile::Builder::new()
                .prefix(TEMPORARY_PREFIX)
                .suffix(ZIP)
                .tempfile_in(folder)?;
            let mut input = File::open(&source)?;
            let mut bytes = job.bytes((0, 100), newest.size);
            let mut buffer = vec![0; CHUNK];
            loop {
                let read = input.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                temporary.write_all(&buffer[..read])?;
                bytes.add(read)?;
            }
            bytes.complete();
            temporary.as_file().sync_all()?;
            persist_unique(temporary, |number| {
                let numbered = if number == 1 {
                    String::new()
                } else {
                    format!(" ({number})")
                };
                folder.join(format!("{stem}{numbered}{ZIP}"))
            })
        })();
        let path = result.map_err(|fault| {
            log::error!(target: LOG, "Couldn't export \"{}\" to \"{}\": {fault}", source.display(), folder.display());
            fault.report(SaveError::ExportFailed)
        })?;
        log::info!(target: LOG, "Exported \"{}\" to \"{}\"", source.display(), path.display());
        Ok(path)
    }

    /// Once per manager, before its first backup or export: removes temporary
    /// zips older than an hour under `backups/saves`, left by a backup cut
    /// short. Younger ones may belong to a backup of another process.
    fn sweep_leftovers(&mut self) {
        if std::mem::replace(&mut self.swept, true) {
            return;
        }
        let mut pending = vec![self.backups.clone()];
        while let Some(dir) = pending.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok) {
                let path = entry.path();
                let Ok(metadata) = entry.metadata() else {
                    continue;
                };
                if metadata.is_dir() {
                    pending.push(path);
                    continue;
                }
                let name = entry.file_name();
                let name = name.to_string_lossy();
                let old = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.elapsed().ok())
                    .is_some_and(|age| age >= LEFTOVER_AGE);
                if old && name.starts_with(TEMPORARY_PREFIX) && name.ends_with(ZIP) {
                    match fs::remove_file(&path) {
                        Ok(()) => {
                            log::info!(target: LOG, "Removed an unfinished save backup at \"{}\"", path.display())
                        }
                        Err(error) => {
                            log::warn!(target: LOG, "Couldn't delete \"{}\": {error}", path.display())
                        }
                    }
                }
            }
        }
    }
}

/// Writes the backup zip of a mounted save: the manifest, the `save/` folder,
/// then the save's folders and files. Returns the number of entries written.
pub(super) fn write_zip(
    output: &mut File,
    mounted: &dyn FileSystem,
    save: SaveKey,
    created: DateTime<Utc>,
    job: &mut Job<'_>,
    range: (u8, u8),
) -> Result<usize, Fault> {
    let entries = mounted::tree(mounted)?;
    let mut bytes = job.bytes(range, entries.iter().map(|entry| entry.size).sum());
    let mut zip = zip::ZipWriter::new(output);
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    zip.start_file(MANIFEST, deflated)?;
    let manifest = ManifestFile {
        title_id: format!("{:016x}", save.title),
        kind: kind_name(save.user),
        user_id: save.user.map(|user| user.to_string()),
        created: created.format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        emulator_version: Some(env!("CARGO_PKG_VERSION")),
        files: entries
            .iter()
            .filter(|entry| !entry.folder)
            .map(|entry| ManifestEntry {
                path: &entry.path,
                size: entry.size,
            })
            .collect(),
    };
    serde_json::to_writer_pretty(&mut zip, &manifest).map_err(io::Error::from)?;
    zip.add_directory(format!("{SAVE_FOLDER}/"), deflated)?;
    for entry in &entries {
        let name = format!("{SAVE_FOLDER}/{}", entry.path);
        if entry.folder {
            zip.add_directory(format!("{name}/"), deflated)?;
            continue;
        }
        zip.start_file(name, deflated.large_file(entry.size >= u64::from(u32::MAX)))?;
        mounted::copy_out(mounted, &entry.path, entry.size, &mut zip, Some(&mut bytes))?;
    }
    zip.finish()?;
    bytes.complete();
    // The manifest and the `save/` folder entry come before the save's entries.
    Ok(entries.len() + 2)
}

/// Reads the zip's central directory back: it is whole and holds every entry.
pub(super) fn check_zip(path: &Path, expected_entries: usize) -> Result<(), Fault> {
    let mut check = zip::ZipArchive::new(File::open(path)?)?;
    if check.len() != expected_entries || check.by_name(MANIFEST).is_err() {
        return Err(Fault::Invalid(format!(
            "the backup holds {} entries, not {expected_entries}",
            check.len()
        )));
    }
    Ok(())
}

/// Moves a finished temporary file to the first name `name(1)`, `name(2)`…
/// that is free, never replacing a file.
fn persist_unique(
    mut temporary: NamedTempFile,
    name: impl Fn(u32) -> PathBuf,
) -> Result<PathBuf, Fault> {
    for number in 1.. {
        let destination = name(number);
        if destination.exists() {
            continue;
        }
        match temporary.persist_noclobber(&destination) {
            Ok(_) => return Ok(destination),
            // Taken meanwhile, so the next number.
            Err(error) if destination.exists() => temporary = error.file,
            Err(error) => return Err(error.error.into()),
        }
    }
    unreachable!("a free name exists")
}

fn parse_user(id: &str) -> Option<UserId> {
    if id.len() != 32 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(UserId([
        u64::from_str_radix(&id[..16], 16).ok()?,
        u64::from_str_radix(&id[16..], 16).ok()?,
    ]))
}

/// A game name as a file name: without control characters, path characters
/// and format characters (Unicode Cf within the BMP, such as bidi overrides
/// and zero-width marks), trimmed of spaces and dots, cut between whole
/// characters at `MAX_EXPORT_NAME_BYTES` UTF-8 bytes, and with `_` after a
/// Windows device name's stem. `None` when nothing is left.
fn export_name(name: &str) -> Option<String> {
    let trim = |text: &str| text.trim().trim_matches('.').trim().to_owned();
    let cleaned = name
        .chars()
        .filter(|c| {
            let format =
                u32::from(*c) <= 0xffff && get_general_category(*c) == GeneralCategory::Format;
            !(c.is_control() || format || "<>:\"/\\|?*".contains(*c))
        })
        .collect::<String>();
    let mut cleaned = trim(&cleaned);
    if cleaned.len() > MAX_EXPORT_NAME_BYTES {
        let mut cut = String::new();
        for grapheme in cleaned.graphemes(true) {
            if cut.len() + grapheme.len() > MAX_EXPORT_NAME_BYTES {
                break;
            }
            cut.push_str(grapheme);
        }
        cleaned = trim(&cut);
    }
    if cleaned.is_empty() {
        return None;
    }
    let stem = cleaned
        .split_once('.')
        .map_or(cleaned.as_str(), |(stem, _)| stem)
        .trim_end();
    if RESERVED_STEMS
        .iter()
        .any(|reserved| reserved.eq_ignore_ascii_case(stem))
    {
        cleaned.insert(stem.len(), '_');
    }
    Some(cleaned)
}
