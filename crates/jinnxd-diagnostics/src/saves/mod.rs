//! Save management for the frontend: lists a game's or a user's saves, and
//! backs them up, restores, imports, exports and deletes them.
//!
//! Saves are the user saves and the device save of a game (User save space,
//! index 0). They are read and written through the process's FS server save
//! repository, as a game does: mounted read-only to read, mounted writable,
//! written and committed to change, extended when the files need more space.
//! Only the listing reads the committed folder on disk directly, for size and
//! time. Backups are zips under `<data>/backups/saves/<title id>/`; see
//! `backup.rs` for their format. A tool that mounts or changes a save first
//! claims ownership of that game's saves.
mod backup;
mod mounted;
mod replace;
mod snapshot;
mod source;
pub use backup::BackupRecord;
use jinnxd_filesystem::{FsError, SaveAccess, SaveAccessError, SaveAttribute, SaveRepository};
use jinnxd_services::application::UserId;
pub use replace::Replaced;
pub use snapshot::save_archive_fingerprint;
use std::{
    fmt, fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::SystemTime,
};

const LOG: &str = "Application";
/// The save data space ID User.
const USER_SPACE: u8 = 1;
/// The save data type Account.
const ACCOUNT: u8 = 1;
/// The save data type Device.
const DEVICE: u8 = 3;

/// Why an operation failed, as the player is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveError {
    BackupFailed,
    RestoreFailed,
    ReadFailed,
    DeleteFailed,
    ExportFailed,
    DeleteBackupFailed,
    NotEnoughSpace,
    /// A restore or import failed and putting the old save back failed too;
    /// the automatic backup holds it.
    RollBackFailed,
    AnotherGamesSave,
    /// The job would change the save of a game that is running.
    StopTheGameFirst,
    SaveChanged,
    Cancelled,
}
impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BackupFailed => "Couldn't back up save.",
            Self::RestoreFailed => "Couldn't restore save.",
            Self::ReadFailed => "Couldn't read save.",
            Self::DeleteFailed => "Couldn't delete save.",
            Self::ExportFailed => "Couldn't export save.",
            Self::DeleteBackupFailed => "Couldn't delete backup.",
            Self::NotEnoughSpace => "Not enough space.",
            Self::RollBackFailed => {
                "Couldn't restore save. Your previous save is in the automatic backup."
            }
            Self::AnotherGamesSave => "This save belongs to another game.",
            Self::StopTheGameFirst => return SaveAccessError::StopTheGameFirst.fmt(f),
            Self::SaveChanged => "The local save changed during synchronization.",
            Self::Cancelled => "Cancelled.",
        })
    }
}
impl std::error::Error for SaveError {}

/// What went wrong inside an operation, logged and then reported as a
/// [`SaveError`] chosen by the operation.
#[derive(Debug)]
enum Fault {
    Io(io::Error),
    Fs(FsError),
    Zip(zip::result::ZipError),
    /// The data is not what it should be: a short file, a CRC mismatch, an
    /// incomplete zip.
    Invalid(String),
    /// A source exceeds the size, entry or nesting limits.
    Limit(String),
    Cancelled,
}
impl Fault {
    fn disk_full(&self) -> bool {
        match self {
            Self::Io(error) => matches!(
                error.kind(),
                io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
            ),
            // FS results 30 to 45: UsableSpaceNotEnough and its sub-results.
            Self::Fs(FsError::Horizon(code)) => {
                code & 0x1ff == 2 && (30..=45).contains(&(code >> 9))
            }
            _ => false,
        }
    }
    /// The player-facing error for this fault in an operation that otherwise
    /// fails with `failed`.
    fn report(&self, failed: SaveError) -> SaveError {
        match self {
            Self::Cancelled => SaveError::Cancelled,
            _ if self.disk_full() => SaveError::NotEnoughSpace,
            _ => failed,
        }
    }
}
impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::Fs(error) => error.fmt(f),
            Self::Zip(error) => error.fmt(f),
            Self::Invalid(message) | Self::Limit(message) => f.write_str(message),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}
impl From<io::Error> for Fault {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
impl From<FsError> for Fault {
    fn from(error: FsError) -> Self {
        Self::Fs(error)
    }
}
impl From<zip::result::ZipError> for Fault {
    fn from(error: zip::result::ZipError) -> Self {
        Self::Zip(error)
    }
}

/// A long operation's cancellation flag and progress sink. Progress is whole
/// percent, reported when it changes.
pub struct Job<'a> {
    cancel: &'a AtomicBool,
    report: &'a mut dyn FnMut(u8),
    last: Option<u8>,
}
impl<'a> Job<'a> {
    pub fn new(cancel: &'a AtomicBool, report: &'a mut dyn FnMut(u8)) -> Self {
        Self {
            cancel,
            report,
            last: None,
        }
    }
    fn check(&self) -> Result<(), Fault> {
        if self.cancel.load(Ordering::Acquire) {
            Err(Fault::Cancelled)
        } else {
            Ok(())
        }
    }
    fn percent(&mut self, percent: u8) {
        if self.last != Some(percent) {
            self.last = Some(percent);
            (self.report)(percent);
        }
    }
    /// Counts `expected` bytes as the percent range `range` of this job.
    fn bytes(&mut self, range: (u8, u8), expected: u64) -> ByteCount<'_, 'a> {
        ByteCount {
            job: self,
            range,
            expected: expected.max(1),
            done: 0,
        }
    }
}

/// Bytes done over bytes expected, as part of a job's percent.
struct ByteCount<'j, 'a> {
    job: &'j mut Job<'a>,
    range: (u8, u8),
    expected: u64,
    done: u64,
}
impl ByteCount<'_, '_> {
    /// Counts bytes copied and fails when the job was cancelled.
    fn add(&mut self, bytes: usize) -> Result<(), Fault> {
        self.done += bytes as u64;
        let (start, end) = self.range;
        let share = u64::from(end - start) * self.done.min(self.expected) / self.expected;
        self.job.percent(start + share as u8);
        self.job.check()
    }
    fn complete(&mut self) {
        self.job.percent(self.range.1);
    }
}

/// A save of a game: a user's save, or the device save every user shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SaveKey {
    pub title: u64,
    /// The owner of a user save; `None` for the device save.
    pub user: Option<UserId>,
}

/// The kind of committed save stored in a backup archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveArchiveKind {
    User,
    Device,
}

/// Verifies an exported archive before a server retains it. The local account
/// ID can differ from the profile ID assigned by the server.
pub fn verify_save_archive(
    path: &Path,
    title: u64,
    kind: SaveArchiveKind,
) -> Result<(), SaveError> {
    save_archive_fingerprint(
        path,
        title,
        kind,
        &Job::new(&AtomicBool::new(false), &mut |_| {}),
    )
    .map(|_| ())
}

/// One save of a game, or a user or the device with backups but no save
/// (`has_save` false, from [`SaveManager::list_game`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveRecord {
    pub key: SaveKey,
    /// Bytes of the committed files on disk.
    pub size: u64,
    /// The newest change of the committed files, when known.
    pub changed: Option<SystemTime>,
    pub backups: usize,
    pub last_backup: Option<SystemTime>,
    pub has_save: bool,
}

/// Whose saves a search finds.
#[derive(Clone, Copy)]
enum Owners {
    /// Every user save and the device save.
    All,
    /// One user's save, or the device save (`None`).
    One(Option<UserId>),
}

/// A save found in the repository's index.
#[derive(Clone, Copy)]
struct Located {
    attribute: SaveAttribute,
    id: u64,
}
impl Located {
    fn key(&self) -> SaveKey {
        SaveKey {
            title: self.attribute.program_id(),
            user: (self.attribute.kind() == ACCOUNT).then(|| UserId(self.attribute.user())),
        }
    }
}

/// Owns the frontend's save operations for one data directory.
pub struct SaveManager {
    repository: Arc<SaveRepository>,
    /// `<data>/backups/saves`.
    backups: PathBuf,
    data: PathBuf,
    /// Leftover temporary backups were looked for.
    swept: bool,
}
impl SaveManager {
    /// Uses the process's FS server save state for `data_root`, the one guest
    /// sessions use.
    pub fn open(data_root: &Path) -> Result<Self, FsError> {
        let storage = jinnxd_filesystem::EmulatedStorage::new(data_root)?;
        let (_, repository) = jinnxd_services::filesystem::open_save_repository(storage)?;
        Ok(Self {
            repository,
            backups: data_root.join("backups").join("saves"),
            data: data_root.to_owned(),
            swept: false,
        })
    }

    /// A game's saves, then a row for each user in `users` or the device that
    /// has backups but no save. Users' saves come in `users` order, saves of
    /// users not in it after them, and the device save last.
    pub fn list_game(&self, title: u64, users: &[UserId]) -> Result<Vec<SaveRecord>, SaveError> {
        let mut rows = self
            .find(Some(title), Owners::All)
            .map_err(|fault| listing_failed(&fault))?
            .iter()
            .map(|save| self.record(save))
            .collect::<Vec<_>>();
        for owner in self.backup_owners(title) {
            let listed = owner.is_none_or(|user| users.contains(&user));
            if !listed || rows.iter().any(|row| row.key.user == owner) {
                continue;
            }
            let key = SaveKey { title, user: owner };
            let backups = self.backup_files(key);
            rows.push(SaveRecord {
                key,
                size: 0,
                changed: None,
                backups: backups.len(),
                last_backup: backups.iter().map(|path| backup::created(path)).max(),
                has_save: false,
            });
        }
        let rank = |row: &SaveRecord| match row.key.user {
            None => usize::MAX,
            Some(user) => users
                .iter()
                .position(|listed| *listed == user)
                .unwrap_or(users.len()),
        };
        rows.sort_by(|a, b| rank(a).cmp(&rank(b)).then(a.key.user.cmp(&b.key.user)));
        Ok(rows)
    }

    /// One user's saves, newest change first.
    pub fn list_user(&self, user: UserId) -> Result<Vec<SaveRecord>, SaveError> {
        let mut rows = self
            .find(None, Owners::One(Some(user)))
            .map_err(|fault| listing_failed(&fault))?
            .iter()
            .map(|save| self.record(save))
            .collect::<Vec<_>>();
        rows.sort_by(|a, b| b.changed.cmp(&a.changed));
        Ok(rows)
    }

    /// Deletes a save; its backups stay.
    pub fn delete(&self, key: SaveKey) -> Result<(), SaveError> {
        let _access = self.tools_access(key, SaveError::DeleteFailed)?;
        let save = self
            .find_save(key)
            .map_err(|fault| {
                log::error!(target: LOG, "Couldn't find the save to delete: {fault}");
                SaveError::DeleteFailed
            })?
            .ok_or(SaveError::DeleteFailed)?;
        self.repository
            .delete(USER_SPACE, save.id)
            .map_err(|error| {
                log::error!(target: LOG, "Couldn't delete save {:016x}: {error}", save.id);
                SaveError::DeleteFailed
            })?;
        log::info!(target: LOG, "Deleted save {:016x} of {:016x}", save.id, key.title);
        Ok(())
    }

    fn tools_access(&self, key: SaveKey, failure: SaveError) -> Result<SaveAccess, SaveError> {
        SaveAccess::acquire(&self.data, key.title).map_err(|error| match error {
            SaveAccessError::StopTheGameFirst => SaveError::StopTheGameFirst,
            SaveAccessError::Io(error) => {
                log::warn!(target: LOG, "Couldn't acquire save ownership: {error}");
                failure
            }
        })
    }

    /// The saves of `owners`, of one game or of every game. Only index 0, the
    /// save a game mounts.
    fn find(&self, title: Option<u64>, owners: Owners) -> Result<Vec<Located>, Fault> {
        let mut saves = self
            .repository
            .list(USER_SPACE)?
            .into_iter()
            .filter(|(attribute, _)| {
                let kind_matches = match owners {
                    Owners::All => matches!(attribute.kind(), ACCOUNT | DEVICE),
                    Owners::One(None) => attribute.kind() == DEVICE,
                    Owners::One(Some(user)) => {
                        attribute.kind() == ACCOUNT && attribute.user() == user.0
                    }
                };
                kind_matches
                    && attribute.program_id() != 0
                    && attribute.index() == 0
                    && title.is_none_or(|title| attribute.program_id() == title)
            })
            .map(|(attribute, value)| Located {
                attribute,
                id: value.save_id(),
            })
            .collect::<Vec<_>>();
        // User saves first, then device saves.
        saves.sort_by_key(|save| save.attribute.kind() != ACCOUNT);
        Ok(saves)
    }

    fn find_save(&self, key: SaveKey) -> Result<Option<Located>, Fault> {
        Ok(self
            .find(Some(key.title), Owners::One(key.user))?
            .into_iter()
            .next())
    }

    fn record(&self, save: &Located) -> SaveRecord {
        let key = save.key();
        let (size, changed) = self.disk_usage(save.id);
        let backups = self.backup_files(key);
        SaveRecord {
            key,
            size,
            changed,
            backups: backups.len(),
            last_backup: backups.iter().map(|path| backup::created(path)).max(),
            has_save: true,
        }
    }

    /// The committed folder's size and newest change, read from disk without
    /// mounting: mounting a running game's save would resynchronise its working
    /// copy. The working folder stands in when nothing was committed yet.
    fn disk_usage(&self, id: u64) -> (u64, Option<SystemTime>) {
        let usage = (|| -> io::Result<Option<(u64, SystemTime)>> {
            let root = self
                .repository
                .storage()
                .save_root(USER_SPACE)
                .map_err(io::Error::other)?
                .join(format!("{id:016x}"));
            let committed = root.join("0");
            let folder = if committed.is_dir() {
                committed
            } else {
                root.join("1")
            };
            if !folder.is_dir() {
                return Ok(None);
            }
            let mut size = 0;
            let mut changed = fs::metadata(&folder)?.modified()?;
            let mut pending = vec![folder];
            while let Some(directory) = pending.pop() {
                for entry in fs::read_dir(directory)? {
                    let entry = entry?;
                    let metadata = entry.metadata()?;
                    changed = changed.max(metadata.modified()?);
                    if metadata.is_dir() {
                        pending.push(entry.path());
                    } else {
                        size += metadata.len();
                    }
                }
            }
            Ok(Some((size, changed)))
        })();
        match usage {
            Ok(Some((size, changed))) => (size, Some(changed)),
            Ok(None) => (0, None),
            Err(error) => {
                log::warn!(target: LOG, "Couldn't read the size of save {id:016x}: {error}");
                (0, None)
            }
        }
    }
}

fn listing_failed(fault: &Fault) -> SaveError {
    log::warn!(target: LOG, "Couldn't list saves: {fault}");
    SaveError::ReadFailed
}

#[cfg(test)]
mod tests;
