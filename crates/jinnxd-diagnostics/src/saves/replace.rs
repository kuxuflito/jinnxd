//! Restore and import: replace a save's files, all or nothing.
use super::{
    Fault, Job, LOG, Located, SaveError, SaveKey, SaveManager, USER_SPACE,
    backup::BackupKind,
    mounted::{self, Written},
    source::{self, SaveSource},
};
use jinnxd_content::{GuestTarget, nacp::Nacp};
use jinnxd_filesystem::FileSystem;
use jinnxd_services::{application::UserId, filesystem::ApplicationSaveData};
use std::path::{Path, PathBuf};

/// The block size a save's space is extended in.
const SPACE_BLOCK: i64 = 0x4000;
/// The percent of a restore or import spent on the automatic backup.
const BACKUP_SHARE: u8 = 40;

/// A finished restore or import.
#[derive(Debug, PartialEq, Eq)]
pub struct Replaced {
    /// The automatic backup made before the save was overwritten; `None` when
    /// the save was created for this operation.
    pub automatic: Option<PathBuf>,
}

/// Why the files could not be written.
enum WriteFailure {
    /// Nothing was committed; the save is as it was.
    Before(Fault),
    /// The commit failed. What the save holds is unknown until it is read back.
    Commit(Written, Fault),
}

impl SaveManager {
    /// Replaces a save's files with a backup's, after an automatic backup of
    /// the save as it is. A save that doesn't exist (a row with backups only)
    /// is created first, as an import does, from `control`, without an
    /// automatic backup.
    pub fn restore(
        &mut self,
        key: SaveKey,
        backup: &str,
        control: Option<&Nacp>,
        job: &mut Job<'_>,
    ) -> Result<Replaced, SaveError> {
        let _access = self.tools_access(key, SaveError::RestoreFailed)?;
        let path = self
            .own_backup(key, backup)
            .ok_or(SaveError::RestoreFailed)?;
        let source = open_source(&path).ok_or(SaveError::RestoreFailed)?;
        self.replace_with(key, source, &path, control, job)
    }

    /// Imports a save from a folder or a zip into a game's user save or device
    /// save. When the game has no such save, only that save is
    /// created, as on a game's first launch, from `control` (the game's NACP)
    /// or with placeholder sizes. An existing save is backed up automatically
    /// first.
    pub fn import(
        &mut self,
        key: SaveKey,
        source_path: &Path,
        control: Option<&Nacp>,
        job: &mut Job<'_>,
    ) -> Result<Replaced, SaveError> {
        let _access = self.tools_access(key, SaveError::RestoreFailed)?;
        self.import_locked(key, source_path, control, job)
    }

    pub(super) fn import_locked(
        &mut self,
        key: SaveKey,
        source_path: &Path,
        control: Option<&Nacp>,
        job: &mut Job<'_>,
    ) -> Result<Replaced, SaveError> {
        let source = open_source(source_path).ok_or(SaveError::ReadFailed)?;
        let replaced = self.replace_with(key, source, source_path, control, job)?;
        log::info!(target: LOG, "Imported \"{}\" into the save of {:016x}", source_path.display(), key.title);
        Ok(replaced)
    }

    fn replace_with(
        &mut self,
        key: SaveKey,
        mut source: SaveSource,
        source_path: &Path,
        control: Option<&Nacp>,
        job: &mut Job<'_>,
    ) -> Result<Replaced, SaveError> {
        if source
            .manifest
            .as_ref()
            .and_then(|manifest| manifest.title)
            .is_some_and(|owner| owner != key.title)
        {
            return Err(SaveError::AnotherGamesSave);
        }
        let existing = self.find_save(key).map_err(|fault| {
            log::error!(target: LOG, "Couldn't look for the save of {:016x}: {fault}", key.title);
            SaveError::RestoreFailed
        })?;
        let (save, back_up_first) = match existing {
            Some(save) => (save, true),
            None => (self.create_save(key, control)?, false),
        };
        let automatic = if back_up_first {
            let made = self
                .write_backup(&save, BackupKind::Automatic, job, (0, BACKUP_SHARE))
                .map_err(|fault| {
                    log::error!(target: LOG, "Couldn't make the automatic backup of save {:016x}: {fault}", save.id);
                    fault.report(SaveError::BackupFailed)
                })?;
            Some(made)
        } else {
            None
        };
        let start = if back_up_first { BACKUP_SHARE } else { 0 };
        let result = self.replace_files(&save, &mut source, automatic.as_deref(), job, start);
        // Only once the outcome is known, and never the backup being restored
        // or the one just made.
        if let Some(automatic) = &automatic {
            self.prune(key, &[automatic, source_path]);
        }
        result?;
        Ok(Replaced { automatic })
    }

    /// Creates only the target save, from the game's NACP with the other
    /// kind's sizes cleared, as `EnsureApplicationSaveData` on a first launch.
    /// The emulator's saves are directories, so the sizes only need to be set;
    /// the write extends them to fit.
    fn create_save(&self, key: SaveKey, control: Option<&Nacp>) -> Result<Located, SaveError> {
        let SaveKey { title, user } = key;
        let empty = Nacp::empty();
        let control = control.unwrap_or(&empty);
        let at_least = |size: i64| if size <= 0 { SPACE_BLOCK } else { size };
        let nacp = match user {
            Some(_) => control.with_save_sizes(
                (
                    at_least(control.user_save_size()),
                    at_least(control.user_save_journal_size()),
                ),
                (0, 0),
            ),
            None => control.with_save_sizes(
                (0, 0),
                (
                    at_least(control.device_save_size()),
                    at_least(control.device_save_journal_size()),
                ),
            ),
        };
        let owner = user.map_or([0; 16], UserId::to_bytes);
        // The save manager knows no guest target, and creating saves does
        // not depend on one.
        let created = ApplicationSaveData::for_launch(self.repository.clone(), GuestTarget::Nx1)
            .ensure(title, &nacp, owner);
        match created {
            Ok((0, _)) => {}
            Ok((code, _)) => {
                log::error!(target: LOG, "Couldn't create the save of {title:016x}: result {code:#x}");
                return Err(SaveError::RestoreFailed);
            }
            Err(fault) => {
                log::error!(target: LOG, "Couldn't create the save of {title:016x}: {fault:?}");
                return Err(SaveError::RestoreFailed);
            }
        }
        log::info!(target: LOG, "Created the save of {title:016x} for a restore or import");
        self.find_save(key)
            .map_err(|fault| {
                log::error!(target: LOG, "Couldn't find the created save of {title:016x}: {fault}");
                SaveError::RestoreFailed
            })?
            .ok_or(SaveError::RestoreFailed)
    }

    fn replace_files(
        &self,
        save: &Located,
        source: &mut SaveSource,
        automatic: Option<&Path>,
        job: &mut Job<'_>,
        start: u8,
    ) -> Result<(), SaveError> {
        if let Err(fault) = self.ensure_space(save, source.total_bytes()) {
            log::error!(target: LOG, "Couldn't extend save {:016x} to {} bytes: {fault}", save.id, source.total_bytes());
            return Err(SaveError::NotEnoughSpace);
        }
        let written = match self.write_and_commit(save, source, Some((job, start))) {
            Ok(written) => written,
            Err(WriteFailure::Before(fault)) => {
                log::error!(target: LOG, "Couldn't write save {:016x}; it is unchanged: {fault}", save.id);
                return Err(fault.report(SaveError::RestoreFailed));
            }
            Err(WriteFailure::Commit(written, fault)) => {
                // The commit swaps folders on disk; cut short, the save may
                // hold the old files or the new ones. It is checked below.
                log::error!(target: LOG, "The commit of save {:016x} failed; checking what it holds: {fault}", save.id);
                written
            }
        };
        let committed = self
            .repository
            .open(USER_SPACE, &save.attribute, true)
            .map_err(Fault::from)
            .and_then(|mounted| mounted::verify(&mounted, &written));
        let Err(fault) = committed else {
            log::info!(target: LOG, "Replaced the files of save {:016x}", save.id);
            return Ok(());
        };
        log::error!(target: LOG, "Save {:016x} doesn't read back as written: {fault}", save.id);
        if self.roll_back(save, automatic) || automatic.is_none() {
            Err(SaveError::RestoreFailed)
        } else {
            Err(SaveError::RollBackFailed)
        }
    }

    /// Puts the automatic backup's files back (or empties a save that had
    /// none) after a commit gone wrong, and reads them back. False when the
    /// save may not hold them.
    fn roll_back(&self, save: &Located, automatic: Option<&Path>) -> bool {
        let result = (|| {
            let mut previous = match automatic {
                Some(path) => SaveSource::open(path)?
                    .ok_or_else(|| Fault::Invalid("the automatic backup can't be read".into()))?,
                None => SaveSource::empty(),
            };
            let written = match self.write_and_commit(save, &mut previous, None) {
                Ok(written) | Err(WriteFailure::Commit(written, _)) => written,
                Err(WriteFailure::Before(fault)) => return Err(fault),
            };
            let mounted = self.repository.open(USER_SPACE, &save.attribute, true)?;
            mounted::verify(&mounted, &written)
        })();
        match result {
            Ok(()) => {
                log::info!(target: LOG, "Put save {:016x} back from its automatic backup", save.id);
                true
            }
            Err(fault) => {
                log::error!(target: LOG, "Couldn't put save {:016x} back: {fault}", save.id);
                false
            }
        }
    }

    /// Extends the save space when the files need more than it has; the
    /// journal size is kept.
    fn ensure_space(&self, save: &Located, required: u64) -> Result<(), Fault> {
        let kind = save.attribute.kind();
        let extra = self.repository.read_extra_data(USER_SPACE, save.id, kind)?;
        let available = extra.data_size();
        let required = i64::try_from(required)
            .map_err(|_| Fault::Limit(format!("{required} bytes do not fit a save")))?;
        if required <= available {
            return Ok(());
        }
        let size = (required + SPACE_BLOCK - 1) / SPACE_BLOCK * SPACE_BLOCK;
        self.repository.extend_directory(
            USER_SPACE,
            save.id,
            kind,
            size,
            extra.journal_size(),
            false,
        )?;
        log::info!(target: LOG, "Extended save {:016x} from {available} to {size} bytes", save.id);
        Ok(())
    }

    /// Cleans the mounted save, writes every item, reads each file back, then
    /// commits. A failure before the commit rolls the working copy back to the
    /// committed save. `job` (with the percent its files start at) makes the
    /// write cancellable until the commit.
    fn write_and_commit(
        &self,
        save: &Located,
        source: &mut SaveSource,
        job: Option<(&mut Job<'_>, u8)>,
    ) -> Result<Written, WriteFailure> {
        let mounted = self
            .repository
            .open(USER_SPACE, &save.attribute, false)
            .map_err(|error| WriteFailure::Before(error.into()))?;
        let mut written = Written::new();
        let result = write_items(&mounted, source, &mut written, job);
        if let Err(fault) = result {
            if let Err(error) = mounted.rollback() {
                log::warn!(target: LOG, "Couldn't reset the working copy of save {:016x}: {error}", save.id);
            }
            return Err(WriteFailure::Before(fault));
        }
        match mounted.commit() {
            Ok(()) => Ok(written),
            Err(error) => Err(WriteFailure::Commit(written, error.into())),
        }
    }
}

fn write_items(
    mounted: &dyn FileSystem,
    source: &mut SaveSource,
    written: &mut Written,
    mut job: Option<(&mut Job<'_>, u8)>,
) -> Result<(), Fault> {
    mounted.clean_directory("/")?;
    let mut items = source.items.clone();
    items.sort_by_key(|item| item.segments.len());
    let expected = source.total_bytes();
    let mut bytes = job
        .as_mut()
        .map(|(job, start)| job.bytes((*start, 100), expected));
    let mut budget = source::MAX_TOTAL_BYTES;
    for item in &items {
        if item.folder() {
            mounted::ensure_folder(mounted, &item.segments)?;
            continue;
        }
        mounted::ensure_folder(mounted, &item.segments[..item.segments.len() - 1])?;
        let path = item.path();
        let mut input = source.open_item(item)?;
        let crc = mounted::copy_in(
            mounted,
            &path,
            item.length,
            &mut input,
            &mut budget,
            bytes.as_mut(),
        )?;
        if item.crc.is_some_and(|declared| declared != crc) {
            return Err(Fault::Invalid(format!(
                "\"{path}\" doesn't match its checksum"
            )));
        }
        written.insert(path, crc);
    }
    mounted::verify(mounted, written)?;
    if let Some(bytes) = &mut bytes {
        bytes.complete();
        bytes.job.check()?;
    }
    Ok(())
}

/// Opens a restore or import source; `None` when it can't be read or holds no
/// save.
fn open_source(path: &Path) -> Option<SaveSource> {
    match SaveSource::open(path) {
        Ok(source) => source,
        Err(fault) => {
            log::warn!(target: LOG, "Couldn't read the save at \"{}\": {fault}", path.display());
            None
        }
    }
}
