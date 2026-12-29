use super::{
    Fault, Job, LOG, SaveAccess, SaveArchiveKind, SaveError, SaveKey, SaveManager, USER_SPACE,
    backup, mounted,
    source::{Item, SaveSource},
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{self, Read, Write},
    path::Path,
};
use tempfile::NamedTempFile;

struct TreeHash(Sha256);

impl TreeHash {
    fn entry(&mut self, path: &str, folder: bool, length: u64) {
        self.0.update((path.len() as u64).to_le_bytes());
        self.0.update(path.as_bytes());
        self.0.update([u8::from(folder)]);
        self.0.update(length.to_le_bytes());
    }
}

impl Write for TreeHash {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The save tree's SHA-256, independent of timestamps, profiles and ZIP layout.
pub fn save_archive_fingerprint(
    path: &Path,
    title: u64,
    kind: SaveArchiveKind,
    job: &Job<'_>,
) -> Result<[u8; 32], SaveError> {
    let path = std::path::absolute(path).map_err(|_| SaveError::ReadFailed)?;
    let mut source = SaveSource::open(&path)
        .map_err(|_| SaveError::ReadFailed)?
        .ok_or(SaveError::ReadFailed)?;
    if !source.has_backup_directory() || !source.has_portable_tree() {
        return Err(SaveError::ReadFailed);
    }
    let manifest = source.manifest.as_ref().ok_or(SaveError::ReadFailed)?;
    if manifest.title != Some(title) {
        return Err(SaveError::AnotherGamesSave);
    }
    if manifest.kind != Some(kind) {
        return Err(SaveError::ReadFailed);
    }
    archive_hash(&mut source, job).map_err(|error| error.report(SaveError::ReadFailed))
}

fn archive_hash(source: &mut SaveSource, job: &Job<'_>) -> Result<[u8; 32], Fault> {
    let mut entries = BTreeMap::<String, Option<Item>>::new();
    for item in std::mem::take(&mut source.items) {
        let path = item.path();
        let mut parents = path.as_str();
        while let Some((parent, _)) = parents.rsplit_once('/') {
            entries.entry(parent.to_owned()).or_default();
            parents = parent;
        }
        let file = (!item.folder()).then_some(item);
        entries.insert(path, file);
    }
    let mut hash = TreeHash(Sha256::new());
    let mut buffer = vec![0; mounted::CHUNK];
    for (path, file) in entries {
        job.check()?;
        hash.entry(
            &path,
            file.is_none(),
            file.as_ref().map_or(0, |file| file.length),
        );
        if let Some(file) = file {
            let mut reader = source.open_item(&file)?.take(file.length + 1);
            let mut length = 0;
            loop {
                job.check()?;
                let read = reader.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                length += read as u64;
                hash.write_all(&buffer[..read])?;
            }
            if length != file.length {
                return Err(Fault::Invalid(format!("Unexpected size for \"{path}\".")));
            }
        }
    }
    Ok(hash.0.finalize().into())
}

impl SaveManager {
    /// Reads the committed tree while the caller owns the game's saves.
    ///
    /// # Errors
    ///
    /// Returns an error if the lock belongs to another game or data
    /// directory, or if the save cannot be read.
    pub fn fingerprint_with_access(
        &self,
        key: SaveKey,
        job: &mut Job<'_>,
        access: &SaveAccess,
    ) -> Result<Option<[u8; 32]>, SaveError> {
        if !access.covers(&self.data, key.title) {
            return Err(SaveError::ReadFailed);
        }
        let mut read = || -> Result<_, Fault> {
            let Some(save) = self.find_save(key)? else {
                return Ok(None);
            };
            let mounted = self.repository.open(USER_SPACE, &save.attribute, true)?;
            let mut entries = mounted::tree(&mounted)?;
            entries.sort_unstable_by(|left, right| left.path.cmp(&right.path));
            let mut hash = TreeHash(Sha256::new());
            let total = entries.iter().map(|entry| entry.size).sum();
            let mut bytes = job.bytes((0, 100), total);
            for entry in entries {
                bytes.add(0)?;
                hash.entry(&entry.path, entry.folder, entry.size);
                if !entry.folder {
                    mounted::copy_out(
                        &mounted,
                        &entry.path,
                        entry.size,
                        &mut hash,
                        Some(&mut bytes),
                    )?;
                }
            }
            Ok(Some(hash.0.finalize().into()))
        };
        read().map_err(|error| {
            log::warn!(target: LOG, "Couldn't fingerprint save {:016x}: {error}", key.title);
            error.report(SaveError::ReadFailed)
        })
    }

    /// Writes an archive of a committed save to staging for synchronization.
    pub fn snapshot(
        &self,
        key: SaveKey,
        directory: &Path,
        job: &mut Job<'_>,
    ) -> Result<NamedTempFile, SaveError> {
        let _access = self.tools_access(key, SaveError::BackupFailed)?;
        let mut write = || -> Result<_, Fault> {
            let save = self
                .find_save(key)?
                .ok_or_else(|| Fault::Invalid("The save is missing.".into()))?;
            let mounted = self.repository.open(USER_SPACE, &save.attribute, true)?;
            let mut file = NamedTempFile::new_in(directory)?;
            let entries = backup::write_zip(
                file.as_file_mut(),
                &mounted,
                key,
                chrono::DateTime::UNIX_EPOCH,
                job,
                (0, 100),
            )?;
            file.as_file().sync_all()?;
            backup::check_zip(file.path(), entries)?;
            Ok(file)
        };
        write().map_err(|error| {
            log::warn!(target: LOG, "Couldn't snapshot save {:016x}: {error}", key.title);
            error.report(SaveError::BackupFailed)
        })
    }

    /// Rechecks the local tree and replaces it while the caller owns the saves.
    ///
    /// Records the intent before modifying the save and records completion
    /// after the replacement commits.
    ///
    /// # Errors
    ///
    /// Returns a save operation error, including a changed tree or a claim for
    /// a different save, or an error from either journal callback.
    pub fn import_if_unchanged<E: From<SaveError>>(
        &mut self,
        key: SaveKey,
        path: &Path,
        expected: Option<[u8; 32]>,
        job: &mut Job<'_>,
        access: &SaveAccess,
        (record, commit): (
            impl FnOnce() -> Result<(), E>,
            impl FnOnce() -> Result<(), E>,
        ),
    ) -> Result<(), E> {
        if self.fingerprint_with_access(key, job, access)? != expected {
            return Err(SaveError::SaveChanged.into());
        }
        record()?;
        self.import_locked(key, path, None, job)?;
        commit()
    }
}
