use crate::*;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs::{self, File as StdFile, TryLockError},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, Weak},
};
#[path = "startup.rs"]
mod startup;
const INDEX_ID: u64 = 0x8000000000000000;
const KNOWN_SYSTEM_SAVES: [(u64, u64, u32, i64); 2] = [
    (0x8000000000000030, 0x010000000000001f, 4, 0x10000),
    (0x8000000000001040, 0x0100000000001009, 0, 0xc000),
];
/// Persistent storage operations below FsSrv's ProgramInfo/AccessControl policy.
/// The service must authorize creation, deletion and access before calling here.
/// System/User share one index, as do SdSystem/SdUser. Index transactions
/// serialize disk updates and ID publication across processes. Each repository
/// keeps its live values, including changes whose disk commit failed, until
/// another process changes the index. The FS service resets the SD index when
/// its device handle changes and runs startup recovery.
///
/// A process holds one repository per data directory, the FS server's, opened
/// with its startup recovery by `jinnxd_services::filesystem::open_save_repository`.
/// Hosts must not construct a second one on the same directory in the same
/// process; it would miss the recovery and diverge from the live index.
pub struct SaveRepository {
    storage: Arc<EmulatedStorage>,
    clock: crate::save::SaveClock,
    mutex: Mutex<BTreeMap<u8, StdFile>>,
    temporary: Mutex<(u64, SaveIndex)>,
    temporary_storage: Mutex<Option<TemporaryStorage>>,
    indexes: Mutex<std::collections::HashMap<u8, Arc<Mutex<IndexState>>>>,
    accessors: Mutex<std::collections::HashMap<(u8, u64), crate::save::WeakSave>>,
}
/// The thumbnail save data meta type.
const THUMBNAIL_META: u32 = 1;
/// The size of a thumbnail meta file.
const THUMBNAIL_META_SIZE: i64 = 0x40060;
#[derive(Default)]
struct CreatedMeta {
    kinds: Vec<u32>,
    directory: bool,
}
struct IndexState {
    index: SaveIndex,
    last: u64,
    revision: u64,
    generation: u64,
    disposed: bool,
    loaded: bool,
    service_opened: bool,
    readers: Vec<Weak<Mutex<IndexCursor>>>,
}
struct IndexTransaction<'a> {
    locked_space: Option<u8>,
    files: MutexGuard<'a, BTreeMap<u8, StdFile>>,
}
impl IndexTransaction<'_> {
    fn file(&self) -> Option<&StdFile> {
        self.locked_space.map(|space| &self.files[&space])
    }

    fn release(&mut self) {
        if let Some(space) = self.locked_space.take()
            && self.files[&space].unlock().is_err()
        {
            // Closing the handle releases the lock if explicit unlock fails.
            drop(self.files.remove(&space));
        }
    }
}
impl Drop for IndexTransaction<'_> {
    fn drop(&mut self) {
        self.release();
    }
}
struct TemporaryStorage {
    root: PathBuf,
    _file: StdFile,
}
struct IndexCursor {
    position: usize,
    length: usize,
    generation: u64,
}
/// A live ordered cursor over the repository's actual persistent index owner.
/// System/User share an index; filtering belongs to the service caller.
pub struct SaveIndexReader {
    repository: Arc<SaveRepository>,
    index: Arc<Mutex<IndexState>>,
    cursor: Arc<Mutex<IndexCursor>>,
    space: u8,
}
impl SaveIndexReader {
    /// Publish each decoded row before advancing, retaining the completed prefix
    /// and cursor progress if a later index value has been released.
    /// Returning false leaves the unpublished row at the current cursor position.
    pub fn read_with(
        &self,
        max: usize,
        mut publish: impl FnMut(SaveAttribute, SaveValue) -> bool,
    ) -> Result<usize> {
        let _transaction = self.repository.index_transaction(self.space)?;
        let index = self.index.lock().unwrap();
        let mut cursor = self.cursor.lock().unwrap();
        if cursor.generation != index.generation {
            return Err(FsError::fs(6068));
        }
        let mut count = 0;
        while cursor.position != cursor.length && count < max {
            // Disposed index values, or slots released by a failed reload, are native faults.
            let row = index
                .index
                .entries()
                .get(cursor.position)
                .filter(|_| !index.disposed)
                .ok_or(FsError::HostFailure(HostFailure::ReleasedSaveIndexValue))?;
            if !publish(row.0, row.1) {
                break;
            }
            cursor.position += 1;
            count += 1;
        }
        Ok(count)
    }
}
impl SaveRepository {
    /// Open a persistent index cursor. Temporary's one-row snapshot is caller-owned.
    pub fn open_index_reader(self: &Arc<Self>, space: u8) -> Result<SaveIndexReader> {
        let _transaction = self.index_transaction(space)?;
        self.load_index(space)?;
        let index = self.indexes.lock().unwrap()[&Self::index_space(space)?].clone();
        let cursor = {
            let mut owner = index.lock().unwrap();
            let cursor = Arc::new(Mutex::new(IndexCursor {
                position: 0,
                length: owner.index.entries().len(),
                generation: owner.generation,
            }));
            owner.readers.retain(|reader| reader.strong_count() != 0);
            owner.readers.push(Arc::downgrade(&cursor));
            cursor
        };
        Ok(SaveIndexReader {
            repository: self.clone(),
            index,
            cursor,
            space,
        })
    }
    pub fn storage(&self) -> Arc<EmulatedStorage> {
        self.storage.clone()
    }
    /// Host maintenance opens the committed payload when present, otherwise the
    /// working payload the save-directory command uses on the next mount.
    pub fn host_payload_path(&self, space: u8, id: u64) -> Result<std::path::PathBuf> {
        if !self
            .list(space)?
            .iter()
            .any(|(_, value)| value.save_id() == id)
        {
            return Err(FsError::TARGET_NOT_FOUND);
        }
        let root = self.save_root(space)?.join(format!("{id:016x}"));
        let committed = root.join("0");
        if committed.is_dir() {
            return Ok(committed);
        }
        let working = root.join("1");
        std::fs::create_dir_all(&working)?;
        Ok(working)
    }
    pub fn new(storage: Arc<EmulatedStorage>) -> Self {
        Self::with_clock(storage, Arc::new(|| None))
    }
    pub fn with_clock(storage: Arc<EmulatedStorage>, clock: crate::save::SaveClock) -> Self {
        Self {
            storage,
            accessors: Mutex::new(std::collections::HashMap::new()),
            clock,
            mutex: Mutex::new(BTreeMap::new()),
            temporary: Mutex::new((0x4000000000000000, SaveIndex::default())),
            temporary_storage: Mutex::new(None),
            indexes: Mutex::new(std::collections::HashMap::new()),
        }
    }
    fn index_space(space: u8) -> Result<u8> {
        Ok(match space {
            0 | 1 => 0,
            2 | 4 => 2,
            101 => 101,
            _ => return Err(FsError::INVALID_ARGUMENT),
        })
    }
    /// Discard the live SD index when the service observes a new SD device handle.
    /// The next SD index access reloads the device's committed representation.
    pub fn reset_sd_index(&self) {
        let _guard = self.mutex.lock().unwrap();
        let old = self.indexes.lock().unwrap().remove(&2);
        if let Some(old) = old {
            let mut owner = old.lock().unwrap();
            owner.index = SaveIndex::default();
            owner.disposed = true;
        }
    }
    fn index_path(&self, space: u8) -> Result<PathBuf> {
        Ok(self
            .storage
            .save_root(Self::index_space(space)?)?
            .join(format!("{INDEX_ID:016x}")))
    }
    fn index_transaction(&self, space: u8) -> Result<IndexTransaction<'_>> {
        let mut transaction = self.index_guard();
        self.lock_index(space, &mut transaction)?;
        Ok(transaction)
    }

    fn index_guard(&self) -> IndexTransaction<'_> {
        IndexTransaction {
            locked_space: None,
            files: self.mutex.lock().unwrap(),
        }
    }

    fn lock_index(&self, space: u8, transaction: &mut IndexTransaction<'_>) -> Result<()> {
        debug_assert!(transaction.locked_space.is_none());
        if space == 3 {
            return Ok(());
        }
        let space = Self::index_space(space)?;
        let file = match transaction.files.entry(space) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let path = self
                    .storage
                    .root()
                    .join(format!("games/.save-locks/index-{space}.lock"));
                entry.insert(crate::save_access::open_lock(&path)?)
            }
        };
        file.lock()?;
        transaction.locked_space = Some(space);
        let revision = Self::index_revision(file)?;
        let owner = self.index_owner(space, 0)?;
        let refresh = {
            let owner = owner.lock().unwrap();
            owner.loaded && owner.revision != revision
        };
        if refresh {
            self.load_index_disk(space, None)?;
        }
        owner.lock().unwrap().revision = revision;
        Ok(())
    }
    /// Resolves the selected save space, using this repository's own slot
    /// for temporary saves.
    ///
    /// # Errors
    ///
    /// Returns an error if the space is unknown or the storage cannot be
    /// opened.
    pub fn save_root(&self, space: u8) -> Result<PathBuf> {
        if space != 3 {
            return self.storage.save_root(space);
        }
        let mut slot = self.temporary_storage.lock().unwrap();
        if let Some(slot) = &*slot {
            return Ok(slot.root.clone());
        }
        // Temporary save IDs start at the same value in each process. Each
        // repository clears only the payloads in the slot it can claim.
        let user = self.storage.root().join("bis/user");
        let mut index = 0u64;
        loop {
            let base = if index == 0 {
                user.clone()
            } else {
                user.join(".temporary-saves").join(index.to_string())
            };
            let file = crate::save_access::open_lock(&base.join(".temporary-save.lock"))?;
            match file.try_lock() {
                Ok(()) => {
                    let root = base.join("temp");
                    Self::clean_temporary_root(&root)?;
                    *slot = Some(TemporaryStorage {
                        root: root.clone(),
                        _file: file,
                    });
                    return Ok(root);
                }
                Err(TryLockError::WouldBlock) => index += 1,
                Err(TryLockError::Error(error)) => return Err(error.into()),
            }
        }
    }

    fn clean_temporary_root(root: &Path) -> Result<()> {
        crate::mounts::create_save_root(root)?;
        HostFileSystem::open(root, true)?.clean_directory("/")
    }

    fn index_revision(mut file: &StdFile) -> Result<u64> {
        file.rewind()?;
        // Zero padding also accepts an interrupted write to a new lock file.
        let mut bytes = [0; size_of::<u64>()];
        let mut remaining = bytes.as_mut_slice();
        while !remaining.is_empty() {
            match file.read(remaining) {
                Ok(0) => break,
                Ok(count) => remaining = &mut remaining[count..],
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(u64::from_le_bytes(bytes))
    }
    fn load_index(&self, space: u8) -> Result<(SaveIndex, u64)> {
        let cached = self
            .indexes
            .lock()
            .unwrap()
            .get(&Self::index_space(space)?)
            .cloned();
        if let Some(cached) = cached {
            let owner = cached.lock().unwrap();
            if owner.loaded {
                return Ok((owner.index.clone(), owner.last));
            }
            drop(owner);
            return self.load_index_disk(space, Some(&cached));
        }
        self.load_index_disk(space, None)
    }
    // The repository mutex keeps reset, reload and mutation out of a lookup.
    fn loaded_index(&self, space: u8) -> Result<Arc<Mutex<IndexState>>> {
        let owner = self.index_owner(space, 0)?;
        if !owner.lock().unwrap().loaded {
            self.load_index_disk(space, Some(&owner))?;
        }
        Ok(owner)
    }
    /// Look up an ID in the shared index's attribute order, without copying rows.
    pub fn entry_by_id(&self, space: u8, id: u64) -> Result<(SaveAttribute, SaveValue)> {
        let _transaction = self.index_transaction(space)?;
        if space == 3 {
            return self
                .temporary
                .lock()
                .unwrap()
                .1
                .entries()
                .iter()
                .find(|(_, value)| value.save_id() == id)
                .copied()
                .ok_or(FsError::TARGET_NOT_FOUND);
        }
        let owner = self.loaded_index(space)?;
        let owner = owner.lock().unwrap();
        let index_space = Self::index_space(space)?;
        owner
            .index
            .entries()
            .iter()
            .find(|(_, value)| {
                value.save_id() == id && Self::index_space(value.space()) == Ok(index_space)
            })
            .copied()
            .ok_or(FsError::TARGET_NOT_FOUND)
    }
    /// Attribute comparison ignores reserved bytes; return the stored key unchanged.
    pub fn entry_by_attribute(
        &self,
        space: u8,
        attribute: &SaveAttribute,
    ) -> Result<(SaveAttribute, SaveValue)> {
        let _transaction = self.index_transaction(space)?;
        let find = |index: &SaveIndex| {
            let rows = index.entries();
            rows.binary_search_by_key(attribute, |row| row.0)
                .ok()
                .map(|position| rows[position])
                .filter(|(_, value)| {
                    space == 3 || Self::index_space(value.space()) == Self::index_space(space)
                })
                .ok_or(FsError::TARGET_NOT_FOUND)
        };
        if space == 3 {
            return find(&self.temporary.lock().unwrap().1);
        }
        let owner = self.loaded_index(space)?;
        find(&owner.lock().unwrap().index)
    }
    fn load_index_disk(
        &self,
        space: u8,
        reloading: Option<&Arc<Mutex<IndexState>>>,
    ) -> Result<(SaveIndex, u64)> {
        if let Some(owner) = reloading {
            owner.lock().unwrap().loaded = false;
        }
        let path = self.index_path(space)?;
        let first = !path.exists();
        fs::create_dir_all(&path)?;
        let save =
            DirectorySave::open_with_clock(path, SaveOptions::default(), self.clock.clone())?;
        if first {
            let mut extra = ExtraData::default();
            extra.0[..64].copy_from_slice(&SaveAttribute::new(0, [0, 0], INDEX_ID, 0, 0, 0).0);
            extra.set_data_size(0xc0000);
            extra.set_journal_size(0xc0000);
            save.write_extra_data(&extra)?;
            save.commit()?;
        }
        // Kvdb.Load releases existing slot values before reading the archive.
        if let Some(owner) = reloading {
            owner.lock().unwrap().index = SaveIndex::default();
        }
        let mut index = SaveIndex::default();
        let decoded = match save.open_file("/imkvdb.arc", OpenMode::READ) {
            Ok(f) => {
                let size = f.size()?;
                if size > 12 + 140 * 0x1080 {
                    return Err(FsError::Horizon(0xa14));
                }
                let mut bytes = vec![0; size as usize];
                f.read(0, &mut bytes)?;
                index.decode_into(&bytes, 0x1080)
            }
            Err(e) if e == FsError::PATH_NOT_FOUND => Ok(()),
            Err(e) => Err(e),
        };
        if let Some(owner) = reloading {
            owner.lock().unwrap().index = index.clone();
        }
        decoded?;
        let mut last = [0u8; 8];
        match save.open_file("/lastPublishedId", OpenMode::READ) {
            Ok(f) => {
                if f.size()? == 8 {
                    f.read(0, &mut last)?;
                }
            }
            Err(e) if e == FsError::PATH_NOT_FOUND => {
                save.create_file("/lastPublishedId", 8)?;
                save.commit()?;
            }
            Err(e) => return Err(e),
        }
        let last = u64::from_le_bytes(last);
        if let Some(owner) = reloading {
            let mut owner = owner.lock().unwrap();
            owner.last = last;
            owner.loaded = true;
        } else {
            self.remember_index(space, &index, last)?;
        }
        Ok((index, last))
    }
    fn remember_index(&self, space: u8, index: &SaveIndex, last: u64) -> Result<()> {
        let owner = self.index_owner(space, last)?;
        let mut owner = owner.lock().unwrap();
        let generation = owner.generation;
        // Apply the ordered index's iterator fix-up rules to these mutations.
        let mut keys: Vec<_> = owner.index.entries().iter().map(|entry| entry.0).collect();
        let mut changes = Vec::new();
        for position in (0..keys.len()).rev() {
            if index.get(&keys[position]).is_err() {
                keys.remove(position);
                changes.push((position, keys.len()));
            }
        }
        for &(key, _) in index.entries() {
            if let Err(position) = keys.binary_search(&key) {
                keys.insert(position, key);
                changes.push((position, keys.len()));
            }
        }
        owner.readers.retain(|reader| {
            let Some(reader) = reader.upgrade() else {
                return false;
            };
            let mut cursor = reader.lock().unwrap();
            if cursor.generation == generation {
                for &(position, length) in &changes {
                    if length > cursor.length {
                        if position <= cursor.position {
                            cursor.position += 1;
                        }
                        cursor.length = length;
                    } else if length < cursor.length {
                        if position < cursor.position {
                            cursor.position -= 1;
                        }
                        cursor.length = length;
                    }
                }
            }
            true
        });
        owner.index = index.clone();
        owner.last = last;
        owner.loaded = true;
        Ok(())
    }
    fn index_owner(&self, space: u8, last: u64) -> Result<Arc<Mutex<IndexState>>> {
        let owner = self
            .indexes
            .lock()
            .unwrap()
            .entry(Self::index_space(space)?)
            .or_insert_with(|| {
                Arc::new(Mutex::new(IndexState {
                    index: SaveIndex::default(),
                    last,
                    revision: 0,
                    generation: 0,
                    disposed: false,
                    loaded: false,
                    service_opened: false,
                    readers: Vec::new(),
                }))
            })
            .clone();
        Ok(owner)
    }
    fn write_index(
        &self,
        transaction: &IndexTransaction<'_>,
        space: u8,
        index: &SaveIndex,
        last: u64,
    ) -> Result<()> {
        self.remember_index(space, index, last)?;
        let mut file = transaction.file().expect("persistent index lock");
        let owner = self.index_owner(space, last)?;
        let mut owner = owner.lock().unwrap();
        let revision = owner.revision.wrapping_add(1);
        // Invalidate peer caches before a commit can change the on-disk index.
        file.rewind()?;
        file.write_all(&revision.to_le_bytes())?;
        owner.revision = revision;
        drop(owner);
        let save = DirectorySave::open_with_clock(
            self.index_path(space)?,
            SaveOptions::default(),
            self.clock.clone(),
        )?;
        let bytes = index.encode();
        match save.delete_file("/imkvdb.arc") {
            Ok(()) => {}
            Err(e) if e == FsError::PATH_NOT_FOUND => {}
            Err(e) => return Err(e),
        }
        save.create_file("/imkvdb.arc", bytes.len() as i64)?;
        save.open_file("/imkvdb.arc", OpenMode::WRITE)?
            .write(0, &bytes, false)?;
        save.open_file("/lastPublishedId", OpenMode::WRITE)?.write(
            0,
            &last.to_le_bytes(),
            false,
        )?;
        save.commit()
    }
    /// Publish a state change without rolling back the live index on commit failure.
    pub fn set_state(&self, space: u8, id: u64, state: u8) -> Result<()> {
        let transaction = self.index_transaction(space)?;
        if space == 3 {
            self.temporary.lock().unwrap().1.value_mut(id)?.0[25] = state;
            return Ok(());
        }
        let (mut index, last) = self.load_index(space)?;
        index.value_mut(id)?.0[25] = state;
        self.write_index(&transaction, space, &index, last)
    }
    /// Mark system saves in one publication, reloading committed data on any failure.
    pub fn mark_for_deletion(&self, ids: &[u64]) -> Result<()> {
        let transaction = self.index_transaction(0)?;
        let (mut index, last) = self.load_index(0)?;
        let result = (|| {
            for &id in ids {
                index.value_mut(id)?.0[25] = 3;
                self.remember_index(0, &index, last)?;
            }
            self.write_index(&transaction, 0, &index, last)
        })();
        if result.is_err() {
            // Returned rollback errors are ignored; native exceptions from finally escape.
            let owner = self.indexes.lock().unwrap()[&0].clone();
            let reloaded = self.load_index_disk(0, Some(&owner));
            if reloaded.is_ok() {
                let mut owner = owner.lock().unwrap();
                owner.generation = owner.generation.wrapping_add(1);
            }
            if let Err(error @ FsError::HostFailure(_)) = reloaded {
                return Err(error);
            }
        }
        result
    }
    /// Extend an actual directory save, keeping state publication and error recovery
    /// in the same index authority as creation/deletion. Negative replacement sizes
    /// are accepted for directory saves. An emulated User root
    /// reaches the target-manager failure after publishing Extending.
    pub fn extend_directory(
        &self,
        space: u8,
        id: u64,
        kind: u8,
        data_size: i64,
        journal_size: i64,
        emulated_user_root: bool,
    ) -> Result<()> {
        let transaction = self.index_transaction(space)?;
        let (mut index, last) = self.load_index(space)?;
        match index.value_mut(id)?.state() {
            0 => {}
            1 | 3 | 4 => return Err(FsError::TARGET_LOCKED),
            2 => return Err(FsError::fs(4301)),
            _ => return Err(FsError::fs(6081)),
        }
        index.value_mut(id)?.0[25] = 4;
        self.write_index(&transaction, space, &index, last)?;
        let result = (|| {
            if emulated_user_root {
                return Err(FsError::HostFailure(HostFailure::UnimplementedSaveRoot));
            }
            let root = HostFileSystem::open(self.save_root(space)?, true)?;
            let path = format!("/{id:016x}");
            match root.entry_type(&path) {
                Ok(EntryType::Directory) => {}
                Ok(EntryType::File) => {
                    // The image is opened first, so open errors take precedence
                    // over the unimplemented save-image failure.
                    let _image = root.open_file(&path, OpenMode::READ_WRITE)?;
                    return Err(FsError::HostFailure(HostFailure::UnimplementedSaveImage));
                }
                Err(FsError::PATH_NOT_FOUND) => return Err(FsError::TARGET_NOT_FOUND),
                Err(error) => return Err(error),
            }
            let save = self.extra_accessor(space, id, kind, false)?;
            let mut extra = save.read_extra_data()?;
            extra.set_data_size(data_size);
            extra.set_journal_size(journal_size);
            save.write_extra_data(&extra)?;
            save.commit()
        })();
        if let Err(error @ FsError::HostFailure(_)) = result {
            // Host failures skip the returned-result recovery path.
            return Err(error);
        }
        if let Err(error) = result {
            if let Err(error @ FsError::HostFailure(_)) = self.delete_meta(space, id, 2) {
                return Err(error);
            }
            index.value_mut(id)?.0[25] = 0;
            if let Err(error @ FsError::HostFailure(_)) =
                self.write_index(&transaction, space, &index, last)
            {
                return Err(error);
            }
            return Err(error);
        }
        // Directory saves do not record an extended total size; the caller
        // sees zero, as in startup extension recovery.
        index.value_mut(id)?.0[8..16].fill(0);
        self.write_index(&transaction, space, &index, last)?;
        match self.delete_meta(space, id, 2) {
            Ok(()) | Err(FsError::PATH_NOT_FOUND) => {}
            Err(error) => return Err(error),
        }
        index.value_mut(id)?.0[25] = 0;
        self.write_index(&transaction, space, &index, last)
    }
    pub fn list(&self, space: u8) -> Result<Vec<(SaveAttribute, SaveValue)>> {
        let _transaction = self.index_transaction(space)?;
        if space == 3 {
            return Ok(self.temporary.lock().unwrap().1.entries().to_vec());
        }
        let (index, _) = self.load_index(space)?;
        Ok(index
            .entries()
            .iter()
            .filter(|e| e.1.space() == space)
            .copied()
            .collect())
    }
    pub fn create(&self, space: u8, attribute: SaveAttribute, extra: ExtraData) -> Result<u64> {
        self.create_with_meta(space, attribute, extra, None, false)
    }
    /// The caller says whether the emulated User root is used. With it, the
    /// physical entity is still created, but its extra-data write and the
    /// DirectorySave initialization that write performs are skipped.
    pub fn create_with_meta(
        &self,
        space: u8,
        attribute: SaveAttribute,
        mut extra: ExtraData,
        meta: Option<(u32, i64)>,
        emulated_user_root: bool,
    ) -> Result<u64> {
        let transaction = self.index_transaction(space)?;
        if attribute.kind() > 5 {
            return Err(FsError::INVALID_ARGUMENT);
        }
        if attribute.static_id() == INDEX_ID {
            // The indexer's own save is an entity, never a row in itself.
            let root = HostFileSystem::open(self.save_root(space)?, true)?;
            let path = format!("/{INDEX_ID:016x}");
            match root.entry_type(&path) {
                Ok(_) => return Err(FsError::PATH_EXISTS),
                Err(error @ FsError::HostFailure(_)) => return Err(error),
                Err(FsError::Horizon(_)) => {}
            }
            extra.0[..64].copy_from_slice(&attribute.0);
            let result = (|| {
                if extra.0[0x54] > 1 {
                    return Err(FsError::HostFailure(HostFailure::UnexpectedSaveFormat));
                }
                root.create_directory(&path)?;
                crate::save::update_commit_metadata(&mut extra, &self.clock)?;
                if !emulated_user_root {
                    let save = DirectorySave::open_with_clock(
                        root.resolve(&path)?,
                        options(attribute.kind(), false)?,
                        self.clock.clone(),
                    )?;
                    save.write_extra_data(&extra)?;
                    save.commit()?;
                }
                self.create_requested_meta(space, INDEX_ID, meta, None)
            })();
            if let Err(error) = result {
                if let Err(native @ FsError::HostFailure(_)) = self.delete_storage(space, INDEX_ID)
                {
                    return Err(native);
                }
                return Err(error);
            }
            return Ok(INDEX_ID);
        }
        if space == 3 {
            return self.create_temporary(attribute, extra, meta);
        }
        let (mut index, mut last) = self.load_index(space)?;
        if let Ok(value) = index.get(&attribute) {
            self.retry_thumbnail(space, value.save_id(), meta)?;
            return Err(FsError::PATH_EXISTS);
        }
        if attribute.kind() != 0 && index.entries().len() >= 0x1000 {
            return Err(FsError::Horizon(0x214));
        }
        let id = if attribute.static_id() != 0 && attribute.0[8..24] == [0; 16] {
            attribute.static_id()
        } else {
            last = last.wrapping_add(1);
            last
        };
        if index.entries().iter().any(|e| e.1.save_id() == id) {
            return Err(FsError::PATH_EXISTS);
        }
        let mut value = SaveValue::new(id, space);
        // Processing until creation completes. The size field stays zero: the
        // total-size query returns zero for a directory save.
        value.0[25] = 1;
        index.insert(attribute, value)?;
        let mut created_entity = false;
        let mut created_meta = CreatedMeta::default();
        let result = (|| {
            // The service caller validates make requests. A direct
            // CreationInfo2 creation reaches this size check after publishing
            // an ID.
            if extra.data_size() < 0 || extra.journal_size() < 0 {
                return Err(FsError::fs(6062));
            }
            self.write_index(&transaction, space, &index, last)?;
            let filesystem = HostFileSystem::open(self.save_root(space)?, true)?;
            let path = format!("/{id:016x}");
            // Format classification occurs after index publication, before entity creation.
            if extra.0[0x54] > 1 {
                return Err(FsError::HostFailure(HostFailure::UnexpectedSaveFormat));
            }
            // EnsureDirectory accepts any existing entry; only PathNotFound
            // creates a directory. Extra-data initialization selects the backend.
            let entry = match filesystem.entry_type(&path) {
                Ok(entry) => entry,
                Err(FsError::PATH_NOT_FOUND) => {
                    filesystem.create_directory(&path)?;
                    created_entity = true;
                    EntryType::Directory
                }
                Err(error) => return Err(error),
            };
            extra.0[..64].copy_from_slice(&attribute.0);
            crate::save::update_commit_metadata(&mut extra, &self.clock)?;
            if !emulated_user_root {
                if entry == EntryType::File {
                    let file = filesystem.open_file(&path, OpenMode::READ_WRITE)?;
                    file.size()?;
                    return Err(FsError::HostFailure(HostFailure::UnimplementedSaveImage));
                }
                let save = DirectorySave::open_with_clock(
                    filesystem.resolve(&path)?,
                    options(attribute.kind(), false)?,
                    self.clock.clone(),
                )?;
                save.write_extra_data(&extra)?;
                save.commit()?;
            }
            self.create_requested_meta(space, id, meta, Some(&mut created_meta))?;
            index.value_mut(id)?.0[25] = 0;
            self.write_index(&transaction, space, &index, last)
        })();
        if let Err(e) = result {
            let cleanup = self.rollback_created_storage(space, id, created_entity, &created_meta);
            index.remove(id).ignore_result();
            let index_cleanup = self.write_index(&transaction, space, &index, last);
            cleanup?;
            if let Err(native @ FsError::HostFailure(_)) = index_cleanup {
                return Err(native);
            }
            return Err(e);
        }
        Ok(id)
    }
    fn create_temporary(
        &self,
        attribute: SaveAttribute,
        mut extra: ExtraData,
        meta: Option<(u32, i64)>,
    ) -> Result<u64> {
        let mut temp = self.temporary.lock().unwrap();
        if let Ok(value) = temp.1.get(&attribute) {
            self.retry_thumbnail(3, value.save_id(), meta)?;
            return Err(FsError::PATH_EXISTS);
        }
        let id = temp.0;
        temp.0 = temp.0.wrapping_add(1);
        temp.1 = SaveIndex::default();
        temp.1.insert(attribute, SaveValue::new(id, 3))?;
        let mut created_entity = false;
        let mut created_meta = CreatedMeta::default();
        let result = (|| {
            if extra.data_size() < 0 || extra.journal_size() < 0 {
                return Err(FsError::fs(6062));
            }
            let root = self.save_root(3)?.join(format!("{id:016x}"));
            if extra.0[0x54] > 1 {
                return Err(FsError::HostFailure(HostFailure::UnexpectedSaveFormat));
            }
            let existed = match fs::metadata(&root) {
                Ok(_) => true,
                Err(error) if error.kind() == io::ErrorKind::NotFound => false,
                Err(error) => return Err(error.into()),
            };
            fs::create_dir_all(&root)?;
            created_entity = !existed;
            extra.0[..64].copy_from_slice(&attribute.0);
            crate::save::update_commit_metadata(&mut extra, &self.clock)?;
            DirectorySave::open_with_clock(
                &root,
                options(attribute.kind(), false)?,
                self.clock.clone(),
            )?
            .write_extra_data(&extra)?;
            self.create_requested_meta(3, id, meta, Some(&mut created_meta))
        })();
        if let Err(error) = result {
            let cleanup = self.rollback_created_storage(3, id, created_entity, &created_meta);
            temp.1.remove(id).ignore_result();
            cleanup?;
            return Err(error);
        }
        Ok(id)
    }
    /// Creates the meta file a creation requests and zeroes a thumbnail's
    /// hash. `created`, when given, records what a creation rollback removes.
    fn create_requested_meta(
        &self,
        space: u8,
        id: u64,
        meta: Option<(u32, i64)>,
        created: Option<&mut CreatedMeta>,
    ) -> Result<()> {
        if let Some((kind, size)) = meta.filter(|m| m.0 != 0) {
            self.create_meta_recorded(space, id, kind, size, created)?;
            if kind == THUMBNAIL_META {
                self.zero_thumbnail_hash(space, id)?;
            }
        }
        Ok(())
    }
    /// Creates an empty thumbnail when an existing save is created again with
    /// a thumbnail request; an existing thumbnail is kept.
    fn retry_thumbnail(&self, space: u8, id: u64, meta: Option<(u32, i64)>) -> Result<()> {
        if meta.is_some_and(|m| m.0 == THUMBNAIL_META) {
            match self.create_meta(space, id, THUMBNAIL_META, THUMBNAIL_META_SIZE) {
                Err(e) if e == FsError::PATH_EXISTS => {}
                result => {
                    result?;
                    self.zero_thumbnail_hash(space, id)?;
                }
            }
        }
        Ok(())
    }
    /// The first 32 bytes of a thumbnail are its SHA-256 hash; zero marks it unused.
    fn zero_thumbnail_hash(&self, space: u8, id: u64) -> Result<()> {
        self.open_meta(space, id, THUMBNAIL_META)?
            .write(0, &[0; 32], true)
    }
    /// Returns the directory-save backend; read_only selects the committed tree.
    /// Service callers use open_filesystem to also enforce the read-only wrapper.
    pub fn open(
        &self,
        space: u8,
        attribute: &SaveAttribute,
        read_only: bool,
    ) -> Result<DirectorySave> {
        let transaction = self.index_transaction(space)?;
        // The indexer's own physical save never has a logical index row.
        if attribute.static_id() == INDEX_ID {
            return self.open_id(space, INDEX_ID, attribute.kind(), read_only);
        }
        let value = if space == 3 {
            self.temporary.lock().unwrap().1.get(attribute)?
        } else {
            let (index, _) = self.load_index(space)?;
            index.get(attribute)?
        };
        if value.space() != space {
            return Err(FsError::TARGET_NOT_FOUND);
        }
        if value.state() == 4 {
            return Err(FsError::fs(6906));
        }
        let result = self.open_id(space, value.save_id(), attribute.kind(), read_only);
        if matches!(
            result,
            Err(FsError::PATH_NOT_FOUND | FsError::TARGET_NOT_FOUND)
        ) {
            if space == 3 {
                self.temporary
                    .lock()
                    .unwrap()
                    .1
                    .remove(value.save_id())
                    .ignore_result();
            } else if let Ok((mut index, last)) = self.load_index(space) {
                index.remove(value.save_id()).ignore_result();
                self.write_index(&transaction, space, &index, last)
                    .ignore_result();
            }
            return Err(FsError::TARGET_NOT_FOUND);
        }
        result
    }
    pub fn open_filesystem(
        &self,
        space: u8,
        attribute: &SaveAttribute,
        read_only: bool,
    ) -> Result<Arc<dyn FileSystem>> {
        let save: Arc<dyn FileSystem> = Arc::new(self.open(space, attribute, read_only)?);
        if read_only {
            Ok(Arc::new(ReadOnlyFileSystem::new(save)))
        } else {
            Ok(save)
        }
    }
    pub fn open_id(&self, space: u8, id: u64, kind: u8, read_only: bool) -> Result<DirectorySave> {
        let filesystem = HostFileSystem::open(self.save_root(space)?, true)?;
        let path = format!("/{id:016x}");
        let entry = match filesystem.entry_type(&path) {
            Ok(entry) => entry,
            Err(FsError::PATH_NOT_FOUND) => return Err(FsError::TARGET_NOT_FOUND),
            Err(error) => return Err(error),
        };
        if entry == EntryType::File {
            // Image storage opens read-write even for a read-only mount and its
            // size is queried, so those errors come before the unsupported
            // save-image failure.
            let file = filesystem.open_file(&path, OpenMode::READ_WRITE)?;
            file.size()?;
            return Err(FsError::HostFailure(HostFailure::UnimplementedSaveImage));
        }
        let save = DirectorySave::open_with_clock(
            filesystem.resolve(&path)?,
            options(kind, read_only)?,
            self.clock.clone(),
        )?;
        self.accessors
            .lock()
            .unwrap()
            .insert((space, id), save.downgrade());
        Ok(save)
    }
    fn extra_accessor(
        &self,
        space: u8,
        id: u64,
        kind: u8,
        read_only: bool,
    ) -> Result<DirectorySave> {
        if let Some(save) = self
            .accessors
            .lock()
            .unwrap()
            .get(&(space, id))
            .and_then(|x| x.upgrade())
        {
            return Ok(save);
        }
        self.open_id(space, id, kind, read_only)
    }
    pub fn read_extra_data(&self, space: u8, id: u64, kind: u8) -> Result<ExtraData> {
        let _g = self.mutex.lock().unwrap();
        self.extra_accessor(space, id, kind, true)?
            .read_extra_data()
    }
    pub fn write_extra_data(
        &self,
        space: u8,
        id: u64,
        kind: u8,
        value: &ExtraData,
        mask: &ExtraData,
    ) -> Result<()> {
        let _g = self.mutex.lock().unwrap();
        let save = self.extra_accessor(space, id, kind, false)?;
        let mut extra = save.read_extra_data()?;
        extra.apply_mask(value, mask);
        save.write_extra_data(&extra)?;
        save.commit_with_extra(|_| Ok(()))
    }
    fn meta_directory_path(&self, space: u8, id: u64) -> Result<PathBuf> {
        let root = self.save_root(space)?;
        Ok(root
            .parent()
            .unwrap()
            .join("saveMeta")
            .join(format!("{id:016x}")))
    }
    pub fn open_meta_directory(&self, space: u8, id: u64) -> Result<HostFileSystem> {
        HostFileSystem::open(self.meta_directory_path(space, id)?, true)
    }
    /// Creates the `kind` meta file of save `id`.
    fn create_meta(&self, space: u8, id: u64, kind: u32, size: i64) -> Result<()> {
        self.create_meta_recorded(space, id, kind, size, None)
    }
    /// [`Self::create_meta`], recording in `created` the meta directory and
    /// file it creates, for a creation rollback.
    fn create_meta_recorded(
        &self,
        space: u8,
        id: u64,
        kind: u32,
        size: i64,
        mut created: Option<&mut CreatedMeta>,
    ) -> Result<()> {
        let directory = if let Some(created) = created.as_mut() {
            let path = self.meta_directory_path(space, id)?;
            fs::create_dir_all(path.parent().unwrap())?;
            match fs::create_dir(&path) {
                Ok(()) => created.directory = true,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
            HostFileSystem::open(path, true)?
        } else {
            self.open_meta_directory(space, id)?
        };
        directory.create_file_tracked(&format!("/{kind:08x}.meta"), size, || {
            if let Some(created) = created.as_mut() {
                created.kinds.push(kind);
            }
        })
    }
    pub fn open_meta(&self, space: u8, id: u64, kind: u32) -> Result<Arc<dyn File>> {
        self.open_meta_directory(space, id)?
            .open_file(&format!("/{kind:08x}.meta"), OpenMode::READ_WRITE)
    }
    pub fn delete_meta(&self, space: u8, id: u64, kind: u32) -> Result<()> {
        self.open_meta_directory(space, id)?
            .delete_file(&format!("/{kind:08x}.meta"))
    }

    /// The host's extra-data repair, separate from FS server recovery. The
    /// callback sees completed operations after save handles/guards drop, so
    /// earlier diagnostics are published even when a later native failure
    /// aborts the sweep.
    pub fn repair_extra_data_with_report(
        &self,
        mut report: impl FnMut(ExtraDataRepairEvent),
    ) -> Result<()> {
        for (id, owner, flags, size) in KNOWN_SYSTEM_SAVES {
            let attribute = SaveAttribute::new(0, [0, 0], id, 0, 0, 0);
            let Some(_access) = self.try_repair_access(&attribute, id)? else {
                continue;
            };
            let root = self.storage.save_root(0)?.join(format!("{id:016x}"));
            if !root.exists() {
                continue;
            }
            let mut extra = ExtraData::default();
            extra.0[..64].copy_from_slice(&attribute.0);
            extra.0[0x40..0x48].copy_from_slice(&owner.to_le_bytes());
            extra.0[0x50..0x54].copy_from_slice(&flags.to_le_bytes());
            extra.set_data_size(size);
            extra.set_journal_size(size);
            let mut changed = false;
            let result = (|| match self.open(0, &attribute, false) {
                Ok(save) => {
                    let old = save.read_extra_data()?;
                    if old.owner_id() == 0
                        || SaveAttribute(old.0[..64].try_into().unwrap()).static_id() == 0
                    {
                        changed = true;
                        save.write_extra_data(&extra)?;
                        save.commit_with_extra(|_| Ok(()))?;
                    }
                    Ok(())
                }
                Err(e) if e == FsError::TARGET_NOT_FOUND => {
                    changed = true;
                    self.create(0, attribute, extra).map(|_| ())
                }
                Err(e) => Err(e),
            })();
            if let Err(error @ FsError::HostFailure(_)) = result {
                return Err(error);
            }
            report(ExtraDataRepairEvent::SystemResult {
                id,
                changed,
                result,
            });
        }
        for space in [0, 1] {
            for (attribute, value) in self.list(space)? {
                let id = value.save_id();
                let Some(_access) = self.try_repair_access(&attribute, id)? else {
                    continue;
                };
                match self.entry_by_id(space, id) {
                    Ok((current, _)) if current == attribute => {}
                    Ok(_) | Err(FsError::TARGET_NOT_FOUND) => continue,
                    Err(error) => return Err(error),
                }
                let mut changed = false;
                let mut creation_failed = false;
                let result = (|| {
                    let root = self.storage.save_root(space)?.join(format!("{id:016x}"));
                    if !root.exists() {
                        let result = fs::create_dir(&root).map_err(FsError::from);
                        if let Err(error @ FsError::HostFailure(_)) = result {
                            return Err(error);
                        }
                        creation_failed = result.is_err();
                        report(ExtraDataRepairEvent::DirectoryResult { space, id, result });
                        result?;
                    }
                    let save = self.open_id(space, id, attribute.kind(), false)?;
                    let mut extra = save.read_extra_data()?;
                    let old = SaveAttribute(extra.0[..64].try_into().unwrap());
                    let empty_program = old.program_id() == 0 && attribute.program_id() != 0;
                    let empty_static = old.static_id() == 0 && attribute.static_id() != 0;
                    let empty_owner = extra.owner_id() == 0 && attribute.kind() != 0;
                    if empty_program || empty_static || empty_owner {
                        changed = true;
                        extra.0[..36].copy_from_slice(&attribute.0[..36]);
                        if attribute.kind() != 0 {
                            extra.0[0x40..0x48]
                                .copy_from_slice(&attribute.program_id().to_le_bytes());
                        } else if let Some((_, owner, flags, size)) = KNOWN_SYSTEM_SAVES
                            .iter()
                            .find(|v| v.0 == attribute.static_id())
                        {
                            extra.0[0x40..0x48].copy_from_slice(&owner.to_le_bytes());
                            extra.0[0x50..0x54].copy_from_slice(&flags.to_le_bytes());
                            extra.set_data_size(*size);
                            extra.set_journal_size(*size);
                        }
                        save.write_extra_data(&extra)?;
                        save.commit_with_extra(|_| Ok(()))?;
                    }
                    Ok(())
                })();
                if let Err(error @ FsError::HostFailure(_)) = result {
                    return Err(error);
                }
                if !creation_failed {
                    report(ExtraDataRepairEvent::EntryResult {
                        space,
                        id,
                        changed,
                        result,
                    });
                }
            }
        }
        Ok(())
    }

    // Startup may hold the index lock. Never wait on a title that can wait
    // for that index, and leave its recovery to an opener that can claim it.
    fn try_repair_access(&self, attribute: &SaveAttribute, id: u64) -> Result<Option<SaveAccess>> {
        match SaveAccess::acquire(self.storage.root(), SaveAccess::save_key(*attribute, id)) {
            Ok(access) => Ok(Some(access)),
            Err(SaveAccessError::StopTheGameFirst) => Ok(None),
            Err(SaveAccessError::Io(error)) => Err(error.into()),
        }
    }

    fn delete_all_meta(&self, space: u8, id: u64) -> Result<()> {
        let path = self.meta_directory_path(space, id)?;
        match fs::remove_dir_all(path) {
            Ok(()) => Ok(()),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                Ok(())
            }
            Err(e) => Err(e.into()),
        }
    }
    // A failed creation owns only the entry and metadata it actually created.
    // Attempt every cleanup even if a native failure must replace the create error.
    fn rollback_created_storage(
        &self,
        space: u8,
        id: u64,
        created_entity: bool,
        created_meta: &CreatedMeta,
    ) -> Result<()> {
        let mut native = None;
        for &kind in &created_meta.kinds {
            if let Err(error @ FsError::HostFailure(_)) = self.delete_meta(space, id, kind) {
                native.get_or_insert(error);
            }
        }
        if created_meta.directory {
            let result = (|| {
                fs::remove_dir(self.meta_directory_path(space, id)?)?;
                Ok(())
            })();
            if let Err(error @ FsError::HostFailure(_)) = result {
                native.get_or_insert(error);
            }
        }
        if created_entity
            && let Err(error @ FsError::HostFailure(_)) = self.delete_entity(space, id)
        {
            native.get_or_insert(error);
        }
        self.accessors.lock().unwrap().remove(&(space, id));
        native.map_or(Ok(()), Err)
    }
    fn delete_storage(&self, space: u8, id: u64) -> Result<()> {
        self.delete_all_meta(space, id)?;
        self.delete_entity(space, id)?;
        self.accessors.lock().unwrap().remove(&(space, id));
        Ok(())
    }
    fn delete_entity(&self, space: u8, id: u64) -> Result<()> {
        let path = self.save_root(space)?.join(format!("{id:016x}"));
        let result = match fs::metadata(&path) {
            Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(path),
            Ok(_) => fs::remove_file(path),
            Err(error) => Err(error),
        };
        match result {
            Ok(()) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) => {}
            Err(e) => return Err(e.into()),
        }
        Ok(())
    }
    pub fn delete(&self, space: u8, id: u64) -> Result<()> {
        let transaction = self.index_transaction(space)?;
        if id == INDEX_ID {
            return Err(FsError::INVALID_ARGUMENT);
        }
        if space == 3 {
            let mut temporary = self.temporary.lock().unwrap();
            temporary.1.get(
                &temporary
                    .1
                    .entries()
                    .iter()
                    .find(|e| e.1.save_id() == id)
                    .ok_or(FsError::TARGET_NOT_FOUND)?
                    .0,
            )?;
            self.delete_storage(space, id)?;
            return temporary.1.remove(id);
        }
        let (mut index, last) = self.load_index(space)?;
        let value = index
            .entries()
            .iter()
            .find(|e| e.1.save_id() == id)
            .ok_or(FsError::TARGET_NOT_FOUND)?
            .1;
        if value.space() != space {
            return Err(FsError::TARGET_NOT_FOUND);
        }
        index.value_mut(id)?.0[25] = 1;
        self.write_index(&transaction, space, &index, last)?;
        self.delete_storage(space, id)?;
        index.remove(id)?;
        self.write_index(&transaction, space, &index, last)
    }
}
fn options(kind: u8, read_only: bool) -> Result<SaveOptions> {
    if kind > 5 {
        return Err(FsError::INVALID_ARGUMENT);
    }
    Ok(SaveOptions {
        journaling_supported: kind != 4,
        multi_commit_supported: matches!(kind, 0 | 1 | 3),
        journaling_enabled: !read_only,
    })
}

#[derive(Debug)]
pub struct SaveRepair {
    pub space: u8,
    pub id: u64,
    pub result: Result<()>,
}

/// Completed operations of the extra-data repair. Changed means the repair
/// predicate requested a repair; only a successful result confirms it completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraDataRepairEvent {
    SystemResult {
        id: u64,
        changed: bool,
        result: Result<()>,
    },
    DirectoryResult {
        space: u8,
        id: u64,
        result: Result<()>,
    },
    EntryResult {
        space: u8,
        id: u64,
        changed: bool,
        result: Result<()>,
    },
}
