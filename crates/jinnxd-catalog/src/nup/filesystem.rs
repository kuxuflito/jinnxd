use super::cache::MemoryCache;
use crate::{CatalogError, Result};
use jinnxd_content::nup::NupArchive;
use jinnxd_filesystem::{
    Directory, DirectoryEntry, DirectoryMode, DirectorySource, EntryType, File, FileSystem,
    FsError, OpenMode, ReadBuffer, ReadInto, ReadOnlyFileSystem, RomFsBuilder, Storage,
};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

/// Decoded bytes of compressed files that all open archives together keep in memory.
const MEMORY_CACHE_BYTES: u64 = 512 << 20;
/// Larger compressed files are decoded into the disk cache instead.
const MAX_MEMORY_FILE_BYTES: u64 = MEMORY_CACHE_BYTES / 2;
/// Largest ratio of decoded size to frame size the disk cache accepts, so the disk a decode
/// fills is bounded by the archive's own size. Smaller files decode into the bounded memory
/// cache, where real packages exceed this ratio.
const MAX_DISK_EXPANSION: u64 = 64;

/// One budget for the process: the guest decides how many add-on storages it opens, and each
/// opens its own archive, so a budget per archive would not bound host memory.
static MEMORY_CACHE: Mutex<MemoryCache> = Mutex::new(MemoryCache::new(MEMORY_CACHE_BYTES));
/// Identities of open archives in the memory cache; never reused, so a closed archive's
/// identity cannot reach another archive's files.
static NEXT_ARCHIVE: AtomicU64 = AtomicU64::new(0);

/// One opened archive, shared by its independently retained file handles.
///
/// Guest reads arrive on the filesystem service thread, and launch preparation reads the
/// ExeFS before the session starts, so reads rarely overlap; handles are shared, so each
/// shared part has its own lock. `MEMORY_CACHE` and `decoded` are each locked before
/// `archive`, and nothing else is locked while `archive` is held.
pub(super) struct Source {
    /// The archive and its one cursor; raw reads seek and read it.
    pub archive: Mutex<NupArchive<fs::File>>,
    cache: PathBuf,
    /// The archive's identity in `MEMORY_CACHE`.
    id: u64,
    // One decoded cursor bounds descriptors even for archives with many large compressed files.
    decoded: Mutex<Option<(u32, fs::File)>>,
    _temporary: Option<tempfile::TempDir>,
}
impl Source {
    pub(super) fn open(path: &Path, selections: &crate::SelectionStore) -> Result<Arc<Self>> {
        let archive = NupArchive::open(fs::File::open(path)?)?;
        let application_id = archive
            .packages()
            .iter()
            .find(|p| p.kind == jinnxd_content::nup::NupKind::Base)
            .unwrap_or(&archive.packages()[0])
            .title_id;
        let cache = selections
            .nca_cache(crate::application_base(application_id))
            .join("nup");
        Ok(Self::new(archive, cache, None))
    }
    pub(super) fn temporary(path: &Path) -> Result<Arc<Self>> {
        let directory = tempfile::tempdir()?;
        Ok(Self::new(
            NupArchive::open(fs::File::open(path)?)?,
            directory.path().to_owned(),
            Some(directory),
        ))
    }
    fn new(
        archive: NupArchive<fs::File>,
        cache: PathBuf,
        temporary: Option<tempfile::TempDir>,
    ) -> Arc<Self> {
        Arc::new(Self {
            archive: Mutex::new(archive),
            cache,
            id: NEXT_ARCHIVE.fetch_add(1, Ordering::Relaxed),
            decoded: Mutex::new(None),
            _temporary: temporary,
        })
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        memory_cache().remove_archive(self.id);
    }
}
/// Locks the memory cache. A reader that panicked while holding it, for example inside a
/// decode, leaves it cleared rather than poisoned, so later reads and closes still work and
/// a closing archive never panics in `drop`.
fn memory_cache() -> MutexGuard<'static, MemoryCache> {
    MEMORY_CACHE.lock().unwrap_or_else(|poisoned| {
        let mut cache = poisoned.into_inner();
        cache.clear();
        MEMORY_CACHE.clear_poison();
        cache
    })
}

// A mounted tree is one package's section tree. At these limits the map holds at most about
// 0.35 GiB.
const MAX_MOUNTED_ENTRIES: usize = 1 << 20;
/// Bytes of all paths built while mounting; they bound the map's keys and pending paths.
const MAX_MOUNTED_PATH_BYTES: usize = 128 << 20;
const MAX_PATH_LENGTH: usize = 0x1000;

/// Path lookup is immutable after mounting. Files retain their source.
pub(super) struct NupFileSystem {
    entries: BTreeMap<String, Option<Arc<NupFile>>>,
}
impl NupFileSystem {
    /// Mounts the tree under `root`; the archive has validated that names are unique.
    pub(super) fn mount(source: &Arc<Source>, root: u32) -> Result<Self> {
        let mut entries = BTreeMap::new();
        let mut path_bytes = 0;
        let archive = source.archive.lock().expect("NUP cursor poisoned");
        let mut pending = vec![(String::new(), root)];
        while let Some((path, node)) = pending.pop() {
            let entry = archive.entry(node).ok_or(CatalogError::UnsupportedInput)?;
            if let Some(size) = entry.size {
                let payload = if !entry.compressed {
                    Payload::Raw
                } else if size <= MAX_MEMORY_FILE_BYTES {
                    Payload::Memory
                } else {
                    let digest = entry.digest.ok_or(CatalogError::UnsupportedInput)?;
                    Payload::Disk {
                        path: source.cache.join(crate::archive::hex(digest)),
                        stored: entry.stored.ok_or(CatalogError::UnsupportedInput)?,
                    }
                };
                entries.insert(
                    path,
                    Some(Arc::new(NupFile {
                        source: source.clone(),
                        node,
                        size,
                        payload,
                    })),
                );
            } else {
                entries.insert(path.clone(), None);
                for &child in archive
                    .children(node)
                    .ok_or(CatalogError::UnsupportedInput)?
                {
                    let name = archive
                        .entry(child)
                        .ok_or(CatalogError::UnsupportedInput)?
                        .name;
                    let child_path = format!("{path}/{name}");
                    path_bytes += child_path.len();
                    if child_path.len() > MAX_PATH_LENGTH
                        || path_bytes > MAX_MOUNTED_PATH_BYTES
                        || entries.len() + pending.len() >= MAX_MOUNTED_ENTRIES
                    {
                        return Err(CatalogError::ResourceLimit);
                    }
                    pending.push((child_path, child));
                }
            }
        }
        Ok(Self { entries })
    }
    pub(super) fn mounted(self) -> Arc<dyn FileSystem> {
        Arc::new(ReadOnlyFileSystem::new(Arc::new(self)))
    }
    pub(super) fn storage(self) -> Result<Arc<dyn Storage>> {
        let mut builder = RomFsBuilder::default();
        for (path, file) in self.entries {
            if let Some(file) = file {
                builder.add_file(&path, file)?;
            } else {
                builder.add_directory(&path)?;
            }
        }
        Ok(Arc::new(builder.build()))
    }
    fn entry(&self, path: &str) -> jinnxd_filesystem::Result<&Option<Arc<NupFile>>> {
        if !path.starts_with('/') {
            return Err(FsError::INVALID_PATH);
        }
        self.entries
            .get(path.trim_end_matches('/'))
            .ok_or(FsError::PATH_NOT_FOUND)
    }
}
impl FileSystem for NupFileSystem {
    fn entry_type(&self, path: &str) -> jinnxd_filesystem::Result<EntryType> {
        Ok(if self.entry(path)?.is_some() {
            EntryType::File
        } else {
            EntryType::Directory
        })
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> jinnxd_filesystem::Result<Arc<dyn File>> {
        mode.validate()?;
        if mode != OpenMode::READ {
            return Err(FsError::INVALID_OPEN_MODE);
        }
        Ok(self
            .entry(path)?
            .as_ref()
            .ok_or(FsError::PATH_NOT_FOUND)?
            .clone())
    }
    fn open_directory(
        &self,
        path: &str,
        mode: DirectoryMode,
    ) -> jinnxd_filesystem::Result<Directory> {
        mode.validate()?;
        if self.entry(path)?.is_some() {
            return Err(FsError::PATH_NOT_FOUND);
        }
        let prefix = format!("{}/", path.trim_end_matches('/'));
        let rows = self
            .entries
            .range(prefix.clone()..)
            .take_while(|(path, _)| path.starts_with(&prefix))
            .filter_map(|(path, file)| {
                let name = &path[prefix.len()..];
                let kind = if file.is_some() {
                    EntryType::File
                } else {
                    EntryType::Directory
                };
                (!name.contains('/') && mode.accepts(kind)).then(|| DirectoryEntry {
                    name: name.as_bytes().to_vec(),
                    attributes: None,
                    kind,
                    size: file.as_ref().map_or(0, |f| f.size),
                })
            })
            .collect();
        Ok(Directory::from_source(NupDirectory { rows, cursor: 0 }))
    }
}
struct NupDirectory {
    rows: Vec<DirectoryEntry>,
    cursor: usize,
}
impl DirectorySource for NupDirectory {
    fn count(&self) -> jinnxd_filesystem::Result<usize> {
        Ok(self.rows.len())
    }
    fn read(&mut self, max: usize) -> jinnxd_filesystem::Result<Vec<DirectoryEntry>> {
        let end = self.cursor.saturating_add(max).min(self.rows.len());
        let rows = self.rows[self.cursor..end].to_vec();
        self.cursor = end;
        Ok(rows)
    }
}

/// Where a file's decoded bytes come from.
enum Payload {
    /// The archive extent.
    Raw,
    /// The process-wide memory cache, decoded on the first read.
    Memory,
    /// A decoded copy in the disk cache, named by the file's SHA-256.
    Disk {
        path: PathBuf,
        /// The frame's size in the archive.
        stored: u64,
    },
}
struct NupFile {
    source: Arc<Source>,
    node: u32,
    size: u64,
    payload: Payload,
}
impl NupFile {
    fn read_raw(&self, offset: u64, destination: ReadBuffer<'_>) -> jinnxd_filesystem::Result<()> {
        self.source
            .archive
            .lock()
            .expect("NUP cursor poisoned")
            .read_raw(self.node, offset, destination)
            .map_err(io::Error::other)?;
        Ok(())
    }
    fn read_memory(
        &self,
        offset: u64,
        mut destination: ReadBuffer<'_>,
    ) -> jinnxd_filesystem::Result<()> {
        let mut memory = memory_cache();
        let bytes = memory.get_or_decode((self.source.id, self.node), self.size, || {
            // At most the memory file limit, so the length fits in usize.
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(self.size as usize)
                .map_err(|_| CatalogError::ResourceLimit)?;
            self.source
                .archive
                .lock()
                .expect("NUP cursor poisoned")
                .copy_file(self.node, &mut bytes)?;
            Ok(bytes.into_boxed_slice())
        });
        let bytes = bytes.map_err(io::Error::other)?;
        let start = offset as usize;
        destination.write(&bytes[start..start + destination.len()])?;
        Ok(())
    }
    fn read_disk(
        &self,
        path: &Path,
        stored: u64,
        offset: u64,
        destination: ReadBuffer<'_>,
    ) -> jinnxd_filesystem::Result<()> {
        let mut decoded = self
            .source
            .decoded
            .lock()
            .expect("NUP decoded cursor poisoned");
        if decoded.as_ref().is_none_or(|(node, _)| *node != self.node) {
            *decoded = None;
            *decoded = Some((
                self.node,
                self.open_decoded(path, stored).map_err(io::Error::other)?,
            ));
        }
        let (_, file) = decoded
            .as_mut()
            .expect("decoded file opened before reading");
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact_into(destination)?;
        Ok(())
    }
    /// Opens the decoded copy, decoding it first when it is absent or has the wrong length.
    /// The decode checks the SHA-256: the copy outlives this archive and is found by digest
    /// from any archive of the application. A frame that claims more than
    /// `MAX_DISK_EXPANSION` times its size is refused before anything is written.
    fn open_decoded(&self, path: &Path, stored: u64) -> Result<fs::File> {
        if self.size > stored.saturating_mul(MAX_DISK_EXPANSION) {
            return Err(CatalogError::ResourceLimit);
        }
        match fs::File::open(path) {
            Ok(file) if file.metadata()?.len() == self.size => return Ok(file),
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        fs::create_dir_all(&self.source.cache)?;
        let mut temporary = tempfile::NamedTempFile::new_in(&self.source.cache)?;
        self.source
            .archive
            .lock()
            .expect("NUP cursor poisoned")
            .copy_verified(self.node, temporary.as_file_mut())?;
        Ok(temporary.persist(path).map_err(|error| error.error)?)
    }
}
impl File for NupFile {
    fn size(&self) -> jinnxd_filesystem::Result<u64> {
        Ok(self.size)
    }
    fn read(&self, offset: i64, destination: &mut [u8]) -> jinnxd_filesystem::Result<usize> {
        self.read_into(offset, ReadBuffer::Owned(destination))
    }
    fn read_into(
        &self,
        offset: i64,
        mut destination: ReadBuffer<'_>,
    ) -> jinnxd_filesystem::Result<usize> {
        let offset = u64::try_from(offset).map_err(|_| FsError::OUT_OF_RANGE)?;
        let count = self
            .size
            .saturating_sub(offset)
            .min(destination.len() as u64) as usize;
        if count == 0 {
            return Ok(0);
        }
        let destination = destination.slice(..count);
        match &self.payload {
            Payload::Raw => self.read_raw(offset, destination),
            Payload::Memory => self.read_memory(offset, destination),
            Payload::Disk { path, stored } => self.read_disk(path, *stored, offset, destination),
        }?;
        Ok(count)
    }
    fn write(&self, _offset: i64, _source: &[u8], _flush: bool) -> jinnxd_filesystem::Result<()> {
        Err(FsError::READ_ONLY_STREAM)
    }
    fn flush(&self) -> jinnxd_filesystem::Result<()> {
        Ok(())
    }
    fn set_size(&self, _size: i64) -> jinnxd_filesystem::Result<()> {
        Err(FsError::READ_ONLY_STREAM)
    }
}
