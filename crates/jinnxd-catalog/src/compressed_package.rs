//! NSZ and XCZ packages: NSP and XCI packages whose large NCAs are stored as
//! NCZ.
//!
//! The package shows each `<content id>.ncz` as `<content id>.nca`. Reads of
//! the NCA header region come from the NCZ itself, so listing and inspecting a
//! package does not decompress it. A launch decompresses the program NCAs it
//! runs before the game starts ([`CompressedPackage::decompress`]); any other
//! read past the header region decompresses that NCA on first use. Either way the NCA is
//! written once into its game's NCA cache and kept only when its SHA-256
//! starts with the content ID, as every NCA's does, so a cached file is always
//! the original NCA and later launches use it without decompressing again.
use crate::{
    CatalogError, Result, SelectionStore,
    archive::{self, FileReader},
    atomic_file::write_file_atomically_with,
};
use jinnxd_content::{
    nca::{NcaArchive, NcaEncoding, NcaLimits},
    ncz::{NCA_HEADER_LENGTH, NczHeader},
};
use jinnxd_filesystem::{
    Directory, DirectoryEntry, DirectoryMode, DirectorySource, EntryType, File, FileSystem,
    FsError, HostFileSystem, OpenMode, ReadBuffer,
};
use std::{
    fmt, fs,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

/// The folder of a game's cache that holds the NCAs decompressed from its
/// NSZ and XCZ packages.
pub const NCA_CACHE_PART: &str = "nca";
const CONTENT_ID_LENGTH: usize = 32;
/// The filesystem result for corrupted content data (2002-4604), which the
/// filesystem service reports as corrupted storage.
const DATA_CORRUPTED: u32 = 4604;
/// Partial files untouched for this long belong to no running decompression,
/// which writes continuously.
const STALE_PARTIAL_FILE_AGE: Duration = Duration::from_secs(10 * 60);

/// Watches the decompression a launch does before the game starts.
pub trait DecompressionMonitor: Send + Sync {
    /// NCA bytes written so far, of `total` for the whole launch.
    fn progress(&self, done: u64, total: u64);
    /// Whether the launch was cancelled. Decompression then stops and
    /// removes its partial file.
    fn cancelled(&self) -> bool;
    /// Decompression ended, whether it finished, failed or was cancelled.
    fn finished(&self);
}

/// Decompression progress across every NCZ of one launch.
pub(crate) struct LaunchDecompression<'a> {
    monitor: Option<&'a dyn DecompressionMonitor>,
    done: u64,
    total: u64,
}
impl<'a> LaunchDecompression<'a> {
    pub(crate) fn new(monitor: Option<&'a dyn DecompressionMonitor>, total: u64) -> Self {
        Self {
            monitor,
            done: 0,
            total,
        }
    }
}

/// One NCZ entry. Every NCA view of the entry shares its decompression.
struct NczEntry {
    content_id: String,
    header: NczHeader,
    path: PathBuf,
    nca: OnceLock<Arc<dyn File>>,
    /// Serializes decompression; reads of a decompressed NCA do not take it.
    decompressing: Mutex<()>,
}
impl NczEntry {
    fn is_cached(&self) -> bool {
        self.nca.get().is_some()
            || fs::metadata(&self.path).is_ok_and(|metadata| {
                metadata.is_file() && metadata.len() == self.header.nca_size()
            })
    }
    /// The decompressed NCA, decompressing it into the cache first when the
    /// cache lacks it.
    fn nca(
        &self,
        ncz: &Arc<dyn File>,
        launch: Option<&mut LaunchDecompression<'_>>,
    ) -> Result<&Arc<dyn File>> {
        if let Some(nca) = self.nca.get() {
            return Ok(nca);
        }
        let _decompressing = self.decompressing.lock().unwrap();
        if let Some(nca) = self.nca.get() {
            return Ok(nca);
        }
        if !self.is_cached() {
            self.decompress(ncz, launch)?;
        }
        let directory = HostFileSystem::open(self.path.parent().unwrap(), false)?;
        let name = self.path.file_name().unwrap().to_string_lossy();
        let nca = directory.open_file(&format!("/{name}"), OpenMode::READ)?;
        Ok(self.nca.get_or_init(|| nca))
    }
    fn decompress(
        &self,
        ncz: &Arc<dyn File>,
        mut launch: Option<&mut LaunchDecompression<'_>>,
    ) -> Result<()> {
        if let Some(cache) = self.path.parent() {
            remove_stale_partial_files(cache);
        }
        log::info!(
            target: "Loader",
            "Decompressing {}.ncz to {}",
            self.content_id,
            self.path.display()
        );
        let result = write_file_atomically_with(&self.path, |file| {
            let mut destination = MonitoredFile {
                file,
                launch: launch.as_deref_mut(),
            };
            let digest = self
                .header
                .decompress(FileReader::new(ncz.clone()), &mut destination)?;
            if archive::hex(&digest[..CONTENT_ID_LENGTH / 2]) != self.content_id {
                return Err(CatalogError::NczContentMismatch(self.content_id.clone()));
            }
            Ok(())
        });
        let cancelled = launch
            .and_then(|launch| launch.monitor)
            .is_some_and(|monitor| monitor.cancelled());
        match result {
            Err(_) if cancelled => Err(CatalogError::LaunchCancelled),
            result => result,
        }
    }
}

/// The cache file being written, reporting progress and stopping when the
/// launch is cancelled.
struct MonitoredFile<'a, 'b> {
    file: &'a mut fs::File,
    launch: Option<&'a mut LaunchDecompression<'b>>,
}
impl Write for MonitoredFile<'_, '_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let monitor = self.launch.as_ref().and_then(|launch| launch.monitor);
        if monitor.is_some_and(|monitor| monitor.cancelled()) {
            return Err(io::Error::other(Cancelled));
        }
        let count = self.file.write(bytes)?;
        if let Some(launch) = &mut self.launch {
            launch.done += count as u64;
            if let Some(monitor) = launch.monitor {
                monitor.progress(launch.done, launch.total);
            }
        }
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
#[derive(Debug)]
struct Cancelled;
impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("launch cancelled")
    }
}
impl std::error::Error for Cancelled {}

/// A package filesystem that shows its NCZ entries as NCAs.
pub(crate) struct CompressedPackage {
    package: Arc<dyn FileSystem>,
    entries: Arc<[Arc<NczEntry>]>,
}
impl CompressedPackage {
    /// Reads the NCZ tables and NCA header of every NCZ entry; decompresses
    /// nothing. Each NCA is cached with the game its program ID belongs to.
    pub(crate) fn open(
        package: Arc<dyn FileSystem>,
        games: &SelectionStore,
        header_key: Option<&[u8; 32]>,
    ) -> Result<Self> {
        let mut entries = Vec::new();
        for name in archive::entries(package.as_ref())? {
            let Some(content_id) = name.strip_suffix(".ncz") else {
                continue;
            };
            if content_id.len() != CONTENT_ID_LENGTH
                || !content_id
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                return Err(CatalogError::UnsupportedInput);
            }
            let file = package.open_file(&format!("/{name}"), OpenMode::READ)?;
            let header = NczHeader::read(&mut FileReader::new(file.clone()))?;
            // Only the header is read and no section is opened, so the limits
            // on hash tables and integrity blocks never apply; the default
            // working limit covers the fixed header state.
            let nca = NcaArchive::open(
                HeaderRegion::new(file, header.nca_size()),
                NcaEncoding::Encrypted,
                header_key,
                NcaLimits::default(),
            )?;
            let info = nca.info();
            let cache = games.nca_cache(crate::application_base(info.program_id));
            entries.push(Arc::new(NczEntry {
                path: cache.join(format!("{content_id}.nca")),
                content_id: content_id.to_owned(),
                header,
                nca: OnceLock::new(),
                decompressing: Mutex::new(()),
            }));
        }
        Ok(Self {
            package,
            entries: entries.into(),
        })
    }
    /// The entries among `contents`, given as content IDs. Other NCAs, such
    /// as the manual or another game's content in a bundle, decompress on
    /// first read.
    fn selected<'a>(&'a self, contents: &'a [String]) -> impl Iterator<Item = &'a Arc<NczEntry>> {
        self.entries
            .iter()
            .filter(|entry| contents.contains(&entry.content_id))
    }
    /// NCA bytes that [`Self::decompress`] would write.
    pub(crate) fn uncached_bytes(&self, contents: &[String]) -> u64 {
        self.selected(contents)
            .filter(|entry| !entry.is_cached())
            .map(|entry| entry.header.nca_size())
            .sum()
    }
    /// Decompresses the entries among `contents` that the cache lacks.
    pub(crate) fn decompress(
        &self,
        contents: &[String],
        launch: &mut LaunchDecompression<'_>,
    ) -> Result<()> {
        for entry in self.selected(contents) {
            let ncz = self.ncz_file(entry)?;
            entry.nca(&ncz, Some(&mut *launch))?;
        }
        Ok(())
    }
    fn ncz_file(&self, entry: &NczEntry) -> jinnxd_filesystem::Result<Arc<dyn File>> {
        self.package
            .open_file(&format!("/{}.ncz", entry.content_id), OpenMode::READ)
    }
    fn entry(&self, path: &str) -> Option<&Arc<NczEntry>> {
        let content_id = path.strip_prefix('/')?.strip_suffix(".nca")?;
        self.entries
            .iter()
            .find(|entry| entry.content_id == content_id)
    }
}
impl FileSystem for CompressedPackage {
    fn entry_type(&self, path: &str) -> jinnxd_filesystem::Result<EntryType> {
        if self.entry(path).is_some() {
            Ok(EntryType::File)
        } else {
            self.package.entry_type(path)
        }
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> jinnxd_filesystem::Result<Arc<dyn File>> {
        let Some(entry) = self.entry(path) else {
            return self.package.open_file(path, mode);
        };
        Ok(Arc::new(NcaFile {
            ncz: self.ncz_file(entry)?,
            entry: entry.clone(),
        }))
    }
    fn open_directory(
        &self,
        path: &str,
        mode: DirectoryMode,
    ) -> jinnxd_filesystem::Result<Directory> {
        Ok(Directory::from_source(NcaDirectory {
            entries: self.package.open_directory(path, mode)?,
            nczs: self.entries.clone(),
        }))
    }
}

/// Removes the partial files an interrupted decompression left in `cache`.
/// A decompression writes continuously, so a partial file it still writes
/// is never old enough to be removed.
fn remove_stale_partial_files(cache: &Path) {
    let rows = match fs::read_dir(cache) {
        Ok(rows) => rows,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return,
        Err(error) => {
            log::warn!(target: "Loader", "Couldn't list {}: {error}", cache.display());
            return;
        }
    };
    for row in rows.flatten() {
        let name = row.file_name();
        let name = name.to_string_lossy();
        let stale = row
            .metadata()
            .and_then(|metadata| metadata.modified())
            .is_ok_and(|modified| {
                modified
                    .elapsed()
                    .is_ok_and(|age| age >= STALE_PARTIAL_FILE_AGE)
            });
        if name.starts_with('.')
            && name.ends_with(".tmp")
            && stale
            && let Err(error) = fs::remove_file(row.path())
        {
            log::warn!(
                target: "Loader",
                "Couldn't remove the partial file {}: {error}",
                row.path().display()
            );
        }
    }
}

/// The NCA header region of an NCZ, sized as the NCA, for reading the NCA
/// header without decompressing.
struct HeaderRegion {
    ncz: FileReader,
    nca_size: u64,
    position: u64,
}
impl HeaderRegion {
    fn new(ncz: Arc<dyn File>, nca_size: u64) -> Self {
        Self {
            ncz: FileReader::new(ncz),
            nca_size,
            position: 0,
        }
    }
}
impl Read for HeaderRegion {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let available = NCA_HEADER_LENGTH.saturating_sub(self.position);
        let length = destination.len().min(available as usize);
        self.ncz.seek(SeekFrom::Start(self.position))?;
        let count = self.ncz.read(&mut destination[..length])?;
        self.position += count as u64;
        Ok(count)
    }
}
impl Seek for HeaderRegion {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::End(offset) => self.nca_size.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        }
        .ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.position)
    }
}

/// The package directory with each NCZ entry named and sized as its NCA.
struct NcaDirectory {
    entries: Directory,
    nczs: Arc<[Arc<NczEntry>]>,
}
impl DirectorySource for NcaDirectory {
    fn terminate_name_at_limit(&self) -> bool {
        self.entries.terminate_name_at_limit()
    }
    fn count(&self) -> jinnxd_filesystem::Result<usize> {
        self.entries.count()
    }
    fn read(&mut self, max: usize) -> jinnxd_filesystem::Result<Vec<DirectoryEntry>> {
        let mut entries = self.entries.read(max)?;
        for entry in &mut entries {
            let Some(ncz) = entry
                .name
                .strip_suffix(b".ncz")
                .and_then(|id| self.nczs.iter().find(|ncz| ncz.content_id.as_bytes() == id))
            else {
                continue;
            };
            entry.name = format!("{}.nca", ncz.content_id).into_bytes();
            entry.size = ncz.header.nca_size();
        }
        Ok(entries)
    }
}

/// An NCA stored as NCZ. Reads past the header region use the decompressed
/// NCA, decompressing it first when no launch did.
struct NcaFile {
    ncz: Arc<dyn File>,
    entry: Arc<NczEntry>,
}
impl NcaFile {
    /// The file to read `length` bytes at `offset` from.
    fn source(&self, offset: i64, length: usize) -> jinnxd_filesystem::Result<&dyn File> {
        let end = u64::try_from(offset)
            .ok()
            .and_then(|offset| offset.checked_add(length as u64))
            .ok_or(FsError::OUT_OF_RANGE)?;
        if end <= NCA_HEADER_LENGTH && self.entry.nca.get().is_none() {
            return Ok(self.ncz.as_ref());
        }
        let nca = self.entry.nca(&self.ncz, None).map_err(|error| {
            log::error!(
                target: "Loader",
                "Could not decompress {}.ncz: {error}",
                self.entry.content_id
            );
            match error {
                CatalogError::Fs(error) => error,
                CatalogError::Io(error)
                | CatalogError::Ncz(jinnxd_content::ncz::NczError::Io(error)) => error.into(),
                _ => FsError::fs(DATA_CORRUPTED),
            }
        })?;
        Ok(nca.as_ref())
    }
}
impl File for NcaFile {
    fn read(&self, offset: i64, destination: &mut [u8]) -> jinnxd_filesystem::Result<usize> {
        self.source(offset, destination.len())?
            .read(offset, destination)
    }
    fn read_into(
        &self,
        offset: i64,
        destination: ReadBuffer<'_>,
    ) -> jinnxd_filesystem::Result<usize> {
        self.source(offset, destination.len())?
            .read_into(offset, destination)
    }
    fn write(&self, _offset: i64, source: &[u8], _flush: bool) -> jinnxd_filesystem::Result<()> {
        if source.is_empty() {
            Ok(())
        } else {
            Err(FsError::READ_ONLY_STREAM)
        }
    }
    fn flush(&self) -> jinnxd_filesystem::Result<()> {
        Ok(())
    }
    fn size(&self) -> jinnxd_filesystem::Result<u64> {
        Ok(self.entry.header.nca_size())
    }
    fn set_size(&self, _size: i64) -> jinnxd_filesystem::Result<()> {
        Err(FsError::READ_ONLY_STREAM)
    }
}
