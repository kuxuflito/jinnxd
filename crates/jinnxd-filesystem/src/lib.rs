//! Host mounts and directory saves. IPC policy lives in the caller.
mod content;
mod romfs_builder;
pub use romfs_builder::{RomFsBuilder, open_romfs_storage};
mod host;
mod index;
mod mounts;
mod multi_commit;
mod paths;
mod read_only;
pub use read_only::ReadOnlyFileSystem;
mod repository;
mod save;
mod storage;
mod subdirectory;
pub use content::{PartitionFileSystem, RomFileSystem};
pub use host::{HostFileSystem, host_paths_equal};
pub use index::{SaveAttribute, SaveIndex, SaveValue};
pub use mounts::{BisPartition, ContentStorage, CustomStorage, EmulatedStorage};
pub use multi_commit::MultiCommitManager;
pub use paths::ContentPaths;
pub use repository::{ExtraDataRepairEvent, SaveIndexReader, SaveRepair, SaveRepository};
pub use save::{DirectorySave, ExtraData, SaveClock, SaveOptions};
mod save_access;
pub use save_access::{SaveAccess, SaveAccessError};
use std::{fmt, io, sync::Arc};
pub use storage::{
    ContentStream, FileStorage, ProcessRomFs, Storage, StorageReader, StreamStorage,
};
pub use subdirectory::SubdirectoryFileSystem;

/// Native backend failures; these are not guest Horizon result codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFailure {
    DirectoryCollision,
    FileCollision,
    DriveNotFound,
    ReadOnlyStream,
    ClosedStream,
    ReleasedSaveIndexValue,
    InvalidStreamOffset,
    InvalidArchivePath,
    UnimplementedSaveImage,
    UnimplementedSaveRoot,
    UnexpectedSaveFormat,
    NonterminatingSaveVerification,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsError {
    Horizon(u32),
    HostFailure(HostFailure),
}
impl FsError {
    pub const fn fs(description: u32) -> Self {
        Self::Horizon((description << 9) | 2)
    }
    pub const INVALID_STREAM_OFFSET: Self = Self::HostFailure(HostFailure::InvalidStreamOffset);
    pub const DIRECTORY_COLLISION: Self = Self::HostFailure(HostFailure::DirectoryCollision);
    pub const FILE_COLLISION: Self = Self::HostFailure(HostFailure::FileCollision);
    pub const DRIVE_NOT_FOUND: Self = Self::HostFailure(HostFailure::DriveNotFound);
    pub const READ_ONLY_STREAM: Self = Self::HostFailure(HostFailure::ReadOnlyStream);
    pub const CLOSED_STREAM: Self = Self::HostFailure(HostFailure::ClosedStream);
    pub const INVALID_ARCHIVE_PATH: Self = Self::HostFailure(HostFailure::InvalidArchivePath);
    pub const PATH_NOT_FOUND: Self = Self::fs(1);
    pub const PATH_EXISTS: Self = Self::fs(2);
    pub const TARGET_LOCKED: Self = Self::fs(7);
    pub const DIRECTORY_NOT_EMPTY: Self = Self::fs(8);
    pub const TARGET_NOT_FOUND: Self = Self::fs(1002);
    pub const NOT_IMPLEMENTED: Self = Self::fs(3001);
    pub const OUT_OF_RANGE: Self = Self::fs(3005);
    pub const INVALID_ARGUMENT: Self = Self::fs(6001);
    pub const INVALID_PATH: Self = Self::fs(6005);
    pub const APPEND_REQUIRED: Self = Self::fs(6201);
    pub const READ_UNPERMITTED: Self = Self::fs(6202);
    pub const WRITE_UNPERMITTED: Self = Self::fs(6203);
    pub const INVALID_OPEN_MODE: Self = Self::fs(6072);
    pub const UNEXPECTED_LOCAL_FS: Self = Self::fs(5309);
    pub const WRITABLE_FILE_OPEN: Self = Self::fs(6457);
    pub const DUPLICATE_COMMIT: Self = Self::fs(6463);
    pub const COMMIT_LIMIT: Self = Self::fs(6710);
}
impl fmt::Display for FsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Horizon(code) => write!(f, "FS result {code:#x}"),
            Self::HostFailure(failure) => write!(f, "host filesystem failure: {failure:?}"),
        }
    }
}
impl std::error::Error for FsError {}
impl From<io::Error> for FsError {
    fn from(e: io::Error) -> Self {
        Self::from_io(&e)
    }
}
impl FsError {
    fn from_io(e: &io::Error) -> Self {
        #[cfg(windows)]
        if matches!(e.raw_os_error(), Some(32 | 33)) {
            return Self::TARGET_LOCKED;
        }
        if let Some(error) = e.get_ref().and_then(|x| x.downcast_ref::<FsError>()) {
            return *error;
        }
        if let Some(error) = e
            .get_ref()
            .and_then(|x| x.downcast_ref::<jinnxd_content::nca::NcaError>())
        {
            match error {
                jinnxd_content::nca::NcaError::IntegrityMismatch { .. } => return Self::fs(4604),
                jinnxd_content::nca::NcaError::OutOfRange => return Self::OUT_OF_RANGE,
                jinnxd_content::nca::NcaError::Io(inner) => return Self::from_io(inner),
                _ => {}
            }
        }
        match e.kind() {
            io::ErrorKind::NotFound
            | io::ErrorKind::NotADirectory
            | io::ErrorKind::InvalidFilename => Self::PATH_NOT_FOUND,
            io::ErrorKind::AlreadyExists => Self::PATH_EXISTS,
            io::ErrorKind::DirectoryNotEmpty => Self::DIRECTORY_NOT_EMPTY,
            io::ErrorKind::PermissionDenied | io::ErrorKind::WouldBlock => Self::TARGET_LOCKED,
            io::ErrorKind::InvalidInput => Self::INVALID_ARGUMENT,
            io::ErrorKind::StorageFull => Self::fs(30),
            _ => Self::UNEXPECTED_LOCAL_FS,
        }
    }
}
pub type Result<T> = std::result::Result<T, FsError>;

/// Marks a cleanup step whose result is dropped on purpose.
pub(crate) trait IgnoreResult {
    fn ignore_result(self);
}
impl<T> IgnoreResult for Result<T> {
    fn ignore_result(self) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenMode(pub u32);
impl OpenMode {
    pub const READ: Self = Self(1);
    pub const WRITE: Self = Self(2);
    pub const READ_WRITE: Self = Self(Self::READ.0 | Self::WRITE.0);
    pub const ALLOW_APPEND: Self = Self(4);
    pub fn writable(self) -> bool {
        self.0 & Self::WRITE.0 != 0
    }
    pub fn validate(self) -> Result<()> {
        if self.0 & !(Self::READ_WRITE | Self::ALLOW_APPEND).0 != 0
            || self.0 & Self::READ_WRITE.0 == 0
        {
            Err(FsError::INVALID_OPEN_MODE)
        } else {
            Ok(())
        }
    }
}
impl std::ops::BitOr for OpenMode {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryType {
    Directory,
    File,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectoryEntry {
    pub name: Vec<u8>,
    /// None means the producer leaves the guest attribute byte untouched.
    pub attributes: Option<u8>,
    pub kind: EntryType,
    pub size: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct DirectoryMode(pub u32);
impl DirectoryMode {
    pub const DIRECTORIES: Self = Self(1);
    pub const FILES: Self = Self(2);
    pub const ALL: Self = Self(Self::DIRECTORIES.0 | Self::FILES.0);
    /// Asks a directory read to skip file sizes. jinnxd's file systems ignore
    /// it and report sizes.
    pub const NO_FILE_SIZE: Self = Self(1 << 31);
    pub fn accepts(self, k: EntryType) -> bool {
        self.0
            & match k {
                EntryType::Directory => Self::DIRECTORIES.0,
                EntryType::File => Self::FILES.0,
            }
            != 0
    }
    /// The open-directory check: at least one entry kind and no unknown
    /// flags.
    pub fn validate(self) -> Result<()> {
        if self.0 & Self::ALL.0 == 0 || self.0 & !(Self::ALL | Self::NO_FILE_SIZE).0 != 0 {
            Err(FsError::INVALID_OPEN_MODE)
        } else {
            Ok(())
        }
    }
}
impl std::ops::BitOr for DirectoryMode {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}
pub trait DirectorySource: Send {
    fn terminate_name_at_limit(&self) -> bool {
        true
    }
    fn count(&self) -> Result<usize>;
    fn read(&mut self, max: usize) -> Result<Vec<DirectoryEntry>>;
    /// Producers that can fail after accepting rows publish incrementally.
    /// Atomic archive providers use the default batch; false stops publication.
    fn read_with(
        &mut self,
        max: usize,
        publish: &mut dyn FnMut(&DirectoryEntry) -> bool,
    ) -> Result<usize> {
        let rows = self.read(max)?;
        let mut count = 0;
        for row in &rows {
            count += 1;
            if !publish(row) {
                break;
            }
        }
        Ok(count)
    }
}
pub struct Directory {
    source: Box<dyn DirectorySource>,
    owner: Option<Arc<dyn FileSystem>>,
}
impl Directory {
    pub fn from_source(source: impl DirectorySource + 'static) -> Self {
        Self {
            source: Box::new(source),
            owner: None,
        }
    }
    pub fn retain(&mut self, owner: Arc<dyn FileSystem>) {
        self.owner = Some(owner);
    }
    pub fn terminate_name_at_limit(&self) -> bool {
        self.source.terminate_name_at_limit()
    }
    pub fn count(&self) -> Result<usize> {
        self.source.count()
    }
    pub fn read(&mut self, max: usize) -> Result<Vec<DirectoryEntry>> {
        self.source.read(max)
    }
    pub fn read_with(
        &mut self,
        max: usize,
        mut publish: impl FnMut(&DirectoryEntry) -> bool,
    ) -> Result<usize> {
        self.source.read_with(max, &mut publish)
    }
}
pub use jinnxd_content::read_into::{ReadBuffer, ReadInto, ReadTarget};

pub trait File: Send + Sync {
    fn read(&self, offset: i64, destination: &mut [u8]) -> Result<usize>;
    fn read_into(&self, offset: i64, mut destination: ReadBuffer<'_>) -> Result<usize> {
        destination.with_owned(|bytes| self.read(offset, bytes))
    }
    fn write(&self, offset: i64, source: &[u8], flush: bool) -> Result<()>;
    fn flush(&self) -> Result<()>;
    fn size(&self) -> Result<u64>;
    fn set_size(&self, size: i64) -> Result<()>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timestamp {
    pub created: i64,
    pub modified: i64,
    pub accessed: i64,
}
#[derive(Clone, Debug, Default)]
pub struct FileSystemAttributes {
    pub directory_name_max: Option<i32>,
    pub file_name_max: Option<i32>,
    pub directory_path_max: Option<i32>,
    pub file_path_max: Option<i32>,
    pub utf16_directory_name_max: Option<i32>,
    pub utf16_file_name_max: Option<i32>,
    pub utf16_directory_path_max: Option<i32>,
    pub utf16_file_path_max: Option<i32>,
    pub utf16_operation_paths: [Option<i32>; 5],
}
impl FileSystemAttributes {
    pub fn encode(&self) -> [u8; 192] {
        let mut b = [0; 192];
        let mut values = [None; 13];
        values[..4].copy_from_slice(&[
            self.directory_name_max,
            self.file_name_max,
            self.directory_path_max,
            self.file_path_max,
        ]);
        values[4..9].copy_from_slice(&self.utf16_operation_paths);
        values[9..].copy_from_slice(&[
            self.utf16_directory_name_max,
            self.utf16_file_name_max,
            self.utf16_directory_path_max,
            self.utf16_file_path_max,
        ]);
        for (i, v) in values.iter().enumerate() {
            if let Some(v) = v {
                b[i] = 1;
                b[40 + i * 4..44 + i * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        b
    }
}
pub trait FileSystem: Send + Sync {
    fn free_space(&self, _path: &str) -> Result<u64> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn total_space(&self, _path: &str) -> Result<u64> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn space(&self, path: &str) -> Result<(u64, u64)> {
        Ok((self.free_space(path)?, self.total_space(path)?))
    }
    fn timestamp(&self, _path: &str) -> Result<Timestamp> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn attributes(&self) -> Result<FileSystemAttributes> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn entry_type(&self, path: &str) -> Result<EntryType>;
    fn open_file(&self, path: &str, mode: OpenMode) -> Result<Arc<dyn File>>;
    fn open_directory(&self, path: &str, mode: DirectoryMode) -> Result<Directory>;
    fn create_file(&self, _path: &str, _size: i64) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn create_directory(&self, _path: &str) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn delete_file(&self, _path: &str) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn delete_directory(&self, _path: &str, _recursive: bool) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn clean_directory(&self, _path: &str) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn rename(&self, _old: &str, _new: &str, _directory: bool) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn commit(&self) -> Result<()> {
        Ok(())
    }
    fn commit_provisionally(&self, _counter: i64) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
    fn rollback(&self) -> Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
}

/// Normalize slash-separated client mount paths. Host filesystems also normalize
/// Windows separators; direct archive operations use the supplied archive path.
pub fn normalize(path: &str) -> Result<String> {
    if path.is_empty() {
        return Err(FsError::INVALID_PATH);
    }
    if path.as_bytes().contains(&0) || path.contains(':') {
        return Err(FsError::fs(6004));
    }
    let mut parts = Vec::new();
    for p in path.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(FsError::fs(6006));
                }
            }
            _ => parts.push(p),
        }
    }
    Ok(format!("/{}", parts.join("/")))
}
pub(crate) fn check_range(offset: i64, length: usize) -> Result<u64> {
    if offset < 0 || offset.checked_add(length as i64).is_none() {
        Err(FsError::OUT_OF_RANGE)
    } else {
        Ok(offset as u64)
    }
}
