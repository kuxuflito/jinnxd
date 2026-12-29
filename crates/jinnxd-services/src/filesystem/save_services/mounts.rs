use jinnxd_filesystem::{
    Directory, DirectoryMode, EntryType, File, FileSystem, FileSystemAttributes, FsError, OpenMode,
    Result, Timestamp,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub(super) struct MountLease(Arc<AtomicUsize>);
impl MountLease {
    pub(super) fn acquire(count: Arc<AtomicUsize>) -> Result<Self> {
        count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                (used < 10).then_some(used + 1)
            })
            .map_err(|_| FsError::fs(6709))?;
        Ok(Self(count))
    }
}
impl Drop for MountLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

// IPC file and directory children retain this owner, so closing only their
// filesystem object cannot release the user-mount semaphore early.
pub(super) struct MountedFileSystem {
    inner: Arc<dyn FileSystem>,
    _lease: MountLease,
}
impl MountedFileSystem {
    pub(super) fn new(inner: Arc<dyn FileSystem>, lease: MountLease) -> Self {
        Self {
            inner,
            _lease: lease,
        }
    }
}
impl FileSystem for MountedFileSystem {
    fn free_space(&self, path: &str) -> Result<u64> {
        self.inner.free_space(path)
    }
    fn total_space(&self, path: &str) -> Result<u64> {
        self.inner.total_space(path)
    }
    fn timestamp(&self, path: &str) -> Result<Timestamp> {
        self.inner.timestamp(path)
    }
    fn attributes(&self) -> Result<FileSystemAttributes> {
        self.inner.attributes()
    }
    fn entry_type(&self, path: &str) -> Result<EntryType> {
        self.inner.entry_type(path)
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> Result<Arc<dyn File>> {
        self.inner.open_file(path, mode)
    }
    fn open_directory(&self, path: &str, mode: DirectoryMode) -> Result<Directory> {
        self.inner.open_directory(path, mode)
    }
    fn create_file(&self, path: &str, size: i64) -> Result<()> {
        self.inner.create_file(path, size)
    }
    fn create_directory(&self, path: &str) -> Result<()> {
        self.inner.create_directory(path)
    }
    fn delete_file(&self, path: &str) -> Result<()> {
        self.inner.delete_file(path)
    }
    fn delete_directory(&self, path: &str, recursive: bool) -> Result<()> {
        self.inner.delete_directory(path, recursive)
    }
    fn clean_directory(&self, path: &str) -> Result<()> {
        self.inner.clean_directory(path)
    }
    fn rename(&self, old: &str, new: &str, directory: bool) -> Result<()> {
        self.inner.rename(old, new, directory)
    }
    fn commit(&self) -> Result<()> {
        self.inner.commit()
    }
    fn commit_provisionally(&self, counter: i64) -> Result<()> {
        self.inner.commit_provisionally(counter)
    }
    fn rollback(&self) -> Result<()> {
        self.inner.rollback()
    }
}
