use crate::*;

/// A read-only file system wrapper, used by read-only save mounts. Read-only
/// directory-save initialization alone only selects the committed tree.
pub struct ReadOnlyFileSystem {
    base: Arc<dyn FileSystem>,
}
impl ReadOnlyFileSystem {
    pub fn new(base: Arc<dyn FileSystem>) -> Self {
        Self { base }
    }
}
impl FileSystem for ReadOnlyFileSystem {
    fn entry_type(&self, path: &str) -> Result<EntryType> {
        self.base.entry_type(path)
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> Result<Arc<dyn File>> {
        mode.validate()?;
        if mode != OpenMode::READ {
            return Err(FsError::INVALID_OPEN_MODE);
        }
        Ok(Arc::new(ReadOnlyFile {
            base: self.base.open_file(path, mode)?,
        }))
    }
    fn open_directory(&self, path: &str, mode: DirectoryMode) -> Result<Directory> {
        self.base.open_directory(path, mode)
    }
    fn free_space(&self, path: &str) -> Result<u64> {
        self.base.free_space(path)
    }
    fn total_space(&self, _path: &str) -> Result<u64> {
        Err(FsError::fs(6371))
    }
    fn attributes(&self) -> Result<FileSystemAttributes> {
        self.base.attributes()
    }
    fn create_file(&self, _path: &str, size: i64) -> Result<()> {
        if size < 0 {
            Err(FsError::OUT_OF_RANGE)
        } else {
            Err(FsError::fs(6369))
        }
    }
    fn create_directory(&self, _path: &str) -> Result<()> {
        Err(FsError::fs(6369))
    }
    fn delete_file(&self, _path: &str) -> Result<()> {
        Err(FsError::fs(6369))
    }
    fn delete_directory(&self, _path: &str, _recursive: bool) -> Result<()> {
        Err(FsError::fs(6369))
    }
    fn clean_directory(&self, _path: &str) -> Result<()> {
        Err(FsError::fs(6369))
    }
    fn rename(&self, _old: &str, _new: &str, _directory: bool) -> Result<()> {
        Err(FsError::fs(6369))
    }
    fn commit_provisionally(&self, _counter: i64) -> Result<()> {
        Err(FsError::fs(6370))
    }
}
struct ReadOnlyFile {
    base: Arc<dyn File>,
}
impl File for ReadOnlyFile {
    fn read_into(&self, offset: i64, destination: ReadBuffer<'_>) -> Result<usize> {
        self.base.read_into(offset, destination)
    }

    fn read(&self, offset: i64, destination: &mut [u8]) -> Result<usize> {
        self.base.read(offset, destination)
    }
    fn size(&self) -> Result<u64> {
        self.base.size()
    }
    fn write(&self, offset: i64, source: &[u8], _flush: bool) -> Result<()> {
        if source.is_empty() {
            return Ok(());
        }
        check_range(offset, source.len())?;
        Err(FsError::fs(6372))
    }
    fn flush(&self) -> Result<()> {
        Ok(())
    }
    fn set_size(&self, size: i64) -> Result<()> {
        if size < 0 {
            Err(FsError::OUT_OF_RANGE)
        } else {
            Err(FsError::fs(6372))
        }
    }
}
