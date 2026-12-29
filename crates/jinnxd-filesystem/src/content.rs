//! Archive mounts share one seek cursor and keep the backing reader alive.
use crate::*;
use jinnxd_content::{
    partition::{PartitionArchive, PartitionError},
    romfs::{RomFsArchive, RomFsChildrenCursor, RomFsEntryId, RomFsEntryKind, RomFsError},
};
use std::{io::Seek, sync::Mutex};
pub struct PartitionFileSystem<R> {
    archive: Arc<Mutex<PartitionArchive<R>>>,
}
pub struct RomFileSystem<R> {
    archive: Arc<Mutex<RomFsArchive<R>>>,
}
impl<R: ReadInto + Seek> PartitionFileSystem<R> {
    pub fn new(archive: PartitionArchive<R>) -> Self {
        Self {
            archive: Arc::new(Mutex::new(archive)),
        }
    }
}
impl<R: ReadInto + Seek> RomFileSystem<R> {
    pub fn new(archive: RomFsArchive<R>) -> Self {
        Self {
            archive: Arc::new(Mutex::new(archive)),
        }
    }
}
macro_rules! reject_writes {
    ($code:expr,$provisional:expr) => {
        fn create_file(&self, _p: &str, size: i64) -> Result<()> {
            if size < 0 {
                Err(FsError::OUT_OF_RANGE)
            } else {
                Err(FsError::fs($code))
            }
        }
        fn create_directory(&self, _p: &str) -> Result<()> {
            Err(FsError::fs($code))
        }
        fn delete_file(&self, _p: &str) -> Result<()> {
            Err(FsError::fs($code))
        }
        fn delete_directory(&self, _p: &str, _r: bool) -> Result<()> {
            Err(FsError::fs($code))
        }
        fn clean_directory(&self, _p: &str) -> Result<()> {
            Err(FsError::fs($code))
        }
        fn rename(&self, _a: &str, _b: &str, _d: bool) -> Result<()> {
            Err(FsError::fs($code))
        }
        fn commit_provisionally(&self, _c: i64) -> Result<()> {
            Err(FsError::fs($provisional))
        }
    };
}
impl<R: ReadInto + Seek + Send + 'static> FileSystem for PartitionFileSystem<R> {
    fn entry_type(&self, path: &str) -> Result<EntryType> {
        let p = path;
        if !p.starts_with('/') {
            return Err(FsError::INVALID_PATH);
        }
        if p == "/" {
            return Ok(EntryType::Directory);
        }
        if self
            .archive
            .lock()
            .unwrap()
            .find(p.as_bytes().get(1..).ok_or(FsError::PATH_NOT_FOUND)?)
            .is_some()
        {
            Ok(EntryType::File)
        } else {
            Err(FsError::PATH_NOT_FOUND)
        }
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> Result<Arc<dyn File>> {
        mode.validate()?;
        let p = path;
        let archive = self.archive.lock().unwrap();
        let index = archive
            .find(p.as_bytes().get(1..).ok_or(FsError::PATH_NOT_FOUND)?)
            .ok_or(FsError::PATH_NOT_FOUND)?;
        let size = archive.entries().nth(index).unwrap().size;
        Ok(Arc::new(PartitionFile {
            archive: self.archive.clone(),
            index,
            size,
            mode,
        }))
    }
    fn open_directory(&self, path: &str, mode: DirectoryMode) -> Result<Directory> {
        if path != "/" {
            return Err(FsError::PATH_NOT_FOUND);
        }
        mode.validate()?;
        Ok(Directory::from_source(PartitionDirectory {
            archive: self.archive.clone(),
            mode,
            cursor: 0,
        }))
    }
    reject_writes!(6374, 6375);
}
impl<R: ReadInto + Seek + Send + 'static> FileSystem for RomFileSystem<R> {
    fn entry_type(&self, path: &str) -> Result<EntryType> {
        let p = rom_path(path)?;
        let a = self.archive.lock().unwrap();
        if a.find_directory(p.as_bytes()).map_err(rom_error)?.is_some() {
            Ok(EntryType::Directory)
        } else if a.find_file(p.as_bytes()).map_err(rom_error)?.is_some() {
            Ok(EntryType::File)
        } else {
            Err(FsError::PATH_NOT_FOUND)
        }
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> Result<Arc<dyn File>> {
        mode.validate()?;
        let p = rom_path(path)?;
        let a = self.archive.lock().unwrap();
        let id = a
            .find_file(p.as_bytes())
            .map_err(rom_error)?
            .ok_or(FsError::PATH_NOT_FOUND)?;
        if mode != OpenMode::READ {
            return Err(FsError::INVALID_ARGUMENT);
        }
        let size = a.entry(id).map_err(rom_error)?.size;
        Ok(Arc::new(RomFile {
            archive: self.archive.clone(),
            id,
            size,
        }))
    }
    fn open_directory(&self, path: &str, mode: DirectoryMode) -> Result<Directory> {
        mode.validate()?;
        let p = rom_path(path)?;
        let a = self.archive.lock().unwrap();
        let id = a
            .find_directory(p.as_bytes())
            .map_err(rom_error)?
            .ok_or(FsError::PATH_NOT_FOUND)?;
        let kind = match (
            mode.accepts(EntryType::Directory),
            mode.accepts(EntryType::File),
        ) {
            (true, false) => Some(RomFsEntryKind::Directory),
            (false, true) => Some(RomFsEntryKind::File),
            _ => None,
        };
        let cursor = a.children_cursor(id, kind).map_err(rom_error)?;
        Ok(Directory::from_source(RomDirectory {
            archive: self.archive.clone(),
            id,
            kind,
            cursor,
        }))
    }
    fn free_space(&self, _path: &str) -> Result<u64> {
        Ok(0)
    }
    fn total_space(&self, _path: &str) -> Result<u64> {
        Err(FsError::fs(6366))
    }
    fn attributes(&self) -> Result<FileSystemAttributes> {
        Ok(FileSystemAttributes {
            directory_name_max: Some(0x300),
            file_name_max: Some(0x300),
            ..FileSystemAttributes::default()
        })
    }
    reject_writes!(6364, 6365);
}

fn rom_path(path: &str) -> Result<&str> {
    if !path.starts_with('/') {
        return Err(FsError::INVALID_ARCHIVE_PATH);
    }
    // A table path may have repeated leading separators and one trailing
    // separator. Dot components remain literal table names.
    let leading = path.len() - path.trim_start_matches('/').len();
    let path = &path[leading - 1..];
    Ok(if path.len() > 1 {
        path.strip_suffix('/').unwrap_or(path)
    } else {
        path
    })
}
struct PartitionDirectory<R> {
    archive: Arc<Mutex<PartitionArchive<R>>>,
    mode: DirectoryMode,
    cursor: usize,
}
impl<R: ReadInto + Seek + Send> DirectorySource for PartitionDirectory<R> {
    fn terminate_name_at_limit(&self) -> bool {
        false
    }
    fn count(&self) -> Result<usize> {
        Ok(if self.mode.accepts(EntryType::File) {
            self.archive.lock().unwrap().entries().len()
        } else {
            0
        })
    }
    fn read(&mut self, max: usize) -> Result<Vec<DirectoryEntry>> {
        if !self.mode.accepts(EntryType::File) {
            return Ok(Vec::new());
        }
        let entries: Vec<_> = self
            .archive
            .lock()
            .unwrap()
            .entries()
            .skip(self.cursor)
            .take(max)
            .map(|e| DirectoryEntry {
                name: e.name[..e.name.len().min(0x2ff)].to_vec(),
                attributes: None,
                kind: EntryType::File,
                size: e.size,
            })
            .collect();
        self.cursor += entries.len();
        Ok(entries)
    }
}
struct RomDirectory<R> {
    archive: Arc<Mutex<RomFsArchive<R>>>,
    id: RomFsEntryId,
    kind: Option<RomFsEntryKind>,
    cursor: RomFsChildrenCursor,
}
impl<R: ReadInto + Seek + Send> DirectorySource for RomDirectory<R> {
    fn count(&self) -> Result<usize> {
        let archive = self.archive.lock().unwrap();
        let mut cursor = archive
            .children_cursor(self.id, self.kind)
            .map_err(rom_error)?;
        let mut count = 0;
        while archive
            .next_child(&mut cursor)
            .map_err(rom_error)?
            .is_some()
        {
            count += 1;
        }
        Ok(count)
    }
    fn read(&mut self, max: usize) -> Result<Vec<DirectoryEntry>> {
        if max == 0 {
            return Ok(Vec::new());
        }
        let archive = self.archive.lock().unwrap();
        let mut entries = Vec::new();
        while entries.len() < max {
            let Some(entry) = archive.next_child(&mut self.cursor).map_err(rom_error)? else {
                break;
            };
            let kind = rom_kind(entry.kind);
            let name = String::from_utf8_lossy(entry.name);
            entries.push(DirectoryEntry {
                name: name.as_bytes()[..name.len().min(0x300)].to_vec(),
                attributes: None,
                kind,
                size: entry.size,
            });
        }
        Ok(entries)
    }
}
fn rom_kind(kind: RomFsEntryKind) -> EntryType {
    match kind {
        RomFsEntryKind::File => EntryType::File,
        RomFsEntryKind::Directory => EntryType::Directory,
    }
}
struct PartitionFile<R> {
    archive: Arc<Mutex<PartitionArchive<R>>>,
    index: usize,
    size: u64,
    mode: OpenMode,
}
struct RomFile<R> {
    archive: Arc<Mutex<RomFsArchive<R>>>,
    id: RomFsEntryId,
    size: u64,
}
macro_rules! archive_file {
    ($name:ident,$error:expr,$read:expr) => {
        impl<R: ReadInto + Seek + Send> File for $name<R> {
            fn read(&self, offset: i64, dest: &mut [u8]) -> Result<usize> {
                self.read_into(offset, ReadBuffer::Owned(dest))
            }
            fn read_into(&self, offset: i64, dest: ReadBuffer<'_>) -> Result<usize> {
                if dest.is_empty() {
                    return Ok(0);
                }
                let offset = check_range(offset, dest.len())?;
                ($read)(self, offset, dest)
            }
            fn write(&self, offset: i64, data: &[u8], _f: bool) -> Result<()> {
                if data.is_empty() {
                    return Ok(());
                }
                check_range(offset, data.len())?;
                Err(FsError::fs($error))
            }
            fn flush(&self) -> Result<()> {
                Ok(())
            }
            fn size(&self) -> Result<u64> {
                Ok(self.size)
            }
            fn set_size(&self, size: i64) -> Result<()> {
                if size < 0 {
                    Err(FsError::OUT_OF_RANGE)
                } else {
                    Err(FsError::fs($error))
                }
            }
        }
    };
}
impl<R: ReadInto + Seek + Send> File for PartitionFile<R> {
    fn read(&self, offset: i64, dest: &mut [u8]) -> Result<usize> {
        self.read_into(offset, ReadBuffer::Owned(dest))
    }
    fn read_into(&self, offset: i64, dest: ReadBuffer<'_>) -> Result<usize> {
        if dest.is_empty() {
            return Ok(0);
        }
        let offset = check_range(offset, dest.len())?;
        if self.mode.0 & OpenMode::READ.0 == 0 {
            return Err(FsError::READ_UNPERMITTED);
        }
        self.archive
            .lock()
            .unwrap()
            .read_into(self.index, offset, dest)
            .map_err(partition_error)
    }
    fn write(&self, offset: i64, data: &[u8], _flush: bool) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let offset = check_range(offset, data.len())?;
        if !self.mode.writable() {
            return Err(FsError::WRITE_UNPERMITTED);
        }
        if offset + data.len() as u64 > self.size {
            return Err(if self.mode.0 & OpenMode::ALLOW_APPEND.0 == 0 {
                FsError::APPEND_REQUIRED
            } else {
                FsError::fs(6376)
            });
        }
        // NSP and ExeFS backing streams are opened read-only. A write reaches
        // that stream and fails; no archive mutation is implemented here.
        Err(FsError::READ_ONLY_STREAM)
    }
    fn flush(&self) -> Result<()> {
        Ok(())
    }
    fn size(&self) -> Result<u64> {
        Ok(self.size)
    }
    fn set_size(&self, size: i64) -> Result<()> {
        if size < 0 {
            return Err(FsError::OUT_OF_RANGE);
        }
        Err(if self.mode.writable() {
            FsError::fs(6376)
        } else {
            FsError::WRITE_UNPERMITTED
        })
    }
}
archive_file!(
    RomFile,
    6367,
    |this: &RomFile<R>, offset, dest: ReadBuffer<'_>| this
        .archive
        .lock()
        .unwrap()
        .read_into(this.id, offset, dest)
        .map_err(rom_error)
);
fn partition_error(error: PartitionError) -> FsError {
    match error {
        PartitionError::OutOfRange => FsError::OUT_OF_RANGE,
        PartitionError::InvalidEntry => FsError::PATH_NOT_FOUND,
        PartitionError::HashMismatch => FsError::fs(4643),
        PartitionError::InvalidHashTarget => FsError::fs(4642),
        PartitionError::Io(e) => e.into(),
        _ => FsError::fs(4646),
    }
}
fn rom_error(error: RomFsError) -> FsError {
    match error {
        RomFsError::OutOfRange => FsError::OUT_OF_RANGE,
        RomFsError::InvalidEntry => FsError::PATH_NOT_FOUND,
        RomFsError::InvalidPath => FsError::PATH_NOT_FOUND,
        RomFsError::Io(e) => e.into(),
        _ => FsError::fs(4141),
    }
}
