use crate::*;
use std::{
    fs::{self, File as StdFile, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
};
/// Compares full host paths lexically, using Windows ordinal case rules on
/// Windows and byte-sensitive path equality elsewhere. No filesystem lookup runs.
pub fn host_paths_equal(left: &Path, right: &Path) -> std::io::Result<bool> {
    let left = crate::paths::lexical_full(left);
    let right = crate::paths::lexical_full(right);
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Globalization::{CSTR_EQUAL, CompareStringOrdinal};
        let left = left.as_os_str().encode_wide().collect::<Vec<_>>();
        let right = right.as_os_str().encode_wide().collect::<Vec<_>>();
        let too_long = || {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Host path exceeds the comparison length limit.",
            )
        };
        let left_len = i32::try_from(left.len()).map_err(|_| too_long())?;
        let right_len = i32::try_from(right.len()).map_err(|_| too_long())?;
        // SAFETY: both UTF-16 buffers stay live for this read-only call; their
        // checked counts cover exactly the initialized code units.
        let result =
            unsafe { CompareStringOrdinal(left.as_ptr(), left_len, right.as_ptr(), right_len, 1) };
        if result == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(result == CSTR_EQUAL)
        }
    }
    #[cfg(not(windows))]
    {
        Ok(left == right)
    }
}

pub struct HostFileSystem {
    root: PathBuf,
}
impl HostFileSystem {
    pub fn open(root: impl AsRef<Path>, ensure_exists: bool) -> Result<Self> {
        let root = root.as_ref();
        if ensure_exists {
            fs::create_dir_all(root)?;
        }
        if !root.is_dir() {
            return Err(FsError::PATH_NOT_FOUND);
        }
        Ok(Self {
            root: crate::paths::lexical_full(&std::path::absolute(root)?),
        })
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn resolve(&self, path: &str) -> Result<PathBuf> {
        if path
            .bytes()
            .any(|b| matches!(b, b'?' | b'*' | b'|' | b'<' | b'>'))
        {
            return Err(FsError::fs(6004));
        }
        let normalized = normalize(&path.replace('\\', "/"))?;
        Ok(self.root.join(normalized.trim_start_matches('/')))
    }
    pub fn space(&self, path: &str) -> Result<(u64, u64)> {
        let p = self.resolve(path)?;
        space(&p)
    }
    pub(crate) fn create_file_tracked(
        &self,
        path: &str,
        size: i64,
        created: impl FnOnce(),
    ) -> Result<()> {
        if size < 0 {
            return Err(FsError::OUT_OF_RANGE);
        }
        let path = self.resolve(path)?;
        #[cfg(unix)]
        if path.is_dir() {
            return Err(FsError::DIRECTORY_COLLISION);
        }
        let f = OpenOptions::new().write(true).create_new(true).open(path)?;
        created();
        f.set_len(size as u64)?;
        Ok(())
    }
    fn require(&self, path: &str, kind: EntryType) -> Result<PathBuf> {
        let p = self.resolve(path)?;
        if self.entry_type(path)? != kind {
            return Err(FsError::PATH_NOT_FOUND);
        }
        Ok(p)
    }
}
impl FileSystem for HostFileSystem {
    fn free_space(&self, p: &str) -> Result<u64> {
        Ok(self.space(p)?.0)
    }
    fn total_space(&self, p: &str) -> Result<u64> {
        Ok(self.space(p)?.1)
    }
    fn space(&self, path: &str) -> Result<(u64, u64)> {
        self.space(path)
    }
    fn timestamp(&self, path: &str) -> Result<Timestamp> {
        let m = fs::metadata(self.require(path, EntryType::File)?)?;
        fn seconds(t: std::time::SystemTime) -> i64 {
            match t.duration_since(std::time::UNIX_EPOCH) {
                Ok(d) => d.as_secs() as i64,
                Err(e) => -(e.duration().as_secs() as i64),
            }
        }
        let modified = m.modified()?;
        let created = m.created().unwrap_or(modified);
        Ok(Timestamp {
            created: seconds(created),
            modified: seconds(modified),
            accessed: seconds(m.accessed()?),
        })
    }
    fn attributes(&self) -> Result<FileSystemAttributes> {
        let n = self
            .root
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .count() as i32;
        Ok(FileSystemAttributes {
            directory_name_max: None,
            file_name_max: None,
            directory_path_max: None,
            file_path_max: None,
            utf16_directory_name_max: Some(255),
            utf16_file_name_max: Some(255),
            utf16_directory_path_max: Some((259 - n).max(0)),
            utf16_file_path_max: Some((259 - n).max(0)),
            utf16_operation_paths: [
                Some((247 - n).max(0)),
                Some((259 - n).max(0)),
                Some((247 - n).max(0)),
                Some((247 - n).max(0)),
                Some((259 - n).max(0)),
            ],
        })
    }

    fn entry_type(&self, path: &str) -> Result<EntryType> {
        let m = fs::metadata(self.resolve(path)?)?;
        if m.is_dir() {
            Ok(EntryType::Directory)
        } else if m.is_file() {
            Ok(EntryType::File)
        } else {
            Err(FsError::PATH_NOT_FOUND)
        }
    }
    fn create_file(&self, path: &str, size: i64) -> Result<()> {
        self.create_file_tracked(path, size, || {})
    }
    fn create_directory(&self, path: &str) -> Result<()> {
        let path = self.resolve(path)?;
        #[cfg(unix)]
        if path.is_file() {
            return Err(FsError::FILE_COLLISION);
        }
        fs::create_dir(path)?;
        Ok(())
    }
    fn delete_file(&self, path: &str) -> Result<()> {
        fs::remove_file(self.require(path, EntryType::File)?)?;
        Ok(())
    }
    fn delete_directory(&self, path: &str, recursive: bool) -> Result<()> {
        let p = self.require(path, EntryType::Directory)?;
        if recursive {
            fs::remove_dir_all(p)?
        } else {
            fs::remove_dir(p)?
        }
        Ok(())
    }
    fn clean_directory(&self, path: &str) -> Result<()> {
        let p = self.require(path, EntryType::Directory)?;
        for e in fs::read_dir(p)? {
            let e = e?;
            if e.file_type()?.is_dir() {
                fs::remove_dir_all(e.path())?
            } else {
                fs::remove_file(e.path())?
            }
        }
        Ok(())
    }
    fn rename(&self, old: &str, new: &str, directory: bool) -> Result<()> {
        let old_resolved = self.resolve(old)?;
        let new_resolved = self.resolve(new)?;
        if old_resolved == new_resolved {
            return Ok(());
        }
        let old = self.require(
            old,
            if directory {
                EntryType::Directory
            } else {
                EntryType::File
            },
        )?;
        let new = self.resolve(new)?;
        if let Ok(metadata) = fs::metadata(&new) {
            if metadata.is_dir() == directory {
                return Err(FsError::PATH_EXISTS);
            }
            #[cfg(unix)]
            return Err(if directory {
                FsError::TARGET_LOCKED
            } else {
                FsError::DIRECTORY_COLLISION
            });
            #[cfg(windows)]
            if !directory {
                return Err(FsError::TARGET_LOCKED);
            }
        }
        fs::rename(old, new)?;
        Ok(())
    }
    fn open_file(&self, path: &str, mode: OpenMode) -> Result<Arc<dyn File>> {
        mode.validate()?;
        let p = self.require(path, EntryType::File)?;
        let mut options = OpenOptions::new();
        options
            .read(mode.0 & OpenMode::READ.0 != 0)
            .write(mode.writable());
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(if mode.writable() { 1 } else { 3 });
        }
        let f = options.open(&p)?;
        Ok(Arc::new(HostFile {
            file: Mutex::new(f),
            mode,
        }))
    }
    fn open_directory(&self, path: &str, mode: DirectoryMode) -> Result<Directory> {
        mode.validate()?;
        let root = self.require(path, EntryType::Directory)?;
        Ok(Directory::from_source(LocalDirectory {
            root,
            mode,
            iterator: None,
        }))
    }
}
struct HostFile {
    file: Mutex<StdFile>,
    mode: OpenMode,
}
impl File for HostFile {
    fn read(&self, offset: i64, dest: &mut [u8]) -> Result<usize> {
        self.read_into(offset, ReadBuffer::Owned(dest))
    }
    fn read_into(&self, offset: i64, mut dest: ReadBuffer<'_>) -> Result<usize> {
        if dest.is_empty() {
            return Ok(0);
        }
        let offset = check_range(offset, dest.len())?;
        if self.mode.0 & OpenMode::READ.0 == 0 {
            return Err(FsError::READ_UNPERMITTED);
        }
        let mut f = self.file.lock().unwrap();
        let size = f.metadata()?.len();
        if offset > size {
            return Err(FsError::OUT_OF_RANGE);
        }
        let count = dest.len().min((size - offset) as usize);
        if count == 0 {
            return Ok(0);
        }
        f.seek(SeekFrom::Start(offset))?;
        loop {
            // FileStream retries interrupted native reads, but a successful
            // short read returns its actual count without filling the suffix.
            match f.read_into(dest.slice(..count)) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => return result.map_err(Into::into),
            }
        }
    }
    fn write(&self, offset: i64, src: &[u8], flush: bool) -> Result<()> {
        if src.is_empty() {
            return if flush { self.flush() } else { Ok(()) };
        }
        let offset = check_range(offset, src.len())?;
        if !self.mode.writable() {
            return Err(FsError::WRITE_UNPERMITTED);
        }
        let mut f = self.file.lock().unwrap();
        if offset + src.len() as u64 > f.metadata()?.len()
            && self.mode.0 & OpenMode::ALLOW_APPEND.0 == 0
        {
            return Err(FsError::APPEND_REQUIRED);
        }
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(src)?;
        if flush {
            f.flush()?
        }
        Ok(())
    }
    fn flush(&self) -> Result<()> {
        if self.mode.writable() {
            self.file.lock().unwrap().flush()?;
        }
        Ok(())
    }
    fn size(&self) -> Result<u64> {
        Ok(self.file.lock().unwrap().metadata()?.len())
    }
    fn set_size(&self, size: i64) -> Result<()> {
        if size < 0 {
            return Err(FsError::OUT_OF_RANGE);
        }
        if !self.mode.writable() {
            return Err(FsError::UNEXPECTED_LOCAL_FS);
        }
        self.file.lock().unwrap().set_len(size as u64)?;
        Ok(())
    }
}
#[cfg(unix)]
fn space(path: &Path) -> Result<(u64, u64)> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| FsError::INVALID_PATH)?;
    let mut out = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is NUL-terminated and `out` is a writable statvfs buffer.
    let rc = unsafe { libc::statvfs(path.as_ptr(), out.as_mut_ptr()) };
    if rc != 0 {
        let error = io::Error::last_os_error();
        return Err(
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) {
                FsError::DRIVE_NOT_FOUND
            } else {
                error.into()
            },
        );
    }
    // SAFETY: a successful statvfs initialized `out`.
    let out = unsafe { out.assume_init() };
    Ok((out.f_bavail * out.f_frsize, out.f_blocks * out.f_frsize))
}
#[cfg(windows)]
fn space(path: &Path) -> Result<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    // DriveInfo queries the Windows drive root, independent of the entry path.
    let drive: PathBuf = path.components().take(2).collect();
    let path: Vec<u16> = drive.as_os_str().encode_wide().chain(Some(0)).collect();
    let (mut free, mut total, mut all) = (0, 0, 0);
    // SAFETY: `path` is NUL-terminated and the output values are writable.
    if unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            path.as_ptr(),
            &mut free,
            &mut total,
            &mut all,
        )
    } == 0
    {
        return Err(io::Error::last_os_error().into());
    }
    Ok((free, total))
}

struct LocalDirectory {
    root: PathBuf,
    mode: DirectoryMode,
    iterator: Option<fs::ReadDir>,
}
impl DirectorySource for LocalDirectory {
    fn count(&self) -> Result<usize> {
        let mut count = 0;
        for e in fs::read_dir(&self.root)? {
            let (_, kind) = directory_metadata(&e?.path())?;
            if self.mode.accepts(kind) {
                count += 1;
            }
        }
        Ok(count)
    }
    fn read(&mut self, max: usize) -> Result<Vec<DirectoryEntry>> {
        let mut rows = Vec::new();
        self.read_with(max, &mut |row| {
            rows.push(row.clone());
            true
        })?;
        Ok(rows)
    }
    fn read_with(
        &mut self,
        max: usize,
        publish: &mut dyn FnMut(&DirectoryEntry) -> bool,
    ) -> Result<usize> {
        if max == 0 {
            return Ok(0);
        }
        if self.iterator.is_none() {
            self.iterator = Some(fs::read_dir(&self.root)?);
        }
        let mut count = 0;
        for e in self.iterator.as_mut().unwrap() {
            let e = e?;
            let (m, kind) = directory_metadata(&e.path())?;
            if self.mode.accepts(kind) {
                let row = DirectoryEntry {
                    name: e.file_name().to_string_lossy().as_bytes().to_vec(),
                    attributes: Some(directory_attributes(&m, kind)),
                    kind,
                    size: if kind == EntryType::File { m.len() } else { 0 },
                };
                count += 1;
                if !publish(&row) || count == max {
                    break;
                }
            }
        }
        Ok(count)
    }
}

fn directory_metadata(path: &Path) -> Result<(fs::Metadata, EntryType)> {
    // FileInfo.Length reports the link's own size. On Unix, its Directory
    // attribute follows a live target, while an unresolved link remains a file.
    let metadata = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    let is_directory = {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x10 != 0
    };
    #[cfg(not(windows))]
    let is_directory = metadata.is_dir()
        || (metadata.file_type().is_symlink()
            && fs::metadata(path).is_ok_and(|target| target.is_dir()));
    let kind = if is_directory {
        EntryType::Directory
    } else {
        EntryType::File
    };
    Ok((metadata, kind))
}

#[cfg(windows)]
fn directory_attributes(metadata: &fs::Metadata, _kind: EntryType) -> u8 {
    use std::os::windows::fs::MetadataExt;
    ((metadata.file_attributes() >> 4) & 3) as u8
}
#[cfg(not(windows))]
fn directory_attributes(_metadata: &fs::Metadata, kind: EntryType) -> u8 {
    u8::from(kind == EntryType::Directory)
}

#[cfg(test)]
mod host_path_tests {
    use super::host_paths_equal;
    use std::path::Path;
    #[test]
    fn parent_components_identify_the_same_host_file() {
        assert!(
            host_paths_equal(
                Path::new("/games/cart.xci"),
                Path::new("/games/staging/../cart.xci")
            )
            .unwrap()
        );
    }
    #[cfg(windows)]
    #[test]
    fn unicode_case_aliases_use_windows_ordinal_comparison() {
        assert!(
            host_paths_equal(
                Path::new("C:/Games/ZELDAÉ.xci"),
                Path::new("c:/games/zeldaé.XCI")
            )
            .unwrap()
        );
        assert!(
            !host_paths_equal(
                Path::new("C:/Games/zelda.xci"),
                Path::new("C:/Games/mario.xci")
            )
            .unwrap()
        );
    }
    #[cfg(not(windows))]
    #[test]
    fn unix_case_variants_remain_distinct() {
        assert!(
            !host_paths_equal(Path::new("/games/ZELDA.xci"), Path::new("/games/zelda.xci"))
                .unwrap()
        );
    }
}
