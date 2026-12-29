use crate::*;
use std::{
    fs::{self, File as StdFile, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Mutex,
};
#[derive(Clone, Copy, Debug)]
pub struct SaveOptions {
    pub journaling_supported: bool,
    pub multi_commit_supported: bool,
    pub journaling_enabled: bool,
}
impl Default for SaveOptions {
    fn default() -> Self {
        Self {
            journaling_supported: true,
            multi_commit_supported: true,
            journaling_enabled: true,
        }
    }
}
/// The complete 0x200-byte save extra-data record, including reserved bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraData(pub [u8; 512]);
impl Default for ExtraData {
    fn default() -> Self {
        Self([0; 512])
    }
}
impl ExtraData {
    pub fn data_size(&self) -> i64 {
        i64::from_le_bytes(self.0[0x58..0x60].try_into().unwrap())
    }
    pub fn set_data_size(&mut self, size: i64) {
        self.0[0x58..0x60].copy_from_slice(&size.to_le_bytes())
    }
    pub fn owner_id(&self) -> u64 {
        u64::from_le_bytes(self.0[0x40..0x48].try_into().unwrap())
    }
    pub fn timestamp(&self) -> i64 {
        i64::from_le_bytes(self.0[0x48..0x50].try_into().unwrap())
    }
    pub fn commit_id(&self) -> i64 {
        i64::from_le_bytes(self.0[0x68..0x70].try_into().unwrap())
    }
    pub fn journal_size(&self) -> i64 {
        i64::from_le_bytes(self.0[0x60..0x68].try_into().unwrap())
    }
    pub fn set_journal_size(&mut self, size: i64) {
        self.0[0x60..0x68].copy_from_slice(&size.to_le_bytes())
    }
    pub fn apply_mask(&mut self, value: &Self, mask: &Self) {
        for i in 0..512 {
            self.0[i] = (self.0[i] & !mask.0[i]) | (value.0[i] & mask.0[i]);
        }
    }
    pub fn masked(&self, mask: &Self) -> Self {
        let mut out = Self::default();
        for i in 0..512 {
            out.0[i] = self.0[i] & mask.0[i];
        }
        out
    }
}
pub type SaveClock = Arc<dyn Fn() -> Option<i64> + Send + Sync>;
struct SaveState {
    clock: Option<SaveClock>,
    root: PathBuf,
    view: Arc<HostFileSystem>,
    _lock: StdFile,
    mutex: Mutex<usize>,
    options: SaveOptions,
}
pub(crate) struct WeakSave {
    state: std::sync::Weak<SaveState>,
}
impl WeakSave {
    pub(crate) fn upgrade(&self) -> Option<DirectorySave> {
        Some(DirectorySave {
            state: self.state.upgrade()?,
        })
    }
}

#[derive(Clone)]
pub struct DirectorySave {
    state: Arc<SaveState>,
}
impl DirectorySave {
    pub(crate) fn downgrade(&self) -> WeakSave {
        WeakSave {
            state: Arc::downgrade(&self.state),
        }
    }
    pub fn open(root: impl AsRef<Path>, options: SaveOptions) -> Result<Self> {
        Self::open_impl(root, options, None)
    }
    pub fn open_with_clock(
        root: impl AsRef<Path>,
        options: SaveOptions,
        clock: SaveClock,
    ) -> Result<Self> {
        Self::open_impl(root, options, Some(clock))
    }
    fn open_impl(
        root: impl AsRef<Path>,
        options: SaveOptions,
        clock: Option<SaveClock>,
    ) -> Result<Self> {
        let root = HostFileSystem::open(root, false)?.root().to_owned();
        let mut options_lock = OpenOptions::new();
        options_lock
            .read(true)
            .write(true)
            .create(true)
            .truncate(false);
        // `.lock` is opened sharing read access only. Windows then excludes
        // another writer; Linux permits it. Arc ownership retains the descriptor.
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options_lock.share_mode(1);
        }
        let lock = options_lock.open(root.join(".lock"))?;
        initialize(&root, options)?;
        let view = Arc::new(HostFileSystem::open(
            root.join(
                if options.journaling_supported && !options.journaling_enabled {
                    "0"
                } else {
                    "1"
                },
            ),
            false,
        )?);
        Ok(Self {
            state: Arc::new(SaveState {
                clock,
                root,
                view,
                _lock: lock,
                mutex: Mutex::new(0),
                options,
            }),
        })
    }
    pub fn root(&self) -> &Path {
        &self.state.root
    }
    fn extra_path(&self) -> PathBuf {
        self.state.root.join(
            if self.state.options.journaling_supported && !self.state.options.journaling_enabled {
                "ExtraData0"
            } else {
                "ExtraData1"
            },
        )
    }
    pub fn read_extra_data(&self) -> Result<ExtraData> {
        let _guard = self.state.mutex.lock().unwrap();
        let mut data = ExtraData::default();
        StdFile::open(self.extra_path())?.read_exact(&mut data.0)?;
        Ok(data)
    }
    pub fn write_extra_data(&self, data: &ExtraData) -> Result<()> {
        let _guard = self.state.mutex.lock().unwrap();
        write_extra(&self.extra_path(), data)
    }
    /// The caller supplies the timestamp/random commit ID policy. With no updater,
    /// this matches DirectorySaveDataFileSystem initialized without a clock getter.
    pub fn commit_with_extra(
        &self,
        update: impl FnOnce(&mut ExtraData) -> Result<()>,
    ) -> Result<()> {
        let guard = self.state.mutex.lock().unwrap();
        let o = self.state.options;
        if !o.journaling_supported || !o.journaling_enabled {
            return Ok(());
        }
        if *guard != 0 {
            return Err(FsError::WRITABLE_FILE_OPEN);
        }
        let root = &self.state.root;
        retry(|| rename_no_replace(&root.join("0"), &root.join("_")).map_err(Into::into))?;
        let mut extra = ExtraData::default();
        StdFile::open(self.extra_path())?.read_exact(&mut extra.0)?;
        update(&mut extra)?;
        write_extra(&self.extra_path(), &extra)?;
        retry(|| {
            rename_no_replace(&root.join("ExtraData0"), &root.join("ExtraData_"))
                .map_err(Into::into)
        })?;
        retry(|| copy_extra(&root.join("ExtraData_"), &root.join("ExtraData1")))?;
        retry(|| fs::rename(root.join("ExtraData_"), root.join("ExtraData0")).map_err(Into::into))?;
        retry(|| sync_directory(&root.join("_"), &root.join("1")))?;
        retry(|| fs::rename(root.join("_"), root.join("0")).map_err(Into::into))?;
        Ok(())
    }
}
impl FileSystem for DirectorySave {
    fn free_space(&self, p: &str) -> Result<u64> {
        Ok(self.space(p)?.0)
    }
    fn total_space(&self, p: &str) -> Result<u64> {
        Ok(self.space(p)?.1)
    }
    fn space(&self, _p: &str) -> Result<(u64, u64)> {
        self.state.view.space("/")
    }
    fn attributes(&self) -> Result<FileSystemAttributes> {
        self.state.view.attributes()
    }

    fn entry_type(&self, p: &str) -> Result<EntryType> {
        let _g = self.state.mutex.lock().unwrap();
        self.state.view.entry_type(p)
    }
    fn open_file(&self, p: &str, m: OpenMode) -> Result<Arc<dyn File>> {
        let mut count = self.state.mutex.lock().unwrap();
        let f = self.state.view.open_file(p, m)?;
        if m.writable() {
            *count += 1;
        }
        Ok(Arc::new(SaveFile {
            file: f,
            state: self.state.clone(),
            writable: m.writable(),
        }))
    }
    fn open_directory(&self, p: &str, m: DirectoryMode) -> Result<Directory> {
        let _g = self.state.mutex.lock().unwrap();
        let mut d = self.state.view.open_directory(p, m)?;
        d.retain(Arc::new(self.clone()));
        Ok(d)
    }
    fn create_file(&self, p: &str, s: i64) -> Result<()> {
        let _g = self.state.mutex.lock().unwrap();
        self.state.view.create_file(p, s)
    }
    fn create_directory(&self, p: &str) -> Result<()> {
        let _g = self.state.mutex.lock().unwrap();
        self.state.view.create_directory(p)
    }
    fn delete_file(&self, p: &str) -> Result<()> {
        let _g = self.state.mutex.lock().unwrap();
        self.state.view.delete_file(p)
    }
    fn delete_directory(&self, p: &str, r: bool) -> Result<()> {
        let _g = self.state.mutex.lock().unwrap();
        self.state.view.delete_directory(p, r)
    }
    fn clean_directory(&self, p: &str) -> Result<()> {
        let _g = self.state.mutex.lock().unwrap();
        self.state.view.clean_directory(p)
    }
    fn rename(&self, a: &str, b: &str, d: bool) -> Result<()> {
        let _g = self.state.mutex.lock().unwrap();
        self.state.view.rename(a, b, d)
    }
    fn commit(&self) -> Result<()> {
        self.commit_with_extra(|extra| {
            if let Some(clock) = &self.state.clock {
                update_commit_metadata(extra, clock)?;
            }
            Ok(())
        })
    }
    fn commit_provisionally(&self, _counter: i64) -> Result<()> {
        if self.state.options.multi_commit_supported {
            Ok(())
        } else {
            Err(FsError::fs(6384))
        }
    }
    fn rollback(&self) -> Result<()> {
        let _g = self.state.mutex.lock().unwrap();
        if self.state.options.journaling_supported {
            initialize(&self.state.root, self.state.options)?;
        }
        Ok(())
    }
}
struct SaveFile {
    file: Arc<dyn File>,
    state: Arc<SaveState>,
    writable: bool,
}
impl Drop for SaveFile {
    fn drop(&mut self) {
        if self.writable {
            *self.state.mutex.lock().unwrap() -= 1;
        }
    }
}
impl File for SaveFile {
    fn read_into(&self, o: i64, d: ReadBuffer<'_>) -> Result<usize> {
        self.file.read_into(o, d)
    }

    fn read(&self, o: i64, d: &mut [u8]) -> Result<usize> {
        self.file.read(o, d)
    }
    fn write(&self, o: i64, s: &[u8], f: bool) -> Result<()> {
        self.file.write(o, s, f)
    }
    fn flush(&self) -> Result<()> {
        self.file.flush()
    }
    fn size(&self) -> Result<u64> {
        self.file.size()
    }
    fn set_size(&self, s: i64) -> Result<()> {
        self.file.set_size(s)
    }
}
fn initialize(root: &Path, o: SaveOptions) -> Result<()> {
    let working = root.join("1");
    let committed = root.join("0");
    let syncing = root.join("_");
    if !working.exists() {
        fs::create_dir(&working)?;
        if o.journaling_supported && !committed.exists() {
            fs::create_dir(&committed)?;
        }
    }
    if o.journaling_supported {
        if committed.exists() {
            if o.journaling_enabled {
                sync_directory(&working, &committed)?;
            }
        } else {
            sync_directory(&syncing, &working)?;
            fs::rename(&syncing, &committed)?;
        }
    }
    let working = root.join("ExtraData1");
    let committed = root.join("ExtraData0");
    let syncing = root.join("ExtraData_");
    if !working.exists() {
        write_extra(&working, &ExtraData::default())?;
        if o.journaling_supported && !committed.exists() {
            if syncing.exists() {
                fs::rename(&syncing, &committed)?;
            } else {
                write_extra(&committed, &ExtraData::default())?;
            }
        }
    } else {
        OpenOptions::new()
            .write(true)
            .open(&working)?
            .set_len(512)?;
    }
    if o.journaling_supported {
        if committed.exists() {
            OpenOptions::new()
                .write(true)
                .open(&committed)?
                .set_len(512)?;
            if o.journaling_enabled {
                copy_extra(&working, &committed)?;
            }
        } else {
            if !syncing.exists() {
                write_extra(&syncing, &ExtraData::default())?;
            }
            copy_extra(&syncing, &working)?;
            fs::rename(&syncing, &committed)?;
        }
    }
    Ok(())
}
fn write_extra(path: &Path, data: &ExtraData) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    f.write_all(&data.0)?;
    f.flush()?;
    Ok(())
}
fn copy_extra(dest: &Path, source: &Path) -> Result<()> {
    let mut extra = ExtraData::default();
    StdFile::open(source)?.read_exact(&mut extra.0)?;
    write_extra(dest, &extra)
}
fn sync_directory(dest: &Path, source: &Path) -> Result<()> {
    match fs::remove_dir_all(dest) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    fs::create_dir(dest)?;
    copy_directory(dest, source)
}
fn copy_directory(dest: &Path, source: &Path) -> Result<()> {
    for e in fs::read_dir(source)? {
        let e = e?;
        let out = dest.join(e.file_name());
        if fs::metadata(e.path())?.is_dir() {
            fs::create_dir(&out)?;
            copy_directory(&out, &e.path())?;
        } else {
            fs::copy(e.path(), &out)?;
        }
    }
    Ok(())
}
fn retry(mut action: impl FnMut() -> Result<()>) -> Result<()> {
    for _ in 0..10 {
        match action() {
            Err(e) if e == FsError::TARGET_LOCKED => {
                std::thread::sleep(std::time::Duration::from_millis(100))
            }
            result => return result,
        }
    }
    action()
}

pub(crate) fn update_commit_metadata(extra: &mut ExtraData, clock: &SaveClock) -> Result<()> {
    if let Some(time) = clock() {
        extra.0[0x48..0x50].copy_from_slice(&time.to_le_bytes());
    }
    let old = extra.commit_id();
    loop {
        let mut bytes = [0; 8];
        getrandom::getrandom(&mut bytes).map_err(|_| FsError::UNEXPECTED_LOCAL_FS)?;
        let next = i64::from_le_bytes(bytes);
        if next != 0 && next != old {
            extra.0[0x68..0x70].copy_from_slice(&bytes);
            return Ok(());
        }
    }
}

fn rename_no_replace(source: &Path, destination: &Path) -> io::Result<()> {
    if destination.exists() {
        return Err(io::Error::from(io::ErrorKind::AlreadyExists));
    }
    fs::rename(source, destination)
}
