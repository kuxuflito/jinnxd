use crate::{
    CatalogError, Result,
    archive::{self, FileReader, Reader},
};
use jinnxd_filesystem::{DirectoryMode, EntryType, FileSystem, HostFileSystem, OpenMode};
use std::{
    collections::BTreeSet,
    fs,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) enum FirmwarePackage {
    FileSystem(Arc<dyn FileSystem>),
    Zip(zip::ZipArchive<fs::File>),
}
impl FirmwarePackage {
    pub(crate) fn open(source: &Path) -> Result<Self> {
        if source.is_dir() {
            return Ok(Self::FileSystem(Arc::new(HostFileSystem::open(
                source, false,
            )?)));
        }
        let file = fs::File::open(source)?;
        match source.extension().and_then(|s| s.to_str()) {
            Some("zip") => Ok(Self::Zip(open_zip(file)?)),
            Some("xci") => Ok(Self::FileSystem(archive::open_card_partition(
                source,
                jinnxd_content::xci::XciPartition::Update,
            )?)),
            _ => Err(CatalogError::InvalidFirmware(
                "input is not a firmware package",
            )),
        }
    }
    pub(crate) fn is_zip(&self) -> bool {
        matches!(self, Self::Zip(_))
    }
    pub(crate) fn entries(&mut self) -> Result<Vec<String>> {
        match self {
            Self::FileSystem(fs) => {
                let mut paths = Vec::new();
                directory_archives(fs.as_ref(), "/", &mut paths)?;
                Ok(paths)
            }
            Self::Zip(zip) => {
                let mut results = Vec::new();
                for i in 0..zip.len() {
                    let entry = zip.by_index(i)?;
                    let name = entry.name()?;
                    if name.ends_with(".nca") || name.ends_with(".nca/00") {
                        results.push(name.into_owned())
                    }
                }
                Ok(results)
            }
        }
    }
    pub(crate) fn reader(&mut self, path: &str, scratch: &Path, limit: usize) -> Result<Reader> {
        match self {
            Self::FileSystem(fs) => {
                let fragment = format!("{path}/00");
                let actual = if fs.entry_type(&fragment).is_ok() {
                    &fragment
                } else {
                    path
                };
                Ok(Box::new(FileReader::new(
                    fs.open_file(actual, OpenMode::READ)?,
                )))
            }
            Self::Zip(zip) => {
                let index = zip
                    .index_for_name(path)
                    .ok_or(zip::result::ZipError::FileNotFound)?;
                // ZipArchiveEntry's Deflate stream does not enforce the ZIP CRC.
                // Firmware verification compares the raw NCA's CNMT SHA-256 instead.
                let mut entry = zip.by_index_with_options(
                    index,
                    zip::ZipReadOptions::default().ignore_crc32(true),
                )?;
                if entry.size() > limit as u64 {
                    return Err(CatalogError::ResourceLimit);
                }
                let mut spool = Spool::create(scratch)?;
                let count = io::copy(
                    &mut (&mut entry).take(limit as u64 + 1),
                    spool.file.as_mut().unwrap(),
                )?;
                if count > limit as u64 {
                    return Err(CatalogError::ResourceLimit);
                }
                spool.seek(SeekFrom::Start(0))?;
                Ok(Box::new(spool))
            }
        }
    }
}
fn directory_archives(fs: &dyn FileSystem, path: &str, output: &mut Vec<String>) -> Result<()> {
    let mut directory = fs.open_directory(path, DirectoryMode::ALL)?;
    loop {
        let entries = directory.read(128)?;
        if entries.is_empty() {
            break;
        }
        for entry in entries {
            let name = String::from_utf8(entry.name).map_err(|_| CatalogError::UnsupportedInput)?;
            let full_path = format!(
                "{}{name}",
                if path == "/" {
                    path.to_owned()
                } else {
                    format!("{path}/")
                }
            );
            // A directory named `*.nca` is a split archive: it is yielded
            // itself before recursing, so reader() opens its /00 fragment by
            // the directory's path.
            if name.ends_with(".nca") {
                output.push(full_path.clone());
            }
            if entry.kind == EntryType::Directory {
                directory_archives(fs, &full_path, output)?;
            }
        }
    }
    Ok(())
}
static NEXT: AtomicU64 = AtomicU64::new(0);
const MAX_ZIP_ENTRIES: usize = 65536;
const MAX_ZIP_DIRECTORY_BYTES: u64 = 16 << 20;
fn open_zip(file: fs::File) -> Result<zip::ZipArchive<fs::File>> {
    let mut directory = file.try_clone()?;
    let zip = zip::ZipArchive::new(file)?;
    let start = zip.central_directory_start();
    if zip.len() > MAX_ZIP_ENTRIES
        || directory.metadata()?.len().saturating_sub(start) > MAX_ZIP_DIRECTORY_BYTES
    {
        return Err(CatalogError::ResourceLimit);
    }
    if zip.is_empty() {
        return Ok(zip);
    }
    // ZipArchive's name map replaces duplicates. Its stream metadata visitor
    // retains every central-directory entry, so reject that unsupported input.
    // Both readers share a cursor; subsequent archive entry reads seek explicitly.
    directory.seek(SeekFrom::Start(start))?;
    let mut visitor = ZipNames::default();
    zip::unstable::stream::ZipStreamReader::new(directory).visit(&mut visitor)?;
    if visitor.count > MAX_ZIP_ENTRIES {
        return Err(CatalogError::ResourceLimit);
    }
    if visitor.duplicate {
        return Err(CatalogError::InvalidFirmware(
            "duplicate ZIP entry names are unsupported",
        ));
    }
    Ok(zip)
}
#[derive(Default)]
struct ZipNames {
    names: BTreeSet<Vec<u8>>,
    count: usize,
    duplicate: bool,
}
impl zip::unstable::stream::ZipStreamVisitor for ZipNames {
    fn visit_file<R: Read>(
        &mut self,
        _: &mut zip::read::ZipFile<'_, R>,
    ) -> zip::result::ZipResult<()> {
        Err(zip::result::ZipError::InvalidArchive(
            "expected the ZIP central directory".into(),
        ))
    }
    fn visit_additional_metadata(
        &mut self,
        metadata: &zip::read::ZipFileEntry<'_>,
    ) -> zip::result::ZipResult<()> {
        self.count += 1;
        if self.count > MAX_ZIP_ENTRIES {
            return Err(zip::result::ZipError::InvalidArchive(
                "ZIP entry limit exceeded".into(),
            ));
        }
        if !self.names.insert(metadata.name_raw().to_vec()) {
            self.duplicate = true;
        }
        Ok(())
    }
}
struct Spool {
    file: Option<fs::File>,
    path: PathBuf,
}
impl Spool {
    fn create(directory: &Path) -> io::Result<Self> {
        fs::create_dir_all(directory)?;
        loop {
            let path = directory.join(format!(
                "firmware-{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => {
                    return Ok(Self {
                        file: Some(file),
                        path,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }
}
impl Read for Spool {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        self.file.as_mut().unwrap().read(b)
    }
}
impl jinnxd_content::read_into::ReadInto for Spool {
    fn read_into(
        &mut self,
        destination: jinnxd_content::read_into::ReadBuffer<'_>,
    ) -> io::Result<usize> {
        self.file.as_mut().unwrap().read_into(destination)
    }
}
impl Seek for Spool {
    fn seek(&mut self, s: SeekFrom) -> io::Result<u64> {
        self.file.as_mut().unwrap().seek(s)
    }
}
impl Drop for Spool {
    fn drop(&mut self) {
        drop(self.file.take());
        // A scratch spool owns no installed content; cleanup cannot fail Drop.
        drop(fs::remove_file(&self.path));
    }
}
pub(crate) fn copy_reader(mut reader: Reader, path: &Path, overwrite: bool) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(overwrite)
        .truncate(overwrite)
        .create_new(!overwrite)
        .open(path)?;
    io::copy(&mut reader, &mut file)?;
    file.flush()?;
    Ok(())
}
