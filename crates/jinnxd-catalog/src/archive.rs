use crate::{CatalogError, Result};
use jinnxd_content::{
    keys::KeySet,
    nca::{
        IntegrityPolicy, NcaArchive, NcaEncoding, NcaEncryptionType, NcaLimits, NcaSectionFormat,
        NcaSectionKeys, NcaSectionRole,
    },
    partition::{PartitionArchive, PartitionLimits},
    read_into::{ReadBuffer, ReadInto},
    romfs::{RomFsArchive, RomFsLimits},
    ticket::Ticket,
    xci::{XciArchive, XciPartition},
};
use jinnxd_filesystem::{
    DirectoryMode, File, FileSystem, OpenMode, PartitionFileSystem, RomFileSystem,
};
use std::{
    fs,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
    sync::{Arc, Mutex},
};

pub(crate) trait ContentReader: ReadInto + Seek + Send {}
impl<T: ReadInto + Seek + Send> ContentReader for T {}
pub(crate) type Reader = Box<dyn ContentReader>;
pub(crate) type Nca = NcaArchive<Reader>;
pub(crate) const PARTITION_LIMITS: PartitionLimits = PartitionLimits {
    max_metadata_bytes: 16 << 20,
    max_entries: 65536,
};
const ROMFS_LIMITS: RomFsLimits = RomFsLimits {
    max_metadata_bytes: 64 << 20,
    max_entries: 1 << 20,
};

/// A file handle with an independent cursor. The handle retains its archive or
/// host filesystem; a mount table or selector can be dropped after opening it.
pub(crate) struct FileReader {
    file: Arc<dyn File>,
    position: u64,
}
impl FileReader {
    pub(crate) fn new(file: Arc<dyn File>) -> Self {
        Self { file, position: 0 }
    }
}
impl Read for FileReader {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let count = self
            .file
            .read(
                i64::try_from(self.position).map_err(io::Error::other)?,
                destination,
            )
            .map_err(io::Error::other)?;
        self.position += count as u64;
        Ok(count)
    }
}
impl ReadInto for FileReader {
    fn read_into(&mut self, destination: ReadBuffer<'_>) -> io::Result<usize> {
        let count = self
            .file
            .read_into(
                i64::try_from(self.position).map_err(io::Error::other)?,
                destination,
            )
            .map_err(io::Error::other)?;
        self.position += count as u64;
        Ok(count)
    }
}
impl Seek for FileReader {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.position = seek_position(
            self.position,
            self.file.size().map_err(io::Error::other)?,
            from,
        )?;
        Ok(self.position)
    }
}
fn seek_position(position: u64, size: u64, from: SeekFrom) -> io::Result<u64> {
    let next = match from {
        SeekFrom::Start(n) => Some(n),
        SeekFrom::Current(n) => position.checked_add_signed(n),
        SeekFrom::End(n) => size.checked_add_signed(n),
    }
    .filter(|p| *p <= i64::MAX as u64)
    .ok_or(io::ErrorKind::InvalidInput)?;
    Ok(next)
}
struct CardPartitionReader {
    card: Arc<Mutex<XciArchive<Reader>>>,
    index: usize,
    size: u64,
    position: u64,
}
impl Read for CardPartitionReader {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        let count = self
            .card
            .lock()
            .unwrap()
            .root()
            .read(self.index, self.position, destination)
            .map_err(io::Error::other)?;
        self.position += count as u64;
        Ok(count)
    }
}
impl ReadInto for CardPartitionReader {
    fn read_into(&mut self, destination: ReadBuffer<'_>) -> io::Result<usize> {
        let count = self
            .card
            .lock()
            .unwrap()
            .root()
            .read_into(self.index, self.position, destination)
            .map_err(io::Error::other)?;
        self.position += count as u64;
        Ok(count)
    }
}
impl Seek for CardPartitionReader {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.position = seek_position(self.position, self.size, from)?;
        Ok(self.position)
    }
}
pub(crate) fn open_card_partition(
    path: &Path,
    partition: XciPartition,
) -> Result<Arc<dyn FileSystem>> {
    let source: Reader = Box::new(fs::File::open(path)?);
    let mut card = XciArchive::open(source, PARTITION_LIMITS)?;
    if !card.has_partition(partition) {
        return Err(CatalogError::InvalidFirmware(
            "requested XCI partition not found",
        ));
    }
    let name = match partition {
        XciPartition::Secure => b"secure".as_slice(),
        XciPartition::Update => b"update",
        XciPartition::Normal => b"normal",
        XciPartition::Logo => b"logo",
    };
    let entry = card.root().entries().find(|e| e.name == name).unwrap();
    let (index, size) = (entry.index, entry.size);
    let reader: Reader = Box::new(CardPartitionReader {
        card: Arc::new(Mutex::new(card)),
        index,
        size,
        position: 0,
    });
    let archive = PartitionArchive::open(reader, PARTITION_LIMITS)?;
    if archive.format() != jinnxd_content::partition::PartitionFormat::Hfs0 {
        return Err(CatalogError::UnsupportedInput);
    }
    Ok(Arc::new(PartitionFileSystem::new(archive)))
}
/// The format of a content file, from its extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentFormat {
    Package(PackageFormat),
    Nca,
    /// A plaintext package of executable and filesystem trees.
    Nup,
    Nro,
    Nso,
}
impl ContentFormat {
    /// None for a file jinnxd does not load.
    pub fn of(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match extension.as_str() {
            "nsp" => Self::Package(PackageFormat::Nsp),
            "pfs0" => Self::Package(PackageFormat::Pfs0),
            "xci" => Self::Package(PackageFormat::Xci),
            "nsz" => Self::Package(PackageFormat::Nsz),
            "xcz" => Self::Package(PackageFormat::Xcz),
            "nca" => Self::Nca,
            "nup" => Self::Nup,
            "nro" => Self::Nro,
            "nso" => Self::Nso,
            _ => return None,
        })
    }
}
/// The container format of a package file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageFormat {
    Nsp,
    /// A bare partition, without the content metadata an NSP carries.
    Pfs0,
    /// A game card image, read through its secure partition.
    Xci,
    /// An NSP whose large NCAs are stored as NCZ.
    Nsz,
    /// An XCI whose large NCAs are stored as NCZ.
    Xcz,
}
impl PackageFormat {
    pub fn of(path: &Path) -> Option<Self> {
        match ContentFormat::of(path)? {
            ContentFormat::Package(format) => Some(format),
            _ => None,
        }
    }
    pub fn is_card(self) -> bool {
        matches!(self, Self::Xci | Self::Xcz)
    }
    pub fn is_compressed(self) -> bool {
        matches!(self, Self::Nsz | Self::Xcz)
    }
}
/// Opens a package's file list. An NSZ or XCZ lists its NCZ entries as they
/// are stored; `ContentLoader` shows them as NCAs.
pub fn open_package(path: &Path) -> Result<Arc<dyn FileSystem>> {
    if PackageFormat::of(path).is_some_and(PackageFormat::is_card) {
        open_card_partition(path, XciPartition::Secure)
    } else {
        let reader: Reader = Box::new(fs::File::open(path)?);
        Ok(Arc::new(PartitionFileSystem::new(PartitionArchive::open(
            reader,
            PARTITION_LIMITS,
        )?)))
    }
}
pub(crate) fn entries(fs: &dyn FileSystem) -> Result<Vec<String>> {
    let mut directory = fs.open_directory("/", DirectoryMode::ALL)?;
    let mut entries = Vec::new();
    loop {
        let batch = directory.read(128)?;
        if batch.is_empty() {
            break;
        }
        for entry in batch {
            entries
                .push(String::from_utf8(entry.name).map_err(|_| CatalogError::UnsupportedInput)?);
        }
    }
    Ok(entries)
}
pub(crate) fn read_file(fs: &dyn FileSystem, path: &str, limit: usize) -> Result<Vec<u8>> {
    let file = fs.open_file(path, OpenMode::READ)?;
    read_handle(file, limit)
}
pub(crate) fn read_handle(file: Arc<dyn File>, limit: usize) -> Result<Vec<u8>> {
    let size = usize::try_from(file.size()?).map_err(|_| CatalogError::ResourceLimit)?;
    if size > limit {
        return Err(CatalogError::ResourceLimit);
    }
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| CatalogError::ResourceLimit)?;
    data.resize(size, 0);
    let mut reader = FileReader::new(file);
    reader.read_exact(&mut data)?;
    Ok(data)
}
pub(crate) fn open_nca(
    fs: &dyn FileSystem,
    path: &str,
    keys: &KeySet,
    encoding: NcaEncoding,
    limits: NcaLimits,
) -> Result<Nca> {
    let reader: Reader = Box::new(FileReader::new(fs.open_file(path, OpenMode::READ)?));
    open_nca_reader(reader, keys, encoding, limits)
}
pub(crate) fn open_nca_reader(
    reader: Reader,
    keys: &KeySet,
    encoding: NcaEncoding,
    limits: NcaLimits,
) -> Result<Nca> {
    Ok(NcaArchive::open(
        reader,
        encoding,
        keys.key("header_key"),
        limits,
    )?)
}
pub(crate) fn section_keys<'a>(
    nca: &Nca,
    index: usize,
    keys: &'a KeySet,
    encoding: NcaEncoding,
) -> Result<NcaSectionKeys<'a>> {
    if encoding == NcaEncoding::Decrypted
        || nca
            .sections()
            .nth(index)
            .is_some_and(|s| s.encryption == NcaEncryptionType::None)
    {
        Ok(NcaSectionKeys::None)
    } else {
        Ok(keys.section_keys(nca.info())?)
    }
}
pub(crate) fn section_fs(
    nca: &Nca,
    index: usize,
    keys: &KeySet,
    encoding: NcaEncoding,
    integrity: IntegrityPolicy,
) -> Result<Arc<dyn FileSystem>> {
    let section = nca.open_section(index, section_keys(nca, index, keys, encoding)?, integrity)?;
    match section.format() {
        NcaSectionFormat::Pfs0 => Ok(Arc::new(PartitionFileSystem::new(PartitionArchive::open(
            section,
            PARTITION_LIMITS,
        )?))),
        NcaSectionFormat::RomFs => Ok(Arc::new(RomFileSystem::new(RomFsArchive::open(
            section,
            ROMFS_LIMITS,
        )?))),
    }
}
pub(crate) fn data_fs(
    nca: &Nca,
    keys: &KeySet,
    encoding: NcaEncoding,
    integrity: IntegrityPolicy,
) -> Result<Arc<dyn FileSystem>> {
    let index = nca
        .section_index(NcaSectionRole::Data)
        .ok_or(CatalogError::InvalidFirmware("NCA has no data section"))?;
    section_fs(nca, index, keys, encoding, integrity)
}
pub fn import_tickets(fs: &dyn FileSystem, keys: &mut KeySet) -> Result<()> {
    for name in entries(fs)?.into_iter().filter(|n| n.ends_with(".tik")) {
        let Ok(file) = fs.open_file(&format!("/{name}"), OpenMode::READ) else {
            continue;
        };
        let mut bytes = [0; 0x2c0];
        if file.read(0, &mut bytes).is_ok_and(|n| n == bytes.len()) {
            let ticket = Ticket::parse(&bytes)?;
            if let Some(key) = ticket.title_key(keys) {
                keys.add_title_key(ticket.rights_id(), *key)?;
            }
        }
    }
    Ok(())
}
pub(crate) fn hex(id: &[u8]) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(id.len() * 2);
    for byte in id {
        write!(&mut result, "{byte:02x}").unwrap();
    }
    result
}
