//! Constructs read-only RomFS storage while retaining file sources for demand reads.
use crate::{FsError, ReadBuffer, ReadInto, Storage, StorageReader, StreamStorage};
use jinnxd_content::romfs::{RomFsArchive, RomFsEntryId};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, File},
    io::{self, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

const FILE_ALIGNMENT: u64 = 0x10;
const HEADER_SIZE: u64 = 0x50;
const HEADER_WITH_PADDING_SIZE: u64 = 0x200;
const EMPTY: u32 = u32::MAX;
/// Bound open descriptors for loose RomFS trees so large extracted dumps never exhaust `RLIMIT_NOFILE`.
const MAX_OPEN_HOST_FILES: usize = 32;

/// Where a file's bytes come from.
enum Source {
    /// A loose host file, opened via `LayeredRomFs`'s bounded handle pool.
    Host(PathBuf),
    /// A file of a RomFS image: the base RomFS or a `romfs.bin` container.
    Archive(Arc<Mutex<RomFsArchive<StorageReader>>>, RomFsEntryId),
    File(Arc<dyn crate::File>),
    /// File bytes built at layout time, such as a patched game file.
    Bytes(Vec<u8>),
}

struct Directory {
    offset: u32,
    parent: u32,
    name: Vec<u8>,
    sibling: u32,
    child_directory: u32,
    child_file: u32,
    last_directory: Option<usize>,
    last_file: Option<usize>,
}

struct FileRecord {
    offset: u32,
    parent: u32,
    name: Vec<u8>,
    sibling: u32,
    data_offset: u64,
    size: u64,
}

/// Builds a RomFS image: entries in creation order, children appended to their
/// parent's chains, data aligned to 16 bytes.
#[derive(Default)]
pub struct RomFsBuilder {
    directories: Vec<Directory>,
    directory_index: HashMap<(u32, Vec<u8>), usize>,
    directory_bytes: u32,
    files: Vec<FileRecord>,
    file_bytes: u32,
    data: Vec<(u64, u64, Source)>,
    data_end: u64,
}

impl std::fmt::Debug for RomFsBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RomFsBuilder")
            .field("directories", &self.directories.len())
            .field("files", &self.files.len())
            .field("data_bytes", &self.data_end)
            .finish_non_exhaustive()
    }
}

fn entry_size(header: u32, name: &[u8]) -> u32 {
    (header + name.len() as u32).next_multiple_of(4)
}

impl RomFsBuilder {
    /// Adds a loose file whose host handle is opened on its first read.
    ///
    /// Paths use absolute guest names and must not duplicate an existing file.
    /// # Errors
    /// Returns an error if the table or storage size exceeds its limit.
    pub fn add_host_file(&mut self, path: &str, size: u64, host: PathBuf) -> crate::Result<()> {
        self.insert_file(path, size, Source::Host(host))
    }
    /// Retains an existing RomFS archive and reads a file on demand.
    ///
    /// The caller supplies a valid file ID and its size from the same archive.
    /// # Errors
    /// Returns an error if the table or storage size exceeds its limit.
    pub fn add_archive_file(
        &mut self,
        path: &str,
        size: u64,
        archive: Arc<Mutex<RomFsArchive<StorageReader>>>,
        id: RomFsEntryId,
    ) -> crate::Result<()> {
        self.insert_file(path, size, Source::Archive(archive, id))
    }
    /// Retains a read-only file handle without materializing its contents.
    ///
    /// # Errors
    /// Returns file-size errors and rejects metadata or storage beyond its limit.
    pub fn add_file(&mut self, path: &str, file: Arc<dyn crate::File>) -> crate::Result<()> {
        self.insert_file(path, file.size()?, Source::File(file))
    }
    /// Adds a file whose bytes the storage holds in memory.
    ///
    /// # Errors
    /// Returns an error if the table or storage size exceeds its limit.
    pub fn add_bytes_file(&mut self, path: &str, bytes: Vec<u8>) -> crate::Result<()> {
        self.insert_file(path, bytes.len() as u64, Source::Bytes(bytes))
    }
    /// Preserves empty directories in a source tree.
    ///
    /// # Errors
    /// Returns an error if the metadata exceeds the table limit.
    pub fn add_directory(&mut self, path: &str) -> crate::Result<()> {
        self.check_growth(path, 0)?;
        let mut parent = self.directory(0, b"");
        for name in path.split('/').filter(|part| !part.is_empty()) {
            parent = self.directory(parent, name.as_bytes());
        }
        Ok(())
    }

    fn check_growth(&self, path: &str, size: u64) -> crate::Result<()> {
        const MAX_TABLE_BYTES: u64 = 64 << 20;
        let growth = path.len() as u64 * 32 + 64;
        if self.directory_bytes as u64 + self.file_bytes as u64 + growth > MAX_TABLE_BYTES
            || self
                .data_end
                .checked_add(size)
                .and_then(|n| {
                    n.checked_add(MAX_TABLE_BYTES + FILE_ALIGNMENT + HEADER_WITH_PADDING_SIZE)
                })
                .is_none_or(|n| n > i64::MAX as u64)
        {
            return Err(FsError::OUT_OF_RANGE);
        }
        Ok(())
    }

    fn directory(&mut self, parent: usize, name: &[u8]) -> usize {
        if self.directories.is_empty() {
            self.directories.push(Directory {
                offset: 0,
                parent: 0,
                name: Vec::new(),
                sibling: EMPTY,
                child_directory: EMPTY,
                child_file: EMPTY,
                last_directory: None,
                last_file: None,
            });
            self.directory_index.insert((0, Vec::new()), 0);
            self.directory_bytes = entry_size(24, &[]);
        }
        let parent_offset = self.directories[parent].offset;
        if let Some(&index) = self.directory_index.get(&(parent_offset, name.to_vec())) {
            return index;
        }
        let index = self.directories.len();
        let offset = self.directory_bytes;
        self.directory_bytes += entry_size(24, name);
        self.directories.push(Directory {
            offset,
            parent: parent_offset,
            name: name.to_vec(),
            sibling: EMPTY,
            child_directory: EMPTY,
            child_file: EMPTY,
            last_directory: None,
            last_file: None,
        });
        self.directory_index
            .insert((parent_offset, name.to_vec()), index);
        match self.directories[parent].last_directory.replace(index) {
            Some(last) => self.directories[last].sibling = offset,
            None => self.directories[parent].child_directory = offset,
        }
        index
    }

    /// Paths are absolute with `/` separators and name a new file.
    fn insert_file(&mut self, path: &str, size: u64, source: Source) -> crate::Result<()> {
        self.check_growth(path, size)?;
        let mut parent = self.directory(0, b"");
        let mut components = path.split('/').filter(|part| !part.is_empty()).peekable();
        let mut name = &[][..];
        while let Some(component) = components.next() {
            if components.peek().is_some() {
                parent = self.directory(parent, component.as_bytes());
            } else {
                name = component.as_bytes();
            }
        }
        let index = self.files.len();
        let offset = self.file_bytes;
        self.file_bytes += entry_size(32, name);
        self.files.push(FileRecord {
            offset,
            parent: self.directories[parent].offset,
            name: name.to_vec(),
            sibling: EMPTY,
            data_offset: self.data_end,
            size,
        });
        match self.directories[parent].last_file.replace(index) {
            Some(last) => self.files[last].sibling = offset,
            None => self.directories[parent].child_file = offset,
        }
        self.data.push((self.data_end, size, source));
        self.data_end = (self.data_end + size).next_multiple_of(FILE_ALIGNMENT);
        Ok(())
    }

    /// Finalizes tables; file sources remain alive until the storage is dropped.
    pub fn build(mut self) -> impl Storage {
        self.directory(0, b"");
        let directory_hashes: Vec<_> = self
            .directories
            .iter()
            .map(|entry| (entry.offset, hash(entry.parent, &entry.name)))
            .collect();
        let (directory_buckets, directory_next) = buckets(&directory_hashes);
        let mut directory_table = Vec::with_capacity(self.directory_bytes as usize);
        for (entry, next) in self.directories.iter().zip(directory_next) {
            for value in [
                entry.parent,
                entry.sibling,
                entry.child_directory,
                entry.child_file,
                next,
                entry.name.len() as u32,
            ] {
                directory_table.extend_from_slice(&value.to_le_bytes());
            }
            push_name(&mut directory_table, &entry.name);
        }
        let file_hashes: Vec<_> = self
            .files
            .iter()
            .map(|entry| (entry.offset, hash(entry.parent, &entry.name)))
            .collect();
        let (file_buckets, file_next) = buckets(&file_hashes);
        let mut file_table = Vec::with_capacity(self.file_bytes as usize);
        for (entry, next) in self.files.iter().zip(file_next) {
            file_table.extend_from_slice(&entry.parent.to_le_bytes());
            file_table.extend_from_slice(&entry.sibling.to_le_bytes());
            file_table.extend_from_slice(&entry.data_offset.to_le_bytes());
            file_table.extend_from_slice(&entry.size.to_le_bytes());
            file_table.extend_from_slice(&next.to_le_bytes());
            file_table.extend_from_slice(&(entry.name.len() as u32).to_le_bytes());
            push_name(&mut file_table, &entry.name);
        }

        let mut parts = Vec::new();
        let mut header = vec![0; HEADER_WITH_PADDING_SIZE as usize];
        let mut position = HEADER_WITH_PADDING_SIZE + self.data_end;
        let mut fields = vec![HEADER_SIZE];
        let tables = [directory_buckets, directory_table, file_buckets, file_table];
        for table in &tables {
            fields.extend([position, table.len() as u64]);
            position += table.len() as u64;
        }
        fields.push(HEADER_WITH_PADDING_SIZE);
        for (index, field) in fields.iter().enumerate() {
            header[index * 8..index * 8 + 8].copy_from_slice(&field.to_le_bytes());
        }
        parts.push((0, Part::Bytes(header)));
        for (offset, size, source) in self.data {
            parts.push((HEADER_WITH_PADDING_SIZE + offset, Part::File(size, source)));
        }
        let mut start = HEADER_WITH_PADDING_SIZE + self.data_end;
        for table in tables {
            let length = table.len() as u64;
            parts.push((start, Part::Bytes(table)));
            start += length;
        }
        LayeredRomFs {
            size: start,
            parts,
            open_host_files: Mutex::new(VecDeque::with_capacity(MAX_OPEN_HOST_FILES)),
        }
    }
}

fn push_name(table: &mut Vec<u8>, name: &[u8]) {
    table.extend_from_slice(name);
    table.resize(table.len().next_multiple_of(4), 0);
}

/// The RomFS hash of an entry name under its parent directory.
fn hash(parent: u32, name: &[u8]) -> u32 {
    name.iter().fold(123456789 ^ parent, |hash, &byte| {
        hash.rotate_right(5) ^ u32::from(byte)
    })
}

/// The bucket table and each entry's next link, filled in ascending entry
/// offset order.
fn buckets(entries: &[(u32, u32)]) -> (Vec<u8>, Vec<u32>) {
    let count = rom_fs_prime(entries.len());
    let mut buckets = vec![EMPTY; count];
    let mut next = Vec::with_capacity(entries.len());
    for &(offset, hash) in entries {
        let bucket = (hash % count as u32) as usize;
        next.push(buckets[bucket]);
        buckets[bucket] = offset;
    }
    let bytes = buckets
        .iter()
        .flat_map(|bucket| bucket.to_le_bytes())
        .collect();
    (bytes, next)
}

/// The bucket count for `min` entries: 3 below three entries, `min | 1` below
/// 19, otherwise the first odd number from `min` with no prime factor below 19.
fn rom_fs_prime(min: usize) -> usize {
    if min < 3 {
        return 3;
    }
    if min < 19 {
        return min | 1;
    }
    (min | 1..)
        .step_by(2)
        .find(|i| [3, 5, 7, 11, 13, 17].iter().all(|p| i % p != 0))
        .unwrap()
}

enum Part {
    Bytes(Vec<u8>),
    /// File bytes followed by zero padding up to the next part.
    File(u64, Source),
}

/// Opens a packed RomFS image file or builds read-only RomFS storage from a
/// loose host directory tree.
///
/// # Errors
/// Returns the host I/O error of a failed open, stat or directory read, an
/// `InvalidInput` error for an entry that is neither a file nor a directory, and
/// the RomFS table-limit `FsError`, wrapped as an I/O error, for oversized trees.
pub fn open_romfs_storage(path: &Path) -> io::Result<Arc<dyn Storage>> {
    if !path.is_dir() {
        let file = File::open(path)?;
        return Ok(Arc::new(
            StreamStorage::new(file).map_err(io::Error::other)?,
        ));
    }
    let mut builder = RomFsBuilder::default();
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    collect_host_romfs(path, "", &mut dirs, &mut files)?;
    dirs.sort();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    for dir in dirs {
        builder.add_directory(&dir).map_err(io::Error::other)?;
    }
    for (guest, host, size) in files {
        builder
            .add_host_file(&guest, size, host)
            .map_err(io::Error::other)?;
    }
    Ok(Arc::new(builder.build()))
}

fn collect_host_romfs(
    root: &Path,
    prefix: &str,
    dirs: &mut Vec<String>,
    files: &mut Vec<(String, PathBuf, u64)>,
) -> io::Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_str().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 RomFS entry name")
        })?;
        let guest = format!("{prefix}/{name}");
        let host = entry.path();
        // A symbolic link to a file reads as that file. Links to directories are refused:
        // following them could revisit a directory without end.
        let kind = entry.file_type()?;
        if kind.is_dir() {
            dirs.push(guest.clone());
            collect_host_romfs(&host, &guest, dirs, files)?;
            continue;
        }
        let metadata = fs::metadata(&host)?;
        if metadata.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is a link to a directory", host.display()),
            ));
        }
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is not a file or directory", host.display()),
            ));
        }
        files.push((guest, host, metadata.len()));
    }
    Ok(())
}

/// File bytes are read on demand; metadata and alignment padding belong to this storage.
struct LayeredRomFs {
    size: u64,
    /// Parts by start offset, contiguous from 0.
    parts: Vec<(u64, Part)>,
    /// Bounded LRU pool of open loose-file descriptors, keyed by part index.
    open_host_files: Mutex<VecDeque<(usize, File)>>,
}

impl LayeredRomFs {
    fn take_host_file(&self, part_index: usize, path: &Path) -> std::io::Result<File> {
        {
            let mut pool = self.open_host_files.lock().unwrap();
            if let Some(pos) = pool.iter().position(|(id, _)| *id == part_index) {
                return Ok(pool.remove(pos).unwrap().1);
            }
        }
        File::open(path)
    }

    fn return_host_file(&self, part_index: usize, file: File) {
        let mut pool = self.open_host_files.lock().unwrap();
        if pool.len() >= MAX_OPEN_HOST_FILES {
            pool.pop_front();
        }
        pool.push_back((part_index, file));
    }

    fn read_file(
        &self,
        part_index: usize,
        source: &Source,
        offset: u64,
        mut output: ReadBuffer<'_>,
    ) -> std::io::Result<()> {
        match source {
            Source::Host(path) => {
                let mut file = self.take_host_file(part_index, path)?;
                let result = file
                    .seek(SeekFrom::Start(offset))
                    .and_then(|_| file.read_exact_into(output));
                if result.is_ok() {
                    self.return_host_file(part_index, file);
                }
                result
            }
            Source::File(file) => {
                let length = output.len();
                let count = file
                    .read_into(offset as i64, output)
                    .map_err(std::io::Error::other)?;
                if count == length {
                    Ok(())
                } else {
                    Err(std::io::ErrorKind::UnexpectedEof.into())
                }
            }
            Source::Bytes(bytes) => {
                let start = offset as usize;
                let end = start + output.len();
                output.write(&bytes[start..end])
            }
            Source::Archive(archive, id) => {
                let length = output.len();
                let read = archive
                    .lock()
                    .unwrap()
                    .read_into(*id, offset, output)
                    .map_err(std::io::Error::other)?;
                if read == length {
                    Ok(())
                } else {
                    Err(std::io::ErrorKind::UnexpectedEof.into())
                }
            }
        }
    }
}

impl Storage for LayeredRomFs {
    fn size(&self) -> crate::Result<u64> {
        Ok(self.size)
    }

    fn read(&self, offset: i64, destination: &mut [u8]) -> crate::Result<()> {
        self.read_into(offset, ReadBuffer::Owned(destination))
    }
    fn read_into(&self, offset: i64, mut destination: ReadBuffer<'_>) -> crate::Result<()> {
        let start = u64::try_from(offset).map_err(|_| FsError::OUT_OF_RANGE)?;
        if start
            .checked_add(destination.len() as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err(FsError::OUT_OF_RANGE);
        }
        let mut position = start;
        let mut written = 0;
        let mut index = self.parts.partition_point(|(part, _)| *part <= start) - 1;
        while written < destination.len() {
            let (part_start, part) = &self.parts[index];
            let part_end = self.parts.get(index + 1).map_or(self.size, |next| next.0);
            let length = ((part_end - position) as usize).min(destination.len() - written);
            let mut output = destination.slice(written..written + length);
            let local = position - part_start;
            match part {
                Part::Bytes(bytes) => {
                    output.write(&bytes[local as usize..local as usize + length])?
                }
                Part::File(size, source) => {
                    let data = (size.saturating_sub(local) as usize).min(length);
                    self.read_file(index, source, local, output.slice(..data))?;
                    output.slice(data..).fill(0)?;
                }
            }
            written += length;
            position += length as u64;
            index += 1;
        }
        Ok(())
    }

    fn write(&self, _offset: i64, _source: &[u8]) -> crate::Result<()> {
        Err(FsError::READ_ONLY_STREAM)
    }

    fn flush(&self) -> crate::Result<()> {
        Ok(())
    }

    fn set_size(&self, _size: i64) -> crate::Result<()> {
        Err(FsError::NOT_IMPLEMENTED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FileSystem, OpenMode, RomFileSystem, StorageReader};
    use jinnxd_content::romfs::{RomFsArchive, RomFsLimits};

    #[test]
    fn loose_romfs_reads_more_files_than_it_keeps_open() {
        let root = std::env::temp_dir().join(format!(
            "jinnxd-loose-romfs-{}-{}",
            std::process::id(),
            MAX_OPEN_HOST_FILES
        ));
        let _ = std::fs::remove_dir_all(&root);
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let file_count = MAX_OPEN_HOST_FILES + 16;
        for i in 0..file_count {
            let path = if i % 2 == 0 {
                root.join(format!("file_{i:03}.bin"))
            } else {
                sub.join(format!("nested_{i:03}.bin"))
            };
            std::fs::write(&path, format!("payload-{i:03}-content").as_bytes()).unwrap();
        }

        let storage = open_romfs_storage(&root).unwrap();
        let archive = RomFsArchive::open(
            StorageReader::new(storage),
            RomFsLimits {
                max_metadata_bytes: 1 << 20,
                max_entries: 1024,
            },
        )
        .unwrap();
        let romfs = RomFileSystem::new(archive);
        for i in 0..file_count {
            let name = if i % 2 == 0 {
                format!("/file_{i:03}.bin")
            } else {
                format!("/sub/nested_{i:03}.bin")
            };
            let file = romfs.open_file(&name, OpenMode::READ).unwrap();
            let size = file.size().unwrap() as usize;
            let mut buf = vec![0u8; size];
            let read = file.read(0, &mut buf).unwrap();
            assert_eq!(read, size);
            assert_eq!(buf, format!("payload-{i:03}-content").as_bytes());
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
