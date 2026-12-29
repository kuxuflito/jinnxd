//! Validated plaintext package trees. Names are labels, never host paths.
mod metadata;
mod payload;
mod table;

use crate::read_into::{ReadBuffer, ReadInto};
pub use metadata::NupMetadata;
use sha2::{Digest, Sha256};
use std::{
    fmt,
    io::{self, Read, Seek, SeekFrom, Write},
    ops::Range,
};

const HEADER_SIZE: usize = 0x80;
const TOC_HEADER_SIZE: usize = 0x30;
const PACKAGE_SIZE: usize = 0x40;
const DIRECTORY_SIZE: usize = 0x18;
const FILE_SIZE: usize = 0x50;
const ABSENT: u32 = u32::MAX;
const EXTENT_ALIGNMENT: u64 = 16;

// Limits for a whole archive, applied before reading its untrusted tables. Each update package
// carries its application's complete file tree, so an archive grows by a full tree per bundled
// update: a base with four updates of a 300,000-node tree is 1.5 million nodes and 134 MiB of
// table. Opening holds the table and its parsed records together, at most about 1.2 GiB at
// these limits, and the opened archive keeps at most about 0.7 GiB.
/// Table and package metadata bytes.
const MAX_METADATA_BYTES: usize = 512 << 20;
const MAX_NODES: usize = 1 << 23;
/// Package records; a parsed record is several times larger than its table record.
/// Applications with many add-ons have hundreds of packages.
const MAX_PACKAGES: usize = 1 << 16;
/// Localized titles and icons across all packages; each is a separate map entry, several
/// times larger than its encoding. This is room for about 7,000 packages with a title and an
/// icon in each of the 18 languages, and at most about 100 MiB of maps.
const MAX_LOCALIZED_ENTRIES: usize = 1 << 18;

#[derive(Debug)]
pub enum NupError {
    Io(io::Error),
    InvalidHeader,
    InvalidTable,
    InvalidMetadata,
    InvalidNode,
    ResourceLimit,
    UnsupportedCodec(u8),
    UnsupportedKind(u8),
    HashMismatch,
    InvalidCompression,
}
impl fmt::Display for NupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "NUP I/O: {e}"),
            Self::InvalidHeader => f.write_str("invalid NUP header or region layout"),
            Self::InvalidTable => f.write_str("invalid NUP package tree or file extent"),
            Self::InvalidMetadata => f.write_str("invalid NUP metadata"),
            Self::InvalidNode => f.write_str("NUP node has the wrong kind or is absent"),
            Self::ResourceLimit => f.write_str("NUP metadata exceeds the resource limit"),
            Self::UnsupportedCodec(c) => write!(f, "unsupported NUP codec {c}"),
            Self::UnsupportedKind(k) => write!(f, "unsupported NUP package kind {k}"),
            Self::HashMismatch => f.write_str("NUP SHA-256 mismatch"),
            Self::InvalidCompression => f.write_str("invalid NUP zstd frame or content size"),
        }
    }
}
impl std::error::Error for NupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}
impl From<io::Error> for NupError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
type Result<T> = std::result::Result<T, NupError>;

/// Package purpose; reserved kinds are parsed but cannot be launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NupKind {
    Base,
    Update,
    AddOn,
    AddOnUpdate,
    System,
}

/// Section roots refer to validated directory nodes, independently of their names.
#[derive(Debug)]
pub struct NupPackage {
    pub title_id: u64,
    pub version: u32,
    pub kind: NupKind,
    pub exefs: Option<u32>,
    pub romfs: Option<u32>,
    pub metadata: NupMetadata,
    /// The package's directory tree; every node belongs to exactly one package's tree.
    pub root: u32,
    standalone: bool,
    meta_range: Range<u64>,
}

#[derive(Debug)]
struct Directory {
    name: Range<usize>,
    children: Range<usize>,
}
#[derive(Debug)]
struct File {
    name: Range<usize>,
    size: u64,
    extent: Range<u64>,
    digest: [u8; 32],
    codec: u8,
}

/// An immutable node view; directories have no file size.
#[derive(Clone, Copy, Debug)]
pub struct NupEntry<'a> {
    pub name: &'a str,
    pub size: Option<u64>,
    pub compressed: bool,
    /// Bytes the file occupies in the archive: its size when raw, its frame when compressed.
    pub stored: Option<u64>,
    pub digest: Option<&'a [u8; 32]>,
}

/// Owns the archive cursor and authenticated, bounded metadata.
#[derive(Debug)]
pub struct NupArchive<R> {
    reader: R,
    packages: Vec<NupPackage>,
    directories: Vec<Directory>,
    files: Vec<File>,
    children: Vec<u32>,
    strings: String,
}
impl<R: Read + Seek> NupArchive<R> {
    /// Opens a v1 archive without reading any file payloads.
    ///
    /// # Errors
    /// Rejects malformed, overlapping or oversized metadata and unauthenticated tables.
    pub fn open(mut reader: R) -> Result<Self> {
        let length = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut header = [0; HEADER_SIZE];
        reader.read_exact(&mut header)?;
        let header_size = u16_at(&header, 4) as u64;
        let toc_offset = u64_at(&header, 8);
        let toc_size = u64_at(&header, 0x10);
        let blob_offset = u64_at(&header, 0x38);
        let package_count = u32_at(&header, 0x48) as usize;
        if &header[..4] != b"NUP\x01"
            || header_size < HEADER_SIZE as u64
            || u16_at(&header, 6) == 0
            || toc_offset != header_size
            || u64_at(&header, 0x40) != length
            || package_count == 0
            || u32_at(&header, 0x4c) != 0
            || header[0x60..].iter().any(|&b| b != 0)
            || !blob_offset.is_multiple_of(EXTENT_ALIGNMENT)
            || blob_offset > length
            || toc_offset
                .checked_add(toc_size)
                .is_none_or(|end| end > blob_offset)
        {
            return Err(NupError::InvalidHeader);
        }
        let toc_length = usize::try_from(toc_size).map_err(|_| NupError::ResourceLimit)?;
        if toc_length > MAX_METADATA_BYTES {
            return Err(NupError::ResourceLimit);
        }
        let toc = read_region(&mut reader, toc_offset, toc_length)?;
        let toc_end = toc_offset + toc_size;
        if Sha256::digest(&toc)[..] != header[0x18..0x38] {
            return Err(NupError::HashMismatch);
        }
        let mut archive = Self {
            reader,
            packages: Vec::new(),
            directories: Vec::new(),
            files: Vec::new(),
            children: Vec::new(),
            strings: String::new(),
        };
        archive.parse_table(&toc, package_count, toc_end, blob_offset, length)?;
        drop(toc);
        archive.validate_extents()?;
        archive.validate_tree()?;
        let mut identity = Sha256::new();
        let mut metadata_bytes = toc_length;
        let mut localized_entries = MAX_LOCALIZED_ENTRIES;
        for package in &mut archive.packages {
            identity.update(package.title_id.to_le_bytes());
            identity.update(package.version.to_le_bytes());
            identity.update([package.kind as u8]);
            let size = usize::try_from(package.meta_range.end - package.meta_range.start)
                .map_err(|_| NupError::ResourceLimit)?;
            metadata_bytes = metadata_bytes
                .checked_add(size)
                .ok_or(NupError::ResourceLimit)?;
            if metadata_bytes > MAX_METADATA_BYTES {
                return Err(NupError::ResourceLimit);
            }
            package.metadata = NupMetadata::parse(
                read_region(&mut archive.reader, package.meta_range.start, size)?,
                &mut localized_entries,
            )?;
        }
        if identity.finalize()[..16] != header[0x50..0x60] {
            return Err(NupError::HashMismatch);
        }
        Ok(archive)
    }

    /// Package order is the order authenticated by the archive UUID.
    pub fn packages(&self) -> &[NupPackage] {
        &self.packages
    }

    /// Returns a borrowed label and file information for a validated node index.
    pub fn entry(&self, node: u32) -> Option<NupEntry<'_>> {
        if let Some(dir) = self.directories.get(node as usize) {
            Some(NupEntry {
                name: &self.strings[dir.name.clone()],
                size: None,
                compressed: false,
                stored: None,
                digest: None,
            })
        } else {
            let file = self
                .files
                .get((node as usize).checked_sub(self.directories.len())?)?;
            Some(NupEntry {
                name: &self.strings[file.name.clone()],
                size: Some(file.size),
                compressed: file.codec == 1,
                stored: Some(file.extent.end - file.extent.start),
                digest: Some(&file.digest),
            })
        }
    }

    /// Directory children are unique and sorted by UTF-8 label bytes.
    pub fn children(&self, directory: u32) -> Option<&[u32]> {
        let directory = self.directories.get(directory as usize)?;
        Some(&self.children[directory.children.clone()])
    }

    fn file(&self, node: u32) -> Result<&File> {
        self.files
            .get(
                (node as usize)
                    .checked_sub(self.directories.len())
                    .ok_or(NupError::InvalidNode)?,
            )
            .ok_or(NupError::InvalidNode)
    }

    /// Streams a file's decoded contents. A raw file is copied from its extent; a compressed
    /// file must be one zstd frame within the window limit that fills its extent and decodes
    /// to exactly the record's size. The SHA-256 is not checked; `copy_verified` checks it.
    /// The caller must discard the destination on error.
    ///
    /// # Errors
    /// Returns invalid-node, I/O and codec framing errors.
    pub fn copy_file(&mut self, node: u32, destination: &mut dyn Write) -> Result<()> {
        let file = self.file(node)?;
        let (size, extent, codec) = (file.size, file.extent.clone(), file.codec);
        payload::copy(&mut self.reader, size, extent, codec, destination)
    }

    /// Streams a file as `copy_file` does and checks its SHA-256 after the last byte.
    /// The caller must discard the destination on error.
    ///
    /// # Errors
    /// Returns the errors of `copy_file`, and a hash mismatch.
    pub fn copy_verified(&mut self, node: u32, destination: &mut dyn Write) -> Result<()> {
        let digest = self.file(node)?.digest;
        let mut hashed = payload::Hashed {
            hash: Sha256::new(),
            destination,
        };
        self.copy_file(node, &mut hashed)?;
        if hashed.hash.finalize()[..] != digest[..] {
            return Err(NupError::HashMismatch);
        }
        Ok(())
    }
}
impl<R: ReadInto + Seek> NupArchive<R> {
    /// Reads part of a raw file straight from its extent, without checking its SHA-256.
    ///
    /// # Errors
    /// Returns an error for non-file or compressed nodes and failed source reads.
    pub fn read_raw(
        &mut self,
        node: u32,
        offset: u64,
        mut destination: ReadBuffer<'_>,
    ) -> Result<usize> {
        let file = self.file(node)?;
        if file.codec != 0 {
            return Err(NupError::InvalidNode);
        }
        let count = file
            .size
            .saturating_sub(offset)
            .min(destination.len() as u64) as usize;
        if count == 0 {
            return Ok(0);
        }
        let position = file
            .extent
            .start
            .checked_add(offset)
            .ok_or(NupError::InvalidNode)?;
        self.reader.seek(SeekFrom::Start(position))?;
        self.reader.read_exact_into(destination.slice(..count))?;
        Ok(count)
    }
}
fn reserve<T>(records: &mut Vec<T>, count: usize) -> Result<()> {
    records
        .try_reserve_exact(count)
        .map_err(|_| NupError::ResourceLimit)
}
fn read_region(reader: &mut (impl Read + Seek), offset: u64, length: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| NupError::ResourceLimit)?;
    bytes.resize(length, 0);
    reader.seek(SeekFrom::Start(offset))?;
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("checked record"),
    )
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked record"),
    )
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked record"),
    )
}
