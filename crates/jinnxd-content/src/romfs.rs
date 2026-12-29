//! Read-only RomFS metadata, byte-path lookup and bounded file reads.
//!
//! Paths here are canonical guest byte paths. Guest path normalization, mounts,
//! service results and ownership shared between consumers belong to callers.

use crate::read_into::{ReadBuffer, ReadInto};
use std::{
    fmt,
    io::{self, Read, Seek, SeekFrom},
    ops::Range,
    sync::Arc,
};

mod metadata;
use metadata::Metadata;

/// Limits retained table bytes and discovered records, including directories.
/// Validation indices and scratch space grow with these bounds, never payloads.
#[derive(Clone, Copy, Debug)]
pub struct RomFsLimits {
    pub max_metadata_bytes: usize,
    pub max_entries: usize,
}

#[derive(Debug)]
pub enum RomFsError {
    Io(io::Error),
    InvalidLayout,
    InvalidGraph,
    MetadataTooLarge,
    AllocationFailed,
    InvalidEntry,
    InvalidPath,
    OutOfRange,
}

impl fmt::Display for RomFsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "RomFS I/O: {error}"),
            Self::InvalidLayout => f.write_str("invalid RomFS table, name or payload range"),
            Self::InvalidGraph => f.write_str("invalid RomFS links or directory ownership"),
            Self::MetadataTooLarge => f.write_str("RomFS metadata exceeds caller limits"),
            Self::AllocationFailed => f.write_str("cannot allocate RomFS metadata"),
            Self::InvalidEntry => f.write_str("RomFS entry does not exist or has the wrong kind"),
            Self::InvalidPath => f.write_str("RomFS path is not canonical and absolute"),
            Self::OutOfRange => f.write_str("read offset exceeds RomFS file range"),
        }
    }
}
impl std::error::Error for RomFsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}
impl From<io::Error> for RomFsError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RomFsEntryKind {
    Directory,
    File,
}

/// An immutable metadata index local to its archive. It does not own a reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RomFsEntryId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RomFsEntry<'a> {
    pub id: RomFsEntryId,
    pub name: &'a [u8],
    pub kind: RomFsEntryKind,
    /// Zero for directories.
    pub size: u64,
}

/// Owns bounded metadata and its backing reader. External backing writes must
/// be excluded by callers needing stable contents; payloads are not snapshots.
pub struct RomFsArchive<R> {
    source: R,
    metadata: Metadata,
    identity: Arc<()>,
}

impl<R: Read + Seek> RomFsArchive<R> {
    /// Opens the whole source, regardless of its initial seek position.
    pub fn open(mut source: R, limits: RomFsLimits) -> Result<Self, RomFsError> {
        let length = source.seek(SeekFrom::End(0))?;
        Self::open_range(source, 0..length, limits)
    }

    /// Opens only the supplied container range. RomFS offsets are relative to
    /// its start; no read can reach bytes before or after this range.
    pub fn open_range(
        mut source: R,
        range: Range<u64>,
        limits: RomFsLimits,
    ) -> Result<Self, RomFsError> {
        let length = source.seek(SeekFrom::End(0))?;
        if range.start > range.end || range.end > length || range.end > i64::MAX as u64 {
            return Err(RomFsError::InvalidLayout);
        }
        let metadata = Metadata::read(&mut source, range, limits)?;
        Ok(Self {
            source,
            metadata,
            identity: Arc::new(()),
        })
    }

    pub fn root(&self) -> RomFsEntryId {
        RomFsEntryId(0)
    }

    pub fn entry(&self, id: RomFsEntryId) -> Result<RomFsEntry<'_>, RomFsError> {
        self.metadata.entry(id)
    }

    /// Follows stored sibling order: directories first, then files.
    pub fn children(&self, id: RomFsEntryId) -> Result<RomFsChildren<'_>, RomFsError> {
        self.metadata.children(id)
    }

    /// Starts an owned position in stored sibling order: directories, then files.
    /// `None` selects both kinds; `Some(kind)` skips the other sibling chain.
    /// The cursor is valid only for this archive, including after it moves. It
    /// retains neither the metadata nor the backing reader.
    pub fn children_cursor(
        &self,
        id: RomFsEntryId,
        kind: Option<RomFsEntryKind>,
    ) -> Result<RomFsChildrenCursor, RomFsError> {
        let children = self.children(id)?;
        Ok(RomFsChildrenCursor {
            identity: self.identity.clone(),
            directory: children
                .directory
                .filter(|_| kind != Some(RomFsEntryKind::File)),
            file: children
                .file
                .filter(|_| kind != Some(RomFsEntryKind::Directory)),
        })
    }

    /// Advances one sibling link without revisiting previously returned entries.
    /// A cursor from another archive returns `InvalidEntry` without advancing;
    /// an exhausted cursor continues to return `None`.
    pub fn next_child(
        &self,
        cursor: &mut RomFsChildrenCursor,
    ) -> Result<Option<RomFsEntry<'_>>, RomFsError> {
        if !Arc::ptr_eq(&self.identity, &cursor.identity) {
            return Err(RomFsError::InvalidEntry);
        }
        let mut children = RomFsChildren {
            metadata: &self.metadata,
            directory: cursor.directory,
            file: cursor.file,
        };
        let entry = children.next();
        cursor.directory = children.directory;
        cursor.file = children.file;
        Ok(entry)
    }

    pub fn find_file(&self, path: &[u8]) -> Result<Option<RomFsEntryId>, RomFsError> {
        self.metadata.find(path, RomFsEntryKind::File)
    }

    pub fn find_directory(&self, path: &[u8]) -> Result<Option<RomFsEntryId>, RomFsError> {
        self.metadata.find(path, RomFsEntryKind::Directory)
    }

    /// Clips to EOF, leaving the unused destination suffix unchanged. Empty
    /// buffers skip offset checks after validating the entry. Nonempty requests
    /// validate the signed requested end before clipping. I/O failure may leave
    /// the destination partially modified.
    pub fn read(
        &mut self,
        id: RomFsEntryId,
        offset: u64,
        destination: &mut [u8],
    ) -> Result<usize, RomFsError> {
        self.read_using(
            id,
            offset,
            ReadBuffer::Owned(destination),
            |source, mut output| output.with_owned(|bytes| source.read_exact(bytes)),
        )
    }
    pub fn read_into(
        &mut self,
        id: RomFsEntryId,
        offset: u64,
        destination: ReadBuffer<'_>,
    ) -> Result<usize, RomFsError>
    where
        R: ReadInto,
    {
        self.read_using(id, offset, destination, |source, output| {
            source.read_exact_into(output)
        })
    }
    fn read_using(
        &mut self,
        id: RomFsEntryId,
        offset: u64,
        mut destination: ReadBuffer<'_>,
        mut read_exact: impl FnMut(&mut R, ReadBuffer<'_>) -> io::Result<()>,
    ) -> Result<usize, RomFsError> {
        let (start, size) = self.metadata.file_range(id)?;
        if destination.is_empty() {
            return Ok(0);
        }
        if offset > size
            || offset
                .checked_add(destination.len() as u64)
                .is_none_or(|end| end > i64::MAX as u64)
        {
            return Err(RomFsError::OutOfRange);
        }
        let length = (size - offset).min(destination.len() as u64) as usize;
        if length != 0 {
            self.source.seek(SeekFrom::Start(start + offset))?;
            read_exact(&mut self.source, destination.slice(..length))?;
        }
        Ok(length)
    }

    /// Exclusively borrows the archive until the returned stream is dropped.
    pub fn reader(&mut self, id: RomFsEntryId) -> Result<RomFsFile<'_, R>, RomFsError> {
        let (_, size) = self.metadata.file_range(id)?;
        Ok(RomFsFile {
            archive: self,
            id,
            position: 0,
            size,
        })
    }
}

/// Borrowed immediate children; metadata was validated before construction.
pub struct RomFsChildren<'a> {
    metadata: &'a Metadata,
    directory: Option<usize>,
    file: Option<usize>,
}
impl<'a> Iterator for RomFsChildren<'a> {
    type Item = RomFsEntry<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        let index = if let Some(index) = self.directory {
            self.directory = self.metadata.sibling(index);
            index
        } else {
            let index = self.file?;
            self.file = self.metadata.sibling(index);
            index
        };
        Some(self.metadata.entry(RomFsEntryId(index)).unwrap())
    }
}
impl std::iter::FusedIterator for RomFsChildren<'_> {}

/// An archive-local, constant-size child position. Obtain it through
/// `RomFsArchive::children_cursor` and advance it through `next_child` on the
/// same archive. It owns no entries and does not keep the archive alive.
pub struct RomFsChildrenCursor {
    identity: Arc<()>,
    directory: Option<usize>,
    file: Option<usize>,
}

/// A standard seekable file view with a logical cursor independent of the
/// backing reader's position. It performs no payload allocation.
pub struct RomFsFile<'a, R> {
    archive: &'a mut RomFsArchive<R>,
    id: RomFsEntryId,
    position: u64,
    size: u64,
}
impl<R: Read + Seek> Read for RomFsFile<'_, R> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        if self.position >= self.size || destination.is_empty() {
            return Ok(0);
        }
        let length = (self.size - self.position).min(destination.len() as u64) as usize;
        let read = self
            .archive
            .read(self.id, self.position, &mut destination[..length])
            .map_err(|error| match error {
                RomFsError::Io(error) => error,
                error => io::Error::other(error),
            })?;
        self.position += read as u64;
        Ok(read)
    }
}
impl<R> Seek for RomFsFile<'_, R> {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::End(offset) => self.size.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        }
        .filter(|position| *position <= i64::MAX as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid RomFS file seek"))?;
        self.position = position;
        Ok(position)
    }
}
