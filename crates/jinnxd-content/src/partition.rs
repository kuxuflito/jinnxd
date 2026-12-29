//! Read-only PFS0/HFS0 archives with bounded metadata and caller-owned read buffers.
//!
//! Use a `File` for large packages or `Cursor<&[u8]>` for borrowed memory. This
//! boundary interprets archive names as bytes, without guest or host path rules.

use crate::read_into::{ReadBuffer, ReadInto};
use sha2::{Digest, Sha256};
use std::{
    fmt,
    io::{self, Read, Seek, SeekFrom},
};

mod metadata;
use metadata::Metadata;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionFormat {
    Pfs0,
    Hfs0,
}

/// Both limits are checked before allocating metadata. Payload size is unlimited
/// within the format's signed 64-bit offset domain and the source's length.
#[derive(Clone, Copy, Debug)]
pub struct PartitionLimits {
    pub max_metadata_bytes: usize,
    pub max_entries: usize,
}

#[derive(Debug)]
pub enum PartitionError {
    Io(io::Error),
    InvalidMagic,
    InvalidLayout,
    InvalidName,
    MetadataTooLarge,
    AllocationFailed,
    InvalidEntry,
    OutOfRange,
    InvalidHashTarget,
    HashMismatch,
}

impl fmt::Display for PartitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "partition I/O: {error}"),
            Self::InvalidMagic => f.write_str("invalid partition magic"),
            Self::InvalidLayout => f.write_str("invalid partition table or entry range"),
            Self::InvalidName => {
                f.write_str("partition name is outside the table or lacks a terminator")
            }
            Self::MetadataTooLarge => f.write_str("partition metadata exceeds caller limits"),
            Self::AllocationFailed => f.write_str("cannot allocate partition metadata"),
            Self::InvalidEntry => f.write_str("partition entry index does not exist"),
            Self::OutOfRange => f.write_str("read offset exceeds partition entry size"),
            Self::InvalidHashTarget => {
                f.write_str("unsupported HFS0 hash target or intersecting read")
            }
            Self::HashMismatch => f.write_str("HFS0 entry SHA-256 mismatch"),
        }
    }
}

impl std::error::Error for PartitionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for PartitionError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// A view of one immutable archive table entry. Indices are local to an archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionEntry<'a> {
    pub index: usize,
    pub name: &'a [u8],
    pub size: u64,
}

/// Owns the reader and allocates only bounded metadata. Reads require
/// exclusive access to its seek cursor. External file writes must be excluded
/// by the caller; this is not an immutable file snapshot or verification cache.
pub struct PartitionArchive<R> {
    source: R,
    metadata: Metadata,
}

impl<R: Read + Seek> PartitionArchive<R> {
    /// Reads an archive beginning at source offset zero, regardless of the
    /// source's initial cursor. Metadata and full entry extents are validated.
    pub fn open(mut source: R, limits: PartitionLimits) -> Result<Self, PartitionError> {
        let metadata = Metadata::read(&mut source, limits)?;
        Ok(Self { source, metadata })
    }

    /// Card images may omit partition padding after their last stored file.
    /// Clip root entry views to physical bytes so nested archives must
    /// contain every byte declared by their file tables.
    pub(crate) fn open_xci_root(
        mut source: R,
        limits: PartitionLimits,
    ) -> Result<Self, PartitionError> {
        let metadata = Metadata::read_xci_root(&mut source, limits)?;
        Ok(Self { source, metadata })
    }

    pub fn format(&self) -> PartitionFormat {
        self.metadata.format
    }

    /// Entries retain table order, duplicate names and uninterpreted name bytes.
    pub fn entries(&self) -> impl ExactSizeIterator<Item = PartitionEntry<'_>> {
        (0..self.metadata.count).map(|index| {
            let entry = self.metadata.entry(index);
            PartitionEntry {
                index,
                name: entry.name,
                size: entry.size,
            }
        })
    }

    /// Exact, case-sensitive name lookup returns the first duplicate. Supply
    /// archive names such as `b"main"`, without a filesystem path prefix.
    pub fn find(&self, name: &[u8]) -> Option<usize> {
        self.entries()
            .find(|entry| entry.name == name)
            .map(|entry| entry.index)
    }

    /// Borrows the archive until this entry reader and any nested readers are dropped.
    /// Payload reads retain the archive's HFS0 hash rules and failure behavior.
    ///
    /// ```compile_fail
    /// use jinnxd_content::partition::{PartitionArchive, PartitionLimits};
    /// use std::io::{Cursor, Read};
    /// let mut archive = PartitionArchive::open(Cursor::new(Vec::<u8>::new()),
    ///     PartitionLimits { max_metadata_bytes: 4096, max_entries: 32 }).unwrap();
    /// let mut file = archive.reader(0).unwrap();
    /// archive.read(0, 0, &mut [0]); // The file still owns the exclusive borrow.
    /// file.read(&mut [0]).unwrap();
    /// ```
    ///
    /// The borrow also remains in a section after dropping its NCA opener:
    /// ```compile_fail
    /// use jinnxd_content::{nca::*, partition::PartitionArchive};
    /// use std::io::{Read, Seek};
    /// fn nested<R: Read + Seek>(package: &mut PartitionArchive<R>) {
    ///     let nca = NcaArchive::open(package.reader(0).unwrap(),
    ///         NcaEncoding::Decrypted, None, NcaLimits::default()).unwrap();
    ///     let mut section = nca.open_section(0, NcaSectionKeys::None,
    ///         IntegrityPolicy::Verify).unwrap();
    ///     drop(nca);
    ///     package.read(0, 0, &mut [0]);
    ///     section.read(&mut [0]).unwrap();
    /// }
    /// ```
    pub fn reader(&mut self, index: usize) -> Result<PartitionFile<'_, R>, PartitionError> {
        if index >= self.metadata.count {
            return Err(PartitionError::InvalidEntry);
        }
        let size = self.metadata.entry(index).size;
        Ok(PartitionFile {
            archive: self,
            index,
            position: 0,
            size,
        })
    }

    /// Reads at most the bytes remaining in the entry. An offset beyond EOF is
    /// an error for a nonempty buffer. Empty buffers return zero without checking
    /// offset or integrity. The unused buffer suffix is untouched.
    ///
    /// HFS0 verifies only reads intersecting its declared hash target; a read
    /// that starts inside the target and ends beyond it fails with
    /// `InvalidHashTarget`. On
    /// hash mismatch the clipped destination is cleared. On I/O failure it may
    /// be partially modified. Entry hashes do not authenticate archive metadata.
    pub fn read(
        &mut self,
        index: usize,
        offset: u64,
        destination: &mut [u8],
    ) -> Result<usize, PartitionError> {
        self.read_using(
            index,
            offset,
            ReadBuffer::Owned(destination),
            |source, mut output| output.with_owned(|bytes| source.read_exact(bytes)),
        )
    }
    pub fn read_into(
        &mut self,
        index: usize,
        offset: u64,
        destination: ReadBuffer<'_>,
    ) -> Result<usize, PartitionError>
    where
        R: ReadInto,
    {
        self.read_using(index, offset, destination, |source, output| {
            source.read_exact_into(output)
        })
    }
    fn read_using(
        &mut self,
        index: usize,
        offset: u64,
        mut destination: ReadBuffer<'_>,
        mut read_exact: impl FnMut(&mut R, ReadBuffer<'_>) -> io::Result<()>,
    ) -> Result<usize, PartitionError> {
        if index >= self.metadata.count {
            return Err(PartitionError::InvalidEntry);
        }
        if destination.is_empty() {
            return Ok(0);
        }
        let entry = self.metadata.entry(index);
        if offset > entry.size
            || offset
                .checked_add(destination.len() as u64)
                .is_none_or(|end| end > i64::MAX as u64)
        {
            return Err(PartitionError::OutOfRange);
        }
        let len = (entry.size - offset).min(destination.len() as u64) as usize;
        let mut destination = destination.slice(..len);
        let start = self.metadata.bytes.len() as u64 + entry.offset;
        let read_end = offset + len as u64;
        if let Some(target) = entry.hash {
            let target_end = target
                .offset
                .checked_add(target.size)
                .ok_or(PartitionError::InvalidHashTarget)?;
            if read_end > target.offset && target_end > offset {
                if target.offset != 0 || target_end > entry.size {
                    return Err(PartitionError::InvalidHashTarget);
                }
                let mut hash = Sha256::new();
                if offset == 0 && target_end <= read_end {
                    self.source.seek(SeekFrom::Start(start + offset))?;
                    read_exact(&mut self.source, destination.slice(..))?;
                    if let Some(bytes) = destination.owned_bytes() {
                        hash.update(&bytes[..target.size as usize]);
                    } else {
                        let mut scratch = [0; 0x200];
                        let mut at = 0;
                        while at < target.size as usize {
                            let end = (at + scratch.len()).min(target.size as usize);
                            destination.slice(at..end).read(&mut scratch[..end - at])?;
                            hash.update(&scratch[..end - at]);
                            at = end;
                        }
                    }
                } else if read_end <= target_end {
                    // Copy from the hashed chunks so verification covers the
                    // returned bytes even for a source with mutable backing.
                    let mut scratch = [0; 0x200];
                    let mut position = 0;
                    self.source.seek(SeekFrom::Start(start))?;
                    while position < target_end {
                        let chunk_len = (target_end - position).min(scratch.len() as u64) as usize;
                        let chunk = &mut scratch[..chunk_len];
                        self.source.read_exact(chunk)?;
                        hash.update(&*chunk);
                        let copy_start = position.max(offset);
                        let copy_end = (position + chunk_len as u64).min(read_end);
                        if copy_start < copy_end {
                            destination
                                .slice((copy_start - offset) as usize..(copy_end - offset) as usize)
                                .write(
                                    &chunk[(copy_start - position) as usize
                                        ..(copy_end - position) as usize],
                                )?;
                        }
                        position += chunk_len as u64;
                    }
                } else {
                    return Err(PartitionError::InvalidHashTarget);
                }
                if hash.finalize().as_slice() != target.digest {
                    destination.fill(0)?;
                    return Err(PartitionError::HashMismatch);
                }
                return Ok(len);
            }
        }
        self.source.seek(SeekFrom::Start(start + offset))?;
        read_exact(&mut self.source, destination.slice(..))?;
        Ok(len)
    }
}

/// A borrowed partition entry with its own bounded logical cursor.
/// No payload buffer or verification cache is allocated by this adapter.
pub struct PartitionFile<'a, R> {
    archive: &'a mut PartitionArchive<R>,
    index: usize,
    position: u64,
    size: u64,
}

impl<R: Read + Seek> Read for PartitionFile<'_, R> {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        if destination.is_empty() || self.position >= self.size {
            return Ok(0);
        }
        let count = (self.size - self.position).min(destination.len() as u64) as usize;
        let read = self
            .archive
            .read(self.index, self.position, &mut destination[..count])
            .map_err(|error| {
                let kind = match &error {
                    PartitionError::Io(error) => error.kind(),
                    _ => io::ErrorKind::Other,
                };
                io::Error::new(kind, error)
            })?;
        self.position += read as u64;
        Ok(read)
    }
}

impl<R> Seek for PartitionFile<'_, R> {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::End(offset) => self.size.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        }
        .filter(|position| *position <= i64::MAX as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, PartitionError::OutOfRange))?;
        self.position = position;
        Ok(position)
    }
}
