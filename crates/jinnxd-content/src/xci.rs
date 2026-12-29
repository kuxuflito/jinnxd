//! Game-card envelopes and their HFS0 partitions. Card secrets are optional for file loading.
use crate::partition::{
    PartitionArchive, PartitionError, PartitionFile, PartitionFormat, PartitionLimits,
};
use crate::read_into::{ReadBuffer, ReadInto};
use sha2::{Digest, Sha256};
use std::{
    fmt,
    io::{self, Read, Seek, SeekFrom},
};

#[derive(Debug)]
pub enum XciError {
    Io(io::Error),
    Partition(PartitionError),
    InvalidHeader,
    InvalidLayout,
    ResourceLimit,
}
impl fmt::Display for XciError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "XCI: {self:?}")
    }
}
impl std::error::Error for XciError {}
impl From<io::Error> for XciError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<PartitionError> for XciError {
    fn from(e: PartitionError) -> Self {
        Self::Partition(e)
    }
}

/// A bounded owning read/seek view. It permits stream seeks beyond EOF, but no read escapes its extent.
pub struct FileRange<R> {
    source: R,
    start: u64,
    size: u64,
    position: u64,
}
impl<R: Read + Seek> FileRange<R> {
    pub fn new(mut source: R, start: u64, size: u64) -> io::Result<Self> {
        let end = start
            .checked_add(size)
            .filter(|n| *n <= i64::MAX as u64)
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        if end > source.seek(SeekFrom::End(0))? {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(Self {
            source,
            start,
            size,
            position: 0,
        })
    }
}
impl<R: Read + Seek> Read for FileRange<R> {
    fn read(&mut self, data: &mut [u8]) -> io::Result<usize> {
        let count = self
            .size
            .saturating_sub(self.position)
            .min(data.len() as u64) as usize;
        if count == 0 {
            return Ok(0);
        }
        self.source
            .seek(SeekFrom::Start(self.start + self.position))?;
        let count = self.source.read(&mut data[..count])?;
        self.position += count as u64;
        Ok(count)
    }
}
impl<R: ReadInto + Seek> ReadInto for FileRange<R> {
    fn read_into(&mut self, mut destination: ReadBuffer<'_>) -> io::Result<usize> {
        let count = self
            .size
            .saturating_sub(self.position)
            .min(destination.len() as u64) as usize;
        if count == 0 {
            return Ok(0);
        }
        self.source
            .seek(SeekFrom::Start(self.start + self.position))?;
        let count = self.source.read_into(destination.slice(..count))?;
        self.position += count as u64;
        Ok(count)
    }
}
impl<R: Read + Seek> Seek for FileRange<R> {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let next = match from {
            SeekFrom::Start(p) => Some(p),
            SeekFrom::End(n) => self.size.checked_add_signed(n),
            SeekFrom::Current(n) => self.position.checked_add_signed(n),
        }
        .filter(|p| *p <= i64::MAX as u64)
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        self.position = next;
        Ok(next)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XciPartition {
    Update,
    Normal,
    Secure,
    Logo,
}
impl XciPartition {
    fn name(self) -> &'static [u8] {
        match self {
            Self::Update => b"update",
            Self::Normal => b"normal",
            Self::Secure => b"secure",
            Self::Logo => b"logo",
        }
    }
}
#[derive(Clone, Debug)]
pub struct XciInfo {
    pub has_initial_data: bool,
    pub package_id: u64,
    pub root_offset: u64,
    pub root_header_size: u64,
    pub root_header_hash_matches: bool,
}
pub struct XciArchive<R> {
    info: XciInfo,
    root: PartitionArchive<FileRange<R>>,
}
impl<R: Read + Seek> XciArchive<R> {
    /// Header hash validity is reported but not enforced, so a card whose
    /// header hash does not match still loads. HFS0 file reads keep the
    /// partition reader's hash checks. Root partition views end at the physical
    /// image length when unused trailing padding is omitted; nested file extents
    /// must fit those views.
    pub fn open(mut source: R, limits: PartitionLimits) -> Result<Self, XciError> {
        let length = source.seek(SeekFrom::End(0))?;
        let mut magic = [0; 4];
        let has_initial_data = if length >= 0x1104 {
            source.seek(SeekFrom::Start(0x1100))?;
            source.read_exact(&mut magic)?;
            &magic == b"HEAD"
        } else {
            false
        };
        let start = if has_initial_data { 0x1000 } else { 0 };
        let mut header = [0; 0x200];
        source.seek(SeekFrom::Start(start))?;
        source.read_exact(&mut header)?;
        if &header[0x100..0x104] != b"HEAD" {
            return Err(XciError::InvalidHeader);
        }
        let u64_at = |offset| u64::from_le_bytes(header[offset..offset + 8].try_into().unwrap());
        let root_offset = u64_at(0x130);
        let root_header_size = u64_at(0x138);
        let absolute = start
            .checked_add(root_offset)
            .ok_or(XciError::InvalidLayout)?;
        if absolute > length
            || root_header_size > length - absolute
            || root_header_size > limits.max_metadata_bytes as u64
        {
            return Err(XciError::ResourceLimit);
        }
        let mut digest = Sha256::new();
        source.seek(SeekFrom::Start(absolute))?;
        let mut remaining = root_header_size;
        let mut buffer = [0; 4096];
        while remaining != 0 {
            let count = remaining.min(buffer.len() as u64) as usize;
            source.read_exact(&mut buffer[..count])?;
            digest.update(&buffer[..count]);
            remaining -= count as u64;
        }
        let info = XciInfo {
            has_initial_data,
            package_id: u64_at(0x110),
            root_offset,
            root_header_size,
            root_header_hash_matches: digest.finalize()[..] == header[0x140..0x160],
        };
        let root = PartitionArchive::open_xci_root(
            FileRange::new(source, absolute, length - absolute)?,
            limits,
        )?;
        if root.format() != PartitionFormat::Hfs0 {
            return Err(XciError::InvalidHeader);
        }
        Ok(Self { info, root })
    }
    pub fn info(&self) -> &XciInfo {
        &self.info
    }
    pub fn root(&mut self) -> &mut PartitionArchive<FileRange<R>> {
        &mut self.root
    }
    pub fn has_partition(&self, partition: XciPartition) -> bool {
        self.root.find(partition.name()).is_some()
    }
    pub fn partition(
        &mut self,
        partition: XciPartition,
        limits: PartitionLimits,
    ) -> Result<PartitionArchive<PartitionFile<'_, FileRange<R>>>, XciError> {
        let index = self
            .root
            .find(partition.name())
            .ok_or(XciError::InvalidLayout)?;
        let archive = PartitionArchive::open(self.root.reader(index)?, limits)?;
        if archive.format() != PartitionFormat::Hfs0 {
            return Err(XciError::InvalidHeader);
        }
        Ok(archive)
    }
}
