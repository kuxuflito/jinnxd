use super::{PartitionError, PartitionFormat, PartitionLimits};
use std::io::{Read, Seek, SeekFrom};

pub(super) struct Metadata {
    pub format: PartitionFormat,
    pub bytes: Vec<u8>,
    pub count: usize,
    names_start: usize,
    source_len: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Entry<'a> {
    pub name: &'a [u8],
    pub offset: u64,
    pub size: u64,
    pub hash: Option<HashTarget<'a>>,
}

#[derive(Clone, Copy)]
pub(super) struct HashTarget<'a> {
    pub offset: u64,
    pub size: u64,
    pub digest: &'a [u8],
}

#[derive(Clone, Copy)]
enum EntryBounds {
    Complete,
    TrimmedCard,
}

impl Metadata {
    pub(super) fn read<R: Read + Seek>(
        source: &mut R,
        limits: PartitionLimits,
    ) -> Result<Self, PartitionError> {
        Self::read_with_bounds(source, limits, EntryBounds::Complete)
    }

    pub(super) fn read_xci_root<R: Read + Seek>(
        source: &mut R,
        limits: PartitionLimits,
    ) -> Result<Self, PartitionError> {
        Self::read_with_bounds(source, limits, EntryBounds::TrimmedCard)
    }

    fn read_with_bounds<R: Read + Seek>(
        source: &mut R,
        limits: PartitionLimits,
        bounds: EntryBounds,
    ) -> Result<Self, PartitionError> {
        let source_len = source.seek(SeekFrom::End(0))?;
        if source_len > i64::MAX as u64 {
            return Err(PartitionError::InvalidLayout);
        }
        source.seek(SeekFrom::Start(0))?;
        let mut header = [0; 16];
        source.read_exact(&mut header)?;
        let format = match &header[..4] {
            b"PFS0" => PartitionFormat::Pfs0,
            b"HFS0" => PartitionFormat::Hfs0,
            _ => return Err(PartitionError::InvalidMagic),
        };
        let count = nonnegative_word(&header, 4)? as usize;
        let names_len = nonnegative_word(&header, 8)? as usize;
        let names_start = count
            .checked_mul(format.entry_size())
            .and_then(|size| size.checked_add(16))
            .ok_or(PartitionError::InvalidLayout)?;
        let size = names_start
            .checked_add(names_len)
            .ok_or(PartitionError::InvalidLayout)?;
        if count > limits.max_entries || size > limits.max_metadata_bytes {
            return Err(PartitionError::MetadataTooLarge);
        }
        if size as u64 > source_len {
            return Err(PartitionError::InvalidLayout);
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| PartitionError::AllocationFailed)?;
        bytes.extend_from_slice(&header);
        bytes.resize(size, 0);
        source.read_exact(&mut bytes[16..])?;
        let metadata = Self {
            format,
            bytes,
            count,
            names_start,
            source_len,
        };
        // Validate once so enumeration and lookup cannot expose invalid slices.
        for index in 0..count {
            let raw = metadata.raw_entry(index);
            let offset = nonnegative_long(raw, 0)?;
            let len = nonnegative_long(raw, 8)?;
            let start = offset
                .checked_add(size as u64)
                .filter(|start| *start <= source_len)
                .ok_or(PartitionError::InvalidLayout)?;
            let end = start
                .checked_add(len)
                .filter(|end| *end <= i64::MAX as u64)
                .ok_or(PartitionError::InvalidLayout)?;
            if end > source_len
                && (matches!(bounds, EntryBounds::Complete) || format != PartitionFormat::Hfs0)
            {
                return Err(PartitionError::InvalidLayout);
            }
            let name_offset = nonnegative_word(raw, 16)? as usize;
            let name_tail = metadata.bytes[metadata.names_start..]
                .get(name_offset..)
                .ok_or(PartitionError::InvalidName)?;
            if !name_tail.contains(&0) {
                return Err(PartitionError::InvalidName);
            }
            if format == PartitionFormat::Hfs0 {
                nonnegative_word(raw, 20)?;
                nonnegative_long(raw, 24)?;
            }
        }
        Ok(metadata)
    }

    fn raw_entry(&self, index: usize) -> &[u8] {
        let start = 16 + index * self.format.entry_size();
        &self.bytes[start..start + self.format.entry_size()]
    }

    pub(super) fn entry(&self, index: usize) -> Entry<'_> {
        let raw = self.raw_entry(index);
        let tail = &self.bytes[self.names_start + word(raw, 16) as usize..];
        let name = &tail[..tail.iter().position(|byte| *byte == 0).unwrap()];
        Entry {
            name,
            offset: long(raw, 0),
            size: long(raw, 8).min(self.source_len - self.bytes.len() as u64 - long(raw, 0)),
            hash: (self.format == PartitionFormat::Hfs0).then(|| HashTarget {
                offset: long(raw, 24),
                size: u64::from(word(raw, 20)),
                digest: &raw[32..64],
            }),
        }
    }
}

impl PartitionFormat {
    fn entry_size(self) -> usize {
        match self {
            Self::Pfs0 => 24,
            Self::Hfs0 => 64,
        }
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn long(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn nonnegative_word(bytes: &[u8], offset: usize) -> Result<u32, PartitionError> {
    let value = word(bytes, offset);
    if value > i32::MAX as u32 {
        return Err(PartitionError::InvalidLayout);
    }
    Ok(value)
}

fn nonnegative_long(bytes: &[u8], offset: usize) -> Result<u64, PartitionError> {
    let value = long(bytes, offset);
    if value > i64::MAX as u64 {
        return Err(PartitionError::InvalidLayout);
    }
    Ok(value)
}
