use super::{RomFsChildren, RomFsEntry, RomFsEntryId, RomFsEntryKind, RomFsError, RomFsLimits};
use std::{
    collections::HashMap,
    io::{Read, Seek, SeekFrom},
    ops::Range,
};

const NONE: u32 = u32::MAX;
use RomFsEntryKind::{Directory, File};

type Key = (RomFsEntryKind, u32);

struct Record {
    key: Key,
    name: Range<usize>,
    parent: u32,
    sibling: u32,
    hash_next: u32,
    directory: u32,
    file: u32,
    start: u64,
    size: u64,
}

pub(super) struct Metadata {
    bytes: Vec<u8>,
    tables: [Range<usize>; 4],
    records: Vec<Record>,
    indices: HashMap<Key, usize>,
}

impl Metadata {
    pub(super) fn read<R: Read + Seek>(
        source: &mut R,
        range: Range<u64>,
        limits: RomFsLimits,
    ) -> Result<Self, RomFsError> {
        let length = range.end - range.start;
        if length < 4 {
            return Err(RomFsError::InvalidLayout);
        }
        source.seek(SeekFrom::Start(range.start))?;
        let mut header = [0; 0x50];
        source.read_exact(&mut header[..4])?;
        let width = if word(&header, 0) == 0x28 { 4 } else { 8 };
        let header_size = width * 10;
        if length < header_size as u64 {
            return Err(RomFsError::InvalidLayout);
        }
        source.read_exact(&mut header[4..header_size])?;
        let field = |index: usize| -> Result<u64, RomFsError> {
            let offset = width * (index + 1);
            if width == 4 {
                nonnegative32(word(&header, offset)).map(u64::from)
            } else {
                nonnegative64(wide(&header, offset))
            }
        };
        let mut ranges: [Range<u64>; 4] = std::array::from_fn(|_| 0..0);
        let mut total = 0usize;
        for (index, table) in ranges.iter_mut().enumerate() {
            let offset = field(index * 2)?;
            let size = field(index * 2 + 1)?;
            let end = offset.checked_add(size).ok_or(RomFsError::InvalidLayout)?;
            if end > length || (index % 2 == 0 && (size == 0 || size % 4 != 0)) {
                return Err(RomFsError::InvalidLayout);
            }
            total = total
                .checked_add(usize::try_from(size).map_err(|_| RomFsError::MetadataTooLarge)?)
                .ok_or(RomFsError::MetadataTooLarge)?;
            *table = offset..end;
        }
        if total > limits.max_metadata_bytes {
            return Err(RomFsError::MetadataTooLarge);
        }
        let data_offset = field(8)?;
        if data_offset > length {
            return Err(RomFsError::InvalidLayout);
        }
        let mut metadata = Self {
            bytes: Vec::new(),
            tables: std::array::from_fn(|_| 0..0),
            records: Vec::new(),
            indices: HashMap::new(),
        };
        metadata
            .bytes
            .try_reserve_exact(total)
            .map_err(|_| RomFsError::AllocationFailed)?;
        metadata.bytes.resize(total, 0);
        let mut start = 0;
        for (index, table) in ranges.into_iter().enumerate() {
            let end = start + (table.end - table.start) as usize;
            source.seek(SeekFrom::Start(range.start + table.start))?;
            source.read_exact(&mut metadata.bytes[start..end])?;
            metadata.tables[index] = start..end;
            start = end;
        }
        metadata.discover((Directory, 0), limits, range.start + data_offset, range.end)?;
        for (kind, table) in [(Directory, 0), (File, 2)] {
            for bucket in (metadata.tables[table].start..metadata.tables[table].end).step_by(4) {
                let offset = link(word(&metadata.bytes, bucket))?;
                if offset != NONE {
                    metadata.discover(
                        (kind, offset),
                        limits,
                        range.start + data_offset,
                        range.end,
                    )?;
                }
            }
        }
        let mut index = 0;
        while index < metadata.records.len() {
            let record = &metadata.records[index];
            let links = [
                (Directory, record.parent),
                (record.key.0, record.sibling),
                (record.key.0, record.hash_next),
                (Directory, record.directory),
                (File, record.file),
            ];
            for key in links {
                if key.1 != NONE {
                    metadata.discover(key, limits, range.start + data_offset, range.end)?;
                }
            }
            index += 1;
        }
        metadata.validate()?;
        Ok(metadata)
    }

    fn discover(
        &mut self,
        key: Key,
        limits: RomFsLimits,
        data_start: u64,
        source_end: u64,
    ) -> Result<(), RomFsError> {
        if self.indices.contains_key(&key) {
            return Ok(());
        }
        if self.records.len() >= limits.max_entries {
            return Err(RomFsError::MetadataTooLarge);
        }
        let table = &self.tables[if key.0 == Directory { 1 } else { 3 }];
        let header_size = if key.0 == Directory { 24 } else { 32 };
        let start = table
            .start
            .checked_add(key.1 as usize)
            .ok_or(RomFsError::InvalidLayout)?;
        let name_start = start
            .checked_add(header_size)
            .ok_or(RomFsError::InvalidLayout)?;
        if name_start > table.end {
            return Err(RomFsError::InvalidLayout);
        }
        let bytes = &self.bytes;
        let name_size = nonnegative32(word(bytes, name_start - 4))? as usize;
        let name_end = name_start
            .checked_add(name_size)
            .ok_or(RomFsError::InvalidLayout)?;
        if name_end > table.end {
            return Err(RomFsError::InvalidLayout);
        }
        let (file_start, size) = if key.0 == File {
            let offset = nonnegative64(wide(bytes, start + 8))?;
            let size = nonnegative64(wide(bytes, start + 16))?;
            let file_start = data_start
                .checked_add(offset)
                .ok_or(RomFsError::InvalidLayout)?;
            if file_start
                .checked_add(size)
                .is_none_or(|end| end > source_end)
            {
                return Err(RomFsError::InvalidLayout);
            }
            (file_start, size)
        } else {
            (0, 0)
        };
        let record = Record {
            key,
            name: name_start..name_end,
            parent: nonnegative32(word(bytes, start))?,
            sibling: link(word(bytes, start + 4))?,
            hash_next: link(word(bytes, name_start - 8))?,
            directory: if key.0 == Directory {
                link(word(bytes, start + 8))?
            } else {
                NONE
            },
            file: if key.0 == Directory {
                link(word(bytes, start + 12))?
            } else {
                NONE
            },
            start: file_start,
            size,
        };
        self.records
            .try_reserve(1)
            .map_err(|_| RomFsError::AllocationFailed)?;
        self.indices
            .try_reserve(1)
            .map_err(|_| RomFsError::AllocationFailed)?;
        self.indices.insert(key, self.records.len());
        self.records.push(record);
        Ok(())
    }

    fn validate(&self) -> Result<(), RomFsError> {
        let root = &self.records[0];
        if root.parent != 0 || !root.name.is_empty() || root.sibling != NONE {
            return Err(RomFsError::InvalidGraph);
        }
        let mut states = Vec::new();
        states
            .try_reserve_exact(self.records.len())
            .map_err(|_| RomFsError::AllocationFailed)?;
        states.resize(self.records.len(), 0);
        self.check_cycles(&mut states, |record| {
            self.index(record.key.0, record.hash_next)
        })?;
        self.check_cycles(&mut states, |record| {
            self.index(record.key.0, record.sibling)
        })?;
        self.check_cycles(&mut states, |record| {
            if record.key == (Directory, 0) {
                None
            } else {
                self.index(Directory, record.parent)
            }
        })?;
        states.fill(0);
        for record in &self.records {
            if record.key.0 != Directory {
                continue;
            }
            for (kind, first) in [(Directory, record.directory), (File, record.file)] {
                let mut next = self.index(kind, first);
                while let Some(index) = next {
                    let child = &self.records[index];
                    if index == 0 || child.parent != record.key.1 || states[index] != 0 {
                        return Err(RomFsError::InvalidGraph);
                    }
                    states[index] = 1;
                    next = self.index(kind, child.sibling);
                }
            }
        }
        Ok(())
    }

    // Every functional graph edge is visited at most twice, including chains
    // shared by several buckets. No recursion follows attacker-controlled depth.
    fn check_cycles(
        &self,
        states: &mut [u8],
        next: impl Fn(&Record) -> Option<usize>,
    ) -> Result<(), RomFsError> {
        states.fill(0);
        for start in 0..self.records.len() {
            let mut current = Some(start);
            while let Some(index) = current {
                match states[index] {
                    1 => return Err(RomFsError::InvalidGraph),
                    2 => break,
                    _ => states[index] = 1,
                }
                current = next(&self.records[index]);
            }
            current = Some(start);
            while let Some(index) = current {
                if states[index] != 1 {
                    break;
                }
                states[index] = 2;
                current = next(&self.records[index]);
            }
        }
        Ok(())
    }

    fn index(&self, kind: RomFsEntryKind, offset: u32) -> Option<usize> {
        if offset == NONE {
            None
        } else {
            Some(self.indices[&(kind, offset)])
        }
    }

    pub(super) fn entry(&self, id: RomFsEntryId) -> Result<RomFsEntry<'_>, RomFsError> {
        let record = self.records.get(id.0).ok_or(RomFsError::InvalidEntry)?;
        Ok(RomFsEntry {
            id,
            name: &self.bytes[record.name.clone()],
            kind: record.key.0,
            size: record.size,
        })
    }

    pub(super) fn file_range(&self, id: RomFsEntryId) -> Result<(u64, u64), RomFsError> {
        let record = self
            .records
            .get(id.0)
            .filter(|record| record.key.0 == File)
            .ok_or(RomFsError::InvalidEntry)?;
        Ok((record.start, record.size))
    }

    pub(super) fn children(&self, id: RomFsEntryId) -> Result<RomFsChildren<'_>, RomFsError> {
        let record = self
            .records
            .get(id.0)
            .filter(|record| record.key.0 == Directory)
            .ok_or(RomFsError::InvalidEntry)?;
        Ok(RomFsChildren {
            metadata: self,
            directory: self.index(Directory, record.directory),
            file: self.index(File, record.file),
        })
    }

    pub(super) fn sibling(&self, index: usize) -> Option<usize> {
        let record = &self.records[index];
        self.index(record.key.0, record.sibling)
    }

    fn lookup(&self, kind: RomFsEntryKind, parent: u32, name: &[u8]) -> Option<usize> {
        let table = &self.tables[if kind == Directory { 0 } else { 2 }];
        let hash = name.iter().fold(123456789 ^ parent, |hash, byte| {
            hash.rotate_right(5) ^ u32::from(*byte)
        });
        let bucket =
            table.start + (u64::from(hash) % ((table.end - table.start) / 4) as u64) as usize * 4;
        let mut next = self.index(kind, word(&self.bytes, bucket));
        while let Some(index) = next {
            let record = &self.records[index];
            if record.parent == parent && self.bytes[record.name.clone()] == *name {
                return Some(index);
            }
            next = self.index(kind, record.hash_next);
        }
        None
    }

    pub(super) fn find(
        &self,
        path: &[u8],
        kind: RomFsEntryKind,
    ) -> Result<Option<RomFsEntryId>, RomFsError> {
        if path.first() != Some(&b'/') || path.contains(&0) {
            return Err(RomFsError::InvalidPath);
        }
        if path == b"/" {
            return Ok(self.lookup(kind, 0, b"").map(RomFsEntryId));
        }
        if path[1..]
            .split(|byte| *byte == b'/')
            .any(|part| part.is_empty() || part == b"." || part == b"..")
        {
            return Err(RomFsError::InvalidPath);
        }
        let Some(root) = self.lookup(Directory, 0, b"") else {
            return Ok(None);
        };
        let mut parent = self.records[root].key.1;
        let mut components = path[1..].split(|byte| *byte == b'/').peekable();
        while let Some(name) = components.next() {
            let component_kind = if components.peek().is_some() {
                Directory
            } else {
                kind
            };
            let Some(index) = self.lookup(component_kind, parent, name) else {
                return Ok(None);
            };
            if components.peek().is_none() {
                return Ok(Some(RomFsEntryId(index)));
            }
            parent = self.records[index].key.1;
        }
        unreachable!("non-root canonical paths have a component")
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn wide(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn nonnegative32(value: u32) -> Result<u32, RomFsError> {
    if value > i32::MAX as u32 {
        Err(RomFsError::InvalidLayout)
    } else {
        Ok(value)
    }
}
fn nonnegative64(value: u64) -> Result<u64, RomFsError> {
    if value > i64::MAX as u64 {
        Err(RomFsError::InvalidLayout)
    } else {
        Ok(value)
    }
}
fn link(value: u32) -> Result<u32, RomFsError> {
    if value == NONE {
        Ok(value)
    } else {
        nonnegative32(value)
    }
}
