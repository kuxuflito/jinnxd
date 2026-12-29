//! Decode bounded bucket metadata once; payloads remain lazy storage reads.
use super::*;
pub(super) const NODE: usize = 0x4000;
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub start: u64,
    pub physical: u64,
    pub kind: u32,
    pub size: u32,
}
pub(super) struct Table {
    pub entries: Vec<Entry>,
    pub end: u64,
}
impl Table {
    pub(super) fn at(&self, offset: u64) -> Result<(Entry, u64), NcaError> {
        let index = self
            .entries
            .partition_point(|e| e.start <= offset)
            .checked_sub(1)
            .ok_or(NcaError::InvalidLayout)?;
        let end = self.entries.get(index + 1).map_or(self.end, |e| e.start);
        if offset >= end {
            return Err(NcaError::OutOfRange);
        }
        Ok((self.entries[index], end))
    }
    pub(super) fn memory_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<Entry>()
    }
}
pub(super) fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
pub(super) fn long(b: &[u8], at: usize) -> Result<u64, NcaError> {
    let n = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    if n > i64::MAX as u64 {
        return Err(NcaError::InvalidLayout);
    }
    Ok(n)
}
pub(super) fn count(header: &[u8]) -> Result<usize, NcaError> {
    if &header[..4] != b"BKTR" || word(header, 4) > 1 || word(header, 8) > i32::MAX as u32 {
        return Err(NcaError::InvalidLayout);
    }
    Ok(word(header, 8) as usize)
}
/// `size` is 20 for indirect/sparse, 16 for counter-extension, 24 for compression.
pub(super) fn read(
    header: &[u8],
    size: usize,
    table_offset: u64,
    table_size: u64,
    limits: NcaLimits,
    budget: &mut budget::WorkingBudget,
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
) -> Result<Table, NcaError> {
    let count = count(header)?;
    if count == 0 {
        return Err(NcaError::InvalidLayout);
    }
    let capacity = (NODE - 16) / size;
    let sets = count.div_ceil(capacity);
    let offsets = (NODE - 16) / 8;
    let l2 = if sets <= offsets {
        0
    } else {
        let n = sets.div_ceil(offsets);
        if n > offsets {
            return Err(NcaError::ResourceLimit);
        }
        (sets - (offsets - (n - 1))).div_ceil(offsets)
    };
    let nodes = 1 + l2;
    let total = (nodes + sets)
        .checked_mul(NODE)
        .ok_or(NcaError::ResourceLimit)?;
    let retained = count
        .checked_mul(std::mem::size_of::<Entry>())
        .ok_or(NcaError::ResourceLimit)?;
    if total as u64 > table_size {
        return Err(NcaError::InvalidLayout);
    }
    if total > limits.max_hash_table_bytes {
        return Err(NcaError::ResourceLimit);
    }
    table_offset
        .checked_add(total as u64)
        .filter(|n| *n <= i64::MAX as u64)
        .ok_or(NcaError::InvalidLayout)?;
    budget.reserve(retained, NODE)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| NcaError::AllocationFailed)?;
    let mut buffer = [0; NODE];
    read_at(table_offset, &mut buffer)?;
    if word(&buffer, 0) != 0 || word(&buffer, 4) == 0 || word(&buffer, 4) as usize > offsets {
        return Err(NcaError::InvalidLayout);
    }
    let end = long(&buffer, 8)?;
    let mut previous_end = 0;
    for set in 0..sets {
        read_at(table_offset + ((nodes + set) * NODE) as u64, &mut buffer)?;
        let n = (count - set * capacity).min(capacity);
        let set_end = long(&buffer, 8)?;
        if word(&buffer, 0) as usize != set
            || word(&buffer, 4) as usize != n
            || set_end > end
            || set_end <= previous_end
        {
            return Err(NcaError::InvalidLayout);
        }
        for raw in buffer[16..16 + n * size].chunks_exact(size) {
            let start = long(raw, 0)?;
            if start < previous_end
                || start >= set_end
                || entries.last().is_some_and(|e: &Entry| e.start >= start)
            {
                return Err(NcaError::InvalidLayout);
            }
            let (physical, kind, physical_size) = match size {
                16 => (0, word(raw, 12), 0),
                20 => (long(raw, 8)?, word(raw, 16), 0),
                24 => (long(raw, 8)?, raw[16] as u32, word(raw, 20)),
                _ => return Err(NcaError::InvalidLayout),
            };
            entries.push(Entry {
                start,
                physical,
                kind,
                size: physical_size,
            });
        }
        if entries[set * capacity].start != previous_end {
            return Err(NcaError::InvalidLayout);
        }
        previous_end = set_end;
    }
    if previous_end != end {
        return Err(NcaError::InvalidLayout);
    }
    Ok(Table { entries, end })
}
