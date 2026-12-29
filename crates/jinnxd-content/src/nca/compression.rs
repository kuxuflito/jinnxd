use super::bucket::{Entry, Table, long};
use super::*;
const CACHE_SLOTS: usize = 4;
const DECODED_TARGET: usize = 512 * 1024;
struct CachedEntry {
    start: u64,
    bytes: Vec<u8>,
}
pub(super) struct Compression {
    // Most recently used first; vacant slots follow all live mappings.
    cache: [Option<CachedEntry>; CACHE_SLOTS],
    cached: usize,
    encoded: Vec<u8>,
    decoded: Vec<u8>,
    work_limit: usize,
    pub table: Table,
}
impl Compression {
    fn validate(
        table: &Table,
        data_size: u64,
        limits: NcaLimits,
        available: usize,
    ) -> Result<usize, NcaError> {
        let mut minimum = 0;
        let mut max_encoded = 0;
        let mut max_decoded = 0;
        for (i, entry) in table.entries.iter().enumerate() {
            let end = table.entries.get(i + 1).map_or(table.end, |e| e.start);
            let virtual_size = end - entry.start;
            let physical = match entry.kind {
                0 => virtual_size,
                1 => continue,
                3 => {
                    let decoded =
                        usize::try_from(virtual_size).map_err(|_| NcaError::ResourceLimit)?;
                    if decoded > limits.max_integrity_block_bytes
                        || entry.size as usize > limits.max_integrity_block_bytes
                        || decoded
                            .checked_add(entry.size as usize)
                            .ok_or(NcaError::ResourceLimit)?
                            > available
                    {
                        return Err(NcaError::ResourceLimit);
                    }
                    minimum = minimum.max(decoded + entry.size as usize);
                    max_encoded = max_encoded.max(entry.size as usize);
                    max_decoded = max_decoded.max(decoded);
                    entry.size as u64
                }
                _ => return Err(NcaError::InvalidCompression),
            };
            if entry
                .physical
                .checked_add(physical)
                .ok_or(NcaError::InvalidLayout)?
                > data_size
            {
                return Err(NcaError::InvalidLayout);
            }
        }
        let decoded_target = max_decoded
            .checked_mul(CACHE_SLOTS)
            .ok_or(NcaError::ResourceLimit)?
            .min(DECODED_TARGET.max(max_decoded));
        let target = max_encoded
            .checked_add(decoded_target)
            .ok_or(NcaError::ResourceLimit)?;
        Ok(available.min(minimum.max(target)))
    }
    fn refill_bytes(&self, encoded: usize, decoded: usize) -> Result<usize, NcaError> {
        self.cache[..self.cached].iter().try_fold(
            self.encoded
                .capacity()
                .max(encoded)
                .checked_add(self.decoded.capacity().max(decoded))
                .ok_or(NcaError::ResourceLimit)?,
            |total, entry| {
                total
                    .checked_add(entry.as_ref().unwrap().bytes.capacity())
                    .ok_or(NcaError::ResourceLimit)
            },
        )
    }
    fn prepare_refill(&mut self, encoded: usize, decoded: usize) -> Result<(), NcaError> {
        // Discard undersized work before reserving replacements. Live cached bytes are
        // never decoded into, and every allocation fits the admitted refill peak.
        if self.encoded.capacity() < encoded {
            self.encoded = Vec::new();
        }
        while self.cached == CACHE_SLOTS || self.refill_bytes(encoded, decoded)? > self.work_limit {
            if self.cached == 0 {
                // A larger previous mapping may leave oversized work. Pair admission
                // still permits this mapping after that unused capacity is released.
                if self.encoded.capacity() > encoded {
                    self.encoded = Vec::new();
                }
                if self.decoded.capacity() > decoded {
                    self.decoded = Vec::new();
                }
                if self.refill_bytes(encoded, decoded)? > self.work_limit {
                    return Err(NcaError::ResourceLimit);
                }
                break;
            }
            self.cached -= 1;
            let evicted = self.cache[self.cached].take().unwrap();
            if evicted.bytes.capacity() >= decoded
                && (self.decoded.capacity() < decoded
                    || evicted.bytes.capacity() < self.decoded.capacity())
            {
                self.decoded = evicted.bytes;
            }
        }
        if self.decoded.capacity() < decoded {
            self.decoded = Vec::new();
        }
        self.encoded
            .try_reserve_exact(encoded.saturating_sub(self.encoded.len()))
            .map_err(|_| NcaError::AllocationFailed)?;
        self.encoded.resize(encoded, 0);
        self.decoded
            .try_reserve_exact(decoded.saturating_sub(self.decoded.len()))
            .map_err(|_| NcaError::AllocationFailed)?;
        self.decoded.resize(decoded, 0);
        Ok(())
    }
    /// Publishes complete mappings only after the storage read and exact decoding succeed.
    pub(super) fn decoded_entry(
        &mut self,
        entry: Entry,
        end: u64,
        mut read_storage: impl FnMut(u64, &mut [u8]) -> Result<(), NcaError>,
    ) -> Result<&[u8], NcaError> {
        if let Some(hit) = self.cache[..self.cached]
            .iter()
            .position(|cache| cache.as_ref().unwrap().start == entry.start)
        {
            self.cache[..=hit].rotate_right(1);
        } else {
            let decoded_size =
                usize::try_from(end - entry.start).map_err(|_| NcaError::ResourceLimit)?;
            self.prepare_refill(entry.size as usize, decoded_size)?;
            read_storage(entry.physical, &mut self.encoded)?;
            let count = lz4_flex::block::decompress_into(&self.encoded, &mut self.decoded)
                .map_err(|_| NcaError::InvalidCompression)?;
            if count != decoded_size {
                return Err(NcaError::InvalidCompression);
            }
            self.cache[..=self.cached].rotate_right(1);
            self.cache[0] = Some(CachedEntry {
                start: entry.start,
                bytes: std::mem::take(&mut self.decoded),
            });
            self.cached += 1;
        }
        Ok(&self.cache[0].as_ref().unwrap().bytes)
    }
    pub(super) fn from_fs<R: Read + Seek>(
        reader: &mut NcaSectionReader<R>,
        fs: &[u8],
        limits: NcaLimits,
        budget: &mut budget::WorkingBudget,
    ) -> Result<Self, NcaError> {
        let offset = long(fs, 0x178)?;
        let size = long(fs, 0x180)?;
        if offset.checked_add(size).ok_or(NcaError::InvalidLayout)? > reader.state.len() {
            return Err(NcaError::InvalidLayout);
        }
        let table = bucket::read(
            &fs[0x188..0x198],
            24,
            offset,
            size,
            limits,
            budget,
            |at, data| reader.read_storage_at(at, data),
        )?;
        let available = budget.remaining();
        let work_limit = Self::validate(&table, offset, limits, available)?;
        budget.reserve(work_limit, 0)?;
        Ok(Self {
            cache: std::array::from_fn(|_| None),
            cached: 0,
            encoded: Vec::new(),
            decoded: Vec::new(),
            work_limit,
            table,
        })
    }
}
