use super::bucket::{self, Table, long};
use super::*;

/// Exact bytes read and transformed before a source or mapping failure.
/// Callers decide which complete units can be published from their staging buffer.
pub(super) struct ReadProgress {
    pub completed: usize,
    pub error: Option<NcaError>,
}
impl ReadProgress {
    fn complete(completed: usize) -> Self {
        Self {
            completed,
            error: None,
        }
    }
    fn failed(completed: usize, error: NcaError) -> Self {
        Self {
            completed,
            error: Some(error),
        }
    }
    pub(super) fn result(self) -> Result<(), NcaError> {
        self.error.map_or(Ok(()), Err)
    }
}

#[derive(Default)]
struct DecryptedSlot {
    start: u64,
    length: usize,
    bytes: Vec<u8>,
}

/// Owns backing references; virtual maps never borrow an archive's opener or key input.
pub(super) struct RawStorage<R> {
    source: Arc<Mutex<R>>,
    extent: Range<u64>,
    transform: crypto::Transform,
    legacy_fs: Option<[u8; 512]>,
    data_skip: u64,
    sector_base: u64,
    sparse: Option<Table>,
    sparse_physical: u64,
    sparse_size: u64,
    counter: Option<Table>,
    counter_end: u64,
    upper: u64,
    relocation: Option<Table>,
    base: Option<Box<Self>>,
    cache_allowed: bool,
    cache: [DecryptedSlot; 4],
}
impl<R: Read + Seek> RawStorage<R> {
    pub(super) fn open(
        archive: &NcaArchive<R>,
        index: usize,
        keys: NcaSectionKeys<'_>,
        budget: &mut budget::WorkingBudget,
    ) -> Result<Self, NcaError> {
        let section = archive.header.checked_section(index)?;
        let fs = archive.header.fs_bytes(index);
        let extent = section
            .extent
            .clone()
            .ok_or(NcaError::AbsentSection(index))?;
        let mut result = Self {
            source: Arc::clone(&archive.source),
            extent,
            transform: archive.header.transform(index, archive.encoding, keys)?,
            legacy_fs: None,
            data_skip: 0,
            sector_base: 0,
            sparse: None,
            sparse_physical: 0,
            sparse_size: 0,
            counter: None,
            counter_end: 0,
            upper: section.upper_counter,
            relocation: None,
            base: None,
            cache_allowed: archive.encoding == NcaEncoding::Encrypted
                && (header::is_nca0(archive.info().version)
                    || matches!(
                        section.encryption,
                        NcaEncryptionType::AesCtr | NcaEncryptionType::AesXts
                    )),
            cache: std::array::from_fn(|_| DecryptedSlot::default()),
        };
        if header::is_nca0(archive.info().version) {
            result.sector_base = (result.extent.start - 0x400) / 512;
            let mut fs = [0; 512];
            result.body_read(0, &mut fs)?;
            if fs[2] == 0 && fs[3] == 3 {
                result.data_skip = 512;
            }
            result.legacy_fs = Some(fs);
            return Ok(result);
        }
        if section.has_sparse {
            let offset = long(fs, 0x148)?;
            let size = long(fs, 0x150)?;
            result.sparse_physical = long(fs, 0x168)?;
            result.sparse_size = offset.checked_add(size).ok_or(NcaError::InvalidLayout)?;
            let count = bucket::count(&fs[0x158..0x168])?;
            if count == 0 {
                result.sparse = Some(Table {
                    entries: Vec::new(),
                    end: result.extent.end - result.extent.start,
                });
            } else {
                let source_len = result
                    .source
                    .lock()
                    .map_err(|_| NcaError::PoisonedSource)?
                    .seek(SeekFrom::End(0))?;
                if result
                    .sparse_physical
                    .checked_add(result.sparse_size)
                    .ok_or(NcaError::InvalidLayout)?
                    > source_len
                {
                    return Err(NcaError::InvalidLayout);
                }
                let sparse_upper = (result.upper & 0xffff_ffff_0000_0000)
                    | ((u16::from_le_bytes(fs[0x170..0x172].try_into().unwrap()) as u64) << 16);
                let mut metadata_transform = archive.header.metadata_ctr_transform(index, keys)?;
                metadata_transform.set_upper(sparse_upper)?;
                let table = bucket::read(
                    &fs[0x158..0x168],
                    20,
                    offset,
                    size,
                    archive.limits,
                    budget,
                    |at, data| {
                        let absolute = result
                            .sparse_physical
                            .checked_add(at)
                            .ok_or(NcaError::InvalidLayout)?;
                        let mut source =
                            result.source.lock().map_err(|_| NcaError::PoisonedSource)?;
                        source.seek(SeekFrom::Start(absolute))?;
                        source.read_exact(data)?;
                        metadata_transform.ctr(absolute, data)
                    },
                )?;
                if table.end != result.extent.end - result.extent.start {
                    return Err(NcaError::InvalidLayout);
                }
                validate_map(&table, result.sparse_size, None)?;
                result.sparse = Some(table);
            }
        }
        if section.encryption == NcaEncryptionType::AesCtrEx
            && archive.encoding == NcaEncoding::Encrypted
        {
            let offset = long(fs, 0x120)?;
            let size = long(fs, 0x128)?;
            result.counter_end = long(fs, 0x100)?;
            let table = bucket::read(
                &fs[0x130..0x140],
                16,
                offset,
                size,
                archive.limits,
                budget,
                |at, data| result.body_read(at, data),
            )?;
            // Counter ranges can cover relocation metadata, which uses ordinary CTR.
            if table.end < result.counter_end {
                return Err(NcaError::InvalidLayout);
            }
            result.counter = Some(table);
        }
        Ok(result)
    }
    pub(super) fn compose(
        mut self,
        base: Option<Self>,
        fs: &[u8],
        limits: NcaLimits,
        budget: &mut budget::WorkingBudget,
    ) -> Result<Self, NcaError> {
        let offset = long(fs, 0x100)?;
        let size = long(fs, 0x108)?;
        if size == 0 {
            return Ok(self);
        }
        let table = bucket::read(
            &fs[0x110..0x120],
            20,
            offset,
            size,
            limits,
            budget,
            |at, data| self.body_read(at, data),
        )?;
        validate_map(
            &table,
            self.extent.end - self.extent.start,
            Some(base.as_ref().map_or(0, |b| b.len())),
        )?;
        self.relocation = Some(table);
        self.base = base.map(Box::new);
        Ok(self)
    }
    pub(super) fn fs_header<'a>(
        &'a self,
        header: &'a header::Header,
        index: usize,
    ) -> &'a [u8; 512] {
        self.legacy_fs
            .as_ref()
            .unwrap_or_else(|| header.fs_bytes(index).try_into().unwrap())
    }
    pub(super) fn len(&self) -> u64 {
        self.relocation
            .as_ref()
            .map_or(self.extent.end - self.extent.start - self.data_skip, |m| {
                m.end
            })
    }
    pub(super) fn base_ownership_bytes() -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of::<Mutex<R>>()
            + 3 * std::mem::size_of::<usize>()
            + std::mem::align_of::<Mutex<R>>()
    }
    pub(super) fn memory_bytes(&self) -> usize {
        self.sparse.as_ref().map_or(0, Table::memory_bytes)
            + self.counter.as_ref().map_or(0, Table::memory_bytes)
            + self.relocation.as_ref().map_or(0, Table::memory_bytes)
            + self
                .cache
                .iter()
                .map(|slot| slot.bytes.capacity())
                .sum::<usize>()
            + self
                .base
                .as_ref()
                .map_or(0, |b| Self::base_ownership_bytes() + b.memory_bytes())
    }
    /// Optional caches are admitted after every mandatory reader allocation.
    pub(super) fn configure_cache(
        &mut self,
        budget: &mut budget::WorkingBudget,
        allowance: usize,
    ) -> Result<(), NcaError> {
        let (size, maximum) = self.cache_shape();
        let own_target = size * maximum;
        let base_target = self.base.as_ref().map_or(0, |base| base.cache_target());
        let total = own_target + base_target;
        let allowance = allowance.min(total).min(budget.remaining());
        let own_allowance = if total == 0 {
            0
        } else {
            allowance * own_target / total
        };
        let slots = if size == 0 {
            0
        } else {
            (own_allowance / size).min(maximum)
        };
        budget.reserve(size * slots, 0)?;
        for slot in &mut self.cache[..slots] {
            slot.bytes
                .try_reserve_exact(size)
                .map_err(|_| NcaError::AllocationFailed)?;
            slot.bytes.resize(size, 0);
        }
        if let Some(base) = &mut self.base {
            base.configure_cache(budget, allowance - size * slots)?;
        }
        Ok(())
    }
    fn cache_shape(&self) -> (usize, usize) {
        if !self.cache_allowed {
            (0, 0)
        } else if matches!(self.transform, crypto::Transform::Xts(_)) {
            (512, 2)
        } else {
            (16 << 10, 4)
        }
    }
    fn cache_target(&self) -> usize {
        let (size, slots) = self.cache_shape();
        size * slots + self.base.as_ref().map_or(0, |base| base.cache_target())
    }
    fn cached_read(&mut self, offset: u64, data: &mut [u8]) -> usize {
        if let Some(index) = self.cache.iter().position(|slot| {
            slot.length != 0 && offset >= slot.start && offset - slot.start < slot.length as u64
        }) {
            self.cache[..=index].rotate_right(1);
            let slot = &self.cache[0];
            let start = (offset - slot.start) as usize;
            let count = data.len().min(slot.length - start);
            data[..count].copy_from_slice(&slot.bytes[start..start + count]);
            count
        } else {
            0
        }
    }
    fn cache_publish(&mut self, mut offset: u64, mut data: &[u8]) {
        let slots = self
            .cache
            .iter()
            .take_while(|slot| !slot.bytes.is_empty())
            .count();
        if slots == 0 {
            return;
        }
        let size = self.cache[0].bytes.len();
        while !data.is_empty() {
            // Split successful bytes into bounded slots without additional source I/O.
            let count = data.len().min(size - (offset % size as u64) as usize);
            let victim = self.cache[..slots]
                .iter()
                .position(|slot| slot.length == 0)
                .unwrap_or(slots - 1);
            self.cache[..=victim].rotate_right(1);
            let slot = &mut self.cache[0];
            slot.bytes[..count].copy_from_slice(&data[..count]);
            slot.start = offset;
            slot.length = count;
            offset += count as u64;
            data = &data[count..];
        }
    }
    /// Authenticated refills always read current backing bytes, including after a failed hash.
    pub(super) fn read_at_fresh(&mut self, offset: u64, data: &mut [u8]) -> Result<(), NcaError> {
        self.read_progress(offset, data, false).result()
    }
    pub(super) fn read_at_progress(&mut self, offset: u64, data: &mut [u8]) -> ReadProgress {
        self.read_progress(offset, data, true)
    }
    fn read_progress(
        &mut self,
        mut offset: u64,
        mut data: &mut [u8],
        cached: bool,
    ) -> ReadProgress {
        if offset
            .checked_add(data.len() as u64)
            .is_none_or(|end| end > self.len())
        {
            return ReadProgress::failed(0, NcaError::OutOfRange);
        }
        let mut completed = 0;
        while !data.is_empty() {
            let progress = if let Some(map) = &self.relocation {
                let (entry, end) = match map.at(offset) {
                    Ok(value) => value,
                    Err(error) => return ReadProgress::failed(completed, error),
                };
                let n = (end - offset).min(data.len() as u64) as usize;
                let at = entry.physical + offset - entry.start;
                if entry.kind == 0 {
                    let Some(base) = &mut self.base else {
                        return ReadProgress::failed(completed, NcaError::InvalidLayout);
                    };
                    base.read_progress(at, &mut data[..n], cached)
                } else {
                    self.body_progress(at, &mut data[..n], cached)
                }
            } else {
                self.body_progress(offset + self.data_skip, data, cached)
            };
            completed += progress.completed;
            if let Some(error) = progress.error {
                return ReadProgress::failed(completed, error);
            }
            data = &mut data[progress.completed..];
            offset += progress.completed as u64;
        }
        ReadProgress::complete(completed)
    }
    fn body_read(&mut self, offset: u64, data: &mut [u8]) -> Result<(), NcaError> {
        self.body_progress(offset, data, false).result()
    }
    fn body_progress(
        &mut self,
        mut offset: u64,
        mut data: &mut [u8],
        cached: bool,
    ) -> ReadProgress {
        if offset
            .checked_add(data.len() as u64)
            .is_none_or(|end| end > self.extent.end - self.extent.start)
        {
            return ReadProgress::failed(0, NcaError::OutOfRange);
        }
        let mut completed = 0;
        if matches!(self.transform, crypto::Transform::Xts(_)) {
            let mut sector = [0; 512];
            while !data.is_empty() {
                let block = offset / 512;
                let start = (offset % 512) as usize;
                let n = (512 - start).min(data.len());
                let hit = if cached {
                    self.cached_read(offset, &mut data[..n])
                } else {
                    0
                };
                if hit == 0 {
                    let progress = self.physical_progress(block * 512, &mut sector);
                    if let Some(error) = progress.error {
                        return ReadProgress::failed(completed, error);
                    }
                    if let Err(error) = self.transform.xts(block + self.sector_base, &mut sector) {
                        return ReadProgress::failed(completed, error);
                    }
                    if cached {
                        self.cache_publish(block * 512, &sector);
                    }
                    data[..n].copy_from_slice(&sector[start..start + n]);
                }
                let n = if hit == 0 { n } else { hit };
                data = &mut data[n..];
                offset += n as u64;
                completed += n;
            }
        } else {
            while !data.is_empty() {
                let (upper, mut end) = if let Some(table) = &self.counter {
                    if offset < self.counter_end {
                        let (entry, end) = match table.at(offset) {
                            Ok(value) => value,
                            Err(error) => return ReadProgress::failed(completed, error),
                        };
                        (
                            (self.upper & 0xffff_ffff_0000_0000) | entry.kind as u64,
                            end.min(self.counter_end),
                        )
                    } else {
                        (self.upper, self.extent.end - self.extent.start)
                    }
                } else {
                    (self.upper, self.extent.end - self.extent.start)
                };
                if let Some(map) = &self.sparse
                    && !map.entries.is_empty()
                {
                    match map.at(offset) {
                        Ok((_, sparse_end)) => end = end.min(sparse_end),
                        Err(error) => return ReadProgress::failed(completed, error),
                    }
                }
                let n = (end - offset).min(data.len() as u64) as usize;
                let hit = if cached {
                    self.cached_read(offset, &mut data[..n])
                } else {
                    0
                };
                if hit != 0 {
                    completed += hit;
                    offset += hit as u64;
                    data = &mut data[hit..];
                    continue;
                }
                if let Err(error) = self.transform.set_upper(upper) {
                    return ReadProgress::failed(completed, error);
                }
                let progress = self.physical_progress(offset, &mut data[..n]);
                if progress.completed != 0
                    && let Err(error) = self
                        .transform
                        .ctr(self.extent.start + offset, &mut data[..progress.completed])
                {
                    return ReadProgress::failed(completed, error);
                }
                completed += progress.completed;
                if let Some(error) = progress.error {
                    return ReadProgress::failed(completed, error);
                }
                if cached {
                    self.cache_publish(offset, &data[..n]);
                }
                offset += n as u64;
                data = &mut data[n..];
            }
        }
        ReadProgress::complete(completed)
    }
    fn physical_progress(&self, mut offset: u64, mut data: &mut [u8]) -> ReadProgress {
        let mut source = match self.source.lock() {
            Ok(source) => source,
            Err(_) => return ReadProgress::failed(0, NcaError::PoisonedSource),
        };
        let mut completed = 0;
        while !data.is_empty() {
            let (physical, n) = if let Some(map) = &self.sparse {
                if map.entries.is_empty() {
                    data.fill(0);
                    return ReadProgress::complete(completed + data.len());
                }
                let (entry, end) = match map.at(offset) {
                    Ok(value) => value,
                    Err(error) => return ReadProgress::failed(completed, error),
                };
                let n = (end - offset).min(data.len() as u64) as usize;
                if entry.kind == 1 {
                    data[..n].fill(0);
                    data = &mut data[n..];
                    offset += n as u64;
                    completed += n;
                    continue;
                }
                (
                    self.sparse_physical + entry.physical + offset - entry.start,
                    n,
                )
            } else {
                (self.extent.start + offset, data.len())
            };
            if let Err(error) = source.seek(SeekFrom::Start(physical)) {
                return ReadProgress::failed(completed, error.into());
            }
            let mut read = 0;
            while read < n {
                match source.read(&mut data[read..n]) {
                    Ok(0) => return ReadProgress::failed(completed + read, NcaError::Truncated),
                    Ok(count) => read += count,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => return ReadProgress::failed(completed + read, error.into()),
                }
            }
            offset += n as u64;
            completed += n;
            data = &mut data[n..];
        }
        ReadProgress::complete(completed)
    }
}
fn validate_map(map: &Table, patch_size: u64, base_size: Option<u64>) -> Result<(), NcaError> {
    for (i, entry) in map.entries.iter().enumerate() {
        let end = map.entries.get(i + 1).map_or(map.end, |e| e.start);
        if entry.kind > 1 {
            return Err(NcaError::InvalidLayout);
        }
        let size = if let Some(base) = base_size {
            if entry.kind == 0 { base } else { patch_size }
        } else {
            if entry.kind == 1 {
                continue;
            }
            patch_size
        };
        if entry
            .physical
            .checked_add(end - entry.start)
            .ok_or(NcaError::InvalidLayout)?
            > size
        {
            return Err(NcaError::InvalidLayout);
        }
    }
    Ok(())
}
