use super::*;
use crate::read_into::ReadBuffer;
use sha2::{Digest, Sha256};
use std::mem::{align_of, size_of};

const LEVELS: usize = 6;
const CHUNK: usize = 512;
#[derive(Clone, Copy, Default)]
struct Level {
    offset: u64,
    size: u64,
    block: usize,
}
pub(super) struct Layout {
    levels: [Level; LEVELS],
    count: usize,
    master: [u8; 32],
    sha: bool,
    unhashed: bool,
}
impl Layout {
    pub(super) fn raw(size: u64) -> Self {
        let mut levels = [Level::default(); LEVELS];
        levels[0] = Level {
            offset: 0,
            size,
            block: CHUNK,
        };
        Self {
            levels,
            count: 1,
            master: [0; 32],
            sha: false,
            unhashed: true,
        }
    }
    pub(super) fn parse(
        fs: &[u8],
        section: &NcaSectionInfo,
        limits: NcaLimits,
    ) -> Result<Self, NcaError> {
        let extent = section.extent.as_ref().ok_or(NcaError::InvalidLayout)?;
        let mut layout = Self {
            levels: [Level::default(); LEVELS],
            count: 0,
            master: [0; 32],
            sha: false,
            unhashed: false,
        };
        match (section.hash, section.format) {
            (NcaHashType::Sha256, _) => {
                if u32_at(fs, 0x2c) != 2 {
                    return Err(NcaError::InvalidLayout);
                }
                let block = u32_at(fs, 0x28);
                if block > i32::MAX as u32 || !block.is_power_of_two() {
                    return Err(NcaError::InvalidLayout);
                }
                layout.sha = true;
                layout.count = 2;
                layout.master.copy_from_slice(&fs[8..0x28]);
                for i in 0..2 {
                    layout.levels[i] =
                        level(fs, 0x30 + i * 16, block as usize, extent.end - extent.start)?;
                }
                coverage(layout.levels[0].size, layout.levels[1])?;
            }
            (NcaHashType::Ivfc, _) => {
                if &fs[8..12] != b"IVFC"
                    || u32_at(fs, 12) != 0x20000
                    || u32_at(fs, 16) != 32
                    || !(2..=7).contains(&u32_at(fs, 20))
                {
                    return Err(NcaError::InvalidLayout);
                }
                layout.count = u32_at(fs, 20) as usize - 1;
                layout.master.copy_from_slice(&fs[0xc8..0xe8]);
                for i in 0..layout.count {
                    let shift = u32_at(fs, 0x28 + i * 24);
                    // Shifts are signed format fields; validate before shifting or converting.
                    if shift >= 63 {
                        return Err(NcaError::InvalidLayout);
                    }
                    let block =
                        usize::try_from(1u64 << shift).map_err(|_| NcaError::ResourceLimit)?;
                    layout.levels[i] = level(fs, 0x18 + i * 24, block, extent.end - extent.start)?;
                }
                if layout.levels[0].size > layout.levels[0].block as u64 {
                    return Err(NcaError::InvalidLayout);
                }
                for pair in layout.levels[..layout.count].windows(2) {
                    coverage(pair[0].size, pair[1])?;
                }
            }
            (NcaHashType::None, _) => {
                return Err(NcaError::UnsupportedFeature(NcaUnsupportedFeature::Hash(1)));
            }
            _ => return Err(NcaError::InvalidLayout),
        }
        for (i, a) in layout.levels[..layout.count].iter().enumerate() {
            if a.block > limits.max_integrity_block_bytes {
                return Err(NcaError::ResourceLimit);
            }
            for b in &layout.levels[i + 1..layout.count] {
                if a.offset < b.offset + b.size && b.offset < a.offset + a.size {
                    return Err(NcaError::InvalidLayout);
                }
            }
        }
        Ok(layout)
    }
    pub(super) fn check_budget<R>(
        &self,
        policy: IntegrityPolicy,
        limits: NcaLimits,
        additional: usize,
    ) -> Result<usize, NcaError> {
        let mut total = Self::fixed_working_bytes::<R>();
        let table = if self.sha && policy == IntegrityPolicy::Verify {
            let size = usize::try_from(self.levels[0].size).map_err(|_| NcaError::ResourceLimit)?;
            if size > limits.max_hash_table_bytes {
                return Err(NcaError::ResourceLimit);
            }
            size
        } else {
            0
        };
        total = total
            .checked_add(table)
            .and_then(|n| n.checked_add(additional))
            .ok_or(NcaError::ResourceLimit)?;
        for size in self.scratch_sizes(policy) {
            total = total.checked_add(size).ok_or(NcaError::ResourceLimit)?;
        }
        if total > limits.max_working_bytes {
            return Err(NcaError::ResourceLimit);
        }
        Ok(total)
    }
    pub(super) fn fixed_working_bytes<R>() -> usize {
        // Retained reader/ownership state and fixed construction, crypto and recursive hash scratch.
        size_of::<NcaArchive<R>>()
            + size_of::<NcaSectionReader<R>>()
            + size_of::<Mutex<R>>()
            + 3 * size_of::<usize>()
            + align_of::<Mutex<R>>()
            + header::HEADER_SIZE
            + size_of::<crypto::Transform>()
            + size_of::<Layout>()
            + CHUNK
            + LEVELS * (size_of::<Sha256>() + 256)
            + size_of::<budget::WorkingBudget>()
    }
    fn scratch_sizes(&self, policy: IntegrityPolicy) -> [usize; LEVELS] {
        let mut sizes = [0; LEVELS];
        if policy == IntegrityPolicy::Unchecked || self.unhashed {
            sizes[self.count - 1] = CHUNK;
        } else {
            for (i, size) in sizes.iter_mut().enumerate().take(self.count) {
                if !self.sha || i == 1 {
                    *size = self.levels[i].block;
                }
            }
        }
        sizes
    }
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn level(fs: &[u8], at: usize, block: usize, section_size: u64) -> Result<Level, NcaError> {
    let offset = u64_at(fs, at);
    let size = u64_at(fs, at + 8);
    let end = offset.checked_add(size).ok_or(NcaError::InvalidLayout)?;
    if size == 0 || offset > i64::MAX as u64 || end > i64::MAX as u64 || end > section_size {
        return Err(NcaError::InvalidLayout);
    }
    Ok(Level {
        offset,
        size,
        block,
    })
}
fn coverage(parent: u64, child: Level) -> Result<(), NcaError> {
    let hashes = child
        .size
        .div_ceil(child.block as u64)
        .checked_mul(32)
        .ok_or(NcaError::InvalidLayout)?;
    if hashes > parent {
        return Err(NcaError::InvalidLayout);
    }
    Ok(())
}
fn buffer(size: usize) -> Result<Vec<u8>, NcaError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| NcaError::AllocationFailed)?;
    bytes.resize(size, 0);
    Ok(bytes)
}
// Slots contain authenticated snapshots. A selected victim loses its key before
// reuse, and a failed refill leaves it unpublished.
#[derive(Default)]
struct Slot {
    block: Option<u64>,
    bytes: Vec<u8>,
}
#[derive(Default)]
struct Cache {
    slots: [Slot; 4],
    count: usize,
}
pub(super) struct State {
    layout: Layout,
    table: Vec<u8>,
    caches: [Cache; LEVELS],
    policy: IntegrityPolicy,
}
impl State {
    pub(super) fn allocate(layout: Layout, policy: IntegrityPolicy) -> Result<Self, NcaError> {
        let mut caches: [Cache; LEVELS] = std::array::from_fn(|_| Cache::default());
        for (cache, size) in caches.iter_mut().zip(layout.scratch_sizes(policy)) {
            if size != 0 {
                cache.slots[0].bytes = buffer(size)?;
                cache.count = 1;
            }
        }
        let table = buffer(if layout.sha && policy == IntegrityPolicy::Verify {
            usize::try_from(layout.levels[0].size).map_err(|_| NcaError::ResourceLimit)?
        } else {
            0
        })?;
        Ok(Self {
            layout,
            table,
            caches,
            policy,
        })
    }
    pub(super) fn grow_cache(
        &mut self,
        budget: &mut budget::WorkingBudget,
    ) -> Result<(), NcaError> {
        if self.uses_unchecked_storage() {
            let bytes = &mut self.caches[self.layout.count - 1].slots[0].bytes;
            let growth = budget.remaining().saturating_sub(bytes.capacity());
            let size = (64 * 1024).min(bytes.len().saturating_add(growth)) / CHUNK * CHUNK;
            if size > bytes.len() {
                // A fallible reserve may keep the original allocation live while
                // allocating its replacement, so admit that construction peak.
                budget.reserve(size - bytes.len(), bytes.capacity())?;
                bytes
                    .try_reserve_exact(size - bytes.len())
                    .map_err(|_| NcaError::AllocationFailed)?;
                bytes.resize(size, 0);
            }
        } else {
            // Add a slot per level per round so large leaves cannot consume every
            // optional byte before ancestors get their own working set.
            for _ in 1..4 {
                for (i, cache) in self.caches.iter_mut().enumerate().take(self.layout.count) {
                    if cache.count == 0 {
                        continue;
                    }
                    let level = self.layout.levels[i];
                    let desired = level.size.div_ceil(level.block as u64).min(4) as usize;
                    if cache.count < desired && level.block <= budget.remaining() {
                        budget.reserve(level.block, 0)?;
                        cache.slots[cache.count].bytes = buffer(level.block)?;
                        cache.count += 1;
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn uses_unchecked_storage(&self) -> bool {
        self.policy == IntegrityPolicy::Unchecked || self.layout.unhashed
    }
    pub(super) fn len(&self) -> u64 {
        self.layout.levels[self.layout.count - 1].size
    }
    pub(super) fn read_chunk_len(&self, offset: u64) -> usize {
        let leaf = self.layout.count - 1;
        if self.uses_unchecked_storage() {
            self.caches[leaf].slots[0].bytes.len()
        } else {
            let block = self.layout.levels[leaf].block;
            block - (offset % block as u64) as usize
        }
    }
    pub(super) fn initialize<R: Read + Seek>(
        &mut self,
        source: &mut layers::RawStorage<R>,
        section: usize,
    ) -> Result<(), NcaError> {
        if self.layout.sha {
            source.read_at_fresh(self.layout.levels[0].offset, &mut self.table)?;
            if Sha256::digest(&self.table)[..] != self.layout.master {
                return Err(NcaError::IntegrityMismatch {
                    section,
                    level: 0,
                    block: 0,
                });
            }
        }
        Ok(())
    }
    pub(super) fn read<R: Read + Seek>(
        &mut self,
        source: &mut layers::RawStorage<R>,
        section: usize,
        offset: u64,
        destination: &mut [u8],
    ) -> Result<(), NcaError> {
        match self
            .read_progress(source, section, offset, ReadBuffer::Owned(destination))
            .error
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
    pub(super) fn read_progress<R: Read + Seek>(
        &mut self,
        source: &mut layers::RawStorage<R>,
        section: usize,
        mut offset: u64,
        mut destination: ReadBuffer<'_>,
    ) -> layers::ReadProgress {
        let leaf = self.layout.count - 1;
        let level = self.layout.levels[leaf];
        let mut completed = 0;
        let result = (|| -> Result<(), NcaError> {
            while completed < destination.len() {
                let remaining = destination.len() - completed;
                let (start, count) = if self.uses_unchecked_storage() {
                    let bytes = &mut self.caches[leaf].slots[0].bytes;
                    let count = remaining.min(bytes.len());
                    let progress =
                        source.read_at_progress(level.offset + offset, &mut bytes[..count]);
                    if let Some(error) = progress.error {
                        // Unchecked exact reads commit only complete 512-byte units.
                        let prefix = progress.completed / CHUNK * CHUNK;
                        destination
                            .slice(completed..completed + prefix)
                            .write(&bytes[..prefix])?;
                        completed += prefix;
                        return Err(error);
                    }
                    (0, count)
                } else {
                    let block = offset / level.block as u64;
                    self.layout.authenticate(
                        source,
                        section,
                        &self.table,
                        &mut self.caches[..self.layout.count],
                        block,
                    )?;
                    let start = (offset % level.block as u64) as usize;
                    (start, remaining.min(level.block - start))
                };
                destination
                    .slice(completed..completed + count)
                    .write(&self.caches[leaf].slots[0].bytes[start..start + count])?;
                completed += count;
                offset += count as u64;
            }
            Ok(())
        })();
        layers::ReadProgress {
            completed,
            error: result.err(),
        }
    }
}
impl Layout {
    fn authenticate<R: Read + Seek>(
        &self,
        source: &mut layers::RawStorage<R>,
        section: usize,
        table: &[u8],
        caches: &mut [Cache],
        block: u64,
    ) -> Result<(), NcaError> {
        let depth = caches.len();
        let level = self.levels[depth - 1];
        let (cache, parents) = caches.split_last_mut().ok_or(NcaError::InvalidLayout)?;
        if let Some(index) = cache.slots[..cache.count]
            .iter()
            .position(|slot| slot.block == Some(block))
        {
            cache.slots[..=index].rotate_right(1);
            return Ok(());
        }
        let victim = cache.count.checked_sub(1).ok_or(NcaError::InvalidLayout)?;
        let slot = &mut cache.slots[victim];
        slot.block = None;
        let begin = block
            .checked_mul(level.block as u64)
            .ok_or(NcaError::InvalidLayout)?;
        if begin >= level.size {
            return Err(NcaError::InvalidLayout);
        }
        let count = (level.size - begin).min(level.block as u64) as usize;
        slot.bytes.fill(0);
        source.read_at_fresh(level.offset + begin, &mut slot.bytes[..count])?;
        let mut expected = self.master;
        if self.sha {
            let at = usize::try_from(block.checked_mul(32).ok_or(NcaError::InvalidLayout)?)
                .map_err(|_| NcaError::InvalidLayout)?;
            expected.copy_from_slice(
                table
                    .get(at..at.checked_add(32).ok_or(NcaError::InvalidLayout)?)
                    .ok_or(NcaError::InvalidLayout)?,
            );
        } else if depth > 1 {
            let parent = self.levels[depth - 2];
            let digest = block.checked_mul(32).ok_or(NcaError::InvalidLayout)?;
            if digest.checked_add(32).ok_or(NcaError::InvalidLayout)? > parent.size {
                return Err(NcaError::InvalidLayout);
            }
            let mut copied = 0;
            while copied < 32 {
                let at = digest + copied as u64;
                self.authenticate(source, section, table, parents, at / parent.block as u64)?;
                let start = (at % parent.block as u64) as usize;
                let count = (32 - copied).min(parent.block - start);
                expected[copied..copied + count].copy_from_slice(
                    &parents[parents.len() - 1].slots[0].bytes[start..start + count],
                );
                copied += count;
            }
        }
        let hashed = if self.sha {
            &slot.bytes[..count]
        } else {
            &slot.bytes[..]
        };
        if Sha256::digest(hashed)[..] != expected {
            return Err(NcaError::IntegrityMismatch {
                section,
                level: if self.sha { 1 } else { depth },
                block,
            });
        }
        slot.block = Some(block);
        cache.slots[..cache.count].rotate_right(1);
        Ok(())
    }
}
