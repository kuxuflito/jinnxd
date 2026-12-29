use crate::{KernelError, MemoryPages, PreparationError};
use jinnxd_memory::{GuestBacking, PAGE_MASK, PAGE_SIZE};
use std::{
    ops::Range,
    sync::{Arc, Mutex},
};

mod page_heap;
use page_heap::PageHeap;

const SHIFTS: [u32; 7] = [12, 16, 21, 22, 25, 29, 30];
/// Physical address of the first DRAM byte; DRAM offsets count from here.
pub(crate) const DRAM_BASE: u64 = 0x80000000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MemoryRegion {
    Application,
    Applet,
    System,
    SystemNonSecure,
}
impl MemoryRegion {
    pub fn from_index(index: usize) -> Result<Self, KernelError> {
        match index {
            0 => Ok(Self::Application),
            1 => Ok(Self::Applet),
            2 => Ok(Self::System),
            3 => Ok(Self::SystemNonSecure),
            _ => Err(KernelError::InvalidEnumValue),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRegionConfig {
    pub address: u64,
    pub size: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRegionInfo {
    pub address: u64,
    pub size: u64,
    pub free_pages: u64,
}

struct RegionState {
    heap: Option<PageHeap>,
    references: Vec<u16>,
    free_pages: u64,
    slab: Option<Vec<u64>>,
}
struct Region {
    config: MemoryRegionConfig,
    dram: GuestBacking,
    state: Mutex<RegionState>,
    slab: bool,
}
impl Region {
    fn check(config: MemoryRegionConfig) -> Result<u64, PreparationError> {
        if config.address < DRAM_BASE
            || (config.address | config.size) & PAGE_MASK != 0
            || config.size == 0
        {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        config
            .address
            .checked_add(config.size)
            .ok_or(PreparationError::SizeOverflow)
    }
    fn new(
        config: MemoryRegionConfig,
        slab: bool,
        dram: &GuestBacking,
    ) -> Result<Arc<Self>, PreparationError> {
        let end = Self::check(config)?;
        if end - DRAM_BASE > dram.size() as u64 {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let count =
            usize::try_from(config.size / PAGE_SIZE).map_err(|_| PreparationError::SizeOverflow)?;
        let heap = if slab {
            None
        } else {
            Some(PageHeap::new(config.address, end)?)
        };
        let mut references = Vec::new();
        references.try_reserve_exact(count)?;
        references.resize(count, 0);
        let mut state = RegionState {
            heap,
            references,
            free_pages: config.size / PAGE_SIZE,
            slab: None,
        };
        if slab {
            let mut items = Vec::new();
            items.try_reserve_exact(count)?;
            items.extend(
                (0..count)
                    .rev()
                    .map(|index| config.address + index as u64 * PAGE_SIZE),
            );
            state.slab = Some(items);
        } else {
            state.free_range(config.address..config.address + config.size);
        }
        Ok(Arc::new(Self {
            config,
            dram: dram.clone(),
            state: Mutex::new(state),
            slab,
        }))
    }
    fn allocate(self: &Arc<Self>, pages: u64) -> Result<MemoryPages, PreparationError> {
        self.allocate_from(pages, false)
    }
    fn allocate_from(
        self: &Arc<Self>,
        pages: u64,
        from_back: bool,
    ) -> Result<MemoryPages, PreparationError> {
        if pages == 0 {
            return Ok(MemoryPages::empty());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if pages > state.free_pages {
            return Err(KernelError::OutOfMemory.into());
        }
        let mut ranges: Vec<Range<u64>> = Vec::new();
        ranges.try_reserve_exact(
            usize::try_from(pages).map_err(|_| PreparationError::SizeOverflow)?,
        )?;
        if state.slab.is_some() {
            if pages != 1 {
                return Err(KernelError::InvalidSize.into());
            }
            let address = state.slab.as_mut().unwrap().pop().unwrap();
            ranges.push(address..address + PAGE_SIZE);
        }
        let mut remaining = if state.slab.is_some() { 0 } else { pages };
        let top = SHIFTS
            .iter()
            .rposition(|shift| (1u64 << (shift - 12)) <= pages)
            .unwrap();
        for level in (0..=top).rev() {
            let count = 1u64 << (SHIFTS[level] - 12);
            while remaining >= count {
                let Some(address) = state.take_block(level, from_back) else {
                    break;
                };
                let end = address + count * PAGE_SIZE;
                if let Some(last) = ranges.last_mut().filter(|r| r.end == address) {
                    last.end = end;
                } else {
                    ranges.push(address..end);
                }
                remaining -= count;
            }
        }
        if remaining != 0 {
            for range in ranges {
                state.free_range(range);
            }
            return Err(KernelError::OutOfMemory.into());
        }
        for range in &ranges {
            if let Err(error) = self
                .dram
                .commit(range.start - DRAM_BASE, range.end - range.start)
            {
                for range in ranges {
                    state.free_range(range);
                }
                return Err(error.into());
            }
        }
        let mut result = MemoryPages::empty();
        if let Err(error) = result.reserve_segments(ranges.len()) {
            for range in ranges {
                state.free_range(range);
            }
            return Err(error);
        }
        for range in &ranges {
            let lease = match PhysicalLease::new(self.clone(), range.clone(), false) {
                Ok(lease) => lease,
                Err(error) => {
                    for range in &ranges {
                        state.free_range(range.clone());
                    }
                    return Err(error);
                }
            };
            result.push_physical(
                self.dram.clone(),
                range.start - DRAM_BASE,
                range.end - range.start,
                lease,
            );
        }
        state.free_pages -= pages;
        for range in &ranges {
            for count in &mut state.references[self.indices(range)] {
                *count = count.wrapping_add(1);
            }
        }
        result.activate_references();
        Ok(result)
    }
    fn indices(&self, range: &Range<u64>) -> Range<usize> {
        ((range.start - self.config.address) / PAGE_SIZE) as usize
            ..((range.end - self.config.address) / PAGE_SIZE) as usize
    }
    fn info(&self) -> MemoryRegionInfo {
        MemoryRegionInfo {
            address: self.config.address,
            size: self.config.size,
            free_pages: self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .free_pages,
        }
    }
}
impl RegionState {
    fn take_block(&mut self, level: usize, from_back: bool) -> Option<u64> {
        self.heap.as_mut()?.allocate_block(level, from_back)
    }
    fn free_range(&mut self, range: Range<u64>) {
        if let Some(items) = &mut self.slab {
            items.extend(range.step_by(PAGE_SIZE as usize));
        } else {
            self.heap.as_mut().unwrap().free(range);
        }
    }
}

/// Four physical regions, the separate user TLS slab and, on Switch 2, the
/// remote memory pool, as offset ranges of one DRAM object addressed by
/// physical address minus [`DRAM_BASE`].
/// Pool occupancy is independent of process resource-limit admission.
pub struct MemoryPools {
    dram: GuestBacking,
    regions: [Arc<Region>; 4],
    tls: Arc<Region>,
    remote: Option<Arc<Region>>,
}
impl MemoryPools {
    pub fn new(configs: [MemoryRegionConfig; 4]) -> Result<Arc<Self>, PreparationError> {
        Self::with_remote(configs, None)
    }
    /// The pools of `configs` and, if `remote` is given, a remote memory pool.
    pub(crate) fn with_remote(
        configs: [MemoryRegionConfig; 4],
        remote: Option<MemoryRegionConfig>,
    ) -> Result<Arc<Self>, PreparationError> {
        let tls = MemoryRegionConfig {
            address: 0x800e5000,
            size: 0x3de000,
        };
        // All share one DRAM object, so no two may overlap.
        let all: Vec<_> = [configs[0], configs[1], configs[2], configs[3], tls]
            .into_iter()
            .chain(remote)
            .collect();
        for (index, a) in all.iter().enumerate() {
            for b in &all[index + 1..] {
                if a.address < b.address.saturating_add(b.size)
                    && b.address < a.address.saturating_add(a.size)
                {
                    return Err(KernelError::InvalidMemoryRange.into());
                }
            }
        }
        // DRAM ends with the highest region; its pages are committed as the
        // pools hand them out, except remote memory pages, which commit on
        // their first access: a GPU-only region the host GPU renders into
        // costs nothing until something reads or writes its guest memory.
        let mut end = Region::check(tls)?;
        for config in configs.into_iter().chain(remote) {
            end = end.max(Region::check(config)?);
        }
        let size = usize::try_from(end - DRAM_BASE).map_err(|_| PreparationError::SizeOverflow)?;
        let dram = match remote {
            Some(config) => GuestBacking::reserve_with_lazy_range(
                size,
                config.address - DRAM_BASE..config.address + config.size - DRAM_BASE,
            )?,
            None => GuestBacking::reserve(size)?,
        };
        Ok(Arc::new(Self {
            regions: [
                Region::new(configs[0], false, &dram)?,
                Region::new(configs[1], false, &dram)?,
                Region::new(configs[2], false, &dram)?,
                Region::new(configs[3], false, &dram)?,
            ],
            tls: Region::new(tls, true, &dram)?,
            remote: remote
                .map(|config| Region::new(config, false, &dram))
                .transpose()?,
            dram,
        }))
    }
    /// Whether these pools have a remote memory pool, which Switch 2 has.
    pub(crate) fn has_remote(&self) -> bool {
        self.remote.is_some()
    }
    /// Allocates remote memory pages, zeroed without taking host memory or
    /// commit charge for pages no earlier owner touched. Pools without a
    /// remote pool fail with `InvalidState`; a pool too short fails with
    /// `OutOfMemory`.
    pub(crate) fn allocate_remote(&self, pages: u64) -> Result<MemoryPages, PreparationError> {
        let pages = self
            .remote
            .as_ref()
            .ok_or(KernelError::InvalidState)?
            .allocate(pages)?;
        pages.zero()?;
        Ok(pages)
    }
    /// The DRAM object every region and the TLS slab allocate from.
    pub(crate) fn dram(&self) -> &GuestBacking {
        &self.dram
    }
    pub fn region_info(&self, index: usize) -> Result<MemoryRegionInfo, KernelError> {
        Ok(self
            .regions
            .get(index)
            .ok_or(KernelError::InvalidEnumValue)?
            .info())
    }
    pub fn allocate(
        &self,
        region: MemoryRegion,
        pages: u64,
    ) -> Result<MemoryPages, PreparationError> {
        self.regions[region as usize].allocate(pages)
    }
    /// An IPC edge requests one contiguous page. The zero-entropy bitmap
    /// selector chooses the highest free bit when allocation is from the back.
    pub(crate) fn allocate_ipc_page(
        &self,
        region: MemoryRegion,
        from_back: bool,
    ) -> Result<MemoryPages, PreparationError> {
        self.regions[region as usize].allocate_from(1, from_back)
    }
    /// Commits fixed physical storage without consuming allocation bitmap bits
    /// or adding page counts, as Horizon does for its NV shared storage.
    pub fn describe_physical(
        &self,
        address: u64,
        size: u64,
    ) -> Result<MemoryPages, PreparationError> {
        if size == 0 {
            return Ok(MemoryPages::empty());
        }
        if (address | size) & PAGE_MASK != 0 {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let end = address
            .checked_add(size)
            .ok_or(KernelError::InvalidMemoryRange)?;
        let region = self
            .regions
            .iter()
            .find(|region| {
                region.config.address <= address
                    && end <= region.config.address + region.config.size
            })
            .ok_or(KernelError::InvalidMemoryRange)?;
        let mut pages = MemoryPages::empty();
        pages.reserve_segments(1)?;
        self.dram.commit(address - DRAM_BASE, size)?;
        pages.push_descriptor(
            self.dram.clone(),
            address - DRAM_BASE,
            size,
            PhysicalDescriptor {
                region: region.clone(),
                range: address..end,
            },
        );
        Ok(pages)
    }
    pub(crate) fn allocate_tls(&self, pages: u64) -> Result<MemoryPages, PreparationError> {
        self.tls.allocate(pages)
    }
}

#[derive(Clone)]
pub(crate) struct PhysicalDescriptor {
    region: Arc<Region>,
    range: Range<u64>,
}
impl PhysicalDescriptor {
    pub(crate) fn address(&self) -> u64 {
        self.range.start
    }
    pub(crate) fn slice(&self, offset: u64, size: u64) -> Self {
        let range = self.range.start + offset..self.range.start + offset + size;
        assert!(range.end <= self.range.end && (offset | size) & PAGE_MASK == 0);
        Self {
            region: self.region.clone(),
            range,
        }
    }
    pub(crate) fn is_slab(&self) -> bool {
        self.region.slab
    }
    pub(crate) fn acquire(&self) -> Result<PhysicalLease, PreparationError> {
        let lease = PhysicalLease::new(self.region.clone(), self.range.clone(), true)?;
        let mut state = self.region.state.lock().unwrap_or_else(|e| e.into_inner());
        for references in &mut state.references[self.region.indices(&self.range)] {
            *references = references.wrapping_add(1);
        }
        Ok(lease)
    }
}

#[derive(Clone)]
pub(crate) struct PhysicalLease(Arc<LeaseView>);
struct LeaseView {
    owner: Arc<ReferenceOwner>,
    range: Range<u64>,
}
struct Coverage {
    range: Range<u64>,
    views: usize,
    active: bool,
}
struct ReferenceOwner {
    region: Arc<Region>,
    coverage: Mutex<Vec<Coverage>>,
}
impl ReferenceOwner {
    fn split_at(coverage: &mut Vec<Coverage>, address: u64) {
        let Some(index) = coverage
            .iter()
            .position(|part| part.range.start < address && address < part.range.end)
        else {
            return;
        };
        let old = &mut coverage[index];
        let right = Coverage {
            range: address..old.range.end,
            views: old.views,
            active: old.active,
        };
        old.range.end = address;
        coverage.insert(index + 1, right);
    }
    fn add_view(&self, range: Range<u64>) -> Result<(), PreparationError> {
        let mut coverage = self
            .coverage
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        coverage.try_reserve(2)?;
        Self::split_at(&mut coverage, range.start);
        Self::split_at(&mut coverage, range.end);
        for part in coverage
            .iter_mut()
            .filter(|part| range.start <= part.range.start && part.range.end <= range.end)
        {
            part.views += 1;
        }
        Ok(())
    }
    fn remove_view(&self, range: Range<u64>) {
        let mut coverage = self
            .coverage
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        // Endpoints were inserted when registering the view. Retirement needs
        // no allocation and only closes pages whose last host view is gone.
        for part in coverage
            .iter_mut()
            .filter(|part| range.start <= part.range.start && part.range.end <= range.end)
        {
            part.views -= 1;
        }
        if coverage.iter().any(|part| part.views == 0 && part.active) {
            let mut state = self
                .region
                .state
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            for part in coverage
                .iter()
                .filter(|part| part.views == 0 && part.active)
            {
                let mut run = None;
                for address in (part.range.start..part.range.end).step_by(PAGE_SIZE as usize) {
                    let index = ((address - self.region.config.address) / PAGE_SIZE) as usize;
                    state.references[index] = state.references[index].wrapping_sub(1);
                    if state.references[index] == 0 {
                        state.free_pages += 1;
                        run.get_or_insert(address);
                    } else if let Some(start) = run.take() {
                        state.free_range(start..address);
                    }
                }
                if let Some(start) = run {
                    state.free_range(start..part.range.end);
                }
            }
        }
        coverage.retain(|part| part.views != 0);
    }
}
impl PhysicalLease {
    fn new(region: Arc<Region>, range: Range<u64>, active: bool) -> Result<Self, PreparationError> {
        let mut coverage = Vec::new();
        coverage.try_reserve_exact(1)?;
        coverage.push(Coverage {
            range: range.clone(),
            views: 1,
            active,
        });
        Ok(Self(Arc::new(LeaseView {
            owner: Arc::new(ReferenceOwner {
                region,
                coverage: Mutex::new(coverage),
            }),
            range,
        })))
    }
    pub(crate) fn activate(&self) {
        let mut coverage = self
            .0
            .owner
            .coverage
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for part in &mut *coverage {
            part.active = true;
        }
    }
    pub(crate) fn descriptor(&self) -> PhysicalDescriptor {
        PhysicalDescriptor {
            region: self.0.owner.region.clone(),
            range: self.0.range.clone(),
        }
    }
    pub(crate) fn slice(&self, offset: u64, size: u64) -> Result<Self, PreparationError> {
        let range = self.0.range.start + offset..self.0.range.start + offset + size;
        assert!(range.end <= self.0.range.end && (offset | size) & PAGE_MASK == 0);
        if range == self.0.range {
            return Ok(self.clone());
        }
        self.0.owner.add_view(range.clone())?;
        Ok(Self(Arc::new(LeaseView {
            owner: self.0.owner.clone(),
            range,
        })))
    }
    pub(crate) fn abandon(&self) {
        let mut coverage = self
            .0
            .owner
            .coverage
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for part in coverage.iter_mut().filter(|part| {
            self.0.range.start <= part.range.start && part.range.end <= self.0.range.end
        }) {
            part.active = false;
        }
    }
}
impl Drop for LeaseView {
    fn drop(&mut self) {
        self.owner.remove_view(self.range.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_views_keep_wrapped_refcount_on_untouched_page() {
        let config = MemoryRegionConfig {
            address: 0x90000000,
            size: 16 * PAGE_SIZE,
        };
        let dram =
            GuestBacking::reserve((config.address + config.size - DRAM_BASE) as usize).unwrap();
        let region = Region::new(config, false, &dram).unwrap();
        let original = region.allocate(2).unwrap();
        {
            let mut state = region.state.lock().unwrap();
            // Equivalent to a wrapped alias count without allocating 65,535
            // guest aliases. Neither occupied page is in the free bitmap.
            state.references[0] = 0;
            assert_eq!(state.references[1], 1);
        }
        let rollback = original.slice(0, PAGE_SIZE).unwrap();
        drop(rollback);
        assert_eq!(region.state.lock().unwrap().references[0], 0);
        assert_eq!(region.info().free_pages, 14);
        let remaining = original.slice(0, PAGE_SIZE).unwrap();
        drop(original);
        let state = region.state.lock().unwrap();
        assert_eq!(state.references[0], 0);
        assert_eq!(state.references[1], 0);
        drop(state);
        assert_eq!(region.info().free_pages, 15);
        let freed = region.allocate(1).unwrap();
        assert_eq!(freed.physical_address(0), Some(0x90001000));
        drop(freed);
        drop(remaining);
        assert_eq!(region.state.lock().unwrap().references[0], u16::MAX);
        assert_eq!(region.info().free_pages, 15);
    }

    #[test]
    fn backing_commit_failure_restores_free_blocks_and_refs() {
        let config = MemoryRegionConfig {
            address: 0x90001000,
            size: 37 * PAGE_SIZE,
        };
        let dram =
            GuestBacking::reserve((config.address + config.size - DRAM_BASE) as usize).unwrap();
        let mut region = Region::new(config, false, &dram).unwrap();
        // A smaller backing makes the real commit boundary reject the selected
        // ranges, without requiring a host allocation failure or a test hook.
        Arc::get_mut(&mut region).unwrap().dram =
            GuestBacking::reserve(PAGE_SIZE as usize).unwrap();
        assert!(matches!(
            region.allocate(37),
            Err(PreparationError::Memory(
                jinnxd_memory::GuestMemoryError::OutOfRange
            ))
        ));
        assert_eq!(region.info().free_pages, 37);
        assert!(
            region
                .state
                .lock()
                .unwrap()
                .references
                .iter()
                .all(|count| *count == 0)
        );
        Arc::get_mut(&mut region).unwrap().dram = dram;
        let pages = region.allocate(37).unwrap();
        assert_eq!(region.info().free_pages, 0);
        let mut addresses: Vec<_> = (0..37)
            .map(|index| pages.physical_address(index * PAGE_SIZE).unwrap())
            .collect();
        addresses.sort_unstable();
        assert_eq!(
            addresses,
            (0..37)
                .map(|index| config.address + index * PAGE_SIZE)
                .collect::<Vec<_>>()
        );
        drop(pages);
        assert_eq!(region.info().free_pages, 37);
    }
    #[test]
    fn fragmented_pages_reuse_low_addresses_and_coalesce_on_free() {
        let config = MemoryRegionConfig {
            address: 0x90001000,
            size: 4096 * PAGE_SIZE,
        };
        let dram =
            GuestBacking::reserve((config.address + config.size - DRAM_BASE) as usize).unwrap();
        let region = Region::new(config, false, &dram).unwrap();
        let mut state = region.state.lock().unwrap();
        let mut allocated = Vec::new();
        for _ in 0..4096 {
            allocated.push(state.take_block(0, false).unwrap());
        }
        assert_eq!(state.take_block(0, false), None);
        allocated.sort_unstable();
        for (index, address) in allocated.iter().enumerate() {
            assert_eq!(*address, config.address + index as u64 * PAGE_SIZE);
        }
        for address in allocated.iter().step_by(2).rev() {
            state.free_range(*address..*address + PAGE_SIZE);
        }
        for address in allocated.iter().step_by(2) {
            assert_eq!(state.take_block(0, false), Some(*address));
        }
        assert_eq!(state.take_block(0, false), None);
        for address in allocated.into_iter().rev() {
            state.free_range(address..address + PAGE_SIZE);
        }
        assert_eq!(state.take_block(3, false), Some(0x90400000));
    }
}
