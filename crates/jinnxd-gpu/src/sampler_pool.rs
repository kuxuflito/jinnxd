use crate::{GpuArchitecture, pool_sequence::PoolSequence, sampler::GuestSampler};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{GuestMemoryError, MemoryRange, MultiRegionHandle, PAGE_SIZE};
use jinnxd_vulkan::gal::ThreadedRenderer;
use std::{
    collections::{TryReserveError, VecDeque},
    fmt,
    sync::{Arc, atomic::AtomicI32},
};

#[derive(Debug)]
pub enum SamplerError {
    InvalidMaximumId,
    Allocation(TryReserveError),
    Memory(GuestMemoryError),
    /// Boxed: the renderer error is large and its path cold.
    Native(Box<jinnxd_vulkan::Error>),
    /// An Ampere sampler header field holds a value jinnxd does not implement.
    UnsupportedDescriptor {
        field: &'static str,
        value: u32,
    },
}
impl From<GuestMemoryError> for SamplerError {
    fn from(error: GuestMemoryError) -> Self {
        Self::Memory(error)
    }
}
impl From<jinnxd_vulkan::Error> for SamplerError {
    #[cold]
    fn from(error: jinnxd_vulkan::Error) -> Self {
        Self::Native(Box::new(error))
    }
}
impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaximumId => f.write_str("invalid sampler pool maximum ID"),
            Self::Allocation(e) => write!(f, "sampler pool allocation: {e}"),
            Self::Memory(e) => write!(f, "sampler descriptor memory: {e}"),
            Self::Native(e) => write!(f, "native guest sampler: {e}"),
            Self::UnsupportedDescriptor { field, value } => {
                write!(f, "sampler header {field} {value:#x} is not supported")
            }
        }
    }
}
impl std::error::Error for SamplerError {}

struct CachedSampler {
    descriptor: [u8; 32],
    sampler: Arc<GuestSampler>,
}

/// A page-tracked sampler pool in CPU virtual coordinates. Cached descriptors
/// are compared inside dirty ranges when the pool and context sequences differ.
pub struct SamplerPool {
    address: u64,
    memory: RetainedProcessMemory,
    renderer: ThreadedRenderer,
    entries: Vec<Option<CachedSampler>>,
    tracking: MultiRegionHandle,
    sequence: Arc<PoolSequence>,
    forced_anisotropy: f32,
    /// The sampler header layout of the pool's entries.
    architecture: GpuArchitecture,
}
impl SamplerPool {
    pub(crate) fn array_sequence(&self) -> &Arc<PoolSequence> {
        &self.sequence
    }

    pub(crate) fn array_entry(
        &self,
        id: u32,
    ) -> Result<(Option<&Arc<GuestSampler>>, [u8; 32]), SamplerError> {
        let Some(entry) = self.entries.get(id as usize) else {
            return Ok((None, [0; 32]));
        };
        if let Some(entry) = entry {
            return Ok((Some(&entry.sampler), entry.descriptor));
        }
        let mut descriptor = [0; 32];
        self.memory
            .device_view()
            .read_untracked(self.address + id as u64 * 32, &mut descriptor)?;
        Ok((None, descriptor))
    }
    pub(crate) fn check_memory_owner(
        &self,
        memory: &RetainedProcessMemory,
    ) -> Result<(), SamplerError> {
        if !self.memory.same_memory_owner(memory) {
            return Err(jinnxd_vulkan::Error::Unsupported("sampler pool process owner").into());
        }
        Ok(())
    }

    fn new(
        renderer: ThreadedRenderer,
        memory: RetainedProcessMemory,
        context: Arc<AtomicI32>,
        address: u64,
        maximum_id: i32,
        policy: f32,
        architecture: GpuArchitecture,
    ) -> Result<Self, SamplerError> {
        // Maximum ID -1 describes an empty pool.
        let count = maximum_id
            .checked_add(1)
            .filter(|count| *count >= 0)
            .and_then(|count| usize::try_from(count).ok())
            .ok_or(SamplerError::InvalidMaximumId)?;
        let size = count as u64 * 32;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(SamplerError::Allocation)?;
        entries.resize_with(count, || None);
        let tracking = memory.begin_granular_tracking(
            address,
            size,
            Vec::new(),
            PAGE_SIZE,
            crate::tracking_ids::POOL_RESOURCE,
            jinnxd_memory::RegionFlags::NONE,
        )?;
        let sequence = Arc::new(PoolSequence::new(context));
        let callback = sequence.clone();
        tracking.register_precise_action(
            address,
            size,
            Some(Arc::new(move |_, _, write| {
                if write {
                    callback.precise_write();
                }
                false
            })),
        )?;
        Ok(Self {
            address,
            memory,
            renderer,
            entries,
            tracking,
            sequence,
            forced_anisotropy: policy,
            architecture,
        })
    }
    pub fn address(&self) -> u64 {
        self.address
    }
    pub fn get(&mut self, id: i32, policy: f32) -> Result<Option<Arc<GuestSampler>>, SamplerError> {
        let Ok(id) = usize::try_from(id) else {
            return Ok(None);
        };
        if id >= self.entries.len() {
            return Ok(None);
        }
        let current = self.sequence.context();
        if self.sequence.sequence() != current {
            // Apply policy before assigning the current sequence here;
            // `check_modified` assigns it before applying policy.
            self.update_policy(policy);
            self.sequence.assign(current);
            self.synchronize()?;
        }
        if let Some(entry) = &self.entries[id] {
            return Ok(Some(entry.sampler.clone()));
        }
        let mut descriptor = [0; 32];
        self.memory
            .device_view()
            .read_untracked(self.address + id as u64 * 32, &mut descriptor)?;
        let sampler = GuestSampler::new(&self.renderer, &descriptor, policy, self.architecture)?;
        self.entries[id] = Some(CachedSampler {
            descriptor,
            sampler: sampler.clone(),
        });
        Ok(Some(sampler))
    }

    pub fn check_modified(&mut self, policy: f32) -> Result<i32, SamplerError> {
        let current = self.sequence.context();
        if self.sequence.sequence() != current {
            self.sequence.assign(current);
            self.update_policy(policy);
            self.synchronize()?;
        }
        Ok(self.modified_sequence())
    }
    pub fn modified_sequence(&self) -> i32 {
        self.sequence.modified()
    }

    fn update_policy(&mut self, policy: f32) {
        // NaN compares unequal to itself, so each policy comparison retires entries.
        if self.forced_anisotropy != policy {
            self.forced_anisotropy = policy;
            self.retire_entries();
            self.sequence.publish_modified();
        }
    }
    fn synchronize(&mut self) -> Result<(), SamplerError> {
        // Tracking reports whole pages; clamp them to the pool's descriptors.
        let (start, end) = (self.address, self.address + self.entries.len() as u64 * 32);
        let mut ranges = Vec::new();
        self.tracking.query_modified(|address, size| {
            let first = address.max(start);
            ranges.push(MemoryRange::new(first, (address + size).min(end) - first));
        })?;
        for range in &ranges {
            let mut address = range.address;
            let end = range.end_address();
            while address < end {
                let id = ((address - self.address) / 32) as usize;
                if let Some(entry) = &self.entries[id] {
                    let mut descriptor = [0; 32];
                    self.memory
                        .device_view()
                        .read_untracked(self.address + id as u64 * 32, &mut descriptor)?;
                    if descriptor != entry.descriptor {
                        let entry = self.entries[id].take().unwrap();
                        entry.sampler.retire();
                    }
                }
                address += 32;
            }
        }
        if !ranges.is_empty() {
            self.sequence.publish_modified();
        }
        Ok(())
    }
    fn retire_entries(&mut self) {
        for entry in self.entries.iter_mut().filter_map(Option::take) {
            entry.sampler.retire();
        }
    }
}
impl Drop for SamplerPool {
    fn drop(&mut self) {
        self.retire_entries();
    }
}

struct CachedPool {
    pool: SamplerPool,
    timestamp: u64,
}

/// Shared by graphics and compute bindings for one process/channel owner.
/// Each binding commit ticks once before lookup. Capacity two is a retirement
/// threshold; younger pools remain cached until 20,000 ticks have elapsed.
pub struct SamplerPoolCache {
    memory: RetainedProcessMemory,
    architecture: GpuArchitecture,
    renderer: ThreadedRenderer,
    sequence: Arc<AtomicI32>,
    pools: VecDeque<CachedPool>,
    timestamp: u64,
}
impl SamplerPoolCache {
    pub fn new(
        renderer: ThreadedRenderer,
        memory: RetainedProcessMemory,
        sequence: Arc<AtomicI32>,
        architecture: GpuArchitecture,
    ) -> Self {
        Self {
            renderer,
            memory,
            architecture,
            sequence,
            pools: VecDeque::new(),
            timestamp: 0,
        }
    }
    pub fn tick(&mut self) {
        self.timestamp = self.timestamp.wrapping_add(1);
    }
    pub fn find_or_create(
        &mut self,
        address: u64,
        maximum_id: i32,
        policy: f32,
    ) -> Result<&mut SamplerPool, SamplerError> {
        // Retirement precedes lookup, even when the oldest pool is requested.
        while self.pools.len() > 2
            && self
                .timestamp
                .wrapping_sub(self.pools.front().unwrap().timestamp)
                >= 20000
        {
            self.pools.pop_front();
        }
        if let Some(index) = self
            .pools
            .iter()
            .position(|entry| entry.pool.address == address)
        {
            if index + 1 != self.pools.len() {
                let pool = self.pools.remove(index).unwrap();
                self.pools.push_back(pool);
            }
            self.pools.back_mut().unwrap().timestamp = self.timestamp;
        } else {
            self.pools
                .try_reserve(1)
                .map_err(SamplerError::Allocation)?;
            let pool = SamplerPool::new(
                self.renderer.clone(),
                self.memory.clone(),
                self.sequence.clone(),
                address,
                maximum_id,
                policy,
                self.architecture,
            )?;
            self.pools.push_back(CachedPool {
                pool,
                timestamp: self.timestamp,
            });
        }
        Ok(&mut self.pools.back_mut().unwrap().pool)
    }
}
