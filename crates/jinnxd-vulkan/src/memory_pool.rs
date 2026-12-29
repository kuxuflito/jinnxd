use crate::{Device, Error, Result, mapped_memory::Growth};
use ash::vk;
mod ranges;
use ranges::Ranges;
use std::{
    ops::Range,
    sync::{Arc, Mutex},
};

/// A pool block larger than its heap; buffer class loops fall back on it.
pub(crate) const POOL_HEAP_REFUSAL: &str = "memory pool block exceeds heap";

/// Size of a standard block when none is configured. Larger blocks reduce the count of
/// `VkDeviceMemory` allocations, which the kernel driver validates on every submission.
const DEFAULT_STANDARD_BLOCK_BYTES: u64 = 64 * 1024 * 1024;
/// Optimal-image allocations at or above this size use separate blocks so evictable render
/// targets do not fragment long-lived small-texture blocks.
const LARGE_IMAGE_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;
/// Standard block size cap for large optimal images on small heaps (`< 4 GiB`) so evicted render
/// targets return device memory promptly without leaving large partially-used blocks behind.
const SMALL_HEAP_LARGE_IMAGE_BLOCK_BYTES: u64 = 16 * 1024 * 1024;
/// Standard block size cap for large optimal images on GPUs with a large device-local heap
/// ([`large_device_local_heap`]), reducing the number of live `VkDeviceMemory` allocations
/// validated on every submission.
const LARGE_HEAP_LARGE_IMAGE_BLOCK_BYTES: u64 = 64 * 1024 * 1024;
/// Device-local heap size threshold for using [`LARGE_HEAP_LARGE_IMAGE_BLOCK_BYTES`].
const LARGE_HEAP_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Standard block size cap for sparse mip tails and shared sparse tiles, keeping small long-lived
/// sparse metadata out of regular and evictable image blocks.
const SPARSE_METADATA_BLOCK_BYTES: u64 = 16 * 1024 * 1024;

/// Whether the device's largest device-local heap holds at least [`LARGE_HEAP_THRESHOLD_BYTES`],
/// so that an empty block of a large-block pool, which the pool may retain, is a small share of
/// it.
pub(crate) fn large_device_local_heap(device: &Device) -> bool {
    device.largest_device_local_heap() >= LARGE_HEAP_THRESHOLD_BYTES
}

/// Allocation settings supplied by the application.
#[derive(Clone, Debug)]
pub struct AllocationSettings {
    /// Size of a standard block; zero selects the default. A larger resource
    /// gets a block of its own size, rounded up to the block alignment.
    pub min_block_bytes: u64,
    /// Empty standard blocks each pool keeps per memory type and mapping, so
    /// that a resource created and destroyed at a block boundary does not
    /// allocate device memory each time.
    pub keep_empty_blocks: usize,
    /// None enables startup preallocation only for integrated GPUs.
    pub preallocation: Option<bool>,
    pub spare_blocks: usize,
    pub preallocation_profile: Option<std::path::PathBuf>,
    /// The cap on an integrated GPU's device-local memory.
    pub uma_vram_cap: UmaVramCap,
    /// Largest request eligible for redirection. None is unbounded.
    pub uma_cap_max_redirect: Option<u64>,
}
impl Default for AllocationSettings {
    fn default() -> Self {
        Self {
            min_block_bytes: 0,
            keep_empty_blocks: 1,
            preallocation: None,
            spare_blocks: 0,
            preallocation_profile: None,
            uma_vram_cap: UmaVramCap::FromReserved,
            uma_cap_max_redirect: None,
        }
    }
}
/// The cap on an integrated GPU's device-local memory, past which device-local requests take a
/// memory type outside the device-local heaps where the device offers one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UmaVramCap {
    /// The memory the firmware reserves for the GPU less half of it or 1 GiB, whichever is
    /// smaller; 512 MiB where the kernel driver reports no reserved memory.
    #[default]
    FromReserved,
    /// No cap: device-local requests stay in the device-local heaps.
    Off,
    /// This many bytes; zero redirects every eligible request.
    Bytes(u64),
}
impl AllocationSettings {
    /// Size of a standard block.
    pub(crate) fn standard_block_bytes(&self) -> u64 {
        match self.min_block_bytes {
            0 => DEFAULT_STANDARD_BLOCK_BYTES,
            configured => configured,
        }
    }
}

/// Resource classes use separate blocks, preserving buffer-image granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryPoolClass {
    Buffer,
    OptimalImage,
}

/// Lifetime and size bucket for blocks within a [`NativeMemoryPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockBucket {
    /// Buffers and small persistent optimal images.
    General,
    /// Large optimal images (`>= LARGE_IMAGE_THRESHOLD_BYTES`).
    LargeImage,
    /// Sparse mip tails and shared sparse tiles, kept out of full-image blocks.
    SparseMetadata,
}

/// The empty image blocks the profile's worker keeps ready while a title runs, so that the
/// render targets a title creates in a burst take held blocks and its draws do not wait for the
/// kernel to allocate one.
const HELD_SPARE_BLOCKS: usize = 8;
/// The share of the device-local budget that the usage with a new spare block stays within; the
/// worker allocates no spare block past it.
const SPARE_BUDGET_PERCENT: u64 = 90;
/// The share of the device-local budget a title's start reserves at most: its first load needs the
/// rest for the game's own memory.
const RESERVED_BUDGET_PERCENT: u64 = 50;

/// The profile keys a pool can have: one for each memory type, mapped or not.
const PROFILE_KEYS: usize = vk::MAX_MEMORY_TYPES * 2;

struct PoolPolicy {
    min_block_bytes: u64,
    retain_empty_blocks: usize,
}

/// Native blocks of one resource class. The last retained resource slice,
/// including pending submissions, keeps this owner alive.
pub(crate) struct NativeMemoryPool {
    class: MemoryPoolClass,
    pub(crate) device: Arc<Device>,
    limits: PoolPolicy,
    block_alignment: u64,
    memory_policy: crate::allocation_policy::MemoryPolicy,
    profile: Mutex<Option<crate::AllocationProfileRegistration>>,
    notifications: Mutex<()>,
    spare_blocks: std::sync::atomic::AtomicUsize,
    state: Mutex<State>,
}
struct State {
    blocks: Vec<Block>,
    next_id: u64,
    reported_keys: u64,
    /// Set once a refused standard block has been logged, so that the refusal
    /// is logged once.
    standard_block_refused: bool,
    /// The fewest blocks without live slices at once since `release_unused_blocks` last ran.
    unused_blocks: usize,
    /// How a running title holds the pool's memory, none while no title does. A held pool keeps
    /// the blocks that empty, except host-cached ones (`AllocationProfile`), and every bucket
    /// uses blocks of the standard size, so that an empty one serves any resource.
    held: Option<crate::HeldMemory>,
}
impl State {
    fn is_held(&self) -> bool {
        self.held.is_some()
    }
    /// Adds `block` in size order, for which the caller reserved room.
    fn insert(&mut self, block: Block) {
        let index = self
            .blocks
            .partition_point(|existing| existing.allocation.size <= block.allocation.size);
        self.blocks.insert(index, block);
    }
    fn empty_blocks(&self) -> usize {
        self.blocks.iter().filter(|block| block.live == 0).count()
    }
    /// Takes the blocks without live slices, which the caller drops outside the lock.
    fn take_empty_blocks(&mut self) -> Vec<Block> {
        self.unused_blocks = 0;
        self.blocks
            .extract_if(.., |block| block.live == 0)
            .collect()
    }
    /// Empty standard blocks of one memory type, mapping and bucket.
    fn empty_standard_blocks(
        &self,
        standard_bytes: u64,
        memory_type: u32,
        mapped: bool,
        bucket: BlockBucket,
    ) -> usize {
        self.blocks
            .iter()
            .filter(|block| {
                block.live == 0
                    && block.allocation.size == standard_bytes
                    && block.memory_type == memory_type
                    && block.allocation.mapped.is_some() == mapped
                    && block.bucket == bucket
            })
            .count()
    }
}
struct Block {
    id: u64,
    allocation: crate::device_memory::MemoryBlock,
    memory_type: u32,
    /// The allocate flags of the block's memory: device addresses for a
    /// block made for a buffer that has one. Such a block also takes
    /// buffers without addresses.
    allocate_flags: vk::MemoryAllocateFlags,
    /// Lifetime and size bucket served by this block.
    bucket: BlockBucket,
    ranges: Ranges,
    live: usize,
    slice_capacity: usize,
    bound: bool,
    preallocated: bool,
}

impl Block {
    /// The block's place among the pool's profile keys: its memory type and whether it is mapped.
    fn key_index(&self) -> usize {
        self.memory_type as usize * 2 + usize::from(self.allocation.mapped.is_some())
    }
    /// Whether the worker counts the block among the spare blocks of its key: an empty block of
    /// the standard size, and of the general bucket unless a title holds the pool (`held`).
    fn is_spare(&self, standard_bytes: u64, held: bool) -> bool {
        self.live == 0
            && self.allocation.size == standard_bytes
            && (held || self.bucket == BlockBucket::General)
    }
}

/// Uses up one of the places `left` still has for a key's spare blocks; false when none is left.
fn take_spare_place(left: &mut usize) -> bool {
    let taken = *left != 0;
    *left -= usize::from(taken);
    taken
}

/// One live range of a pool block. The block counts the slice in `live` and is
/// retired only when its last slice drops, so the block's memory and mapping
/// outlive every slice cut from it.
pub(crate) struct MemorySlice {
    pool: Arc<NativeMemoryPool>,
    block: u64,
    range: Range<u64>,
    /// Host address of the range start in a mapped block, resolved once at allocation.
    mapped: Option<usize>,
}
impl NativeMemoryPool {
    pub(crate) fn supports_profile_key(&self, key: crate::AllocationProfileKey) -> bool {
        key.for_buffer == (self.class == MemoryPoolClass::Buffer)
            && key.memory_type < self.device.memory.memory_type_count
            && (!key.mapped
                || self.device.memory.memory_types[key.memory_type as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
    }
    /// Allocates empty standard blocks of `key` until the pool has its spares, at most `count`.
    pub(crate) fn preallocate(&self, key: crate::AllocationProfileKey, count: usize) -> Result<()> {
        for _ in 0..count {
            if !self.allocate_empty_block(key, EmptyBlock::Spare)? {
                break;
            }
        }
        Ok(())
    }
    /// Allocates one empty standard block of `key` for the title that holds the pool.
    pub(crate) fn reserve_block(&self, key: crate::AllocationProfileKey) -> Result<Reservation> {
        if !self.is_held() {
            return Ok(Reservation::NotHeld);
        }
        Ok(
            match self.allocate_empty_block(key, EmptyBlock::Reserved)? {
                true => Reservation::Made,
                false if !self.is_held() => Reservation::NotHeld,
                false => Reservation::Refused,
            },
        )
    }
    /// Allocates one empty standard block of `key`, outside the pool's lock. False when the device
    /// refuses the block, when its use would pass the budget share of `purpose`, the integrated
    /// GPU's cap on device-local memory or the kernel driver's limit on the processor's memory
    /// the GPU maps, or when the pool no longer wants it once allocated. A
    /// block past the cap would hold memory that the policy places elsewhere, and resources take
    /// an existing block before the memory type the policy selects (`allocate_with_flags`).
    fn allocate_empty_block(
        &self,
        key: crate::AllocationProfileKey,
        purpose: EmptyBlock,
    ) -> Result<bool> {
        if !self.supports_profile_key(key) {
            return Err(Error::Unsupported(
                "allocation profile memory type or class",
            ));
        }
        let budget_percent = match purpose {
            EmptyBlock::Spare => SPARE_BUDGET_PERCENT,
            EmptyBlock::Reserved => RESERVED_BUDGET_PERCENT,
        };
        if self.memory_policy.block_over_cap(
            &self.device,
            key.memory_type,
            self.limits.min_block_bytes,
        ) || self
            .device
            .device_local_budget()
            .is_some_and(|(usage, budget)| {
                usage + self.limits.min_block_bytes > budget.saturating_mul(budget_percent) / 100
            })
        {
            return Ok(false);
        }
        let id = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !self.wants_empty_block(&state, key, purpose) {
                return Ok(false);
            }
            let id = state.next_id;
            state.next_id = id
                .checked_add(1)
                .ok_or(Error::Unsupported("memory pool identity overflow"))?;
            id
        };
        // A block whose memory has device addresses also takes buffers without one.
        let addressed = key.for_buffer && self.device.has_host_driver_device_addresses();
        let block = match self.new_block(BlockSpec {
            id,
            size: self.limits.min_block_bytes,
            memory_type: key.memory_type,
            mapped: key.mapped,
            allocate_flags: match addressed {
                true => vk::MemoryAllocateFlags::DEVICE_ADDRESS,
                false => vk::MemoryAllocateFlags::empty(),
            },
            bucket: BlockBucket::General,
            preallocated: true,
            growth: Growth::Optional,
        }) {
            Ok(block) => block,
            Err(
                Error::Vulkan(_)
                | Error::Unsupported(POOL_HEAP_REFUSAL)
                | Error::MappedMemoryShortfall(_),
            ) => return Ok(false),
            Err(error) => return Err(error),
        };
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            // The title may have ended or the spares filled up while the block was allocated.
            if !self.wants_empty_block(&state, key, purpose) {
                drop(state);
                drop(block);
                return Ok(false);
            }
            self.reserve_block_slot(&mut state)?;
            state.insert(block);
        }
        self.notify_usage(false);
        Ok(true)
    }
    /// Whether the pool takes one more empty block of `key` for `purpose`.
    fn wants_empty_block(
        &self,
        state: &State,
        key: crate::AllocationProfileKey,
        purpose: EmptyBlock,
    ) -> bool {
        match purpose {
            EmptyBlock::Reserved => state.is_held(),
            EmptyBlock::Spare => {
                let ready = state
                    .blocks
                    .iter()
                    .filter(|block| {
                        block.is_spare(self.limits.min_block_bytes, state.is_held())
                            && block.memory_type == key.memory_type
                            && block.allocation.mapped.is_some() == key.mapped
                    })
                    .count();
                ready < self.spare_target(state)
            }
        }
    }
    /// The empty blocks the profile's worker keeps ready.
    fn spare_target(&self, state: &State) -> usize {
        let configured = self.spare_blocks.load(std::sync::atomic::Ordering::Acquire);
        match state.is_held() && self.class == MemoryPoolClass::OptimalImage {
            true => configured.max(HELD_SPARE_BLOCKS),
            false => configured,
        }
    }
    pub(crate) fn is_held(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_held()
    }
    /// Keeps every block that is not host-cached until `end_hold`, as `held` says.
    pub(crate) fn hold(&self, held: crate::HeldMemory) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).held = Some(held);
    }
    /// Returns the empty blocks to the device. Blocks that empty later follow the pool's limits.
    pub(crate) fn end_hold(&self) {
        let emptied = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.held = None;
            state.take_empty_blocks()
        };
        self.return_blocks(emptied);
    }
    fn registration(&self) -> Option<crate::AllocationProfileRegistration> {
        self.profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
    /// Returns the empty blocks of this pool and of the profile's other ones to the device, spare
    /// ones included, and ends the title's reservation, which would take them again. The caller
    /// holds no pool's lock.
    #[cold]
    fn return_all_empty_blocks(&self) {
        match self.registration() {
            Some(registration) => registration
                .stop_reserving()
                .iter()
                .for_each(|pool| pool.return_own_empty_blocks()),
            None => self.return_own_empty_blocks(),
        }
    }
    fn return_own_empty_blocks(&self) {
        let emptied = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.take_empty_blocks()
        };
        self.return_blocks(emptied);
    }
    /// Asks the profile's worker to return the blocks that stayed empty
    /// (`release_unused_blocks`), so that the caller does not wait for the kernel to free them.
    pub(crate) fn request_unused_release(&self) {
        if let Some(registration) = self.registration() {
            registration.request_unused_release();
        }
    }
    /// Returns as many empty blocks to the device as stayed empty since the last call, except the
    /// spare ones, where the pool's title holds memory with [`crate::HeldMemory::ReturnUnused`].
    /// The spare ones are the standard blocks the worker keeps ready for each memory type and
    /// mapping (`wants_empty_block`): a block returned from them would be allocated again.
    /// The blocks that resources still come back to stay: allocating one again takes the kernel
    /// tens of milliseconds, in which no draw can be submitted.
    pub(crate) fn release_unused_blocks(&self) {
        let released: Vec<_> = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.held != Some(crate::HeldMemory::ReturnUnused) {
                return;
            }
            let standard_bytes = self.limits.min_block_bytes;
            let held = state.is_held();
            let mut left = [self.spare_target(&state); PROFILE_KEYS];
            let kept = state
                .blocks
                .iter()
                .filter(|block| {
                    block.is_spare(standard_bytes, held)
                        && take_spare_place(&mut left[block.key_index()])
                })
                .count();
            let unused = state.unused_blocks.saturating_sub(kept);
            self.take_blocks_beyond_spares(&mut state, unused)
        };
        self.return_blocks(released);
    }
    /// Returns every empty block to the device, except the spare ones that the settings keep
    /// ready. A pool whose memory a title or a fixed profile holds keeps them all.
    pub(crate) fn release_empty_blocks(&self) {
        let released = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.is_held() {
                return;
            }
            self.take_blocks_beyond_spares(&mut state, usize::MAX)
        };
        self.return_blocks(released);
    }
    /// Takes at most `limit` empty blocks, none of them a spare one, which the caller drops
    /// outside the lock.
    fn take_blocks_beyond_spares(&self, state: &mut State, limit: usize) -> Vec<Block> {
        let standard_bytes = self.limits.min_block_bytes;
        let held = state.is_held();
        let mut left = [self.spare_target(state); PROFILE_KEYS];
        let taken = state
            .blocks
            .extract_if(.., |block| {
                let kept = block.is_spare(standard_bytes, held)
                    && take_spare_place(&mut left[block.key_index()]);
                block.live == 0 && !kept
            })
            .take(limit)
            .collect();
        state.unused_blocks = state.empty_blocks();
        taken
    }
    /// Frees blocks taken from the pool, outside its lock, and tells the profile.
    fn return_blocks(&self, blocks: Vec<Block>) {
        if !blocks.is_empty() {
            drop(blocks);
            self.notify_usage(false);
        }
    }
    /// The free device-local bytes in the blocks of a held pool; none for a pool that returns
    /// its empty blocks. It walks the blocks, which a present does once: a running count would
    /// cost every allocation and free, which are far more frequent.
    pub(crate) fn held_free_bytes(&self) -> Option<u64> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.is_held() {
            return None;
        }
        let free = state
            .blocks
            .iter()
            .filter(|block| block.allocation.is_device_local())
            .map(|block| block.ranges.total_available())
            .sum();
        Some(free)
    }
}
/// What the profile's worker allocates an empty block for.
#[derive(Clone, Copy)]
enum EmptyBlock {
    /// One of the empty blocks kept ready (`spare_target`).
    Spare,
    /// One of the blocks a title's start reserves.
    Reserved,
}
/// The result of reserving a block for a title.
pub(crate) enum Reservation {
    Made,
    /// The device refused the block, or the title's memory would pass its share of the budget.
    Refused,
    /// No title holds the pool, or not yet.
    NotHeld,
}
impl MemorySlice {
    pub(crate) fn pool(&self) -> &Arc<NativeMemoryPool> {
        &self.pool
    }
    pub(crate) fn mapped_pointer(&self) -> Result<*const u8> {
        self.mapped
            .map(|mapped| mapped as *const u8)
            .ok_or(Error::Unsupported("unmapped pooled buffer CPU read"))
    }
}
impl Drop for MemorySlice {
    fn drop(&mut self) {
        let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        let index = state
            .blocks
            .iter()
            .position(|block| block.id == self.block)
            .unwrap();
        let held = state.is_held();
        let block = &mut state.blocks[index];
        block.ranges.free_range(self.range.clone());
        block.live -= 1;
        let empty = block.live == 0;
        let memory_type = block.memory_type;
        let mapped = block.allocation.mapped.is_some();
        let bucket = block.bucket;
        let standard_bytes = self.pool.standard_block_bytes_for(bucket, held);
        // Only standard blocks stay empty, which bounds the device memory an
        // idle pool holds; a block of a resource's own size is released.
        let reusable =
            block.allocation.size == standard_bytes && (block.bound || block.preallocated);
        let base_retain = if bucket == BlockBucket::LargeImage {
            let multiplier = (self.pool.limits.min_block_bytes / standard_bytes).max(1) as usize;
            self.pool
                .limits
                .retain_empty_blocks
                .saturating_mul(multiplier)
        } else {
            self.pool.limits.retain_empty_blocks
        };
        let retain = base_retain.max(
            self.pool
                .spare_blocks
                .load(std::sync::atomic::Ordering::Acquire),
        );
        let kept = !empty
            || (held && !self.pool.device.is_host_cached(memory_type))
            || (reusable
                && state.empty_standard_blocks(standard_bytes, memory_type, mapped, bucket)
                    <= retain);
        let retired = (!kept).then(|| state.blocks.remove(index));
        if retired.is_some() {
            state.unused_blocks = state.unused_blocks.min(state.empty_blocks());
        }
        drop(state);
        drop(retired);
        self.pool.notify_usage(true);
    }
}
impl NativeMemoryPool {
    pub(crate) fn attach_profile(
        self: &Arc<Self>,
        profile: Arc<crate::AllocationProfile>,
    ) -> Result<()> {
        if !profile.enabled() && profile.spare_blocks() == 0 {
            return Ok(());
        }
        profile.validate_device(&self.device)?;
        if self.limits.min_block_bytes != profile.block_size() {
            return Err(Error::Unsupported("allocation profile block size mismatch"));
        }
        let mut current = self.profile.lock().unwrap_or_else(|e| e.into_inner());
        if current.is_some() {
            return Err(Error::Unsupported("allocation profile already attached"));
        }
        let registration = profile.register(Arc::downgrade(self))?;
        self.spare_blocks
            .store(profile.spare_blocks(), std::sync::atomic::Ordering::Release);
        *current = Some(registration.clone());
        drop(current);
        self.notify_usage(false);
        registration.hold_while_title_runs(self);
        Ok(())
    }
    fn notify_usage(&self, schedule_spares: bool) {
        let _ordered = self.notifications.lock().unwrap_or_else(|e| e.into_inner());
        let Some(registration) = self.registration() else {
            return;
        };
        let mut usage = [crate::AllocationProfileUsage::default(); PROFILE_KEYS];
        let mut empty = [0usize; PROFILE_KEYS];
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut keys = 0u64;
        for block in &state.blocks {
            let index = block.key_index();
            keys |= 1 << index;
            if block.allocation.size == self.limits.min_block_bytes {
                usage[index].standard_blocks += 1;
                usage[index].used_standard_bytes +=
                    block.allocation.size - block.ranges.total_available();
                empty[index] += usize::from(block.live == 0);
            }
        }
        let reported = keys | state.reported_keys;
        state.reported_keys = keys;
        let target = self.spare_target(&state);
        drop(state);
        for index in 0..PROFILE_KEYS {
            if reported & (1 << index) != 0 {
                let key = crate::AllocationProfileKey {
                    memory_type: (index / 2) as u32,
                    for_buffer: self.class == MemoryPoolClass::Buffer,
                    mapped: index % 2 != 0,
                };
                registration.update(key, usage[index]);
                if schedule_spares && target != 0 {
                    registration.request_spares(key, target.saturating_sub(empty[index]));
                }
            }
        }
    }
    pub(crate) fn class(&self) -> MemoryPoolClass {
        self.class
    }
    pub(crate) fn memory_policy(&self) -> crate::allocation_policy::MemoryPolicy {
        self.memory_policy
    }
    pub(crate) fn allocation_policy(
        device: Arc<Device>,
        settings: &AllocationSettings,
        class: MemoryPoolClass,
    ) -> Result<Arc<Self>> {
        let count = device.limits().max_memory_allocation_count;
        if count == 0 {
            return Err(Error::Unsupported("memory pool block allocation count"));
        }
        let block_alignment =
            ((16u64 * 1024 * 1024 * 1024) / u64::from(count)).min(i32::MAX as u64);
        let limits = PoolPolicy {
            min_block_bytes: settings.standard_block_bytes(),
            retain_empty_blocks: settings.keep_empty_blocks.min(i32::MAX as usize),
        };
        Self::new_aligned(device, limits, block_alignment, settings, class)
    }
    pub(crate) fn for_domain(
        device: Arc<Device>,
        class: MemoryPoolClass,
        settings: &AllocationSettings,
        profile: Arc<crate::AllocationProfile>,
    ) -> Result<Arc<Self>> {
        let pool = Self::allocation_policy(device, settings, class)?;
        pool.attach_profile(profile)?;
        Ok(pool)
    }
    fn new_aligned(
        device: Arc<Device>,
        limits: PoolPolicy,
        block_alignment: u64,
        settings: &AllocationSettings,
        class: MemoryPoolClass,
    ) -> Result<Arc<Self>> {
        let memory_policy = crate::allocation_policy::MemoryPolicy::new(&device, settings)?;
        if limits.min_block_bytes > (usize::MAX / 4) as u64 {
            return Err(Error::Unsupported("native memory pool limits"));
        }
        Ok(Arc::new(Self {
            class,
            device,
            limits,
            block_alignment,
            memory_policy,
            profile: Mutex::new(None),
            notifications: Mutex::new(()),
            spare_blocks: std::sync::atomic::AtomicUsize::new(0),
            state: Mutex::new(State {
                blocks: Vec::new(),
                next_id: 0,
                reported_keys: 0,
                standard_block_refused: false,
                unused_blocks: 0,
                held: None,
            }),
        }))
    }
    /// A slice for a buffer in a block whose memory has at least
    /// `allocate_flags`.
    pub(crate) fn allocate_in_class(
        self: &Arc<Self>,
        requirements: vk::MemoryRequirements,
        class: crate::buffer_memory::BufferMemoryClass,
        allocate_flags: vk::MemoryAllocateFlags,
    ) -> Result<(vk::DeviceMemory, u32, MemorySlice)> {
        if self.class != MemoryPoolClass::Buffer {
            return Err(Error::Unsupported("buffer allocation in image pool"));
        }
        self.allocate_with_flags(
            requirements,
            class.flags(),
            class.mapped(),
            allocate_flags,
            BlockBucket::General,
        )
    }
    pub(crate) fn allocate_image(
        self: &Arc<Self>,
        requirements: vk::MemoryRequirements,
    ) -> Result<(vk::DeviceMemory, u32, MemorySlice)> {
        let bucket = if requirements.size >= LARGE_IMAGE_THRESHOLD_BYTES {
            BlockBucket::LargeImage
        } else {
            BlockBucket::General
        };
        self.allocate_image_in_bucket(requirements, bucket)
    }
    pub(crate) fn allocate_image_in_bucket(
        self: &Arc<Self>,
        requirements: vk::MemoryRequirements,
        bucket: BlockBucket,
    ) -> Result<(vk::DeviceMemory, u32, MemorySlice)> {
        if self.class != MemoryPoolClass::OptimalImage {
            return Err(Error::Unsupported("image allocation in memory pool"));
        }
        self.allocate_with_flags(
            requirements,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
            vk::MemoryAllocateFlags::empty(),
            bucket,
        )
    }
    fn allocate_with_flags(
        self: &Arc<Self>,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
        mapped: bool,
        allocate_flags: vk::MemoryAllocateFlags,
        bucket: BlockBucket,
    ) -> Result<(vk::DeviceMemory, u32, MemorySlice)> {
        if let Some(kind) = self.memory_policy.type_past_cap(
            &self.device,
            requirements.memory_type_bits,
            requirements.size,
            flags,
        ) {
            match self.allocate_selected(requirements, kind, mapped, allocate_flags, bucket, false)
            {
                Ok(allocation) => return Ok(allocation),
                Err(Error::Unsupported("memory pool no existing capacity")) => {}
                Err(error) => return Err(error),
            }
        }
        let kind = self
            .memory_policy
            .select(&self.device, requirements, flags)
            .map_err(|_| Error::Unsupported("native memory class unavailable"))?;
        self.allocate_selected(requirements, kind, mapped, allocate_flags, bucket, true)
    }
    /// The size of a standard block of `bucket`, in a pool that a title holds when `held`.
    fn standard_block_bytes_for(&self, bucket: BlockBucket, held: bool) -> u64 {
        if held {
            return self.limits.min_block_bytes;
        }
        match bucket {
            BlockBucket::General => self.limits.min_block_bytes,
            BlockBucket::LargeImage => {
                let cap = if large_device_local_heap(&self.device) {
                    LARGE_HEAP_LARGE_IMAGE_BLOCK_BYTES
                } else {
                    SMALL_HEAP_LARGE_IMAGE_BLOCK_BYTES
                };
                self.limits.min_block_bytes.min(cap)
            }
            BlockBucket::SparseMetadata => {
                self.limits.min_block_bytes.min(SPARSE_METADATA_BLOCK_BYTES)
            }
        }
    }
    fn allocate_selected(
        self: &Arc<Self>,
        requirements: vk::MemoryRequirements,
        kind: u32,
        mapped: bool,
        allocate_flags: vk::MemoryAllocateFlags,
        bucket: BlockBucket,
        allow_new_block: bool,
    ) -> Result<(vk::DeviceMemory, u32, MemorySlice)> {
        if requirements.size == 0
            || requirements.size > (usize::MAX / 4) as u64
            || !requirements.alignment.is_power_of_two()
            || requirements.alignment > (usize::MAX / 4) as u64
        {
            return Err(Error::Unsupported("memory pool native extent"));
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let fits = |block: &Block| {
            block.memory_type == kind
                && block.allocation.mapped.is_some() == mapped
                && block.allocate_flags.contains(allocate_flags)
        };
        // An empty block of another bucket joins this one before the device allocates.
        for joins in [false, true] {
            for block in &mut state.blocks {
                let serves = match joins {
                    false => block.bucket == bucket,
                    true => block.live == 0,
                };
                if serves
                    && fits(block)
                    && let Some(selected) = block
                        .ranges
                        .select(requirements.size, requirements.alignment)
                {
                    if block.live == block.slice_capacity {
                        self.grow_slice_capacity(block)?;
                    }
                    let range = block.ranges.allocate(selected);
                    let was_empty = block.live == 0;
                    block.live += 1;
                    block.bucket = bucket;
                    let result = (
                        block.allocation.memory,
                        kind,
                        MemorySlice {
                            pool: self.clone(),
                            block: block.id,
                            mapped: block.host_pointer(&range),
                            range,
                        },
                    );
                    if was_empty {
                        state.unused_blocks = state.unused_blocks.min(state.empty_blocks());
                    }
                    drop(state);
                    self.notify_usage(true);
                    return Ok(result);
                }
            }
        }
        if !allow_new_block {
            return Err(Error::Unsupported("memory pool no existing capacity"));
        }
        let id = state.next_id;
        state.next_id = id
            .checked_add(1)
            .ok_or(Error::Unsupported("memory pool identity overflow"))?;
        // Vulkan alignment applies to selected offsets; a block's size need
        // not be an alignment multiple.
        let own_size = rounded_block_size(requirements.size, self.block_alignment)?;
        let standard_size = own_size.max(self.standard_block_bytes_for(bucket, state.is_held()));
        self.reserve_block_slot(&mut state)?;
        let mut refused = None;
        // A block of the resource's own size follows a standard block refused, and a standard
        // block follows the held empty blocks freed: only the last try's refusal fails the game.
        let own_size_follows = own_size < standard_size;
        let standard_growth = match own_size_follows {
            true => Growth::Optional,
            false => Growth::Required,
        };
        let base_spec = BlockSpec {
            id,
            size: standard_size,
            memory_type: kind,
            mapped,
            allocate_flags,
            bucket,
            preallocated: false,
            growth: match state.is_held() {
                true => Growth::Optional,
                false => standard_growth,
            },
        };
        let mut created = self.new_block(base_spec);
        if state.is_held()
            && matches!(
                created,
                Err(Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                    | Error::MappedMemoryShortfall(_))
            )
        {
            // The empty blocks are too small, of another kind or of another pool: their memory
            // serves this one.
            drop(state);
            self.return_all_empty_blocks();
            created = self.new_block(BlockSpec {
                growth: standard_growth,
                ..base_spec
            });
            state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.reserve_block_slot(&mut state)?;
        }
        let mut block = match created {
            // A heap without room for a standard block may still hold the
            // resource alone. `new_block` compares the size with the heap
            // before the device memory owner does, so its refusal is the one
            // an oversized standard block gets.
            Err(
                error @ (Error::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                | Error::Unsupported(POOL_HEAP_REFUSAL)
                | Error::MappedMemoryShortfall(_)),
            ) if own_size_follows => {
                refused = Some(error);
                self.new_block(BlockSpec {
                    size: own_size,
                    growth: Growth::Required,
                    ..base_spec
                })?
            }
            block => block?,
        };
        let memory = block.allocation.memory;
        let range = block
            .ranges
            .allocate_range_aligned(requirements.size, requirements.alignment)
            .map_err(|_| Error::Unsupported("memory pool fresh block extent"))?;
        block.live = 1;
        let mapped = block.host_pointer(&range);
        state.insert(block);
        let result = (
            memory,
            kind,
            MemorySlice {
                pool: self.clone(),
                block: id,
                mapped,
                range,
            },
        );
        let unreported =
            refused.filter(|_| !std::mem::replace(&mut state.standard_block_refused, true));
        drop(state);
        if let Some(error) = unreported {
            log::warn!(target: "Gpu", "Device memory type {kind} refused a standard block of {standard_size} bytes ({error}); resources get blocks of their own size while it does");
        }
        self.notify_usage(true);
        Ok(result)
    }
    /// Room for one more block, so that inserting it cannot fail.
    fn reserve_block_slot(&self, state: &mut State) -> Result<()> {
        state
            .blocks
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("memory pool table allocation"))
    }
    /// Room for twice the block's live slices, so that freeing one cannot
    /// allocate in `Drop`.
    fn grow_slice_capacity(&self, block: &mut Block) -> Result<()> {
        let capacity = block
            .slice_capacity
            .checked_mul(2)
            .ok_or(Error::Unsupported("memory pool slice capacity overflow"))?;
        block.ranges.reserve(capacity)?;
        block.slice_capacity = capacity;
        Ok(())
    }
    fn new_block(&self, spec: BlockSpec) -> Result<Block> {
        let BlockSpec {
            id,
            size,
            memory_type: kind,
            mapped,
            allocate_flags,
            bucket,
            preallocated,
            growth,
        } = spec;
        // The range table starts with room for one slice and doubles as
        // slices are added (`grow_slice_capacity`).
        let slice_capacity = 1;
        if size == 0 || size > (usize::MAX / 4) as u64 {
            return Err(Error::Unsupported("memory pool block size overflow"));
        }
        let heap = self.device.memory.memory_types[kind as usize].heap_index as usize;
        if size > self.device.memory.memory_heaps[heap].size {
            return Err(Error::Unsupported(POOL_HEAP_REFUSAL));
        }
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(kind);
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(allocate_flags);
        if !allocate_flags.is_empty() {
            info = info.push_next(&mut flags_info);
        }
        let allocation =
            crate::device_memory::MemoryBlock::new(self.device.clone(), &info, mapped, growth)?;
        Ok(Block {
            id,
            allocation,
            memory_type: kind,
            allocate_flags,
            bucket,
            ranges: Ranges::new(size, slice_capacity)?,
            live: 0,
            slice_capacity,
            bound: false,
            preallocated,
        })
    }
}
#[derive(Clone, Copy)]
struct BlockSpec {
    id: u64,
    size: u64,
    memory_type: u32,
    mapped: bool,
    allocate_flags: vk::MemoryAllocateFlags,
    bucket: BlockBucket,
    preallocated: bool,
    /// What a refusal under the kernel driver's limit on the processor's memory the GPU maps
    /// means to the caller.
    growth: Growth,
}
impl Block {
    /// Host address of the range start, if the block is mapped.
    fn host_pointer(&self, range: &Range<u64>) -> Option<usize> {
        self.allocation
            .mapped
            .map(|base| base + range.start as usize)
    }
}
impl MemorySlice {
    pub(crate) fn commit_binding(&self) {
        let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .blocks
            .iter_mut()
            .find(|block| block.id == self.block)
            .unwrap()
            .bound = true;
    }
    pub(crate) fn size(&self) -> u64 {
        self.range.end - self.range.start
    }
    pub(crate) fn offset(&self) -> u64 {
        self.range.start
    }
}

// Use mask rounding even for non-power-of-two automatic block alignments.
// Wrapped or undersized extents are invalid input.
fn rounded_block_size(size: u64, alignment: u64) -> Result<u64> {
    let mask = alignment
        .checked_sub(1)
        .ok_or(Error::Unsupported("memory pool block alignment"))?;
    let rounded = size
        .checked_add(mask)
        .map(|n| n & !mask)
        .ok_or(Error::Unsupported("memory pool block size overflow"))?;
    if rounded < size {
        return Err(Error::Unsupported("memory pool block extent is undersized"));
    }
    Ok(rounded)
}
#[cfg(test)]
mod tests {
    use super::rounded_block_size;
    #[test]
    fn block_growth_aligns_and_rejects_invalid_extents() {
        assert_eq!(rounded_block_size(64, 4).unwrap(), 64);
        assert_eq!(rounded_block_size(6 << 20, 4 << 20).unwrap(), 8 << 20);
        assert_eq!(rounded_block_size(4096, i32::MAX as u64).unwrap(), 1 << 31);
        assert!(rounded_block_size(u64::MAX, 4).is_err());
        assert!(rounded_block_size(64, 0).is_err());
    }

    #[cfg(feature = "fault-injection")]
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn pool_grows_and_retains_only_live_native_storage() {
        use super::*;

        let instance = crate::Instance::new(&[], true).unwrap();
        let validation = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        drop(queue);
        let before = device.memory_stats();
        let settings = AllocationSettings {
            min_block_bytes: 2 * 1024 * 1024,
            preallocation: Some(false),
            uma_vram_cap: UmaVramCap::Off,
            ..Default::default()
        };
        struct Observed {
            initial_blocks: u64,
            reused: bool,
            grown_blocks: u64,
            held: bool,
            released: bool,
            byte: u8,
            reused_byte: u8,
            others_intact: bool,
        }
        // The first byte of a slice's mapping.
        let write = |slice: &MemorySlice, byte: u8| -> Result<()> {
            // SAFETY: every slice is at least one byte; only this thread
            // accesses the mapping.
            unsafe { jinnxd_memory::copy::write(slice.mapped_pointer()?.cast_mut(), &[byte]) };
            Ok(())
        };
        let read = |slice: &MemorySlice| -> Result<u8> {
            let mut byte = [0];
            // SAFETY: as for `write`.
            unsafe { jinnxd_memory::copy::read(slice.mapped_pointer()?, &mut byte) };
            Ok(byte[0])
        };
        let result = (|| -> Result<Observed> {
            let profile = crate::AllocationProfile::lazy(&device, &settings);
            let pool = NativeMemoryPool::for_domain(
                device.clone(),
                MemoryPoolClass::Buffer,
                &settings,
                profile,
            )?;
            let tiny = vk::MemoryRequirements {
                size: 1,
                alignment: 1,
                memory_type_bits: u32::MAX,
            };
            let class = crate::graphics::BufferMemoryClass::HostMapped;
            let (_, _, retained) =
                pool.allocate_in_class(tiny, class, vk::MemoryAllocateFlags::empty())?;
            write(&retained, 0x5a)?;
            let mut slices = Vec::new();
            for _ in 0..1024 {
                slices.push(
                    pool.allocate_in_class(tiny, class, vk::MemoryAllocateFlags::empty())?
                        .2,
                );
            }
            let initial_blocks = device.memory_stats().blocks - before.blocks;
            let hole = slices.swap_remove(512);
            let old_range = hole.range.clone();
            let old_block = hole.block;
            drop(hole);
            let replacement = pool
                .allocate_in_class(tiny, class, vk::MemoryAllocateFlags::empty())?
                .2;
            let reused = replacement.block == old_block && replacement.range == old_range;
            write(&replacement, 0xa5)?;
            // The other slices get bytes below the replacement's 0xa5,
            // written after it: a replacement mapped onto any of them reads
            // back that slice's byte instead of 0xa5.
            let slice_byte = |index: usize| (index % 0xa5) as u8;
            for (index, slice) in slices.iter().enumerate() {
                write(slice, slice_byte(index))?;
            }
            let size = rounded_block_size(pool.block_alignment, pool.block_alignment)?
                .max(settings.min_block_bytes);
            let large = vk::MemoryRequirements { size, ..tiny };
            let mut blocks = Vec::new();
            for _ in 0..65 {
                blocks.push(
                    pool.allocate_in_class(large, class, vk::MemoryAllocateFlags::empty())?
                        .2,
                );
            }
            let grown_blocks = device.memory_stats().blocks - before.blocks;
            let reused_byte = read(&replacement)?;
            let mut others_intact = true;
            for (index, slice) in slices.iter().enumerate() {
                others_intact &= read(slice)? == slice_byte(index);
            }
            drop(replacement);
            drop(blocks);
            drop(slices);
            let weak = Arc::downgrade(&pool);
            drop(pool);
            let held = weak.upgrade().is_some();
            let byte = read(&retained)?;
            drop(retained);
            Ok(Observed {
                initial_blocks,
                reused,
                grown_blocks,
                held,
                released: weak.upgrade().is_none(),
                byte,
                reused_byte,
                others_intact,
            })
        })();
        let after = device.memory_stats();
        let observed = result.unwrap();
        assert_eq!(observed.initial_blocks, 1);
        assert!(observed.reused);
        assert_eq!(observed.grown_blocks, 66);
        assert_eq!(observed.reused_byte, 0xa5);
        assert!(observed.others_intact);
        assert!(observed.held);
        assert!(observed.released);
        assert_eq!(observed.byte, 0x5a);
        assert_eq!(after, before);
        assert!(
            validation.messages().is_empty(),
            "{:?}",
            validation.messages()
        );
    }
}
