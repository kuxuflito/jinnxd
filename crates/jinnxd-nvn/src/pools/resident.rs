//! VRAM-resident memory pools for discrete and importless Vulkan devices.
//!
//! Guest RAM (`GuestBacking`) remains the CPU home of every pool so guest page addresses never
//! point at uncached BAR or device memory. On first GPU use, each 64 MiB chunk is allocated in
//! `DEVICE_LOCAL` VRAM (or `HostMapped` / ReBAR `DeviceLocalMapped` for small uncached chunks,
//! and host memory for chunks demoted for CPU traffic) and populated from resident OS pages via
//! `GuestBacking::resident_ranges`.
//! Ongoing CPU-to-GPU coherency uses 4 KiB write-watch (`HOST_DRIVER_BUFFER_RESOURCE` with
//! `RegionFlags::WRITE_NOTICES`: stores that know of write notices mark their pages written
//! instead of faulting), and GPU-to-CPU coherency uses lazy fault-driven `BufferSave` readback
//! on `ResourceRegistration::arm`.
mod eviction;
mod import_writes;
mod page_copies;
mod save;
mod segment_reads;
mod sync;
mod upload;

use super::{
    ADDRESS_SPACE_SIZE, DEVICE_ADDRESS_ALIGNMENT, NewPool, ReleasedWord, Reported,
    live::{LivePool, LivePools},
    unsupported,
};
use crate::memory::CpuAccess;
use import_writes::ImportWrites;
use jinnxd_gpu::{FinalizedPools, HostDriverError, PoolRegistration};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{
    DirtyNotices, HOST_DRIVER_BUFFER_RESOURCE, MultiRegionHandle, PAGE_BITS, PAGE_SIZE,
    RegionFlags, RegionHandle, ResourceRegistration,
};
use jinnxd_vulkan::{
    Device,
    driver::{
        BufferIndex, DriverPoolBuffer, DriverRange, DriverRecorder, LoadOrder, Parts,
        PoolBufferPlacement,
    },
    gal::{BufferAccess, ThreadedRenderer},
};
use save::{BufferSave, ChunkWrite, ReadbackRing};
use std::{
    collections::BTreeSet,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use upload::{UploadRun, upload_chunk, upload_runs};

/// Maximum byte span of one resident chunk buffer.
pub(super) const CHUNK_BYTES: u64 = 64 << 20;
/// `CPU_UNCACHED` chunks at or below this size use host-visible mappings directly.
const TINY_UNCACHED_BYTES: u64 = 256 << 10;
/// `VK_EXT_memory_budget` usage threshold that triggers idle LRU chunk eviction.
const BUDGET_PRESSURE_PERCENT: u64 = 93;
/// Divides the largest device-local heap into the most bytes device-local resident chunks take.
const DEVICE_LOCAL_HEAP_SHARE: u64 = 4;
/// The most bytes one upload stages at once.
pub(crate) const UPLOAD_SLICE_BYTES: u64 = 4 << 20;

/// Resident chunk collections and VRAM residency state for all live pools on discrete GPUs.
pub(crate) struct ResidentPools {
    renderer: ThreadedRenderer,
    parts: Arc<Parts>,
    finalized: FinalizedPools,
    memory: RetainedProcessMemory,
    pools: Vec<Option<ResidentPool>>,
    /// Live pools indexed by storage range so overlap and scan loops skip finalized pool slots.
    live_pools: LivePools,
    /// The frames presented since the start, which the chunks' fault readbacks read on guest
    /// threads.
    frame: Arc<AtomicU64>,
    any_dirty_hot: Arc<AtomicBool>,
    readback_ring: Option<ReadbackRing>,
    has_rebar: bool,
    resident_device_local_bytes: u64,
    max_device_local_bytes: u64,
    over_vram_budget: bool,
    /// The device-local `(usage, budget)` read at the last present, or at creation before it:
    /// the kernel is asked once a frame.
    budget: Option<(u64, u64)>,
    /// `resident_device_local_bytes` when `budget` was read.
    resident_bytes_at_budget: u64,
    /// `device.memory_stats().device_local_bytes` when `budget` was read, so pooled block growth
    /// between presents is counted in `budget_usage` immediately.
    device_local_bytes_at_budget: u64,
    cpu_mappable_chunks: usize,
    any_needs_rearm: Arc<AtomicBool>,
    any_chunk_dirty: Arc<AtomicBool>,
    /// The chunks with write tracking, by guest start, pool and chunk index.
    tracked_chunks: BTreeSet<(u64, u32, usize)>,
    /// With segment units, the chunks whose write tracking reported writes since
    /// `pending_uploads` last took them, by `chunk_key`.
    dirty_notices: Arc<DirtyNotices>,
    /// The keys `pending_uploads` takes, kept for their allocation.
    notice_keys: Vec<u64>,
    last_bda_epoch: u64,
    /// A sync's dirty and written pages, kept for their allocation.
    dirty_candidates: Vec<usize>,
    /// An arm's pages with an announced noticed store, kept for their allocation.
    announced_pages: Vec<usize>,
    /// A sync's candidates with an unsaved GPU write, kept for their allocation.
    gpu_written_candidates: Vec<usize>,
    /// A sync's upload, kept for its allocation.
    upload_runs: Vec<UploadRun>,
    /// The guest bytes a sync read for its upload, kept for their allocation.
    upload_scratch: Vec<u8>,
    /// Whether chunks back the units of the GPU address space's segments: their grid follows
    /// the unit grid, their memory is unit-aligned, and a unit that holds bytes of two pools
    /// shows the import, never a chunk (`refresh_shared_units`).
    segment_units: bool,
    /// Whether the segments' units bind device memory only: every unit a pool holds bytes of
    /// shows a home the address space owns, every chunk arrives with its pool and stays until
    /// the pool's release, and a chunk is a view of the segment over its units (except the
    /// chunks of a pool `segment_view` declines, which hold memory of their own). Nothing
    /// takes an import, moves to host memory or is evicted.
    unit_homes: bool,
    /// The guest bytes of the chunks put on probation since the last `take_probation`.
    probation: Vec<Range<u64>>,
    /// The last frame a program accessed addresses in.
    address_frame: u64,
    /// The chunks budget pressure evicted after their probation spanned a program that
    /// accesses addresses, which records no use: they return to device memory once the budget
    /// has room.
    evicted_addressed: Vec<(u32, usize)>,
    /// The segment units draws read through address segments in the open epoch.
    segment_reads: segment_reads::SegmentReads,
}

/// The bytes of a unit of the GPU address space's segments.
const UNIT_BYTES: u64 = jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

/// The memory a chunk is created in.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChunkMemory {
    /// The memory the pool's CPU access and the chunk's demotion select.
    ByPolicy,
    /// Host memory, for a pool without an import fallback that the address tables reach.
    HostMemory,
}

/// Where a buffer range of a resident pool lies.
pub(crate) enum BufferHome {
    /// In a present chunk, or past what one chunk holds: the resident path resolves it.
    Resident,
    /// On the import fallback.
    Import,
    /// In chunk `.0`, absent, which the range materializes.
    Absent(usize),
}

/// Where a chunk's first bytes come from.
pub(crate) enum ChunkContents {
    /// The guest pages as the CPU reads them when the chunk is recorded, on a device without
    /// address segments, whose chunks arrive at their first use.
    GuestPages,
    /// Copies on the GPU in command order.
    Copied {
        /// Ranges that show the chunk's guest pages, each with its offset in the chunk.
        sources: Vec<(DriverRange, u64)>,
        /// The guest ranges of recorded GPU writes that may not have finished.
        unfinished: Vec<Range<u64>>,
    },
}

/// Placed resident chunk range together with any chunk guest range newly materialized for it.
pub(crate) struct PlacedRange {
    pub(crate) range: DriverRange,
    pub(crate) newly_materialized: Option<Range<u64>>,
}

struct ResidentPool {
    registration: PoolRegistration,
    storage: u64,
    size: u64,
    /// Where the pool's chunk grid starts: its storage, or on a device whose chunks back address
    /// segment units, the unit boundary at or below it.
    chunk_base: u64,
    cpu_access: CpuAccess,
    cpu_mappable: bool,
    /// Whether GPU writes are saved back into guest RAM when the CPU reads them: the game can
    /// map the pool, or the driver reads shader code from it.
    saves_gpu_writes: bool,
    physical: bool,
    compressible: bool,
    chunks: Vec<Option<ResidentChunk>>,
    /// Per chunk, whether CPU traffic demoted it out of device-local memory.
    demoted: Vec<bool>,
    has_images: Vec<bool>,
    bound_as_buffer: Vec<bool>,
    evicted_to_fallback: Vec<bool>,
    /// Per chunk, whether its arrival is queued for the end of the command.
    arriving: Vec<bool>,
    /// Per chunk, with segment units, whether it takes the import fallback so that every unit
    /// shows one home: a unit it holds also holds bytes of another live pool, the pool is a
    /// physical pool off the unit grid, whose virtual units no chunk unit lines up with, or
    /// trimming `chunk_bytes` left the chunk no bytes.
    shares_units: Vec<bool>,
    /// The pool bytes its chunks hold: all of them, or with segment units, all but a first or
    /// last unit that holds bytes of another live pool, which shows the import. Only a pool
    /// `in_segments` trims those units: a range over a trimmed unit and a chunk resolves
    /// through the segments, which show both.
    chunk_bytes: Range<u64>,
    /// Whether the address segments show the pool's storage at its own GPU address
    /// (`HostPool::in_segments`), so that it trims a shared first or last unit off its chunks
    /// (`chunk_bytes`) rather than sending the chunk that holds it to the import.
    in_segments: bool,
    /// Per chunk, whether its buffer ranges take the import while it is absent, whatever the
    /// budget: it takes the import fallback (`takes_import`) or was evicted to it.
    on_import: Vec<bool>,
    /// Whether the chunks are views of the segments over the homes of the pool's units, which
    /// hold the pool's bytes; otherwise they hold memory of their own.
    segment_view: bool,
}

struct ResidentChunk {
    buffer: DriverPoolBuffer,
    guest_start: u64,
    size: u64,
    last_used_frame: u64,
    /// The frame budget pressure first chose the chunk for eviction while a use through an
    /// address segment could leave `last_used_frame` behind: it is evicted when chosen again
    /// without a use since.
    probation: Option<u64>,
    last_touched_epoch: u64,
    sync_uploads_this_frame: u32,
    consecutive_upload_frames: u8,
    tracking: Option<ChunkTracking>,
}

struct ResidentRegistration(ResourceRegistration);
// SAFETY: A `ResourceRegistration` is `!Send` because its owner reads and writes its cells
// without synchronization, so it must stay on one thread. No `ResidentRegistration` exists before the executor reaches its GPU thread:
// the executor moves there while its pools are `PoolBacking::Unstarted`, and registrations are
// created only by GPU writes the executor records there. `HostPools` never leaves that thread
// afterwards, so each registration is created, used and dropped on one thread.
unsafe impl Send for ResidentRegistration {}

/// A chunk's fault readback and the registration whose action runs it.
type ChunkSave = (Arc<BufferSave>, ResidentRegistration);

/// Runs `save`, a save of guest range `address..address + size` outside the fault action, while
/// it holds the chunk's fault action and traps the range's pages that hold a snapshot: no fault
/// action saves the chunk meanwhile, and no guest write lands in a page while the save merges
/// it. Afterwards it lifts the trap of those pages that the save left with no unsaved GPU
/// write, which the CPU then reaches without a fault.
fn save_held<R>(
    (save, registration): &ChunkSave,
    (address, size): (u64, u64),
    run: impl FnOnce(&BufferSave) -> Result<R, HostDriverError>,
) -> Result<R, HostDriverError> {
    let _hold = registration.0.hold_actions();
    let spans = save.snapshot_spans(address, size);
    for &(span_address, span_size) in &spans {
        registration.0.arm(span_address, span_size)?;
    }
    let result = run(save)?;
    for (span_address, span_size) in spans {
        registration.0.release(span_address, span_size)?;
    }
    Ok(result)
}

/// Saves the GPU writes on `rel_range` (chunk-relative bytes inside the chunk starting at
/// `guest_start`) back to guest memory outside the fault action. It waits for their epochs
/// before it holds the chunk's actions, so no guest access to the chunk waits for the GPU
/// behind it; under the hold it saves the pages whose writes the wait completed.
fn flush_chunk_range(
    chunk_save: &ChunkSave,
    guest_start: u64,
    rel_range: Range<u64>,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    let Some(completed) = chunk_save.0.wait_for_range(&rel_range, recorder)? else {
        return Ok(());
    };
    let range = (
        guest_start + rel_range.start,
        rel_range.end - rel_range.start,
    );
    save_held(chunk_save, range, |save| {
        save.save_completed_range(rel_range, completed)
    })
}

struct ChunkTracking {
    handles: MultiRegionHandle,
    /// Whether the chunk's pages take write notices. Written marks and announcements are kept
    /// per guest page and one chunk takes them, so a chunk takes notices only when no other
    /// tracked chunk overlapped it when it started. A chunk that starts over another tracks its
    /// pages without notices. While its handle for a page is clean, the page is no notice page,
    /// and a CPU write to it faults into each chunk's dirty bits. While that handle is dirty,
    /// the page can be a notice page of the other chunk; this chunk reads the page again at its
    /// next sync after protecting it, which ends the notice, so a store that lands before the
    /// read is in the bytes read and one that lands after takes the tracking event at its
    /// second notice check.
    noticed: bool,
    save: Option<ChunkSave>,
    /// GPU writes to the chunk's guest pages that may not have finished.
    import_writes: Option<Arc<ImportWrites>>,
    /// Whether CPU writes on a page with an unsaved GPU write and no snapshot were reported,
    /// which happens once per chunk.
    reported_unknown_ancestor: bool,
}

/// Decides Vulkan buffer placement for a chunk from pool access policy and device capabilities.
fn chunk_access(
    cpu_access: CpuAccess,
    chunk_size: u64,
    demoted: bool,
    has_rebar: bool,
) -> BufferAccess {
    if demoted {
        return BufferAccess::HOST_MEMORY;
    }
    match cpu_access {
        CpuAccess::NoAccess | CpuAccess::Cached => BufferAccess::DEVICE_MEMORY,
        CpuAccess::Uncached => {
            if chunk_size <= TINY_UNCACHED_BYTES {
                if has_rebar {
                    BufferAccess::DEVICE_MEMORY_MAPPED
                } else {
                    BufferAccess::HOST_MEMORY
                }
            } else {
                BufferAccess::DEVICE_MEMORY
            }
        }
    }
}

impl ResidentPools {
    pub(crate) fn new(
        device: Arc<Device>,
        renderer: ThreadedRenderer,
        parts: Arc<Parts>,
        finalized: FinalizedPools,
        memory: RetainedProcessMemory,
        segment_units: bool,
    ) -> Self {
        let has_rebar = device.has_rebar_device_local();
        let unit_homes = device.segment_unit_homes();
        let max_device_local_bytes = device.largest_device_local_heap() / DEVICE_LOCAL_HEAP_SHARE;
        let budget = device.device_local_budget();
        let device_local_bytes_at_budget = device.memory_stats().device_local_bytes;
        Self {
            renderer,
            parts,
            finalized,
            memory,
            pools: Vec::new(),
            live_pools: LivePools::default(),
            frame: Arc::new(AtomicU64::new(0)),
            any_dirty_hot: Arc::new(AtomicBool::new(false)),
            readback_ring: None,
            has_rebar,
            resident_device_local_bytes: 0,
            max_device_local_bytes,
            over_vram_budget: false,
            budget,
            resident_bytes_at_budget: 0,
            device_local_bytes_at_budget,
            cpu_mappable_chunks: 0,
            any_needs_rearm: Arc::new(AtomicBool::new(false)),
            any_chunk_dirty: Arc::new(AtomicBool::new(false)),
            tracked_chunks: BTreeSet::new(),
            dirty_notices: Arc::default(),
            notice_keys: Vec::new(),
            last_bda_epoch: 0,
            dirty_candidates: Vec::new(),
            announced_pages: Vec::new(),
            gpu_written_candidates: Vec::new(),
            upload_runs: Vec::new(),
            upload_scratch: Vec::new(),
            segment_units,
            unit_homes,
            probation: Vec::new(),
            address_frame: 0,
            evicted_addressed: Vec::new(),
            segment_reads: segment_reads::SegmentReads::new(),
        }
    }

    /// Marks `(start, size)` as read through address segments in `epoch`, so later CPU uploads
    /// to its chunks in the same open epoch stay in command order.
    pub(crate) fn record_segment_read(&mut self, start: u64, size: u64, epoch: u64) {
        self.segment_reads.record(start, size, epoch);
    }

    /// Whether `(guest_start, size)` may have been read through address segments during
    /// `epoch`.
    pub(super) fn segment_read_in_epoch(&self, guest_start: u64, size: u64, epoch: u64) -> bool {
        self.segment_reads.read_in_epoch(guest_start, size, epoch)
    }

    /// The frames presented since the start.
    fn frame(&self) -> u64 {
        self.frame.load(Ordering::Relaxed)
    }

    /// Whether the segments' units show homes of device memory (`ResidentPools::unit_homes`).
    pub(crate) fn unit_homes(&self) -> bool {
        self.unit_homes
    }

    pub(crate) fn has_cpu_mappable_chunks(&self) -> bool {
        self.cpu_mappable_chunks != 0
    }

    /// Whether a chunk may hold CPU writes that `pending_uploads` does not report: without
    /// segment units the chunks post no dirty notices, only the dirty summary and their
    /// written pages.
    pub(crate) fn may_have_unnoticed_writes(&self) -> bool {
        !self.segment_units
            && (self
                .any_chunk_dirty
                .load(std::sync::atomic::Ordering::Acquire)
                || self.any_chunk_written())
    }

    pub(crate) fn note_image_range(&mut self, id: u32, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let Some(pool) = self.pools.get_mut(id as usize).and_then(Option::as_mut) else {
            return;
        };
        let pool_end = pool.storage + pool.size;
        let start = address.max(pool.storage);
        let end = address.saturating_add(size).min(pool_end);
        if start >= end {
            return;
        }
        let first = pool.chunk_index(start);
        let last = pool.chunk_index(end - 1);
        for slot in &mut pool.has_images[first..=last] {
            *slot = true;
        }
    }

    fn refresh_vram_budget(&mut self) {
        self.over_vram_budget = self.budget_usage().is_some_and(|(usage, budget)| {
            usage > budget.saturating_mul(BUDGET_PRESSURE_PERCENT) / 100
        });
    }

    /// The device-local `(usage, budget)` the last present read, with both block bytes and chunk
    /// bytes allocated since added to the usage (taking the larger so pooled block growth is seen
    /// immediately).
    fn budget_usage(&self) -> Option<(u64, u64)> {
        let (usage, budget) = self.budget?;
        let block_usage = usage
            .saturating_add(self.renderer.device().memory_stats().device_local_bytes)
            .saturating_sub(self.device_local_bytes_at_budget);
        let chunk_usage = usage
            .saturating_add(self.resident_device_local_bytes)
            .saturating_sub(self.resident_bytes_at_budget);
        Some((block_usage.max(chunk_usage), budget))
    }

    fn vram_over_budget(&self) -> bool {
        (self.max_device_local_bytes > 0
            && self.resident_device_local_bytes >= self.max_device_local_bytes)
            || self.over_vram_budget
    }

    pub(crate) fn should_use_address_fallback(&self, id: u32, chunk_idx: usize) -> bool {
        let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref) else {
            return false;
        };
        if pool.chunks[chunk_idx].is_some() {
            return false;
        }
        pool.compressible
            || pool.shares_units[chunk_idx]
            || pool.evicted_to_fallback[chunk_idx]
            || !pool.bound_as_buffer[chunk_idx]
            || self.vram_over_budget()
    }

    /// Where a buffer range of `address..address + size` in pool `id` lies.
    #[inline]
    pub(crate) fn buffer_home(&self, id: u32, address: u64, size: u64) -> BufferHome {
        let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref) else {
            return BufferHome::Resident;
        };
        let end = address.saturating_add(size.max(1));
        if address < pool.storage || end > pool.storage + pool.size {
            return BufferHome::Resident;
        }
        if end <= pool.chunk_bytes.start || address >= pool.chunk_bytes.end {
            return BufferHome::Import;
        }
        let first_chunk = pool.chunk_index(address);
        let last_chunk = pool.chunk_index(end - 1);
        if first_chunk != last_chunk || pool.chunks[first_chunk].is_some() {
            return BufferHome::Resident;
        }
        if pool.on_import[first_chunk] || self.vram_over_budget() {
            BufferHome::Import
        } else {
            BufferHome::Absent(first_chunk)
        }
    }

    /// Lists chunk `(id, chunk_idx)` as arriving; false when it is listed already. The chunk
    /// counts as bound as a buffer, as it does when a range materializes it at once, so the
    /// image-only eviction at a present keeps it.
    pub(crate) fn join_arrivals(&mut self, (id, chunk_idx): (u32, usize)) -> bool {
        let Some(pool) = self.pools.get_mut(id as usize).and_then(Option::as_mut) else {
            return false;
        };
        pool.bound_as_buffer[chunk_idx] = true;
        !std::mem::replace(&mut pool.arriving[chunk_idx], true)
    }

    /// Takes chunk `(id, chunk_idx)` off the arriving list.
    pub(crate) fn leave_arrivals(&mut self, (id, chunk_idx): (u32, usize)) {
        if let Some(arriving) = self
            .pools
            .get_mut(id as usize)
            .and_then(Option::as_mut)
            .and_then(|pool| pool.arriving.get_mut(chunk_idx))
        {
            *arriving = false;
        }
    }

    /// Stores the home of every chunk of pool `id` (`ResidentPool::on_import`).
    pub(super) fn refresh_homes(&mut self, id: u32) {
        let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref) else {
            return;
        };
        let on_import: Vec<bool> = (0..pool.chunks.len())
            .map(|chunk_idx| {
                self.takes_import(pool, chunk_idx) || pool.evicted_to_fallback[chunk_idx]
            })
            .collect();
        self.pools[id as usize]
            .as_mut()
            .expect("a listed pool")
            .on_import = on_import;
    }

    /// Whether chunk `chunk_idx` of `pool` takes the import fallback whatever the budget.
    /// With segment units a demoted chunk, which its policy places in host memory, stays on
    /// the import the units show, which holds the guest bytes without uploads.
    fn takes_import(&self, pool: &ResidentPool, chunk_idx: usize) -> bool {
        !self.unit_homes
            && (pool.shares_units[chunk_idx]
                || pool.compressible
                || pool.cpu_access == CpuAccess::Uncached
                || (self.segment_units && pool.demoted[chunk_idx]))
    }

    /// Adds `pool`, which the address segments show at its own GPU address when `in_segments`.
    /// With segment units, evicts the chunks of other pools whose units it now shares, and
    /// returns their ranges and buffers as [`Self::on_present`] does.
    pub(crate) fn add(
        &mut self,
        pool: &NewPool,
        in_segments: bool,
        recorder: &mut DriverRecorder,
    ) -> Result<(Vec<Range<u64>>, Vec<BufferIndex>), HostDriverError> {
        let end = pool.storage.checked_add(pool.size).ok_or_else(|| {
            unsupported(
                "nvnMemoryPoolInitialize",
                "pool storage outside process memory",
            )
        })?;
        if end > ADDRESS_SPACE_SIZE {
            return Err(unsupported(
                "nvnMemoryPoolInitialize",
                "pool storage outside process memory",
            ));
        }
        let segment_view = self.segment_view(pool);
        // A physical pool off the unit grid keeps chunks on its own grid: its virtual units map
        // whole units of its storage from its start, which no process unit lines up with.
        let own_grid = self.unit_homes && pool.physical && !segment_view;
        let chunk_base = if self.segment_units && !own_grid {
            pool.storage & !(UNIT_BYTES - 1)
        } else {
            pool.storage
        };
        let chunk_count = (end - chunk_base).div_ceil(CHUNK_BYTES) as usize;
        for live in self.live_pools.overlapping(pool.storage..end) {
            let Some(old_pool) = self.pools[live.id as usize].as_ref() else {
                continue;
            };
            for chunk in old_pool.chunks.iter().flatten() {
                if pool.storage < chunk.guest_start + chunk.size
                    && end > chunk.guest_start
                    && let Some((save, _)) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref())
                {
                    save.mark_storage_overlapped();
                }
            }
        }
        let index = pool.id as usize;
        if self.pools.len() <= index {
            self.pools.resize_with(index + 1, || None);
        }
        if let Some(previous) = &self.pools[index] {
            self.live_pools.remove(previous.storage, pool.id);
        }
        let mut chunks = Vec::with_capacity(chunk_count);
        chunks.resize_with(chunk_count, || None);
        self.pools[index] = Some(ResidentPool {
            registration: pool.registration,
            storage: pool.storage,
            size: pool.size,
            chunk_base,
            cpu_access: pool.cpu_access,
            cpu_mappable: pool.cpu_mappable,
            saves_gpu_writes: pool.cpu_mappable || pool.shader_code,
            physical: pool.physical,
            compressible: pool.compressible,
            chunks,
            demoted: vec![false; chunk_count],
            has_images: vec![false; chunk_count],
            bound_as_buffer: vec![false; chunk_count],
            evicted_to_fallback: vec![false; chunk_count],
            arriving: vec![false; chunk_count],
            shares_units: vec![false; chunk_count],
            chunk_bytes: pool.storage..end,
            in_segments,
            on_import: vec![false; chunk_count],
            segment_view,
        });
        self.live_pools.insert(LivePool {
            start: pool.storage,
            end,
            id: pool.id,
            gpu_visible: pool.gpu_visible,
            in_segments,
        });
        self.refresh_homes(pool.id);
        let mut evicted = (Vec::new(), Vec::new());
        if self.segment_units && !self.unit_homes {
            for id in self.pools_over_units(pool.storage..end) {
                for chunk_idx in self.refresh_shared_units(id) {
                    let (range, buffer) = self.evict_chunk(
                        id as usize,
                        chunk_idx,
                        eviction::Eviction::ReturnOnUse,
                        recorder,
                    )?;
                    evicted.0.push(range);
                    evicted.1.push(buffer);
                }
            }
        }
        Ok(evicted)
    }

    /// The live pools whose units meet the units over `storage`.
    fn pools_over_units(&self, storage: Range<u64>) -> Vec<u32> {
        let units = super::segments::units_over(&storage);
        let mut ids: Vec<u32> = self
            .live_pools
            .overlapping(units)
            .map(|live| live.id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Recomputes the units pool `id` shares with another live pool, and returns its
    /// materialized chunks that hold a shared unit, which leave for the import. A materialized
    /// chunk keeps the bytes it holds: a unit trimmed off it stays trimmed until it leaves.
    fn refresh_shared_units(&mut self, id: u32) -> Vec<usize> {
        let (mut shared, mut chunk_bytes) = self.unit_sharing(id);
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        let last_chunk = pool.chunks.len().saturating_sub(1);
        let mut leaving = Vec::new();
        for (chunk_idx, chunk) in pool.chunks.iter().enumerate() {
            let Some(chunk) = chunk else {
                continue;
            };
            let held = chunk.guest_start..chunk.guest_start + chunk.size;
            if shared[chunk_idx] || held.start < chunk_bytes.start || held.end > chunk_bytes.end {
                leaving.push(chunk_idx);
                continue;
            }
            if chunk_idx == 0 {
                chunk_bytes.start = held.start;
            }
            if chunk_idx == last_chunk {
                chunk_bytes.end = held.end;
            }
        }
        let pool = self.pools[id as usize].as_mut().expect("a listed pool");
        pool.chunk_bytes = chunk_bytes;
        for (chunk_idx, chunk_shared) in shared.iter_mut().enumerate() {
            *chunk_shared |= pool.chunk_range(chunk_idx).is_empty();
        }
        pool.shares_units = shared;
        self.refresh_homes(id);
        leaving
    }

    /// Per chunk of pool `id`, whether a unit it holds shares bytes with another live pool in a
    /// way that sends the chunk to the import, and the pool bytes the chunks may hold. A pool
    /// that trims shared units leaves a first or last unit another pool's bytes reach out of
    /// its chunks; any other shared unit sends the chunk that holds it to the import.
    fn unit_sharing(&self, id: u32) -> (Vec<bool>, Range<u64>) {
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        let bytes = pool.storage..pool.storage + pool.size;
        let units = super::segments::units_over(&bytes);
        let off_grid = pool.physical && !pool.storage.is_multiple_of(UNIT_BYTES);
        let mut shared = vec![off_grid; pool.chunks.len()];
        let (mut first_shared, mut last_shared) = (false, false);
        for other in self.live_pools.overlapping(units) {
            if other.id == id {
                continue;
            }
            let other = other.storage();
            if pool.in_segments && (other.end <= bytes.start || bytes.end <= other.start) {
                first_shared |= other.end <= bytes.start;
                last_shared |= bytes.end <= other.start;
                continue;
            }
            for (chunk_idx, chunk_shared) in shared.iter_mut().enumerate() {
                let chunk_units = super::segments::units_over(&pool.grid_range(chunk_idx));
                *chunk_shared |= other.start < chunk_units.end && chunk_units.start < other.end;
            }
        }
        let chunk_bytes = trimmed(&bytes, first_shared, last_shared);
        if chunk_bytes.is_empty() {
            shared.fill(true);
            return (shared, bytes);
        }
        (shared, chunk_bytes)
    }

    /// The buffer of the materialized chunk of pool `id` that holds the whole unit at
    /// `unit`, and the unit's offset in the buffer's table entry; none when the chunk is absent,
    /// takes the import fallback, does not hold the unit's bytes of the pool, or is a view of
    /// the segments over the units' homes.
    pub(crate) fn unit_memory(&self, id: u32, unit: u64) -> Option<(BufferIndex, u64)> {
        let pool = self.pools.get(id as usize)?.as_ref()?;
        let pool_end = pool.storage + pool.size;
        if unit < pool.chunk_base || unit >= pool_end {
            return None;
        }
        let chunk_idx = pool.chunk_index(unit.max(pool.storage));
        if pool.segment_view || pool.shares_units[chunk_idx] {
            return None;
        }
        let chunk = pool.chunks[chunk_idx].as_ref()?;
        if unit.max(pool.storage) < chunk.guest_start
            || (unit + UNIT_BYTES).min(pool_end) > chunk.guest_start + chunk.size
        {
            return None;
        }
        // The chunk's bytes start `phase` bytes into its buffer.
        let (_, phase) = chunk.buffer.native();
        Some((chunk.buffer.index(), unit + phase - chunk.guest_start))
    }

    /// Gives every chunk of pool `id`, just added on a device with unit homes and shown by
    /// units, its buffer and the pool's bytes: `view` gives the view of the segment over the
    /// units of a GPU range, whose homes exist and are bound; a pool on its own grid takes
    /// memory of its own.
    pub(crate) fn materialize_pool(
        &mut self,
        id: u32,
        mut view: impl FnMut(
            Range<u64>,
            &mut DriverRecorder,
        ) -> Result<Option<DriverPoolBuffer>, HostDriverError>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        let segment_view = pool.segment_view;
        for chunk_idx in 0..pool.chunks.len() {
            let range = self.pools[id as usize]
                .as_ref()
                .expect("a listed pool")
                .chunk_range(chunk_idx);
            let buffer = if segment_view {
                view(range, recorder)?.ok_or_else(|| {
                    unsupported(
                        "nvnMemoryPoolInitialize",
                        "pool storage past the address segments",
                    )
                })?
            } else {
                recorder.create_pool_buffer(
                    range.end - range.start,
                    BufferAccess::DEVICE_MEMORY,
                    PoolBufferPlacement::Units { phase: 0 },
                )?
            };
            self.install_chunk(id, chunk_idx, buffer, ChunkContents::GuestPages, recorder)?;
        }
        Ok(())
    }

    /// Whether the segments show `pool`'s storage at its own GPU address through the homes of
    /// its units, on a device with unit homes: every GPU-visible or physical pool's, except a
    /// physical pool's off the unit grid, whose virtual units bind its own chunks.
    pub(crate) fn segment_view(&self, pool: &NewPool) -> bool {
        self.unit_homes
            && if pool.physical {
                pool.storage.is_multiple_of(UNIT_BYTES)
            } else {
                pool.gpu_visible
            }
    }

    /// The guest bytes of chunk `chunk_idx` of pool `id`.
    pub(crate) fn chunk_range(&self, id: u32, chunk_idx: usize) -> Range<u64> {
        self.pools[id as usize]
            .as_ref()
            .expect("a listed pool")
            .chunk_range(chunk_idx)
    }

    /// The guest bytes of chunk `chunk_idx` of pool `id` when it is absent and may take memory
    /// of its own now.
    pub(crate) fn arrival_bytes(&self, id: u32, chunk_idx: usize) -> Option<Range<u64>> {
        let pool = self.pools.get(id as usize)?.as_ref()?;
        (!self.unit_homes
            && pool.chunks.get(chunk_idx).is_some_and(Option::is_none)
            && !self.takes_import(pool, chunk_idx)
            && !self.vram_over_budget())
        .then(|| pool.chunk_range(chunk_idx))
    }

    /// Materializes chunk `chunk_idx` of pool `id` with copies of `sources`, each to its offset
    /// in the chunk, and returns its guest bytes. `unfinished` are the guest ranges of the
    /// chunk that recorded GPU writes may still write. The caller ends the epoch.
    pub(crate) fn materialize_copied(
        &mut self,
        (id, chunk_idx): (u32, usize),
        sources: Vec<(DriverRange, u64)>,
        unfinished: Vec<Range<u64>>,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<Range<u64>>, HostDriverError> {
        self.ensure_chunk(
            id,
            chunk_idx,
            ChunkMemory::ByPolicy,
            ChunkContents::Copied {
                sources,
                unfinished,
            },
            recorder,
        )
    }

    /// The renderer the address segments record through.
    pub(crate) fn renderer(&self) -> &ThreadedRenderer {
        &self.renderer
    }

    /// The bytes of pool `id` around `address`, a byte of the pool, that one home holds: those
    /// of its chunk, or a first or last unit trimmed off the chunks, which shows the import.
    pub(crate) fn chunk_extent(&self, id: u32, address: u64) -> Range<u64> {
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        if address < pool.chunk_bytes.start {
            return pool.storage..pool.chunk_bytes.start;
        }
        if address >= pool.chunk_bytes.end {
            return pool.chunk_bytes.end..pool.storage + pool.size;
        }
        pool.chunk_range(pool.chunk_index(address))
    }

    /// The first byte of pool `id` its chunks hold, past a first unit trimmed off them.
    pub(crate) fn chunks_start(&self, id: u32) -> u64 {
        self.pools[id as usize]
            .as_ref()
            .expect("a listed pool")
            .chunk_bytes
            .start
    }

    /// Releases every materialized chunk belonging to finalized pool `id`, flushing any pending
    /// GPU writes on un-overlapped chunks of a pool that saves them first.
    pub(crate) fn release(
        &mut self,
        id: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<Vec<BufferIndex>, HostDriverError> {
        let Some(mut pool) = self.pools.get_mut(id as usize).and_then(Option::take) else {
            return Ok(Vec::new());
        };
        self.live_pools.remove(pool.storage, id);
        if self.segment_units && !self.unit_homes {
            for other in self.pools_over_units(pool.storage..pool.storage + pool.size) {
                self.refresh_shared_units(other);
            }
        }
        self.tracked_chunks.retain(|&(_, pool_id, _)| pool_id != id);
        self.evicted_addressed.retain(|&(pool_id, _)| pool_id != id);
        let mut released = Vec::new();
        for chunk in pool.chunks.drain(..).flatten() {
            self.forget_written_marks(&chunk)?;
            if pool.saves_gpu_writes
                && let Some(chunk_save) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref())
                && !chunk_save.0.is_storage_overlapped()
            {
                flush_chunk_range(chunk_save, chunk.guest_start, 0..chunk.size, recorder)?;
            }
            if pool.cpu_mappable {
                self.cpu_mappable_chunks = self.cpu_mappable_chunks.saturating_sub(1);
            }
            if chunk.buffer.is_device_local() {
                self.resident_device_local_bytes =
                    self.resident_device_local_bytes.saturating_sub(chunk.size);
            }
            if !pool.segment_view {
                released.push(chunk.buffer.index());
            }
            release_chunk(chunk)?;
        }
        Ok(released)
    }

    /// Stages hot GPU-written pages into the host-cached download ring in the open command buffer
    /// before hand-over so subsequent guest readbacks copy from host memory without a GPU round-trip.
    pub(crate) fn stage_hot_readbacks(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if !self.any_dirty_hot.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        recorder.publish_reports();
        let ring = match &mut self.readback_ring {
            Some(ring) => ring,
            slot @ None => slot.insert(ReadbackRing::new(recorder)?),
        };
        let epoch = recorder.epoch();
        let completed = self.parts.completed();
        for id in self.live_pools.ids() {
            let Some(pool) = self.pools[id as usize].as_ref() else {
                continue;
            };
            if !pool.saves_gpu_writes {
                continue;
            }
            for chunk in pool.chunks.iter().flatten() {
                if let Some((save, _)) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref()) {
                    save.stage_hot_pages(&chunk.buffer, ring, epoch, completed, recorder);
                }
            }
        }
        Ok(())
    }

    /// Re-arms `PROT_NONE` writeback tracking on pages whose fault arrived before their GPU
    /// write epoch was handed over.
    pub(crate) fn rearm_incomplete_saves(&mut self) -> Result<(), HostDriverError> {
        if !self.any_needs_rearm.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        for id in self.live_pools.ids() {
            let Some(pool) = self.pools[id as usize].as_ref() else {
                continue;
            };
            if !pool.saves_gpu_writes {
                continue;
            }
            for chunk in pool.chunks.iter().flatten() {
                if let Some((save, reg)) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref()) {
                    for (addr, len) in save.take_rearm_spans() {
                        reg.0.arm(addr, len)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether `pool`'s bytes cover `[address, address + size)` inside one chunk and are
    /// CPU-mappable with no materialized VRAM chunk yet (eligible for one-shot upload bypass).
    pub(crate) fn is_unmaterialized_cpu_mappable(&self, id: u32, address: u64, size: u64) -> bool {
        let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref) else {
            return false;
        };
        if !pool.cpu_mappable || size == 0 {
            return false;
        }
        let Some(end) = address.checked_add(size) else {
            return false;
        };
        if address < pool.storage || end > pool.storage + pool.size {
            return false;
        }
        let first_chunk = pool.chunk_index(address);
        let last_chunk = pool.chunk_index(end - 1);
        (first_chunk..=last_chunk).all(|idx| pool.chunks[idx].is_none())
    }

    /// Resolves `address..address+size` inside pool `id` into one resident chunk, materializing
    /// it on first use and synchronizing pending CPU writes before use. Returns `Ok(None)` when
    /// the range crosses a 64 MiB chunk boundary or reaches a unit trimmed off the chunks. An
    /// empty range lies at a byte of a chunk.
    pub(crate) fn range(
        &mut self,
        id: u32,
        address: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<PlacedRange>, HostDriverError> {
        let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref) else {
            return Err(unsupported(
                "ResidentPools::range",
                "a buffer range outside every live pool",
            ));
        };
        debug_assert!(
            address >= pool.storage && address.saturating_add(size) <= pool.storage + pool.size,
            "callers resolve the range's pool first"
        );
        let end = address.checked_add(size).ok_or_else(|| {
            unsupported(
                "ResidentPools::range",
                "buffer range wrapping the address space",
            )
        })?;
        let first_chunk = pool.chunk_index(address);
        let chunk_bytes = pool.chunk_range(first_chunk);
        if address < chunk_bytes.start || end > chunk_bytes.end {
            return Ok(None);
        }
        self.pools[id as usize]
            .as_mut()
            .expect("a listed pool")
            .bound_as_buffer[first_chunk] = true;
        let newly_materialized = self.ensure_chunk(
            id,
            first_chunk,
            ChunkMemory::ByPolicy,
            ChunkContents::GuestPages,
            recorder,
        )?;
        let rel_offset = address - chunk_bytes.start;
        let frame = self.frame();
        let epoch = recorder.epoch();
        self.sync_chunk_range(id, first_chunk, rel_offset, size, recorder)?;
        let chunk = self.chunk_mut(id, first_chunk);
        chunk.last_used_frame = frame;
        chunk.last_touched_epoch = chunk.last_touched_epoch.max(epoch);
        Ok(Some(PlacedRange {
            range: chunk.buffer.range(rel_offset, size),
            newly_materialized,
        }))
    }

    /// Records that the command recorded next writes `bytes`, an address and size, of pool `id`.
    /// In a pool that saves GPU writes, the pages are trapped for fault readback, the CPU
    /// writes they hold are uploaded at the current recording position, before the command,
    /// and only then is the write published: the chunk holds every CPU byte of a page once the
    /// page is GPU-written.
    pub(crate) fn mark_gpu_written(
        &mut self,
        id: u32,
        bytes: (u64, u64),
        reported: Reported,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let epoch = recorder.epoch();
        self.mark_written(id, (bytes, reported), epoch, Some(recorder))
    }

    /// Records that address stores retired by `epoch` wrote `address..address + size` of pool
    /// `id`, trapping the pages for fault readback. The stores wrote before the mark, so no
    /// upload precedes it.
    pub(crate) fn mark_retired_gpu_written(
        &mut self,
        id: u32,
        address: u64,
        size: u64,
        epoch: u64,
    ) -> Result<(), HostDriverError> {
        self.mark_written(id, ((address, size), Reported::Whole), epoch, None)
    }

    /// Marks the GPU write of `address..address + size` of pool `id` at `epoch` in each
    /// materialized chunk, uploading CPU writes first through `recorder` when given.
    fn mark_written(
        &mut self,
        id: u32,
        ((address, size), reported): ((u64, u64), Reported),
        epoch: u64,
        mut recorder: Option<&mut DriverRecorder>,
    ) -> Result<(), HostDriverError> {
        if size == 0 {
            return Ok(());
        }
        let (start, end, first_chunk, last_chunk) = {
            let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref) else {
                return Ok(());
            };
            if !pool.saves_gpu_writes {
                return Ok(());
            }
            let start = address.max(pool.storage);
            let end = address.saturating_add(size).min(pool.storage + pool.size);
            if start >= end {
                return Ok(());
            }
            (
                start,
                end,
                pool.chunk_index(start),
                pool.chunk_index(end - 1),
            )
        };
        let epoch = epoch.max(1);
        for chunk_idx in first_chunk..=last_chunk {
            let pool = self.pools[id as usize].as_ref().unwrap();
            let Some(chunk) = &pool.chunks[chunk_idx] else {
                continue;
            };
            let chunk_start = chunk.guest_start;
            let (sub_start, sub_end) = (start.max(chunk_start), end.min(chunk_start + chunk.size));
            if sub_start >= sub_end {
                continue;
            }
            let rel_offset = sub_start - chunk_start;
            let sub_size = sub_end - sub_start;
            let chunk = self.chunk_mut(id, chunk_idx);
            chunk.last_touched_epoch = chunk.last_touched_epoch.max(epoch);
            self.arm_chunk_gpu_write(
                (id, chunk_idx),
                ChunkWrite {
                    offset: rel_offset,
                    size: sub_size,
                    epoch,
                    reported,
                },
                recorder.as_deref_mut(),
            )?;
        }
        Ok(())
    }

    /// Calls `visit` with each chunk save over `address..address + size` that has an unsaved
    /// GPU write there, the write's epoch and the chunk's part of the range.
    fn visit_pending_saves<'a>(
        &'a self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
        mut visit: impl FnMut(&'a ChunkSave, u64, u64, u64),
    ) {
        if size == 0 {
            return;
        }
        let end = address.saturating_add(size);
        let mut visit_pool = |pool: &'a ResidentPool| {
            if !pool.saves_gpu_writes {
                return;
            }
            let pool_end = pool.storage + pool.size;
            let p_start = address.max(pool.storage);
            let p_end = end.min(pool_end);
            if p_start >= p_end {
                return;
            }
            let first = pool.chunk_index(p_start);
            let last = pool.chunk_index(p_end - 1);
            for chunk in pool.chunks[first..=last].iter().flatten() {
                let Some(chunk_save) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref()) else {
                    continue;
                };
                if !chunk_save.0.has_pending() {
                    continue;
                }
                let o_start = p_start.max(chunk.guest_start);
                let o_end = p_end.min(chunk.guest_start + chunk.size);
                if o_start >= o_end {
                    continue;
                }
                let pending = chunk_save
                    .0
                    .max_pending_epoch(o_start - chunk.guest_start, o_end - o_start);
                if pending != 0 {
                    visit(chunk_save, pending, o_start, o_end - o_start);
                }
            }
        };
        if let Some(id) = pool_id
            && let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref)
            && address >= pool.storage
            && end <= pool.storage + pool.size
        {
            visit_pool(pool);
            return;
        }
        for live in self.live_pools.overlapping(address..end) {
            if let Some(pool) = self.pools[live.id as usize].as_ref() {
                visit_pool(pool);
            }
        }
    }

    /// Ensures GPU writes covering `address..address+size` are saved back into guest RAM so a
    /// host CPU read sees them.
    pub(crate) fn ensure_host_readable(
        &self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut max_epoch = 0u64;
        let mut overlaps = Vec::new();
        self.visit_pending_saves(pool_id, address, size, |chunk_save, pending, start, len| {
            max_epoch = max_epoch.max(pending);
            overlaps.push((chunk_save, start, len));
        });
        if overlaps.is_empty() {
            return Ok(());
        }
        if max_epoch >= recorder.epoch() {
            let waited = recorder.hand_over_signalled()?;
            recorder.parts().wait(waited)?;
        } else {
            // The recorder thread works on the open epoch during the wait.
            recorder.publish();
            recorder.parts().wait(max_epoch)?;
        }
        for (chunk_save, start, len) in overlaps {
            save_held(chunk_save, (start, len), |save| save.save_range(start, len))?;
        }
        Ok(())
    }

    /// Triggers already-completed GPU-to-CPU readbacks on `address..address+size` without
    /// submitting or waiting on any in-flight GPU work.
    pub(crate) fn sync_host_readable_completed(
        &self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        let completed = self.parts.completed();
        if completed == 0 {
            return Ok(());
        }
        let mut overlaps = Vec::new();
        self.visit_pending_saves(pool_id, address, size, |chunk_save, pending, start, len| {
            if pending <= completed {
                overlaps.push((chunk_save, start, len));
            }
        });
        for (chunk_save, start, len) in overlaps {
            save_held(chunk_save, (start, len), |save| save.save_range(start, len))?;
        }
        Ok(())
    }

    /// Writes the word a completed release left at `address` of pool `id` into guest memory
    /// where a later GPU write to the word's page holds back the page's save
    /// ([`BufferSave::save_released_word`]).
    pub(crate) fn save_released_word(
        &self,
        id: u32,
        address: u64,
        released: ReleasedWord,
    ) -> Result<(), HostDriverError> {
        let mut pending = None;
        self.visit_pending_saves(
            Some(id),
            address,
            ReleasedWord::BYTES,
            |chunk_save, _, _, _| {
                pending = Some(chunk_save);
            },
        );
        let Some(chunk_save) = pending else {
            return Ok(());
        };
        save_held(chunk_save, (address, ReleasedWord::BYTES), |save| {
            save.save_released_word(address, released)
        })
    }

    /// Whether any resident chunk overlapping `address..address+size` has an unsaved GPU write.
    pub(crate) fn has_pending_gpu_writes(
        &self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
    ) -> bool {
        let mut pending = false;
        self.visit_pending_saves(pool_id, address, size, |_, _, _, _| {
            pending = true;
        });
        pending
    }

    /// Copies back the GPU writes on `address..address+size` whose epochs were handed over,
    /// without a hand-over; later writes stay pending.
    pub(crate) fn sync_host_readable_handed(
        &self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        let mut overlaps = Vec::new();
        self.visit_pending_saves(pool_id, address, size, |chunk_save, _, start, len| {
            overlaps.push((chunk_save, start, len));
        });
        for (chunk_save, start, len) in overlaps {
            let Some((pages, handed)) = chunk_save.0.handed_writes_in(start, len) else {
                continue;
            };
            if !self.parts.wait_handed_epoch(handed)? {
                continue;
            }
            save_held(chunk_save, (start, len), |save| {
                save.save_completed_writes(pages, handed)
            })?;
        }
        Ok(())
    }

    /// Flushes all pending GPU-written pages across all chunks so subsequent guest RAM reads see
    /// the latest GPU outputs (used by `HostPools::finish_writes`).
    pub(crate) fn flush_all_gpu_owned(
        &self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        for id in self.live_pools.ids() {
            let Some(pool) = self.pools[id as usize].as_ref() else {
                continue;
            };
            if !pool.saves_gpu_writes {
                continue;
            }
            for chunk in pool.chunks.iter().flatten() {
                if let Some(chunk_save) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref()) {
                    flush_chunk_range(chunk_save, chunk.guest_start, 0..chunk.size, recorder)?;
                }
            }
        }
        Ok(())
    }

    /// Flushes only GPU-written pages overlapping `guest_range` back to guest RAM.
    pub(crate) fn flush_gpu_owned_in_range(
        &self,
        guest_range: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if guest_range.is_empty() {
            return Ok(());
        }
        for live in self.live_pools.overlapping(guest_range.clone()) {
            let Some(pool) = self.pools[live.id as usize].as_ref() else {
                continue;
            };
            if !pool.saves_gpu_writes {
                continue;
            }
            let pool_end = pool.storage + pool.size;
            let start = guest_range.start.max(pool.storage);
            let end = guest_range.end.min(pool_end);
            let first_chunk = pool.chunk_index(start);
            let last_chunk = pool.chunk_index(end - 1) + 1;
            for chunk in pool.chunks[first_chunk..last_chunk.min(pool.chunks.len())]
                .iter()
                .flatten()
            {
                if let Some(chunk_save) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref()) {
                    let c_start = start.max(chunk.guest_start);
                    let c_end = end.min(chunk.guest_start + chunk.size);
                    if c_start < c_end {
                        flush_chunk_range(
                            chunk_save,
                            chunk.guest_start,
                            (c_start - chunk.guest_start)..(c_end - chunk.guest_start),
                            recorder,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Populates 4 KiB device-address entries for `subspan` inside one chunk of pool `id`,
    /// materializing the chunk in `memory` and syncing CPU writes beforehand.
    ///
    /// No other address entry of a chunk this materializes points elsewhere: a chunk leaves
    /// residency only by eviction, which invalidates the address entries of its whole range,
    /// and an absent chunk takes the import fallback here, where there is one, until a buffer
    /// binding materializes it.
    pub(crate) fn fill_copy_subspan(
        &mut self,
        id: u32,
        chunk_idx: usize,
        subspan: Range<u64>,
        (leaf_start, entries): (u64, &mut [u64]),
        memory: ChunkMemory,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.ensure_chunk(id, chunk_idx, memory, ChunkContents::GuestPages, recorder)?;
        let chunk_start = self.chunk_ref(id, chunk_idx).guest_start;
        self.sync_chunk_range(
            id,
            chunk_idx,
            subspan.start - chunk_start,
            subspan.end - subspan.start,
            recorder,
        )?;
        let frame = self.frame();
        let epoch = recorder.epoch();
        let chunk = self.chunk_mut(id, chunk_idx);
        chunk.last_used_frame = frame;
        chunk.last_touched_epoch = chunk.last_touched_epoch.max(epoch);
        let base_bda = chunk.buffer.device_address();
        for addr in subspan.step_by(PAGE_SIZE as usize) {
            entries[((addr - leaf_start) >> PAGE_BITS) as usize] = base_bda + (addr - chunk_start);
        }
        Ok(())
    }

    fn ensure_chunk(
        &mut self,
        id: u32,
        chunk_idx: usize,
        memory: ChunkMemory,
        contents: ChunkContents,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<Range<u64>>, HostDriverError> {
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        if pool.chunks[chunk_idx].is_some() {
            return Ok(None);
        }
        let chunk = pool.chunk_range(chunk_idx);
        let (guest_start, chunk_size) = (chunk.start, chunk.end - chunk.start);
        let access = if memory == ChunkMemory::HostMemory || self.vram_over_budget() {
            BufferAccess::HOST_MEMORY
        } else {
            chunk_access(
                pool.cpu_access,
                chunk_size,
                pool.demoted[chunk_idx],
                self.has_rebar,
            )
        };
        // With segment units a chunk is device memory of a type the segments bind, which units
        // show in place of their import. A chunk whose policy selects host memory (demoted, of
        // an uncached pool, or over the budget) stays on that import instead, which holds the
        // guest bytes without uploads (`buffer_home`); one a range needs without
        // a pool import fallback is device memory.
        let placement = if self.segment_units {
            PoolBufferPlacement::Units {
                phase: guest_start % UNIT_BYTES,
            }
        } else if pool.physical {
            PoolBufferPlacement::SparseAliasable
        } else {
            PoolBufferPlacement::Plain
        };
        let buffer = recorder.create_pool_buffer(chunk_size, access, placement)?;
        self.install_chunk(id, chunk_idx, buffer, contents, recorder)?;
        Ok(Some(guest_start..guest_start + chunk_size))
    }

    /// Makes `buffer` chunk `chunk_idx` of pool `id`, tracks the guest writes over it and fills
    /// it with `contents`.
    fn install_chunk(
        &mut self,
        id: u32,
        chunk_idx: usize,
        buffer: DriverPoolBuffer,
        contents: ChunkContents,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let pool = self.pools[id as usize].as_ref().expect("a listed pool");
        let guest_start = pool.chunk_range(chunk_idx).start;
        let chunk_size = buffer.size();
        let cpu_mappable = pool.cpu_mappable;
        debug_assert_eq!(buffer.device_address() % DEVICE_ADDRESS_ALIGNMENT, 0);
        if buffer.is_device_local() {
            self.resident_device_local_bytes =
                self.resident_device_local_bytes.saturating_add(chunk_size);
            self.refresh_vram_budget();
        }
        // A `CPU_NO_ACCESS` pool's storage is still process memory the game can write, so its
        // chunks track writes too.
        let tracking = Some(self.initialize_chunk_tracking(
            (id, chunk_idx),
            &buffer,
            guest_start,
            contents,
            recorder,
        )?);
        let frame = self.frame();
        let pool = self.pools[id as usize].as_mut().expect("a listed pool");
        pool.evicted_to_fallback[chunk_idx] = false;
        pool.on_import[chunk_idx] = false;
        let init_epoch = recorder.epoch();
        pool.chunks[chunk_idx] = Some(ResidentChunk {
            buffer,
            guest_start,
            size: chunk_size,
            last_used_frame: frame,
            last_touched_epoch: init_epoch,
            sync_uploads_this_frame: 0,
            consecutive_upload_frames: 0,
            probation: None,
            tracking,
        });
        if cpu_mappable {
            self.cpu_mappable_chunks += 1;
        }
        self.tracked_chunks.insert((guest_start, id, chunk_idx));
        self.any_chunk_dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Starts tracking the guest writes over the chunk's new `buffer`, which nothing has used
    /// yet, and fills it with `contents`.
    fn initialize_chunk_tracking(
        &self,
        (id, chunk_idx): (u32, usize),
        buffer: &DriverPoolBuffer,
        guest_start: u64,
        contents: ChunkContents,
        recorder: &mut DriverRecorder,
    ) -> Result<ChunkTracking, HostDriverError> {
        let chunk_size = buffer.size();
        let view = self.memory.device_view();
        let noticed = self
            .tracked_chunks_over(guest_start..guest_start + chunk_size)
            .next()
            .is_none();
        let flags = if noticed {
            RegionFlags::WRITE_NOTICES | RegionFlags::MARKED_ON_LANDING
        } else {
            RegionFlags::MARKED_ON_LANDING
        };
        let handles = view.begin_granular_tracking(
            guest_start,
            chunk_size,
            Vec::new(),
            PAGE_SIZE,
            HOST_DRIVER_BUFFER_RESOURCE,
            flags,
        )?;
        // Protection goes on before the guest bytes are read, so a CPU write that lands during
        // or after the upload faults or marks its page written for the next sync. Marks of
        // earlier tracking of the pages describe bytes the upload reads.
        RegionHandle::reprotect_all_clean(handles.handles())?;
        handles.clear_dirty_flag();
        if noticed {
            handles.take_written(guest_start, chunk_size, |_| {})?;
        }
        handles.attach_dirty_summary(self.any_chunk_dirty.clone());
        if self.segment_units {
            handles.attach_dirty_notice(self.dirty_notices.clone(), chunk_key(id, chunk_idx));
        }
        let import_writes = match contents {
            ChunkContents::GuestPages => {
                upload_chunk(&view, buffer, guest_start, chunk_size, recorder)?;
                None
            }
            // In command order the copies follow every GPU write recorded through the sources.
            ChunkContents::Copied {
                sources,
                unfinished,
            } => {
                for (source, offset) in sources {
                    recorder.copy_buffer(source, &buffer.range(offset, source.size));
                }
                ImportWrites::new(recorder.epoch(), unfinished)
            }
        };
        Ok(ChunkTracking {
            handles,
            noticed,
            save: None,
            import_writes,
            reported_unknown_ancestor: false,
        })
    }

    /// Makes the bytes of `write` GPU-written in the chunk. Under the chunk's action hold it
    /// traps the pages, uploads their CPU writes through `recorder` when given, and publishes the
    /// write. An access to a trapped page waits for the hold, so
    /// none is served between the trap and the publication; the hold is the registration's
    /// source monitor, which the upload takes before the tracking monitor, in the tracking lock
    /// order. The trap ends the pages' write notices; a noticed store announced before that
    /// may still land, so each announced page is uploaded from the snapshot its publication
    /// takes, which a late store differs from.
    fn arm_chunk_gpu_write(
        &mut self,
        (id, chunk_idx): (u32, usize),
        write: ChunkWrite,
        recorder: Option<&mut DriverRecorder>,
    ) -> Result<(), HostDriverError> {
        let Self {
            pools,
            memory,
            finalized,
            renderer,
            parts,
            any_needs_rearm,
            frame,
            any_dirty_hot,
            ..
        } = self;
        let pool = pools[id as usize].as_mut().expect("a listed pool");
        let registration = pool.registration;
        let chunk = pool.chunks[chunk_idx].as_mut().expect("chunk materialized");
        let guest_start = chunk.guest_start;
        let Some(tracking) = &mut chunk.tracking else {
            return Ok(());
        };
        let (save, resource_reg) = match &mut tracking.save {
            Some(pair) => pair,
            slot @ None => {
                let (native_buffer, native_offset) = chunk.buffer.native();
                let save = Arc::new(BufferSave::new(
                    (guest_start, chunk.size),
                    registration,
                    memory.clone(),
                    finalized.clone(),
                    renderer.clone(),
                    parts.clone(),
                    (native_buffer.clone(), native_offset),
                    any_needs_rearm.clone(),
                    frame.clone(),
                    any_dirty_hot.clone(),
                    tracking.import_writes.clone(),
                ));
                let action = {
                    let save = save.clone();
                    Arc::new(move |addr, len| save.save_faulted_range(addr, len))
                };
                let unflushed = {
                    let save = save.clone();
                    Arc::new(move |addr, len| save.has_pending_in_guest_range(addr, len))
                };
                let reg = tracking.handles.resource_registration(
                    action,
                    unflushed,
                    Some(save.clone()),
                )?;
                slot.insert((save, ResidentRegistration(reg)))
            }
        };
        let _hold = resource_reg.0.hold_actions();
        if let Some((arm_addr, arm_size)) = save.pages_to_arm(write.offset, write.size) {
            resource_reg.0.arm(arm_addr, arm_size)?;
        }
        let mut announced = std::mem::take(&mut self.announced_pages);
        announced.clear();
        if tracking.noticed {
            tracking
                .handles
                .take_announced(guest_start + write.offset, write.size, |page| {
                    announced.push(page)
                })?;
        }
        let result = (|| {
            match recorder {
                Some(recorder) => {
                    self.sync_chunk_range(id, chunk_idx, write.offset, write.size, recorder)?;
                    if !announced.is_empty() {
                        return self.publish_over_announced_stores(
                            (id, chunk_idx),
                            write,
                            &announced,
                            recorder,
                        );
                    }
                }
                None if !announced.is_empty() => {
                    // A mark after the write cannot send the announced stores before it.
                    let chunk = self.chunk_mut(id, chunk_idx);
                    let guest_start = chunk.guest_start;
                    let tracking = chunk.tracking.as_mut().expect("a tracked chunk");
                    tracking.report_unknown_ancestor(guest_start);
                }
                None => {}
            }
            let tracking = self.chunk_ref(id, chunk_idx).tracking.as_ref();
            let (save, _) = tracking
                .and_then(|tracking| tracking.save.as_ref())
                .expect("a chunk with a GPU write has a save");
            save.publish_gpu_write(write);
            Ok(())
        })();
        self.announced_pages = announced;
        result
    }

    /// Publishes `write`, which the command recorded next makes, and uploads its pages
    /// `announced`, where a noticed store may still land, as they were at that moment
    /// (`BufferSave::publish_over_announced_stores`).
    #[cold]
    fn publish_over_announced_stores(
        &mut self,
        (id, chunk_idx): (u32, usize),
        write: ChunkWrite,
        announced: &[usize],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut runs = std::mem::take(&mut self.upload_runs);
        let mut scratch = std::mem::take(&mut self.upload_scratch);
        runs.clear();
        scratch.clear();
        let chunk = self.chunk_mut(id, chunk_idx);
        let tracking = chunk.tracking.as_mut().expect("a tracked chunk");
        let (save, _) = tracking
            .save
            .as_ref()
            .expect("a chunk with a GPU write has a save");
        let published = import_writes::finish_before_upload(
            &mut tracking.import_writes,
            chunk.guest_start,
            announced,
            recorder,
        )
        .and_then(|()| {
            let uploads = (&mut scratch, &mut runs);
            save.publish_over_announced_stores(write, announced, uploads)
        });
        let result = published.and_then(|()| {
            let chunk = self.chunk_ref(id, chunk_idx);
            upload_runs(
                &self.memory.device_view(),
                &chunk.buffer,
                chunk.guest_start,
                &runs,
                &scratch,
                LoadOrder::InCommandOrder,
                recorder,
            )
        });
        self.upload_runs = runs;
        self.upload_scratch = scratch;
        result
    }

    fn chunk_ref(&self, id: u32, chunk_idx: usize) -> &ResidentChunk {
        self.pools[id as usize]
            .as_ref()
            .and_then(|pool| pool.chunks[chunk_idx].as_ref())
            .expect("chunk materialized")
    }

    fn chunk_mut(&mut self, id: u32, chunk_idx: usize) -> &mut ResidentChunk {
        self.pools[id as usize]
            .as_mut()
            .and_then(|pool| pool.chunks[chunk_idx].as_mut())
            .expect("chunk materialized")
    }
}

impl ResidentPool {
    /// The index of the chunk that holds `address`, a byte of the pool.
    fn chunk_index(&self, address: u64) -> usize {
        ((address - self.chunk_base) / CHUNK_BYTES) as usize
    }

    /// The pool bytes chunk `chunk_idx` holds, inside `chunk_bytes`.
    fn chunk_range(&self, chunk_idx: usize) -> Range<u64> {
        let start = self.chunk_base + chunk_idx as u64 * CHUNK_BYTES;
        start.max(self.chunk_bytes.start)..(start + CHUNK_BYTES).min(self.chunk_bytes.end)
    }

    /// The pool bytes in grid slot `chunk_idx`, a unit trimmed off the chunks included.
    fn grid_range(&self, chunk_idx: usize) -> Range<u64> {
        let start = self.chunk_base + chunk_idx as u64 * CHUNK_BYTES;
        start.max(self.storage)..(start + CHUNK_BYTES).min(self.storage + self.size)
    }
}

/// `bytes` without its first unit when `first` and without its last unit when `last`, which
/// hold bytes of other pools; empty when no whole unit of the pool remains between them.
fn trimmed(bytes: &Range<u64>, first: bool, last: bool) -> Range<u64> {
    let start = if first {
        bytes.start.next_multiple_of(UNIT_BYTES)
    } else {
        bytes.start
    };
    let end = if last {
        bytes.end & !(UNIT_BYTES - 1)
    } else {
        bytes.end
    };
    start..end.max(start)
}

impl ResidentPools {
    /// Clears the written marks over `chunk`, which leaves the tracked chunks: it was the only
    /// chunk that takes the marks of its pages, so no sync takes them once it is gone.
    fn forget_written_marks(&self, chunk: &ResidentChunk) -> Result<(), HostDriverError> {
        if let Some(tracking) = &chunk.tracking
            && tracking.noticed
        {
            tracking
                .handles
                .take_written(chunk.guest_start, chunk.size, |_| {})?;
        }
        Ok(())
    }

    /// The tracked chunks that overlap guest range `range`, as `(pool, chunk, guest range)`.
    fn tracked_chunks_over(
        &self,
        range: Range<u64>,
    ) -> impl Iterator<Item = (u32, usize, Range<u64>)> + '_ {
        let first_start = range.start.saturating_sub(CHUNK_BYTES - 1);
        self.tracked_chunks
            .range((first_start, 0, 0)..(range.end, 0, 0))
            .filter_map(move |&(start, id, chunk_idx)| {
                let chunk = self.materialized(id, chunk_idx)?;
                (start + chunk.size > range.start)
                    .then(|| (id, chunk_idx, start..start + chunk.size))
            })
    }
}

/// Ends the chunk's tracking. Its owner releases its buffer once no segment unit shows the
/// buffer's memory.
fn release_chunk(chunk: ResidentChunk) -> Result<(), HostDriverError> {
    if let Some(tracking) = chunk.tracking {
        tracking.handles.dispose()?;
    }
    Ok(())
}

/// The key a chunk's write tracking posts in the dirty notices.
fn chunk_key(id: u32, chunk_idx: usize) -> u64 {
    (u64::from(id) << 32) | chunk_idx as u64
}

/// The chunk a dirty notice key names.
fn chunk_of_key(key: u64) -> (u32, usize) {
    ((key >> 32) as u32, (key & u64::from(u32::MAX)) as usize)
}
