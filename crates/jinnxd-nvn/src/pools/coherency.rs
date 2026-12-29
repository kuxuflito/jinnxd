//! The ordering of pool storage accesses against uniform updates and GPU writes, and the
//! resident backend's CPU write syncs, readbacks and evictions.
use super::{HostPools, PoolBacking, PoolSpan, RangeAccess};
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::driver::DriverRecorder;
use std::ops::Range;

/// The word a GPU event release writes to its pool, as the executor recorded the release.
#[derive(Clone, Copy)]
pub(crate) struct ReleasedWord {
    /// The value the release writes.
    pub(crate) value: u32,
    /// The value guest memory held when the release was recorded.
    pub(crate) replaced: u32,
    /// The recording epoch of the release.
    pub(crate) epoch: u64,
}
impl ReleasedWord {
    /// The size of an event word.
    pub(crate) const BYTES: u64 = 4;
}

impl HostPools {
    pub(crate) fn has_resident_cpu_mappable_chunks(&self) -> bool {
        matches!(
            &self.backing,
            PoolBacking::Resident { resident, .. } if resident.has_cpu_mappable_chunks()
        )
    }

    /// Starts a submission's resident sync: CPU writes before it reach the chunks at
    /// their next use, so the units over chunks with pending uploads need attention. Without
    /// address segments, or when writes may go unnoticed by segment tracking, ranges kept from
    /// earlier draws resolve again.
    pub(crate) fn begin_submission_sync(&mut self) {
        if let PoolBacking::Resident { resident, .. } = &mut self.backing {
            let pending = resident.pending_uploads();
            let unnoticed = resident.may_have_unnoticed_writes();
            if pending.is_empty() && !unnoticed {
                return;
            }
            if self.address_space.is_none() || unnoticed {
                self.cpu_write_syncs += 1;
            }
            if self.address_space.is_some() {
                for range in pending {
                    self.attend(range);
                }
            }
        }
    }

    /// Copies the handed-over GPU writes over `address..address + size` back to process memory
    /// before a record-time read of it. A read at record time sees process memory as of
    /// recording: GPU writes not yet handed over have not run on either backend, so the bytes
    /// they cover are read as they are.
    pub(super) fn sync_resident_read(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            let pool_id = self.containing(address, size);
            resident.sync_host_readable_handed(pool_id, address, size)?;
        }
        Ok(())
    }

    /// Orders pending uniform updates and CPU/GPU coherency around an already-placed storage range.
    pub(crate) fn access_storage(
        &mut self,
        (start, size): (u64, u64),
        access: RangeAccess,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.sync_placed(start, size, recorder)?;
        match access {
            RangeAccess::Written(reported) => self.gpu_written((start, size), reported, recorder),
            RangeAccess::Read | RangeAccess::ReadBesideUpdates => {
                self.commit_updates_for(access, start..start + size, recorder)
            }
        }
    }

    pub(super) fn access_storage_synced(
        &mut self,
        resident_id: Option<u32>,
        (start, size): (u64, u64),
        access: RangeAccess,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        match access {
            RangeAccess::Written(reported) => {
                self.gpu_written_in_pool(resident_id, (start, size), reported, recorder)
            }
            RangeAccess::Read | RangeAccess::ReadBesideUpdates => {
                self.commit_updates_for(access, start..start + size, recorder)
            }
        }
    }

    /// Commits the waiting uniform updates before `access` to `range`, physical or virtual, when
    /// one writes a byte of it, unless the access reads beside them.
    pub(super) fn commit_updates_for(
        &mut self,
        access: RangeAccess,
        range: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if access != RangeAccess::ReadBesideUpdates && self.waiting_overlaps(range) {
            self.commit_updates(recorder)?;
        }
        Ok(())
    }

    /// Synchronizes CPU writes to an already-placed physical span in resident mode.
    pub(crate) fn sync_placed(
        &mut self,
        start: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if !self.is_resident() {
            return Ok(());
        }
        let id = self
            .containing(start, size)
            .or_else(|| self.pool_covering(start..start.saturating_add(size)));
        if let (Some(id), PoolBacking::Resident { resident, .. }) = (id, &mut self.backing) {
            resident.sync_range(id, start, size, recorder)?;
        }
        Ok(())
    }

    /// Synchronizes CPU writes to an already-placed physical span whose pool `id` is known.
    pub(crate) fn sync_placed_in_pool(
        &mut self,
        id: u32,
        start: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let PoolBacking::Resident { resident, .. } = &mut self.backing {
            resident.sync_range(id, start, size, recorder)?;
        }
        Ok(())
    }

    /// Ensures the bytes of pools that save GPU writes (CPU-mappable or shader code pools)
    /// covering `address..address+size` are flushed from VRAM back into guest RAM so a host CPU
    /// read sees GPU writes.
    pub(crate) fn ensure_host_readable(
        &self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            let pool_id = pool_id.or_else(|| self.containing(address, size));
            resident.ensure_host_readable(pool_id, address, size, recorder)?;
        }
        Ok(())
    }

    /// Whether guest memory holds every write recorded over `range`. Of a pool that is neither
    /// CPU-mappable nor shader code, writes its chunks hold do not count.
    pub(crate) fn guest_memory_holds_writes(&mut self, range: &Range<u64>) -> bool {
        if self.has_pending_write(range) {
            return false;
        }
        let PoolBacking::Resident { resident, .. } = &self.backing else {
            return true;
        };
        let (address, size) = (range.start, range.end - range.start);
        !resident.has_pending_gpu_writes(self.containing(address, size), address, size)
    }

    /// Saves the finished GPU writes over `range` into guest memory, without waiting. Returns
    /// whether guest memory then holds every write recorded over it: not while one is
    /// unfinished, nor while an unfinished write to the same page holds back a finished one's
    /// save. A pool that is neither CPU-mappable nor shader code never saves GPU writes, and
    /// those its chunks hold do not count.
    pub(crate) fn save_finished_writes(
        &mut self,
        range: &Range<u64>,
    ) -> Result<bool, HostDriverError> {
        if self.guest_memory_holds_writes(range) {
            return Ok(true);
        }
        if self.has_pending_write(range) {
            return Ok(false);
        }
        let (address, size) = (range.start, range.end - range.start);
        self.sync_host_readable_completed(None, address, size)?;
        Ok(self.guest_memory_holds_writes(range))
    }

    /// Brings every write recorded over `range` into guest memory, before a CPU load of texels
    /// from it. It waits for the GPU only when a write is unfinished.
    pub(crate) fn load_ready(
        &mut self,
        range: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if !self.save_finished_writes(range)? {
            self.finish_writes_in_range(range, recorder)?;
        }
        Ok(())
    }

    /// Flushes already-completed GPU writes covering `address..address+size` back into guest RAM
    /// without submitting or waiting on in-flight GPU work.
    pub(crate) fn sync_host_readable_completed(
        &self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            let pool_id = pool_id.or_else(|| self.containing(address, size));
            resident.sync_host_readable_completed(pool_id, address, size)?;
        }
        Ok(())
    }

    /// Writes the word a completed release left at `address` of pool `pool` into guest memory
    /// where a later GPU write to the word's page holds back the page's save.
    pub(crate) fn save_released_word(
        &self,
        pool: u32,
        address: u64,
        released: ReleasedWord,
    ) -> Result<(), HostDriverError> {
        if let PoolBacking::Resident { resident, .. } = &self.backing {
            resident.save_released_word(pool, address, released)?;
        }
        Ok(())
    }

    /// Whether `span` is inside a CPU-mappable pool with no VRAM chunk allocated yet.
    pub(crate) fn is_unmaterialized_cpu_mappable(&self, span: PoolSpan, size: u64) -> bool {
        let (Some(id), PoolBacking::Resident { resident, .. }) = (span.id, &self.backing) else {
            return false;
        };
        resident.is_unmaterialized_cpu_mappable(id, span.start, size)
    }

    /// Stages hot GPU-written pages into the host-cached readback ring before hand-over.
    pub(crate) fn stage_hot_readbacks(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let PoolBacking::Resident { resident, .. } = &mut self.backing {
            resident.stage_hot_readbacks(recorder)?;
        }
        Ok(())
    }

    pub(crate) fn rearm_incomplete_saves(&mut self) -> Result<(), HostDriverError> {
        if let PoolBacking::Resident { resident, .. } = &mut self.backing {
            resident.rearm_incomplete_saves()?;
        }
        Ok(())
    }

    /// Performs end-of-frame pool promotion, LRU VRAM pressure eviction and the return of a
    /// chunk to device memory, invalidating any affected address-table entries and composite
    /// views and binding the units they change.
    /// `budget` is the device-local `(usage, budget)` the present read.
    pub(crate) fn on_present(
        &mut self,
        budget: Option<(u64, u64)>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let PoolBacking::Resident { resident, .. } = &mut self.backing else {
            return Ok(());
        };
        let changes = resident.on_present(budget, recorder)?;
        for range in resident.take_probation() {
            self.attend(range);
        }
        if let Some(restored) = changes.restored {
            self.defer_arrival(restored);
        }
        self.apply_resident_evictions(changes.invalidated, changes.released_buffers, recorder)
    }

    /// Follows the eviction of the resident chunks over `invalidated` with buffers
    /// `released_buffers`: their ranges resolve and their units bind again, and the buffers are
    /// released after.
    pub(super) fn apply_resident_evictions(
        &mut self,
        invalidated: Vec<Range<u64>>,
        released_buffers: Vec<jinnxd_vulkan::driver::BufferIndex>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if invalidated.is_empty() && released_buffers.is_empty() {
            return Ok(());
        }
        self.generation += 1;
        if let Some(dirty) = &mut self.address_dirty {
            dirty.extend(invalidated.iter().cloned());
        }
        // A use of an evicted chunk's bytes materializes it again.
        for range in &invalidated {
            self.attend(range.clone());
        }
        for &buffer in &released_buffers {
            self.composite.retire_source(buffer, recorder);
        }
        self.release_chunk_buffers(&invalidated, &released_buffers, recorder)
    }

    /// The number of submissions that began with CPU writes pending for resident chunks: a
    /// range kept under an older count may hold bytes those writes changed.
    #[inline]
    pub(crate) fn cpu_write_syncs(&self) -> u64 {
        self.cpu_write_syncs
    }
}
