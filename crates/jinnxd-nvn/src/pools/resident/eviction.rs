//! Demotion of resident chunks with CPU traffic and eviction of idle chunks under VRAM pressure.
use super::{BUDGET_PRESSURE_PERCENT, ResidentPools, release_chunk};
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::driver::{BufferIndex, DriverRecorder};
use std::ops::Range;

/// Uploads of CPU writes in one frame that demote a device-local chunk.
const DEMOTE_UPLOADS_PER_FRAME: u32 = 4;
/// Consecutive frames with uploads of CPU writes that demote a device-local chunk.
const DEMOTE_UPLOAD_FRAMES: u8 = 2;
/// Frames a chunk must remain idle before LRU eviction under VRAM pressure may release it.
const IDLE_EVICTION_FRAMES: u64 = 2;

/// Where an evicted chunk's bytes stay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Eviction {
    /// On the import fallback until room in the budget returns the chunk: budget pressure or
    /// CPU traffic evicted it.
    KeepOnImport,
    /// Wherever the chunk's home sends them; the chunk arrives again at its next buffer use: it
    /// left for holding a unit another pool shares, or for images alone using it.
    ReturnOnUse,
}

/// What a present changed in the resident chunks.
#[derive(Default)]
pub(crate) struct PresentChanges {
    /// The guest bytes of the evicted chunks.
    pub(crate) invalidated: Vec<Range<u64>>,
    /// The buffers of the evicted chunks.
    pub(crate) released_buffers: Vec<BufferIndex>,
    /// A chunk to return to device memory, as `(pool, chunk)`, at the end of the present.
    pub(crate) restored: Option<(u32, usize)>,
}

impl ResidentPools {
    /// End-of-frame maintenance: demotes CPU-mappable device-local chunks with CPU traffic,
    /// evicts idle ones under VRAM budget pressure, and with room in the budget returns a chunk
    /// evicted while programs read it through addresses to device memory.
    /// `budget` is the device-local `(usage, budget)` the present read.
    pub(crate) fn on_present(
        &mut self,
        budget: Option<(u64, u64)>,
        recorder: &mut DriverRecorder,
    ) -> Result<PresentChanges, HostDriverError> {
        self.frame
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.budget = budget;
        self.resident_bytes_at_budget = self.resident_device_local_bytes;
        self.device_local_bytes_at_budget =
            self.renderer.device().memory_stats().device_local_bytes;
        let mut changes = PresentChanges::default();
        // Homes of device memory are the only GPU copy of their units' bytes.
        if self.unit_homes {
            return Ok(changes);
        }
        self.demote_cpu_active_chunks(
            recorder,
            &mut changes.invalidated,
            &mut changes.released_buffers,
        )?;
        let pressed = self.evict_under_budget_pressure(
            recorder,
            &mut changes.invalidated,
            &mut changes.released_buffers,
        )?;
        if !pressed && !self.evicted_addressed.is_empty() {
            changes.restored = self.addressed_chunk_to_restore();
        }
        self.refresh_vram_budget();
        Ok(changes)
    }

    /// The first chunk evicted while programs read it through addresses that still lies on the
    /// import and fits the budget's room: one per present, so that its copy does not stall a
    /// frame.
    #[cold]
    fn addressed_chunk_to_restore(&mut self) -> Option<(u32, usize)> {
        let room = self.budget_room();
        while let Some(&(id, chunk_idx)) = self.evicted_addressed.first() {
            let Some(bytes) = self.arrival_bytes(id, chunk_idx) else {
                self.evicted_addressed.remove(0);
                continue;
            };
            if bytes.end - bytes.start > room {
                return None;
            }
            self.evicted_addressed.remove(0);
            return Some((id, chunk_idx));
        }
        None
    }

    /// The device-local bytes chunks can take before budget pressure evicts them.
    fn budget_room(&self) -> u64 {
        let budget = self.budget_usage().map_or(u64::MAX, |(usage, budget)| {
            (budget.saturating_mul(BUDGET_PRESSURE_PERCENT) / 100).saturating_sub(usage)
        });
        if self.max_device_local_bytes == 0 {
            return budget;
        }
        budget.min(
            self.max_device_local_bytes
                .saturating_sub(self.resident_device_local_bytes),
        )
    }

    /// Moves CPU-mappable device-local chunks out of device memory when the CPU uses them: after
    /// a readback fault, with `DEMOTE_UPLOADS_PER_FRAME` uploads in the
    /// frame or with uploads in `DEMOTE_UPLOAD_FRAMES` consecutive frames. A demoted chunk takes
    /// the import fallback where the device has one, and host memory otherwise.
    fn demote_cpu_active_chunks(
        &mut self,
        recorder: &mut DriverRecorder,
        invalidated_ranges: &mut Vec<Range<u64>>,
        released_buffers: &mut Vec<BufferIndex>,
    ) -> Result<(), HostDriverError> {
        const MAX_DEMOTE_READBACK_PER_FRAME: usize = 2;
        const MAX_DEMOTE_FREE_PER_FRAME: usize = 8;
        let mut to_demote = Vec::new();
        for &(_, pool_id, chunk_idx) in &self.tracked_chunks {
            let pool_idx = pool_id as usize;
            let Some(pool) = self.pools.get_mut(pool_idx).and_then(Option::as_mut) else {
                continue;
            };
            if !pool.cpu_mappable {
                continue;
            }
            let Some(chunk) = pool.chunks[chunk_idx].as_mut() else {
                continue;
            };
            let uploads = std::mem::take(&mut chunk.sync_uploads_this_frame);
            if uploads > 0 {
                chunk.consecutive_upload_frames = chunk.consecutive_upload_frames.saturating_add(1);
            } else {
                chunk.consecutive_upload_frames = 0;
            }
            let save = chunk.tracking.as_ref().and_then(|t| t.save.as_ref());
            let faults = save.map_or(0, |(save, _)| save.take_readback_faults());
            let needs_readback = save.is_some_and(|(save, _)| save.has_pending());
            if chunk.buffer.is_device_local()
                && !chunk.buffer.is_host_mapped()
                && (faults >= 1
                    || uploads >= DEMOTE_UPLOADS_PER_FRAME
                    || chunk.consecutive_upload_frames >= DEMOTE_UPLOAD_FRAMES)
            {
                to_demote.push((needs_readback, faults == 0, pool_idx, chunk_idx));
            }
        }
        to_demote.sort_unstable();
        let mut readbacks = 0usize;
        let mut free_demotes = 0usize;
        for (needs_readback, _, pool_idx, chunk_idx) in to_demote {
            if needs_readback {
                if readbacks >= MAX_DEMOTE_READBACK_PER_FRAME {
                    continue;
                }
                readbacks += 1;
            } else {
                if free_demotes >= MAX_DEMOTE_FREE_PER_FRAME {
                    continue;
                }
                free_demotes += 1;
            }
            if let Some(pool) = self.pools[pool_idx].as_mut() {
                pool.demoted[chunk_idx] = true;
            }
            let range = self.evict_chunk(pool_idx, chunk_idx, Eviction::KeepOnImport, recorder)?;
            invalidated_ranges.push(range.0);
            released_buffers.push(range.1);
        }
        Ok(())
    }

    /// Returns whether the budget was under pressure.
    fn evict_under_budget_pressure(
        &mut self,
        recorder: &mut DriverRecorder,
        invalidated_ranges: &mut Vec<Range<u64>>,
        released_buffers: &mut Vec<BufferIndex>,
    ) -> Result<bool, HostDriverError> {
        const MAX_EVICT_READBACK_PER_FRAME: usize = 2;
        const MAX_EVICT_FREE_PER_FRAME: usize = 8;
        let mut readbacks = 0usize;
        let mut free_evicts = 0usize;
        let mut image_only = self.image_only_chunks();
        image_only.sort_unstable();
        for (needs_readback, pool_idx, chunk_idx) in image_only {
            if needs_readback {
                if readbacks >= MAX_EVICT_READBACK_PER_FRAME {
                    continue;
                }
                readbacks += 1;
            } else {
                if free_evicts >= MAX_EVICT_FREE_PER_FRAME {
                    continue;
                }
                free_evicts += 1;
            }
            let (range, buffer_index) =
                self.evict_chunk(pool_idx, chunk_idx, Eviction::ReturnOnUse, recorder)?;
            invalidated_ranges.push(range);
            released_buffers.push(buffer_index);
        }

        let budget_info = self
            .budget_usage()
            .map(|(usage, budget)| (usage, budget.saturating_mul(BUDGET_PRESSURE_PERCENT) / 100));
        let mut usage = budget_info.map_or(0, |(u, _)| u);
        let limit = budget_info.map_or(u64::MAX, |(_, l)| l);
        let over_local_cap = self.max_device_local_bytes > 0
            && self.resident_device_local_bytes > self.max_device_local_bytes;
        if usage <= limit && !over_local_cap {
            return Ok(false);
        }
        // A chunk that went through probation while programs read through addresses, which
        // record no use, may be in use every frame: it goes last.
        let mut candidates: Vec<_> = self
            .idle_device_local_chunks()
            .into_iter()
            .map(|(needs_readback, last_used, size, pool_idx, chunk_idx)| {
                let address_reached = self
                    .chunk_ref(pool_idx as u32, chunk_idx)
                    .probation
                    .is_some_and(|since| self.address_frame >= since);
                (
                    address_reached,
                    needs_readback,
                    last_used,
                    size,
                    pool_idx,
                    chunk_idx,
                )
            })
            .collect();
        candidates.sort_unstable();
        for (address_reached, needs_readback, _, size, pool_idx, chunk_idx) in candidates {
            let still_over_cap = self.max_device_local_bytes > 0
                && self.resident_device_local_bytes > self.max_device_local_bytes;
            if usage <= limit && !still_over_cap {
                break;
            }
            if self.put_on_probation(pool_idx, chunk_idx) {
                continue;
            }
            if needs_readback {
                if readbacks >= MAX_EVICT_READBACK_PER_FRAME {
                    continue;
                }
                readbacks += 1;
            } else {
                if free_evicts >= MAX_EVICT_FREE_PER_FRAME {
                    continue;
                }
                free_evicts += 1;
            }
            let (range, buffer_index) =
                self.evict_chunk(pool_idx, chunk_idx, Eviction::KeepOnImport, recorder)?;
            invalidated_ranges.push(range);
            released_buffers.push(buffer_index);
            usage = usage.saturating_sub(size);
            if address_reached {
                self.evicted_addressed.push((pool_idx as u32, chunk_idx));
            }
        }
        Ok(true)
    }

    /// Puts the chunk on probation, on a device whose segment units show chunks, unless it is
    /// on probation with no use since: a use through a segment takes the slow path once its
    /// units need attention, which records the use. Returns whether the chunk stays.
    fn put_on_probation(&mut self, pool_idx: usize, chunk_idx: usize) -> bool {
        if !self.segment_units {
            return false;
        }
        let frame = self.frame();
        let chunk = self.chunk_mut(pool_idx as u32, chunk_idx);
        if chunk
            .probation
            .is_some_and(|since| chunk.last_used_frame < since)
        {
            return false;
        }
        chunk.probation = Some(frame);
        let bytes = chunk.guest_start..chunk.guest_start + chunk.size;
        self.probation.push(bytes);
        true
    }

    /// A program that accesses addresses runs in the current frame.
    pub(crate) fn note_address_use(&mut self) {
        self.address_frame = self.frame();
    }

    /// The guest bytes of the chunks put on probation since the last call, whose units need
    /// attention.
    pub(crate) fn take_probation(&mut self) -> Vec<Range<u64>> {
        std::mem::take(&mut self.probation)
    }

    /// The tracked CPU-mappable chunks that only images use, with whether each has GPU writes
    /// to save: `(needs_readback, pool, chunk)`.
    fn image_only_chunks(&self) -> Vec<(bool, usize, usize)> {
        let mut image_only = Vec::new();
        for &(_, pool_id, chunk_idx) in &self.tracked_chunks {
            let pool_idx = pool_id as usize;
            let Some(pool) = self.pools.get(pool_idx).and_then(Option::as_ref) else {
                continue;
            };
            if !pool.cpu_mappable {
                continue;
            }
            if let Some(chunk) = pool.chunks[chunk_idx].as_ref()
                && pool.has_images[chunk_idx]
                && !pool.bound_as_buffer[chunk_idx]
            {
                let needs_readback = chunk
                    .tracking
                    .as_ref()
                    .and_then(|t| t.save.as_ref())
                    .is_some_and(|(s, _)| s.has_pending());
                image_only.push((needs_readback, pool_idx, chunk_idx));
            }
        }
        image_only
    }

    /// The tracked CPU-mappable device-local chunks unused for `IDLE_EVICTION_FRAMES`:
    /// `(needs_readback, last_used_frame, size, pool, chunk)`.
    fn idle_device_local_chunks(&self) -> Vec<(bool, u64, u64, usize, usize)> {
        let mut candidates = Vec::new();
        let frame = self.frame();
        for &(_, pool_id, chunk_idx) in &self.tracked_chunks {
            let pool_idx = pool_id as usize;
            let Some(pool) = self.pools.get(pool_idx).and_then(Option::as_ref) else {
                continue;
            };
            if !pool.cpu_mappable {
                continue;
            }
            let Some(chunk) = pool.chunks[chunk_idx].as_ref() else {
                continue;
            };
            if chunk.buffer.is_device_local()
                && chunk.last_used_frame + IDLE_EVICTION_FRAMES < frame
            {
                let needs_readback = chunk
                    .tracking
                    .as_ref()
                    .and_then(|t| t.save.as_ref())
                    .is_some_and(|(s, _)| s.has_pending());
                candidates.push((
                    needs_readback,
                    chunk.last_used_frame,
                    chunk.size,
                    pool_idx,
                    chunk_idx,
                ));
            }
        }
        candidates
    }

    /// Evicts chunk `chunk_idx` of pool `pool_idx` and stores the home of its bytes as
    /// `eviction` names. With segment units the pool's chunks then take back a trimmed unit that
    /// no other live pool shares (`refresh_shared_units`).
    pub(super) fn evict_chunk(
        &mut self,
        pool_idx: usize,
        chunk_idx: usize,
        eviction: Eviction,
        recorder: &mut DriverRecorder,
    ) -> Result<(Range<u64>, BufferIndex), HostDriverError> {
        let pool = self.pools[pool_idx]
            .as_mut()
            .expect("evicted pool must exist");
        pool.evicted_to_fallback[chunk_idx] = eviction == Eviction::KeepOnImport;
        let cpu_mappable = pool.cpu_mappable;
        let chunk = pool.chunks[chunk_idx]
            .take()
            .expect("evicted chunk must be present");
        self.tracked_chunks
            .remove(&(chunk.guest_start, pool_idx as u32, chunk_idx));
        self.forget_written_marks(&chunk)?;
        if cpu_mappable {
            self.cpu_mappable_chunks = self.cpu_mappable_chunks.saturating_sub(1);
        }
        if let Some(chunk_save) = chunk.tracking.as_ref().and_then(|t| t.save.as_ref()) {
            super::flush_chunk_range(chunk_save, chunk.guest_start, 0..chunk.size, recorder)?;
        }
        if chunk.buffer.is_device_local() {
            self.resident_device_local_bytes =
                self.resident_device_local_bytes.saturating_sub(chunk.size);
        }
        let guest_range = chunk.guest_start..chunk.guest_start + chunk.size;
        let buffer_index = chunk.buffer.index();
        release_chunk(chunk)?;
        if self.segment_units && !self.unit_homes {
            self.refresh_shared_units(pool_idx as u32);
        } else {
            self.refresh_homes(pool_idx as u32);
        }
        Ok((guest_range, buffer_index))
    }
}
