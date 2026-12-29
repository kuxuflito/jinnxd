//! Uploads of CPU writes to resident chunks, found by write-watch and write notices.
use super::{
    ChunkTracking, ResidentChunk, ResidentPools, chunk_of_key,
    import_writes::finish_before_upload,
    upload::{UploadRun, upload_runs},
};
use jinnxd_gpu::HostDriverError;
use jinnxd_memory::{PAGE_BITS, PAGE_SIZE, RegionHandle};
use jinnxd_vulkan::driver::{DriverRecorder, LoadOrder};
use std::{ops::Range, sync::atomic::Ordering};

impl ResidentPools {
    /// Synchronizes any CPU writes to an already-materialized span in pool `id`.
    pub(crate) fn sync_range(
        &mut self,
        id: u32,
        address: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if size == 0 {
            return Ok(());
        }
        let (start, end, first_chunk, last_chunk) = {
            let Some(pool) = self.pools.get(id as usize).and_then(Option::as_ref) else {
                return Ok(());
            };
            let end = address.saturating_add(size).min(pool.storage + pool.size);
            let start = address.max(pool.storage);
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
        let frame = self.frame();
        let epoch = recorder.epoch();
        let any_dirty = self.any_chunk_dirty.load(Ordering::Acquire);
        for chunk_idx in first_chunk..=last_chunk {
            let pool = self.pools[id as usize].as_ref().unwrap();
            let Some(chunk) = &pool.chunks[chunk_idx] else {
                continue;
            };
            let chunk_start = chunk.guest_start;
            let written = start.max(chunk_start)..end.min(chunk_start + chunk.size);
            if written.is_empty() {
                continue;
            }
            if any_dirty
                || chunk
                    .tracking
                    .as_ref()
                    .is_some_and(|tracking| tracking.has_written(written.clone()))
            {
                let sub_start = written.start - chunk_start;
                self.sync_chunk_range(
                    id,
                    chunk_idx,
                    sub_start,
                    written.end - written.start,
                    recorder,
                )?;
            }
            let chunk = self.chunk_mut(id, chunk_idx);
            if chunk.last_used_frame != frame {
                chunk.last_used_frame = frame;
            }
            if chunk.last_touched_epoch < epoch {
                chunk.last_touched_epoch = epoch;
            }
        }
        Ok(())
    }

    /// The guest bytes of the materialized chunks whose write tracking reported writes since
    /// the last call, and the groups of pages noticed stores marked written.
    pub(crate) fn pending_uploads(&mut self) -> Vec<Range<u64>> {
        let mut pending = Vec::new();
        let mut keys = std::mem::take(&mut self.notice_keys);
        if self.dirty_notices.take(&mut keys) {
            for &key in &keys {
                let (pool_id, chunk_idx) = chunk_of_key(key);
                let Some(chunk) = self.materialized(pool_id, chunk_idx) else {
                    continue;
                };
                // Rearmed before the sync reads the writes, so a later write posts again.
                if let Some(tracking) = &chunk.tracking {
                    tracking.handles.rearm_dirty_notice();
                }
                pending.push(chunk.guest_start..chunk.guest_start + chunk.size);
            }
        }
        self.notice_keys = keys;
        self.written_chunks(|_, _, written| pending.push(written));
        pending
    }

    /// Whether a noticed store marked a page of a tracked chunk written.
    pub(super) fn any_chunk_written(&self) -> bool {
        let mut written = false;
        self.written_chunks(|_, _, _| written = true);
        written
    }

    /// Calls `visit` with each tracked chunk that takes written marks and that a group of pages
    /// noticed stores marked written overlaps, as `(pool, chunk, the group's part of the
    /// chunk)`, in time proportional to the marked groups.
    fn written_chunks(&self, mut visit: impl FnMut(u32, usize, Range<u64>)) {
        self.memory.device_view().written_groups(|group| {
            for (id, chunk_idx, chunk) in self.tracked_chunks_over(group.clone()) {
                let noticed = self
                    .materialized(id, chunk_idx)
                    .and_then(|chunk| chunk.tracking.as_ref())
                    .is_some_and(|tracking| tracking.noticed);
                if !noticed {
                    continue;
                }
                visit(
                    id,
                    chunk_idx,
                    group.start.max(chunk.start)..group.end.min(chunk.end),
                );
            }
        });
    }

    pub(super) fn materialized(&self, pool_id: u32, chunk_idx: usize) -> Option<&ResidentChunk> {
        self.pools
            .get(pool_id as usize)?
            .as_ref()?
            .chunks
            .get(chunk_idx)?
            .as_ref()
    }

    /// Synchronizes every materialized chunk that has pending CPU writes before a shader reads
    /// or writes through 64-bit global device addresses.
    pub(crate) fn sync_all_dirty_for_addresses(
        &mut self,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let epoch = recorder.epoch();
        let mut candidates = smallvec::SmallVec::<[(u32, usize); 8]>::new();
        if self.any_chunk_dirty.swap(false, Ordering::AcqRel) {
            for &(_, pool_id, chunk_idx) in &self.tracked_chunks {
                if self
                    .materialized(pool_id, chunk_idx)
                    .and_then(|chunk| chunk.tracking.as_ref())
                    .is_some_and(|tracking| tracking.handles.has_any_dirty())
                {
                    candidates.push((pool_id, chunk_idx));
                }
            }
        }
        self.written_chunks(|pool_id, chunk_idx, _| candidates.push((pool_id, chunk_idx)));
        candidates.sort_unstable();
        candidates.dedup();
        for (pool_id, chunk_idx) in candidates {
            let chunk_size = self.chunk_ref(pool_id, chunk_idx).size;
            self.sync_chunk_range(pool_id, chunk_idx, 0, chunk_size, recorder)?;
        }
        self.last_bda_epoch = self.last_bda_epoch.max(epoch);
        Ok(())
    }

    pub(super) fn sync_chunk_range(
        &mut self,
        id: u32,
        chunk_idx: usize,
        rel_offset: u64,
        size: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if size == 0 {
            return Ok(());
        }
        let epoch = recorder.epoch();
        let last_bda_epoch = self.last_bda_epoch;
        let segment_units = self.segment_units;
        let mut dirty_candidates = std::mem::take(&mut self.dirty_candidates);
        let mut gpu_written = std::mem::take(&mut self.gpu_written_candidates);
        let mut runs = std::mem::take(&mut self.upload_runs);
        let mut scratch = std::mem::take(&mut self.upload_scratch);
        dirty_candidates.clear();
        runs.clear();
        scratch.clear();
        let result = (|| -> Result<(), HostDriverError> {
            let (chunk_guest_start, chunk_size) = {
                let chunk = self.chunk_ref(id, chunk_idx);
                (chunk.guest_start, chunk.size)
            };
            // On devices with address segments, `segment_range()` reads resident chunks directly
            // without bumping `chunk.last_touched_epoch`, so its uploads stay in command order when
            // any unit overlapping this chunk was read through address segments in `epoch`.
            let segment_read =
                segment_units && self.segment_read_in_epoch(chunk_guest_start, chunk_size, epoch);
            let chunk = self.chunk_mut(id, chunk_idx);
            let untouched =
                !segment_read && chunk.last_touched_epoch < epoch && last_bda_epoch < epoch;
            let order = if untouched {
                LoadOrder::BeforePart
            } else {
                LoadOrder::InCommandOrder
            };
            let Some(tracking) = &mut chunk.tracking else {
                return Ok(());
            };
            let total_pages = tracking.handles.handles().len();
            let first_page = (rel_offset >> PAGE_BITS) as usize;
            let end_page = rel_offset
                .saturating_add(size)
                .min(chunk_size)
                .div_ceil(PAGE_SIZE) as usize;
            let any_dirty = tracking.handles.has_any_dirty();
            let range_end = rel_offset.saturating_add(size).min(chunk_size);
            let range_written =
                tracking.has_written(chunk_guest_start + rel_offset..chunk_guest_start + range_end);
            if !(range_written || (any_dirty && has_dirty_page(tracking, first_page..end_page))) {
                return Ok(());
            }
            // Batch all pending dirty and written pages of this chunk in one upload burst so
            // subsequent draws in the same render pass do not break rendering page by page.
            if any_dirty {
                tracking.handles.take_dirty_flag();
                collect_candidate_pages(tracking, total_pages, &mut dirty_candidates);
            }
            // Taken before the pages are read: a store that lands after the read marks its
            // page for the next sync.
            if tracking.noticed {
                tracking
                    .handles
                    .take_written(chunk_guest_start, chunk_size, |page| {
                        dirty_candidates.push(page)
                    })?;
            }
            if dirty_candidates.is_empty() {
                return Ok(());
            }
            dirty_candidates.sort_unstable();
            dirty_candidates.dedup();
            // Before the hold, so that no guest fault waits for the GPU behind it.
            recorder.reserve_staging(dirty_candidates.len() as u64 * PAGE_SIZE)?;
            // The hold keeps the fault action, which saves and snapshots these pages, from
            // running while the sync reads and updates their snapshots. A texture's save can
            // still write texels: it marks the pages dirty again for the next sync.
            let held = match &tracking.save {
                Some((save, registration)) if save.has_pending() => {
                    Some((save.clone(), registration.0.hold_actions()))
                }
                _ => None,
            };
            if let Some((save, _)) = &held {
                save.split_gpu_written(&mut dirty_candidates, &mut gpu_written);
                if !gpu_written.is_empty() {
                    // Write-protected again, the pages mark a later CPU write before their
                    // bytes are read.
                    let handles = tracking.handles.handles();
                    RegionHandle::reprotect_all_clean(
                        gpu_written.iter().map(|&page| &handles[page]),
                    )?;
                    if save.take_cpu_runs(&gpu_written, epoch, &mut scratch, &mut runs)? {
                        tracking.report_unknown_ancestor(chunk_guest_start);
                    }
                }
            }

            finish_before_upload(
                &mut tracking.import_writes,
                chunk_guest_start,
                &dirty_candidates,
                recorder,
            )?;
            take_pages_to_upload(tracking, &dirty_candidates, &mut runs)?;
            if runs.is_empty() {
                return Ok(());
            }

            let memory = self.memory.clone();
            let chunk = self.chunk_mut(id, chunk_idx);
            let buffer = &chunk.buffer;
            let guest_start = chunk.guest_start;
            upload_runs(
                &memory.device_view(),
                buffer,
                guest_start,
                &runs,
                &scratch,
                order,
                recorder,
            )?;
            let chunk = self.chunk_mut(id, chunk_idx);
            chunk.last_touched_epoch = chunk.last_touched_epoch.max(epoch);
            chunk.sync_uploads_this_frame = chunk.sync_uploads_this_frame.saturating_add(1);
            Ok(())
        })();
        self.dirty_candidates = dirty_candidates;
        self.gpu_written_candidates = gpu_written;
        self.upload_runs = runs;
        self.upload_scratch = scratch;
        result.or_else(|error| {
            // The sync took the chunk's dirty flag before the step that failed; marking the
            // chunk dirty again keeps its unsynced pages in view of the next sync.
            let chunk = self.chunk_ref(id, chunk_idx);
            if let Some(tracking) = &chunk.tracking {
                tracking
                    .handles
                    .force_dirty(chunk.guest_start, chunk.size)?;
            }
            Err(error)
        })
    }
}

impl ChunkTracking {
    /// Whether a noticed store may have marked a page of guest range `range` of the chunk
    /// written; never for a chunk that does not take the marks.
    pub(super) fn has_written(&self, range: Range<u64>) -> bool {
        let mut written = false;
        if self.noticed {
            self.handles
                .written_groups(range.start, range.end - range.start, |_| written = true)
                .expect("a chunk's range lies in its tracking");
        }
        written
    }

    /// Reports, once per chunk, that pages with an unsaved GPU write are marked written and have
    /// nothing to merge CPU writes by, which the GPU's bytes replace at the next save. The mark can
    /// also be of a texture's save whose texels an earlier sync took before that mark, or that has
    /// yet to record them and marks the pages again; nothing is lost then.
    pub(super) fn report_unknown_ancestor(&mut self, chunk_guest_start: u64) {
        if std::mem::replace(&mut self.reported_unknown_ancestor, true) {
            return;
        }
        log::warn!(
            target: "Nvn",
            "pool chunk at {chunk_guest_start:#x} may hold CPU writes, with no common copy to \
             merge them by, on pages that address stores wrote or that an emulator writer \
             changed without a fault; the GPU's bytes replace them"
        );
    }
}

/// Pushes to `runs` the whole `candidates` pages, the chunk's dirty and written pages, and
/// reprotects the dirty ones clean before their bytes are read.
fn take_pages_to_upload(
    tracking: &ChunkTracking,
    candidates: &[usize],
    runs: &mut Vec<UploadRun>,
) -> Result<(), HostDriverError> {
    let handles = tracking.handles.handles();
    runs.extend(candidates.iter().map(|&page| UploadRun {
        offset: (page as u64) << PAGE_BITS,
        len: PAGE_SIZE,
        scratch: None,
    }));
    RegionHandle::reprotect_all_clean(
        candidates
            .iter()
            .map(|&page| &handles[page])
            .filter(|handle| handle.dirty()),
    )?;
    Ok(())
}

/// Whether a write-watch page in `pages` of the chunk is dirty.
fn has_dirty_page(tracking: &ChunkTracking, pages: Range<usize>) -> bool {
    let (first_page, end_page) = (pages.start, pages.end);
    let mut page = first_page;
    while page < end_page {
        let word = page / 64;
        let bit_start = page % 64;
        let bit_end = (end_page - word * 64).min(64);
        let mask = (u64::MAX << bit_start) & (u64::MAX >> (64 - bit_end));
        if (tracking.handles.dirty_word(word) & mask) != 0 {
            return true;
        }
        page = (word + 1) * 64;
    }
    false
}

/// Pushes to `candidates` each of the chunk's `total_pages` pages that is dirty.
fn collect_candidate_pages(
    tracking: &ChunkTracking,
    total_pages: usize,
    candidates: &mut Vec<usize>,
) {
    let mut page = 0usize;
    while page < total_pages {
        let word = page / 64;
        let bit_end = (total_pages - word * 64).min(64);
        let mask = u64::MAX >> (64 - bit_end);
        let mut bits = tracking.handles.dirty_word(word) & mask;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= !(1u64 << bit);
            candidates.push(word * 64 + bit);
        }
        page = (word + 1) * 64;
    }
}
