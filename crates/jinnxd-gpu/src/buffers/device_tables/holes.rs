//! Write watches on the CPU pages whose copy table entries are holes. An
//! update looks again only at the hole pages written since the last one:
//! through tracking, by a flush or a pool copy, or by the GPU thread without
//! tracking.
use super::{BufferCacheError, PAGE_BITS};
use crate::tracking_ids::WATCH_RESOURCE;
use jinnxd_kernel::DeviceMemoryView;
use jinnxd_memory::{RegionFlags, RegionHandle};
use jinnxd_shader::device_address::LEAF_PAGES;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The watches of a process's hole pages. Every hole page lies in a watch,
/// and an update that finds a watch written leaves watches over its hole
/// pages only.
#[derive(Default)]
pub(super) struct HoleWatches {
    watches: Vec<HoleWatch>,
    /// Counts the times a watch turned written. Writers advance it from the
    /// watch's dirty event, after its dirty flag is set.
    writes: Arc<AtomicU64>,
    /// The count read at the last scan of the watches.
    scanned: u64,
    /// Whether a watch that is written but without a dirty event was
    /// created since the last scan: a watch starts written and without
    /// protection.
    created: bool,
    /// The pages that became holes in the update in progress.
    pending: Vec<u32>,
    /// The hole pages the GPU thread wrote without signalling tracking.
    written: Vec<u32>,
    /// The watches replacing written ones, gathered before they join
    /// `watches`.
    replacements: Vec<HoleWatch>,
    /// The hole runs of a written watch.
    runs: Vec<(u32, u32)>,
}

/// A watch on CPU pages `first..end`, within one copy table leaf, which
/// were holes when it was created.
struct HoleWatch {
    first: u32,
    end: u32,
    handle: RegionHandle,
    /// Whether the update in progress found it written.
    fired: bool,
}

impl HoleWatches {
    /// Records that `page` became a hole in the update in progress.
    pub(super) fn became_hole(&mut self, page: u32) {
        self.pending.push(page);
    }

    /// Records that the GPU thread wrote hole page `page` without
    /// signalling tracking.
    pub(super) fn written(&mut self, page: u32) {
        self.written.push(page);
    }

    /// Adds to `runs` the runs of hole pages written since the last call,
    /// each within one leaf. A written watch is protected again before its
    /// pages are listed, so a write after the caller looks at them marks
    /// it again; [`Self::refresh`] then narrows it to its hole pages.
    pub(super) fn take_written(
        &mut self,
        is_hole: impl Fn(u32) -> bool,
        runs: &mut Vec<(u32, u32)>,
    ) -> Result<(), BufferCacheError> {
        let writes = self.writes.load(Ordering::Acquire);
        if writes != self.scanned || self.created {
            self.scanned = writes;
            self.created = false;
            let mut index = 0;
            while index < self.watches.len() {
                let watch = &mut self.watches[index];
                if !watch.handle.dirty() {
                    index += 1;
                    continue;
                }
                watch.handle.reprotect(false)?;
                let before = runs.len();
                hole_runs(watch.first, watch.end, &is_hole, runs);
                if runs.len() == before {
                    self.watches.swap_remove(index);
                } else {
                    watch.fired = true;
                    index += 1;
                }
            }
        }
        self.written.sort_unstable();
        self.written.dedup();
        for &page in &self.written {
            if is_hole(page) {
                runs.push((page, page + 1));
            }
        }
        self.written.clear();
        Ok(())
    }

    /// Replaces each watch the update found written by protected watches
    /// over its pages that are still holes, once the update wrote their
    /// entries. The old watch stays protected until its replacements are,
    /// so a write meanwhile marks it, and then marks the replacements for
    /// the next update.
    pub(super) fn refresh(
        &mut self,
        memory: &DeviceMemoryView<'_>,
        is_hole: impl Fn(u32) -> bool,
    ) -> Result<(), BufferCacheError> {
        let mut index = 0;
        while index < self.watches.len() {
            let watch = &mut self.watches[index];
            if !watch.fired {
                index += 1;
                continue;
            }
            watch.fired = false;
            self.runs.clear();
            hole_runs(watch.first, watch.end, &is_hole, &mut self.runs);
            if self.runs.as_slice() == [(watch.first, watch.end)] {
                index += 1;
                continue;
            }
            let start = self.replacements.len();
            for &(first, end) in &self.runs {
                let replacement = self.watch(memory, first, end)?;
                replacement.handle.reprotect(false)?;
                self.replacements.push(replacement);
            }
            if self.watches[index].handle.dirty() {
                for replacement in &self.replacements[start..] {
                    replacement.handle.force_dirty();
                }
                self.created = true;
            }
            self.watches.swap_remove(index);
        }
        self.watches.append(&mut self.replacements);
        Ok(())
    }

    /// Watches the pages that became holes in this update, a watch per run
    /// within one leaf. A new watch is written until the next update
    /// protects it: the update found the pages without data before the
    /// watch existed.
    pub(super) fn watch_pending(
        &mut self,
        memory: &DeviceMemoryView<'_>,
    ) -> Result<(), BufferCacheError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        self.pending.sort_unstable();
        self.pending.dedup();
        let mut position = 0;
        while position < self.pending.len() {
            let first = self.pending[position];
            let mut end = first + 1;
            position += 1;
            while position < self.pending.len()
                && self.pending[position] == end
                && !end.is_multiple_of(LEAF_PAGES as u32)
            {
                end += 1;
                position += 1;
            }
            let watch = self.watch(memory, first, end)?;
            self.watches.push(watch);
        }
        self.pending.clear();
        self.created = true;
        Ok(())
    }

    /// A watch on pages `first..end`, written and without protection.
    fn watch(
        &self,
        memory: &DeviceMemoryView<'_>,
        first: u32,
        end: u32,
    ) -> Result<HoleWatch, BufferCacheError> {
        let handle = memory.begin_tracking(
            u64::from(first) << PAGE_BITS,
            u64::from(end - first) << PAGE_BITS,
            WATCH_RESOURCE,
            RegionFlags::NONE,
        )?;
        let writes = self.writes.clone();
        handle.register_dirty_event(Arc::new(move || {
            writes.fetch_add(1, Ordering::Release);
        }));
        Ok(HoleWatch {
            first,
            end,
            handle,
            fired: false,
        })
    }
}

/// Adds the runs of pages `first..end` that are holes to `runs`.
fn hole_runs(first: u32, end: u32, is_hole: impl Fn(u32) -> bool, runs: &mut Vec<(u32, u32)>) {
    let mut page = first;
    while page < end {
        if !is_hole(page) {
            page += 1;
            continue;
        }
        let start = page;
        while page < end && is_hole(page) {
            page += 1;
        }
        runs.push((start, page));
    }
}
