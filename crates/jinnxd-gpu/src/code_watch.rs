//! Write tracking of the guest shader code that program table entries were
//! compared with. A lookup skips the comparison while the code's pages are
//! unwritten.
use crate::GpuAddressSpace;
use crate::program_reuse::StageCode;
use crate::tracking_ids::WATCH_RESOURCE;
use jinnxd_kernel::DeviceMemoryView;
use jinnxd_memory::copy::SharedBytes;
use jinnxd_memory::{GuestMemoryError, PAGE_MASK, PAGE_SIZE, RegionFlags, RegionHandle};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The most code pages a process's watches cover: 64 MiB of code. Code on
/// further pages is compared at every lookup.
const MAX_WATCHED_PAGES: usize = 16_384;

/// Writes a buffer or texture flush, or a pool page of the device tables, to
/// guest memory without signalling tracking, which leaves the writing
/// resource's handles clean, and then marks the write watches on the range.
/// Every GPU write that signals no tracking goes through here or reports to
/// `CodeWatches::written`.
pub(crate) fn write_flush(
    memory: &DeviceMemoryView<'_>,
    address: u64,
    data: &[u8],
) -> Result<(), GuestMemoryError> {
    memory.write_untracked(address, data)?;
    memory.signal_untracked_write(address, data.len() as u64, WATCH_RESOURCE)
}

/// As `write_flush`, from bytes other threads may change meanwhile.
pub(crate) fn write_flush_shared(
    memory: &DeviceMemoryView<'_>,
    address: u64,
    data: SharedBytes<'_>,
) -> Result<(), GuestMemoryError> {
    let size = data.len() as u64;
    memory.write_untracked_shared(address, data)?;
    memory.signal_untracked_write(address, size, WATCH_RESOURCE)
}

/// A program table entry: a program and the check of its guest code.
pub(crate) struct WatchedProgram<P> {
    pub(crate) program: Arc<P>,
    pub(crate) check: CodeCheck,
}
impl<P> WatchedProgram<P> {
    /// An entry whose first lookup compares its code.
    pub(crate) fn new(program: Arc<P>) -> Self {
        Self {
            program,
            check: CodeCheck::default(),
        }
    }
}

/// Where a table entry's guest code lies in process memory, and whether the
/// code was equal when its pages were last protected.
#[derive(Default)]
pub(crate) struct CodeCheck {
    /// The address space mapping generation `pages` were translated under.
    generation: Option<(u64, u64)>,
    /// One page per GPU page of the code, in guest order. Empty when the
    /// code cannot be watched.
    pages: Vec<WatchedPage>,
    /// Whether the last comparison, made at the pages' recorded epochs,
    /// found the code equal with every page protected.
    equal: bool,
    /// The count of writes to watched pages, read before the pages were last
    /// examined.
    writes: u64,
    /// The tracker's count of unmappings, read before the last comparison.
    unmaps: u64,
}

/// A page of a check: the slot of its watch, and the watch's epoch at the
/// check's last comparison.
struct WatchedPage {
    slot: u32,
    epoch: u64,
}

/// One write-tracking handle per process page of guest code that a program
/// table entry was compared on, kept until the process ends. The GPU thread
/// owns them with the process's program tables.
#[derive(Default)]
pub(crate) struct CodeWatches {
    /// Each watched page's address and its slot in `pages`, by address.
    index: Vec<(u64, u32)>,
    pages: Vec<PageWatch>,
    /// The slots of the translation in progress, kept for its storage.
    translated: Vec<u32>,
    /// Counts the times a watched page turned written. Guest threads advance
    /// it from the page's dirty event, after the page's dirty flag is set, so
    /// it is shared; a lookup that reads the count its check recorded skips
    /// reading the tracking state of every page.
    writes: Arc<AtomicU64>,
    /// An address range without watched pages that held the last write
    /// reported by `written`.
    unwatched: Range<u64>,
}

struct PageWatch {
    handle: RegionHandle,
    /// Counts the times the page was protected again after a write. A check
    /// that recorded another epoch compares its code.
    epoch: u64,
}

impl CodeWatches {
    /// Whether guest memory holds `code`, each stage with its guest address.
    /// Compares the code only when a page of it was written, or the address
    /// space changed where it lies, since `check` last found it equal.
    pub(crate) fn matches<'code>(
        &mut self,
        check: &mut CodeCheck,
        code: impl Iterator<Item = (u64, &'code StageCode)> + Clone,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
    ) -> Result<bool, GuestMemoryError> {
        let generation = maps.buffer_mapping_generation();
        // Both counts are read before any page's state. A write marks its
        // page and then advances the write count, and an unmapping marks its
        // pages and then advances the unmap count, so a page examined below
        // under a count yet to advance is examined at the next lookup.
        let unmaps = memory.unmap_count();
        let writes = self.writes.load(Ordering::Acquire);
        if check.equal
            && check.writes == writes
            && check.unmaps == unmaps
            && check.generation == generation
        {
            return Ok(true);
        }
        // Cleared until the lookup completes: one that fails leaves a check
        // that compares. Memory mapped again after an unmapping holds other
        // bytes on pages that look unwritten.
        let mut unwritten = std::mem::take(&mut check.equal) && check.unmaps == unmaps;
        if generation.is_none() || check.generation != generation {
            unwritten &= self.translate(check, generation, code.clone(), maps, memory)?;
        }
        check.writes = writes;
        check.unmaps = unmaps;
        if unwritten && self.current(&check.pages) {
            check.equal = true;
            return Ok(true);
        }
        // Protecting first makes a later guest write fault and mark its
        // page; an earlier one is in memory when the comparison reads.
        let protected = self.protect(&mut check.pages)?;
        let equal = code
            .into_iter()
            .all(|(address, code)| code.matches(address, maps, memory));
        // A mapping change during the translation or the comparison leaves the
        // pages unrelated to the bytes compared.
        check.equal = equal
            && protected
            && !check.pages.is_empty()
            && maps.buffer_mapping_generation() == check.generation;
        Ok(equal)
    }

    /// Marks the watched pages that a write by the GPU thread overlaps. For
    /// a writer that signals no tracking and writes too often to take the
    /// tracking monitor each time; consecutive writes into one range without
    /// watched pages cost two comparisons each.
    pub(crate) fn written(&mut self, address: u64, size: u64) {
        let end = address.saturating_add(size);
        if self.unwatched.start <= address && end <= self.unwatched.end {
            return;
        }
        let first = self
            .index
            .partition_point(|&(page, _)| page + PAGE_SIZE <= address);
        let overlapped = self.index[first..]
            .iter()
            .take_while(|&&(page, _)| page < end);
        let mut marked = false;
        for &(_, slot) in overlapped {
            self.pages[slot as usize].handle.force_dirty();
            marked = true;
        }
        if marked {
            self.writes.fetch_add(1, Ordering::Release);
            return;
        }
        let below = first
            .checked_sub(1)
            .map_or(0, |last| self.index[last].0 + PAGE_SIZE);
        let above = self.index.get(first).map_or(u64::MAX, |&(page, _)| page);
        self.unwatched = below..above;
    }

    /// Finds the watch of every page of `code` under `generation`, when it
    /// is complete, and records the generation. True when these are the
    /// pages the check holds, which keeps its epochs: a GPU page maps a
    /// process page at the same offset, so the same pages in the same order
    /// hold the same code bytes.
    fn translate<'code>(
        &mut self,
        check: &mut CodeCheck,
        generation: Option<(u64, u64)>,
        code: impl Iterator<Item = (u64, &'code StageCode)>,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
    ) -> Result<bool, GuestMemoryError> {
        self.translated.clear();
        if generation.is_some() {
            let mut ranges = code
                .flat_map(|(address, code)| code.guest_ranges(address))
                .filter(|(_, bytes)| !bytes.is_empty());
            let watched = ranges.try_fold(true, |watched, (guest, bytes)| {
                Ok(watched && self.translate_range(guest, bytes.len() as u64, maps, memory)?)
            })?;
            if !watched {
                self.translated.clear();
            }
        }
        let kept = check
            .pages
            .iter()
            .map(|page| page.slot)
            .eq(self.translated.iter().copied());
        if !kept {
            check.pages.clear();
            check.pages.extend(
                self.translated
                    .iter()
                    .map(|&slot| WatchedPage { slot, epoch: 0 }),
            );
        }
        check.generation = generation;
        Ok(kept)
    }

    /// Appends the slot of each page of a guest range to the translation.
    /// False when a page of the range cannot be watched.
    fn translate_range(
        &mut self,
        guest: u64,
        size: u64,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView<'_>,
    ) -> Result<bool, GuestMemoryError> {
        let Some(end) = guest.checked_add(size + PAGE_MASK) else {
            return Ok(false);
        };
        for run in maps.cpu_runs(guest & !PAGE_MASK, end & !PAGE_MASK) {
            let Some(cpu) = run.cpu_address else {
                return Ok(false);
            };
            for page in (cpu..cpu + run.size).step_by(PAGE_SIZE as usize) {
                let Some(slot) = self.slot(page, memory)? else {
                    return Ok(false);
                };
                self.translated.push(slot);
            }
        }
        Ok(true)
    }

    /// The slot of the watch on the process page at `page`, which it creates
    /// when the page has none. `None` when the page lies outside process
    /// memory or the watches are full.
    fn slot(
        &mut self,
        page: u64,
        memory: &DeviceMemoryView<'_>,
    ) -> Result<Option<u32>, GuestMemoryError> {
        let position = match self.index.binary_search_by_key(&page, |&(page, _)| page) {
            Ok(found) => return Ok(Some(self.index[found].1)),
            Err(_) if self.pages.len() == MAX_WATCHED_PAGES => return Ok(None),
            Err(position) => position,
        };
        let handle = match memory.begin_tracking(page, PAGE_SIZE, WATCH_RESOURCE, RegionFlags::NONE)
        {
            Ok(handle) => handle,
            Err(GuestMemoryError::OutOfRange) => return Ok(None),
            Err(error) => return Err(error),
        };
        let writes = self.writes.clone();
        handle.register_dirty_event(Arc::new(move || {
            writes.fetch_add(1, Ordering::Release);
        }));
        let slot = self.pages.len() as u32;
        self.pages.push(PageWatch { handle, epoch: 0 });
        self.index.insert(position, (page, slot));
        // The new watch may lie inside `unwatched`.
        self.unwatched = 0..0;
        Ok(Some(slot))
    }

    /// Whether every page is mapped, unwritten and at its recorded epoch. A
    /// volatile page never is.
    fn current(&self, pages: &[WatchedPage]) -> bool {
        pages.iter().all(|page| {
            let watch = &self.pages[page.slot as usize];
            watch.epoch == page.epoch
                && !watch.handle.dirty_or_volatile()
                && !watch.handle.unmapped()
        })
    }

    /// Protects every written page again, which starts a new epoch of it,
    /// and records the epoch of every page. False when a page is left
    /// unprotected: an unmapped page, or a volatile one, which the tracker
    /// leaves written.
    fn protect(&mut self, pages: &mut [WatchedPage]) -> Result<bool, GuestMemoryError> {
        let mut protected = true;
        for page in pages {
            let watch = &mut self.pages[page.slot as usize];
            if watch.handle.dirty() {
                watch.epoch += 1;
                watch.handle.reprotect(false)?;
                protected &= !watch.handle.dirty();
            }
            protected &= !watch.handle.unmapped();
            page.epoch = watch.epoch;
        }
        Ok(protected)
    }
}

#[cfg(test)]
#[path = "code_watch_tests.rs"]
mod tests;
