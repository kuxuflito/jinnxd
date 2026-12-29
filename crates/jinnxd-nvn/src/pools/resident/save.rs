//! Fault-driven GPU-to-CPU readback for VRAM-resident memory pool chunks.
//!
//! A page with an unsaved GPU write has two copies: guest memory and the chunk. While the CPU
//! may write such a page unseen, the chunk keeps a snapshot of the page from the moment the
//! fault action gave the page to the CPU; both copies descend from it. An upload then sends
//! only the bytes guest memory changed since the snapshot, and a save keeps those bytes and
//! takes the chunk's elsewhere. The fault action runs under the chunk's action hold
//! (`ResourceRegistration::hold_actions`), and so does everything else that takes or changes a
//! snapshot.
//!
//! A texture's save writes texels into such a page too (`UnsavedWrites::write_over`), without
//! the hold, which a fault action keeps while it waits for the GPU. The GPU writes left in the
//! page precede the texels or lie beside them: the executor saves a texture before it records or
//! publishes a buffer write over it. So the page records which bytes the texels took
//! (`PageCopies`), and its save and upload treat them as newer than the chunk's. The lock of the
//! state makes the record and the write of the texels one step, and the merge, the write and the
//! end of the GPU write in a save another. A page whose first unsaved GPU write is published while
//! the texels are written gets its record after them (`UnsavedWrites::keep_written`).
use super::{
    super::{ReleasedWord, Reported},
    import_writes::ImportWrites,
    page_copies::{PAGE_BYTES, PageCopies},
    upload::UploadRun,
};
use jinnxd_gpu::{FinalizedPools, HostDriverError, PoolRegistration};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::{
    GuestMemoryError, HOST_DRIVER_IMAGE_RESOURCE, PAGE_BITS, PAGE_SIZE, UnsavedWrites,
    WATCH_RESOURCE, WriteAddresses, WrittenRuns,
};
use jinnxd_vulkan::{
    driver::{BufferIndex, DriverPoolBuffer, DriverRecorder, Parts, PoolBufferPlacement},
    gal::{BufferAccess, ThreadedRenderer},
    graphics::NativeBuffer,
};
use std::{
    collections::VecDeque,
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, RwLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
};

/// Half-window in 4 KiB pages coalesced around a cold completed readback into one host transfer.
const COALESCE_HALF_WINDOW_PAGES: usize = 16;
/// Frames a readback page stays hot for proactive staging into the host-cached download ring.
const HOT_FRAMES: u64 = 60;
/// Size of the persistently mapped host-cached download ring for hot readbacks.
const READBACK_RING_BYTES: u64 = 16 << 20;
/// The most bytes a save from the readback ring copies at a time, which bounds the buffer
/// each chunk keeps for those copies.
const RING_COPY_BYTES: usize = 64 << 10;

/// Host-cached ring buffer shared between `GPU.Back` (writer via GPU copies) and guest threads
/// (readers via direct mapped copies after the copy epoch completes).
pub(super) struct ReadbackRingShared {
    native: Arc<NativeBuffer>,
    size: u64,
    valid_from: AtomicU64,
    wrap_lock: RwLock<()>,
}

impl ReadbackRingShared {
    /// Copies the `len` bytes staged from monotonic byte position `ring_pos` through `slice`,
    /// at most `RING_COPY_BYTES` at a time, and hands each piece to `each` with its offset in
    /// the run. The wrap lock covers only each piece's copy out of the ring, so `each` runs
    /// without it. Returns `Ok(false)` when a later wrap overwrote the piece about to be copied;
    /// the pieces before it were handed to `each`.
    fn read_run(
        &self,
        (ring_pos, len): (u64, usize),
        slice: &mut Vec<u8>,
        mut each: impl FnMut(usize, &mut [u8]) -> Result<(), ReadbackError>,
    ) -> Result<bool, ReadbackError> {
        let mut done = 0;
        while done < len {
            slice.resize((len - done).min(RING_COPY_BYTES), 0);
            let piece_pos = ring_pos + done as u64;
            {
                let _guard = self
                    .wrap_lock
                    .read()
                    .unwrap_or_else(PoisonError::into_inner);
                if piece_pos < self.valid_from.load(Ordering::Acquire) {
                    return Ok(false);
                }
                self.native
                    .read_mapped(piece_pos % self.size, slice)
                    .map_err(|error| ReadbackError::Vulkan(Arc::new(error)))?;
            }
            each(done, slice)?;
            done += slice.len();
        }
        Ok(true)
    }
}

/// Persistent host-cached download ring owned by `ResidentPools`.
pub(super) struct ReadbackRing {
    buffer: DriverPoolBuffer,
    shared: Arc<ReadbackRingShared>,
    head: u64,
    tail: u64,
    in_flight: VecDeque<(u64, u64)>,
}

impl ReadbackRing {
    pub(super) fn new(recorder: &mut DriverRecorder) -> Result<Self, HostDriverError> {
        let buffer = recorder.create_pool_buffer(
            READBACK_RING_BYTES,
            BufferAccess::HOST_MEMORY,
            PoolBufferPlacement::Plain,
        )?;
        let (native, _) = buffer.native();
        let shared = Arc::new(ReadbackRingShared {
            native: native.clone(),
            size: READBACK_RING_BYTES,
            valid_from: AtomicU64::new(0),
            wrap_lock: RwLock::new(()),
        });
        Ok(Self {
            buffer,
            shared,
            head: 0,
            tail: 0,
            in_flight: VecDeque::new(),
        })
    }

    pub(super) fn buffer_index(&self) -> BufferIndex {
        self.buffer.index()
    }

    pub(super) fn shared(&self) -> Arc<ReadbackRingShared> {
        self.shared.clone()
    }

    /// Reclaims ring space whose copy epochs have completed and reserves a contiguous `len`-byte
    /// slice (never crossing the physical wrap boundary). Returns `(ring_pos, physical_offset)`.
    fn allocate(&mut self, len: u64, epoch: u64, completed: u64) -> Option<(u64, u64)> {
        if len == 0 || len > self.shared.size {
            return None;
        }
        while let Some(&(end_pos, slot_epoch)) = self.in_flight.front() {
            if slot_epoch <= completed {
                self.tail = self.tail.max(end_pos);
                self.in_flight.pop_front();
            } else {
                break;
            }
        }
        let size = self.shared.size;
        let mut pos = self.head;
        let phys = pos % size;
        if phys + len > size {
            pos += size - phys;
        }
        let end = pos + len;
        if end.saturating_sub(self.tail) > size {
            return None;
        }
        let min_valid = end.saturating_sub(size);
        if min_valid > self.shared.valid_from.load(Ordering::Acquire) {
            let _guard = self
                .shared
                .wrap_lock
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            self.shared.valid_from.store(min_valid, Ordering::Release);
        }
        self.head = end;
        self.in_flight.push_back((end, epoch));
        Some((pos, pos % size))
    }
}

/// Pages `start..end` whose GPU writes a save copies from the readback ring, staged
/// contiguously from `ring_pos`.
#[derive(Clone, Copy)]
struct StagedRun {
    start: usize,
    end: usize,
    ring_pos: u64,
}

#[derive(Clone, Copy, Default)]
struct StagedPage {
    epoch: u64,
    ring_pos: u64,
}

/// A GPU write of the `size` bytes from `offset` in a chunk, in commands of `epoch`.
#[derive(Clone, Copy)]
pub(super) struct ChunkWrite {
    pub(super) offset: u64,
    pub(super) size: u64,
    pub(super) epoch: u64,
    /// `Before` holds a guest address, not a chunk offset.
    pub(super) reported: Reported,
}

struct SaveState {
    /// Zero when CPU-authoritative; otherwise the latest GPU write epoch covering that page.
    page_epoch: Vec<u64>,
    /// Per page with an unsaved GPU write, the epoch of its earliest unsaved GPU write.
    unsaved_since: Vec<u64>,
    /// Whether the images learn of an unsaved GPU write of the page only from its save
    /// (`Reported::Before`).
    unreported: Vec<bool>,
    /// What tells the newer bytes of guest memory in the pages with an unsaved GPU write.
    copies: PageCopies,
    /// Last frame index during which this page is proactively staged into the readback ring.
    hot_until_frame: Vec<u64>,
    /// The latest copy of each page that a staging pass made into the host-cached readback ring.
    staged: Vec<StagedPage>,
    /// Hot pages marked GPU-written since the last proactive staging pass.
    dirty_hot: Vec<usize>,
    /// Reference to the host-cached readback ring once any page has been staged into it.
    ring: Option<Arc<ReadbackRingShared>>,
    pending_count: usize,
    /// The runs of pages a save copies from the readback ring, kept for reuse.
    ring_runs: Vec<StagedRun>,
    /// A piece of a run a save copies from the readback ring, kept for reuse; at most
    /// `RING_COPY_BYTES` long.
    ring_bytes: Vec<u8>,
}

/// Coordinates on-demand readback of GPU-written pages in one chunk back into guest RAM.
pub(super) struct BufferSave {
    guest_start: u64,
    chunk_size: u64,
    registration: PoolRegistration,
    memory: RetainedProcessMemory,
    finalized: FinalizedPools,
    renderer: ThreadedRenderer,
    parts: Arc<Parts>,
    /// The chunk's buffer and where the chunk's bytes start in it.
    buffer: (Arc<NativeBuffer>, u64),
    state: Mutex<SaveState>,
    pending_pages: AtomicUsize,
    readback_faults: AtomicU32,
    needs_rearm: AtomicBool,
    any_needs_rearm: Arc<AtomicBool>,
    frame: Arc<AtomicU64>,
    has_dirty_hot: AtomicBool,
    any_dirty_hot: Arc<AtomicBool>,
    storage_overlapped: AtomicBool,
    /// GPU writes to the chunk's guest pages that may not have finished.
    import_writes: Option<Arc<ImportWrites>>,
}

impl BufferSave {
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs one chunk save coordinator"
    )]
    pub(super) fn new(
        (guest_start, chunk_size): (u64, u64),
        registration: PoolRegistration,
        memory: RetainedProcessMemory,
        finalized: FinalizedPools,
        renderer: ThreadedRenderer,
        parts: Arc<Parts>,
        buffer: (Arc<NativeBuffer>, u64),
        any_needs_rearm: Arc<AtomicBool>,
        frame: Arc<AtomicU64>,
        any_dirty_hot: Arc<AtomicBool>,
        import_writes: Option<Arc<ImportWrites>>,
    ) -> Self {
        let pages = (chunk_size >> PAGE_BITS) as usize;
        Self {
            guest_start,
            chunk_size,
            registration,
            memory,
            finalized,
            renderer,
            parts,
            buffer,
            state: Mutex::new(SaveState {
                page_epoch: vec![0; pages],
                unsaved_since: vec![0; pages],
                unreported: vec![false; pages],
                copies: PageCopies::new(pages),
                hot_until_frame: vec![0; pages],
                staged: vec![StagedPage::default(); pages],
                dirty_hot: Vec::new(),
                ring: None,
                pending_count: 0,
                ring_runs: Vec::new(),
                ring_bytes: Vec::new(),
            }),
            pending_pages: AtomicUsize::new(0),
            readback_faults: AtomicU32::new(0),
            needs_rearm: AtomicBool::new(false),
            any_needs_rearm,
            frame,
            has_dirty_hot: AtomicBool::new(false),
            any_dirty_hot,
            storage_overlapped: AtomicBool::new(false),
            import_writes,
        }
    }

    pub(super) fn mark_storage_overlapped(&self) {
        self.storage_overlapped.store(true, Ordering::Release);
    }

    pub(super) fn is_storage_overlapped(&self) -> bool {
        self.storage_overlapped.load(Ordering::Acquire)
    }

    pub(super) fn take_rearm_spans(&self) -> Vec<(u64, u64)> {
        if !self.needs_rearm.swap(false, Ordering::SeqCst) {
            return Vec::new();
        }
        let state = self.lock_state();
        spans_where(0..state.page_epoch.len(), |page| {
            state.page_epoch[page] != 0
        })
        .into_iter()
        .map(|span| self.guest_span(span))
        .collect()
    }

    /// The guest spans of the pages of guest range `[address, address + size)` that hold a
    /// snapshot. Such a page may be released to the CPU, so a save outside the fault action
    /// traps them before it merges them.
    pub(super) fn snapshot_spans(&self, address: u64, size: u64) -> Vec<(u64, u64)> {
        let Some(pages) = self.guest_pages(address, size) else {
            return Vec::new();
        };
        if !self.has_pending() {
            return Vec::new();
        }
        let state = self.lock_state();
        spans_where(pages, |page| state.copies.has_snapshot(page))
            .into_iter()
            .map(|span| self.guest_span(span))
            .collect()
    }

    /// The guest address and length of the pages `start..end`.
    fn guest_span(&self, (start, end): (usize, usize)) -> (u64, u64) {
        (
            self.guest_start + ((start as u64) << PAGE_BITS),
            ((end - start) as u64) << PAGE_BITS,
        )
    }

    /// The page-aligned guest range of the pages overlapping `[rel_offset, rel_offset + size)`
    /// that a GPU write must trap: those without an unsaved GPU write, which no trap covers, or
    /// all of them while pages released before their hand-over wait to be trapped again.
    /// `None` when every covered page is trapped.
    pub(super) fn pages_to_arm(&self, rel_offset: u64, size: u64) -> Option<(u64, u64)> {
        let pages = self.chunk_relative_pages(rel_offset, size)?;
        let (arm_first, arm_end) = if self.needs_rearm.load(Ordering::Acquire) {
            (pages.start, pages.end)
        } else {
            let state = self.lock_state();
            let epochs = &state.page_epoch[pages.clone()];
            let first = epochs.iter().position(|&epoch| epoch == 0)?;
            let last = epochs.iter().rposition(|&epoch| epoch == 0)?;
            (pages.start + first, pages.start + last + 1)
        };
        let aligned_start = (arm_first as u64) << PAGE_BITS;
        let aligned_len = ((arm_end - arm_first) as u64) << PAGE_BITS;
        Some((self.guest_start + aligned_start, aligned_len))
    }

    /// Records `write` for the pages it overlaps. The caller has trapped them and holds the chunk's
    /// actions.
    pub(super) fn publish_gpu_write(&self, write: ChunkWrite) {
        self.publish_locked(self.lock_state(), write);
    }

    /// `publish_gpu_write` over the pages `announced` of the range, where a noticed store may
    /// still land. In the same step they are read into `scratch` and added to `runs`, for an
    /// upload before the GPU write. What was read is their snapshot, so a later store differs from
    /// it: a save keeps the store and the next sync uploads it. A page that has a snapshot keeps
    /// it, and its CPU writes since are uploaded as differences from it. Guest memory holds the
    /// GPU's writes through the import to the announced pages.
    pub(super) fn publish_over_announced_stores(
        &self,
        write: ChunkWrite,
        announced: &[usize],
        (scratch, runs): (&mut Vec<u8>, &mut Vec<UploadRun>),
    ) -> Result<(), HostDriverError> {
        let view = self.memory.device_view();
        let mut state = self.lock_state();
        for &page in announced {
            if state.copies.has_snapshot(page) {
                continue;
            }
            let guest = self.read_page(&view, page)?;
            state.copies.upload_whole(page, &guest);
            runs.push(UploadRun {
                offset: (page as u64) << PAGE_BITS,
                len: PAGE_SIZE,
                scratch: Some(scratch.len()),
            });
            scratch.extend_from_slice(&guest);
        }
        self.publish_locked(state, write);
        Ok(())
    }

    fn publish_locked(&self, mut state: MutexGuard<'_, SaveState>, write: ChunkWrite) {
        let Some(pages) = self.chunk_relative_pages(write.offset, write.size) else {
            return;
        };
        let current_frame = self.frame.load(Ordering::Relaxed);
        if let Reported::Before(address) = write.reported {
            let first = (address.saturating_sub(self.guest_start) >> PAGE_BITS) as usize;
            state.unreported[first.clamp(pages.start, pages.end)..pages.end].fill(true);
        }
        let mut pushed_hot = false;
        for page in pages {
            pushed_hot |= state.note_gpu_write(page, write.epoch, current_frame);
        }
        self.pending_pages
            .store(state.pending_count, Ordering::Release);
        drop(state);
        if pushed_hot {
            self.note_dirty_hot();
        }
    }

    /// The bytes guest memory holds of `page`.
    fn read_page(
        &self,
        view: &jinnxd_kernel::DeviceMemoryView<'_>,
        page: usize,
    ) -> Result<[u8; PAGE_BYTES], ReadbackError> {
        let mut guest = [0; PAGE_BYTES];
        view.read_untracked(self.page_address(page), &mut guest)
            .map_err(ReadbackError::Memory)?;
        Ok(guest)
    }

    fn page_address(&self, page: usize) -> u64 {
        self.guest_start + ((page as u64) << PAGE_BITS)
    }

    /// Records that a texture's save writes the bytes of guest range `texels` in `page`.
    fn add_texels(&self, state: &mut SaveState, page: usize, texels: &Range<u64>) {
        let start = self.page_address(page);
        let texels = texels.start.max(start)..texels.end.min(start + PAGE_SIZE);
        let bytes = (texels.start - start) as usize..(texels.end - start) as usize;
        state.copies.add_texels(page, bytes);
    }

    /// The chunk's pages overlapping `[rel_offset, rel_offset + size)`; none when empty.
    fn chunk_relative_pages(&self, rel_offset: u64, size: u64) -> Option<Range<usize>> {
        if size == 0 || rel_offset >= self.chunk_size {
            return None;
        }
        let end = rel_offset.saturating_add(size).min(self.chunk_size);
        Some((rel_offset >> PAGE_BITS) as usize..end.div_ceil(PAGE_SIZE) as usize)
    }

    /// The chunk's pages overlapping guest range `[address, address + size)`; none when the
    /// range misses the chunk.
    fn guest_pages(&self, address: u64, size: u64) -> Option<Range<usize>> {
        let start = address.max(self.guest_start);
        let end = address
            .saturating_add(size)
            .min(self.guest_start + self.chunk_size);
        (start < end).then(|| {
            ((start - self.guest_start) >> PAGE_BITS) as usize
                ..(end - self.guest_start).div_ceil(PAGE_SIZE) as usize
        })
    }

    fn note_dirty_hot(&self) {
        self.has_dirty_hot.store(true, Ordering::Release);
        self.any_dirty_hot.store(true, Ordering::Release);
    }

    /// Moves the `candidates` with an unsaved GPU write to `gpu_written`; the CPU-owned
    /// pages stay.
    pub(super) fn split_gpu_written(
        &self,
        candidates: &mut Vec<usize>,
        gpu_written: &mut Vec<usize>,
    ) {
        gpu_written.clear();
        if candidates.is_empty() || !self.has_pending() {
            return;
        }
        let state = self.lock_state();
        candidates.retain(|&page| {
            let cpu_owned = state.page_epoch[page] == 0;
            if !cpu_owned {
                gpu_written.push(page);
            }
            cpu_owned
        });
    }

    /// Takes the CPU writes of `pages`, dirty pages with an unsaved GPU write, for an upload
    /// recorded in `epoch`, whose write protection the caller restored first. The runs of bytes
    /// the chunk lacks (`PageCopies::take_changes`) are read into `scratch` and added to `runs`,
    /// and the page's GPU write moves to `epoch`, so a save waits for the upload. Returns whether
    /// a page had neither a snapshot nor texels: guest memory and the chunk have no known common
    /// bytes, and its CPU writes are not uploaded. The caller holds the chunk's actions.
    pub(super) fn take_cpu_runs(
        &self,
        pages: &[usize],
        epoch: u64,
        scratch: &mut Vec<u8>,
        runs: &mut Vec<UploadRun>,
    ) -> Result<bool, HostDriverError> {
        if pages.is_empty() {
            return Ok(false);
        }
        let view = self.memory.device_view();
        let current_frame = self.frame.load(Ordering::Relaxed);
        let mut unknown = false;
        let mut pushed_hot = false;
        let mut state = self.lock_state();
        for &page in pages {
            let at = scratch.len();
            let guest = self.read_page(&view, page)?;
            let page_offset = (page as u64) << PAGE_BITS;
            let mut changed = false;
            let known = state.copies.take_changes(page, &guest, |run| {
                runs.push(UploadRun {
                    offset: page_offset + run.start as u64,
                    len: run.len() as u64,
                    scratch: Some(at + run.start),
                });
                changed = true;
            });
            unknown |= !known;
            if changed {
                scratch.extend_from_slice(&guest);
                pushed_hot |= state.note_gpu_write(page, epoch, current_frame);
            }
        }
        drop(state);
        if pushed_hot {
            self.note_dirty_hot();
        }
        Ok(unknown)
    }

    /// Copies hot GPU-written pages of this chunk into `ring` in the open command buffer before
    /// hand-over so subsequent guest readbacks read directly from host-cached memory without a
    /// separate queue submission or fence wait.
    pub(super) fn stage_hot_pages(
        &self,
        chunk_buffer: &DriverPoolBuffer,
        ring: &mut ReadbackRing,
        epoch: u64,
        completed: u64,
        recorder: &mut DriverRecorder,
    ) {
        if !self.has_dirty_hot.swap(false, Ordering::AcqRel)
            || self.storage_overlapped.load(Ordering::Acquire)
        {
            return;
        }
        let mut state = self.lock_state();
        if state.dirty_hot.is_empty() {
            return;
        }
        let mut pages = std::mem::take(&mut state.dirty_hot);
        pages.sort_unstable();
        pages.dedup();
        pages.retain(|&page| {
            let pending = state.page_epoch[page];
            pending != 0 && state.staged[page].epoch < pending
        });
        if pages.is_empty() {
            state.dirty_hot = pages;
            return;
        }
        let mut copies = smallvec::SmallVec::<[ash::vk::BufferCopy; 16]>::new();
        let mut idx = 0;
        let mut staged_any = false;
        while idx < pages.len() {
            let start_page = pages[idx];
            let mut end_page = start_page + 1;
            idx += 1;
            while idx < pages.len() && pages[idx] == end_page {
                end_page += 1;
                idx += 1;
            }
            let src_offset = (start_page as u64) << PAGE_BITS;
            let len = ((end_page - start_page) as u64) << PAGE_BITS;
            let Some((ring_pos, dst_offset)) = ring.allocate(len, epoch, completed) else {
                break;
            };
            let src = chunk_buffer.range(src_offset, len);
            copies.push(ash::vk::BufferCopy {
                src_offset: src.offset,
                dst_offset,
                size: len,
            });
            for (offset_pages, page) in (start_page..end_page).enumerate() {
                state.staged[page] = StagedPage {
                    epoch,
                    ring_pos: ring_pos + ((offset_pages as u64) << PAGE_BITS),
                };
            }
            staged_any = true;
        }
        if staged_any && state.ring.is_none() {
            state.ring = Some(ring.shared());
        }
        pages.clear();
        state.dirty_hot = pages;
        drop(state);
        if !copies.is_empty() {
            recorder.copy_buffer_regions(chunk_buffer.index(), ring.buffer_index(), &copies);
        }
    }

    /// Whether any page in this chunk currently has an unsaved GPU write.
    pub(super) fn has_pending(&self) -> bool {
        self.pending_pages.load(Ordering::Acquire) != 0
    }

    /// Highest GPU write epoch among pending pages in `[rel_offset, rel_offset + size)`.
    pub(super) fn max_pending_epoch(&self, rel_offset: u64, size: u64) -> u64 {
        if !self.has_pending() {
            return 0;
        }
        let Some(pages) = self.chunk_relative_pages(rel_offset, size) else {
            return 0;
        };
        let state = self.lock_state();
        if state.pending_count == 0 {
            return 0;
        }
        state.page_epoch[pages].iter().copied().max().unwrap_or(0)
    }

    /// Whether any page in guest range `[address, address + size)` still holds an unsaved GPU write.
    pub(super) fn has_pending_in_guest_range(&self, address: u64, size: u64) -> bool {
        let start = address.max(self.guest_start);
        let end = address
            .saturating_add(size)
            .min(self.guest_start + self.chunk_size);
        start < end && self.max_pending_epoch(start - self.guest_start, end - start) != 0
    }

    /// Returns and resets the number of fault actions that copied pages back since the last
    /// call.
    pub(super) fn take_readback_faults(&self) -> u32 {
        self.readback_faults.swap(0, Ordering::AcqRel)
    }

    /// The fault action, which `ResourceAction::call` runs under the chunk's action hold before
    /// the CPU reads or writes `address..address + size`: saves the range as `save_range` does,
    /// then takes a snapshot of each of its pages that keeps an unsaved GPU write, since the
    /// access gives the page to the CPU.
    pub(super) fn save_faulted_range(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        if self.save_range(address, size)? {
            self.readback_faults.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(pages) = self.guest_pages(address, size)
            && self.has_pending()
        {
            self.snapshot_unsaved_pages(pages)?;
        }
        Ok(())
    }

    /// Takes a snapshot of each page of `pages` that keeps an unsaved GPU write and has none. The
    /// page was trapped since its GPU write was published, which followed the upload of its CPU
    /// writes, so guest memory holds the chunk's bytes except the GPU's and the recorded texels
    /// once the writes through the import finished, which it waits for. The caller holds the
    /// chunk's actions, so no other snapshot is taken during the wait.
    fn snapshot_unsaved_pages(&self, pages: Range<usize>) -> Result<(), HostDriverError> {
        let lacks_snapshot = |state: &SaveState, page: usize| {
            state.page_epoch[page] != 0 && !state.copies.has_snapshot(page)
        };
        if let Some(writes) = &self.import_writes {
            let unfinished = {
                let state = self.lock_state();
                pages.clone().any(|page| {
                    lacks_snapshot(&state, page) && writes.touch(self.guest_start, page)
                })
            };
            if unfinished {
                writes.wait(&self.parts)?;
            }
        }
        let view = self.memory.device_view();
        let mut state = self.lock_state();
        for page in pages {
            if !lacks_snapshot(&state, page) {
                continue;
            }
            let guest = self.read_page(&view, page)?;
            state.copies.take_snapshot(page, &guest);
        }
        Ok(())
    }

    /// Copies the GPU-written pages of `address..address + size` back into guest memory before
    /// the CPU reads or writes it, waiting for writes handed over. Only the GPU-written pages
    /// of the range are copied back: the CPU's own pages between them may hold writes the
    /// chunk does not have yet. True when any were copied. Runs under the chunk's action
    /// hold, with the range's snapshot pages trapped.
    pub(super) fn save_range(&self, address: u64, size: u64) -> Result<bool, HostDriverError> {
        let Some(pages) = self.guest_pages(address, size) else {
            return Ok(false);
        };
        let max_epoch = self.mark_hot_through(pages.clone(), u64::MAX);
        if max_epoch == 0 {
            return Ok(false);
        }
        let mut ready = self.parts.wait_handed_epoch(max_epoch)?;
        if !ready {
            // The executor re-arms the pages once it hands the epoch over. The flag goes up
            // before the second wait, so a hand-over between the two waits either completes
            // the second wait or sees the flag.
            self.needs_rearm.store(true, Ordering::SeqCst);
            self.any_needs_rearm.store(true, Ordering::SeqCst);
            ready = self.parts.wait_handed_epoch(max_epoch)?;
        }
        if ready {
            self.save_completed_writes(pages, max_epoch)
        } else if let Some(handed) = self.handed_writes(pages.clone())
            && self.parts.wait_handed_epoch(handed)?
        {
            self.save_completed_writes(pages, handed)
        } else {
            Ok(false)
        }
    }

    /// The guest pages of `address..address + size` and the latest handed-over epoch among
    /// their unsaved GPU writes, marking the pages of those writes hot; `None` when no page of
    /// the range has a handed-over write.
    pub(super) fn handed_writes_in(&self, address: u64, size: u64) -> Option<(Range<usize>, u64)> {
        let pages = self.guest_pages(address, size)?;
        let handed = self.handed_writes(pages.clone())?;
        Some((pages, handed))
    }

    /// The latest handed-over epoch among the unsaved GPU writes of `pages`, marking their
    /// pages hot; `None` when no page has one.
    fn handed_writes(&self, pages: Range<usize>) -> Option<u64> {
        let handed = self.parts.handed();
        if handed == 0 {
            return None;
        }
        Some(self.mark_hot_through(pages, handed)).filter(|&epoch| epoch != 0)
    }

    /// Marks hot the pages of `pages` whose unsaved GPU write is at or before epoch `through`,
    /// and returns the latest such epoch; zero when there is none.
    fn mark_hot_through(&self, pages: Range<usize>, through: u64) -> u64 {
        let current_frame = self.frame.load(Ordering::Relaxed);
        let mut state = self.lock_state();
        if state.pending_count == 0 {
            return 0;
        }
        let hot_until = current_frame.max(1).saturating_add(HOT_FRAMES);
        let mut max_epoch = 0u64;
        for page in pages {
            let epoch = state.page_epoch[page];
            if epoch != 0 && epoch <= through {
                state.hot_until_frame[page] = state.hot_until_frame[page].max(hot_until);
                max_epoch = max_epoch.max(epoch);
            }
        }
        max_epoch
    }

    /// Writes `released`, the word a completed GPU release wrote to `address` in the chunk,
    /// into guest memory while the page's unsaved GPU write includes the release: a later GPU
    /// write to the page holds back the page's save. A CPU write or texels to the word since the
    /// release was recorded keep their value. The page's snapshot takes the released value, so the
    /// page's save keeps the chunk's word. Runs under the chunk's action hold, with the
    /// snapshot pages trapped.
    pub(super) fn save_released_word(
        &self,
        address: u64,
        released: ReleasedWord,
    ) -> Result<(), HostDriverError> {
        let Some(pages) = self.guest_pages(address, ReleasedWord::BYTES) else {
            return Ok(());
        };
        let page = pages.start;
        let offset = (address - self.page_address(page)) as usize;
        let value = released.value.to_le_bytes();
        let view = self.memory.device_view();
        self.write_live(&view, (address, ReleasedWord::BYTES), &mut || {
            let mut state = self.lock_state();
            if state.page_epoch[page] == 0 || state.unsaved_since[page] > released.epoch {
                return Ok(Written::Nothing);
            }
            let mut guest = [0; ReleasedWord::BYTES as usize];
            view.read_untracked(address, &mut guest)?;
            if u32::from_le_bytes(guest) != released.replaced
                || !state.copies.save_word(page, offset, &value)
            {
                return Ok(Written::Nothing);
            }
            view.write_untracked(address, &value)?;
            Ok(Written::Range)
        })?;
        Ok(())
    }

    /// Copies back the GPU-written pages of `pages` whose writes completed by `epoch`, which
    /// the caller waited for; later writes stay pending. True when any were copied. Runs under
    /// the chunk's action hold, with the snapshot pages of `pages` trapped.
    pub(super) fn save_completed_writes(
        &self,
        pages: Range<usize>,
        epoch: u64,
    ) -> Result<bool, HostDriverError> {
        self.save_completed_pages(pages, self.parts.completed().max(epoch))
    }

    /// Copies back completed pages covering `pages`, preferring already-staged host-cached ring
    /// copies (zero queue submit) and falling back to a coalesced device readback for cold pages.
    fn save_completed_pages(
        &self,
        pages: Range<usize>,
        completed: u64,
    ) -> Result<bool, HostDriverError> {
        if self.try_copy_staged_to_guest(pages.clone(), completed)? {
            return Ok(true);
        }
        let spans = self.coalesced_spans(pages, completed);
        if spans.is_empty() {
            return Ok(false);
        }
        self.copy_spans_to_guest(&spans, completed)?;
        Ok(true)
    }

    /// Attempts to satisfy all pending completed pages in `pages` directly from the host-cached
    /// readback ring without submitting a GPU readback.
    fn try_copy_staged_to_guest(
        &self,
        pages: Range<usize>,
        completed: u64,
    ) -> Result<bool, ReadbackError> {
        let (ring, runs, mut bytes) = {
            let mut state = self.lock_state();
            let Some(ring) = state.ring.clone() else {
                return Ok(false);
            };
            let mut runs = std::mem::take(&mut state.ring_runs);
            runs.clear();
            if !staged_runs(&state, pages, completed, &mut runs) || runs.is_empty() {
                state.ring_runs = runs;
                return Ok(false);
            }
            (ring, runs, std::mem::take(&mut state.ring_bytes))
        };
        let copied = self.copy_staged_runs(&ring, &runs, &mut bytes, completed);
        let mut state = self.lock_state();
        state.ring_runs = runs;
        state.ring_bytes = bytes;
        copied
    }

    /// Saves `runs`, whose GPU writes completed by `completed`, from the readback ring through
    /// `bytes`; false when the ring overwrote a piece of them, which leaves the pages from there
    /// on to a device readback.
    fn copy_staged_runs(
        &self,
        ring: &ReadbackRingShared,
        runs: &[StagedRun],
        bytes: &mut Vec<u8>,
        completed: u64,
    ) -> Result<bool, ReadbackError> {
        if self.storage_overlapped.load(Ordering::Acquire) {
            for run in runs {
                self.end_saved_writes(&mut self.lock_state(), run.start..run.end, completed);
            }
            return Ok(true);
        }
        let view = self.memory.device_view();
        for run in runs {
            let len = (run.end - run.start) << PAGE_BITS;
            let copied = ring.read_run((run.ring_pos, len), bytes, |offset, piece| {
                let first_page = run.start + offset / PAGE_SIZE as usize;
                self.save_pages(&view, first_page, piece, completed)
            })?;
            if !copied {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The spans of completed GPU-written pages in `pages` and in a window around them. A page
    /// of the window outside `pages` with a snapshot is left to its own fault: it may be
    /// released to the CPU, which a merge must not race.
    fn coalesced_spans(&self, pages: Range<usize>, completed: u64) -> Vec<(usize, usize)> {
        let state = self.lock_state();
        let win_start = pages.start.saturating_sub(COALESCE_HALF_WINDOW_PAGES);
        let win_end = pages
            .end
            .saturating_add(COALESCE_HALF_WINDOW_PAGES)
            .min(state.page_epoch.len());
        spans_where(win_start..win_end, |page| {
            let epoch = state.page_epoch[page];
            epoch != 0
                && epoch <= completed
                && (pages.contains(&page) || !state.copies.has_snapshot(page))
        })
    }

    /// Waits until the GPU writes on `rel_range` (chunk-relative bytes inside the chunk)
    /// complete, handing the recording over when one of them is in it. Returns the epoch they
    /// complete by, or `None` when the range holds no unsaved GPU write.
    pub(super) fn wait_for_range(
        &self,
        rel_range: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<u64>, HostDriverError> {
        let max_epoch = self.max_pending_epoch(rel_range.start, rel_range.end - rel_range.start);
        if max_epoch == 0 {
            return Ok(None);
        }
        if max_epoch >= recorder.epoch() {
            let waited = recorder.hand_over_signalled()?;
            recorder.parts().wait(waited)?;
        } else {
            // The recorder thread works on the open epoch during the wait.
            recorder.publish();
            recorder.parts().wait(max_epoch)?;
        }
        Ok(Some(max_epoch))
    }

    /// Copies the GPU-written pages of `rel_range` (chunk-relative bytes inside the chunk) whose
    /// writes completed by `completed` back to guest RAM, with a single GPU readback for all
    /// their spans; later writes stay pending. The caller holds the chunk's actions with the
    /// range's snapshot pages trapped.
    pub(super) fn save_completed_range(
        &self,
        rel_range: Range<u64>,
        completed: u64,
    ) -> Result<(), HostDriverError> {
        let first_page = (rel_range.start >> PAGE_BITS) as usize;
        let end_page = rel_range.end.div_ceil(PAGE_SIZE) as usize;
        let spans = {
            let state = self.lock_state();
            spans_where(first_page..end_page, |page| {
                let epoch = state.page_epoch[page];
                epoch != 0 && epoch <= completed
            })
        };
        if spans.is_empty() {
            return Ok(());
        }
        Ok(self.copy_spans_to_guest(&spans, completed)?)
    }

    fn copy_spans_to_guest(
        &self,
        spans: &[(usize, usize)],
        max_epoch: u64,
    ) -> Result<(), ReadbackError> {
        let first_page = spans[0].0;
        let last_page = spans[spans.len() - 1].1;
        let read_offset = (first_page as u64) << PAGE_BITS;
        let read_len = ((last_page - first_page) as u64) << PAGE_BITS;
        if self.storage_overlapped.load(Ordering::Acquire) {
            let mut state = self.lock_state();
            for &(start_page, end_page) in spans {
                self.end_saved_writes(&mut state, start_page..end_page, max_epoch);
            }
            return Ok(());
        }
        let mut bytes = vec![0u8; read_len as usize];
        self.renderer
            .read_driver_buffer(
                self.buffer.0.clone(),
                self.buffer.1 + read_offset,
                &mut bytes,
            )
            .map_err(ReadbackError::Vulkan)?;
        let view = self.memory.device_view();
        for &(start_page, end_page) in spans {
            let slice_start = (start_page - first_page) << PAGE_BITS;
            let slice_len = (end_page - start_page) << PAGE_BITS;
            self.save_pages(
                &view,
                start_page,
                &mut bytes[slice_start..slice_start + slice_len],
                max_epoch,
            )?;
        }
        Ok(())
    }

    /// Writes `bytes`, the chunk's bytes of the pages from `first_page`, into guest memory and
    /// ends the pages' GPU writes through epoch `completed`. A page keeps the bytes of guest
    /// memory that follow its GPU write and that an upload owes the chunk
    /// (`PageCopies::keep_newer`), and takes the chunk's bytes elsewhere. The save marks the images
    /// over the pages with a write they had no report of, where it changes guest memory: the range
    /// of such a write can hold pages the shader left alone. The load the mark causes can replace a
    /// later GPU write to the image, so no other page is marked; a reported write reached the images
    /// over it in command order. The caller holds the chunk's actions and has the pages trapped.
    fn save_pages(
        &self,
        view: &jinnxd_kernel::DeviceMemoryView<'_>,
        first_page: usize,
        bytes: &mut [u8],
        completed: u64,
    ) -> Result<(), ReadbackError> {
        let pages = first_page..first_page + bytes.len() / PAGE_SIZE as usize;
        let address = self.guest_start + ((first_page as u64) << PAGE_BITS);
        let size = bytes.len() as u64;
        let mut changed: Vec<(usize, usize)> = Vec::new();
        let written = self.write_live(view, (address, size), &mut || {
            let mut state = self.lock_state();
            let (saved, []) = bytes.as_chunks_mut::<PAGE_BYTES>() else {
                panic!("a save of partial pages");
            };
            for (page, saved) in pages.clone().zip(saved) {
                let address = self.page_address(page);
                if state.copies.has_copy(page) {
                    let mut guest = [0; PAGE_BYTES];
                    view.read_untracked(address, &mut guest)?;
                    state.copies.keep_newer(page, &guest, saved);
                }
                if state.unreported[page] && !view.matches_untracked(address, saved)? {
                    match changed.last_mut() {
                        Some((_, end)) if *end == page => *end = page + 1,
                        _ => changed.push((page, page + 1)),
                    }
                }
            }
            view.write_untracked(address, bytes)?;
            self.end_saved_writes(&mut state, pages.clone(), completed);
            Ok(Written::Range)
        })?;
        for span in changed {
            let (address, size) = self.guest_span(span);
            view.signal_untracked_write(address, size, HOST_DRIVER_IMAGE_RESOURCE)
                .map_err(ReadbackError::Memory)?;
        }
        if written == Written::Nothing {
            self.end_saved_writes(&mut self.lock_state(), pages, completed);
        }
        Ok(())
    }

    fn lock_state(&self) -> MutexGuard<'_, SaveState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Ends the unsaved GPU writes of `pages` that a save through epoch `completed` covered. A
    /// page that keeps a later one is trapped again.
    fn end_saved_writes(&self, state: &mut SaveState, pages: Range<usize>, completed: u64) {
        let mut newer_remaining = false;
        for page in pages {
            newer_remaining |= state.end_saved_write(page, completed);
        }
        self.pending_pages
            .store(state.pending_count, Ordering::Release);
        if newer_remaining {
            self.needs_rearm.store(true, Ordering::SeqCst);
            self.any_needs_rearm.store(true, Ordering::SeqCst);
        }
    }

    /// Runs `write`, which may write the `size` bytes of guest memory from `address`, and marks the
    /// write watches over them when it did. It writes nothing when the pool is finalized and its
    /// storage unmapped. `write` may lock the state: the record of finalized pools comes before that
    /// lock, as in a texture's save.
    fn write_live(
        &self,
        view: &jinnxd_kernel::DeviceMemoryView<'_>,
        (address, size): (u64, u64),
        write: &mut dyn FnMut() -> Result<Written, GuestMemoryError>,
    ) -> Result<Written, ReadbackError> {
        let written = match self
            .finalized
            .access_if_live(self.registration, &mut *write)
        {
            Some(written) => written.map_err(ReadbackError::Memory)?,
            None => match write() {
                Ok(written) => written,
                Err(GuestMemoryError::Unmapped { .. }) => return Ok(Written::Nothing),
                Err(error) => return Err(ReadbackError::Memory(error)),
            },
        };
        if written == Written::Nothing {
            return Ok(written);
        }
        view.signal_untracked_write(address, size, WATCH_RESOURCE)
            .map_err(ReadbackError::Memory)?;
        Ok(written)
    }
}

/// What a write into guest memory did (`BufferSave::write_live`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Written {
    Range,
    Nothing,
}

impl UnsavedWrites for BufferSave {
    /// Pages without an unsaved GPU write are written without the state's lock, so a large
    /// texture does not hold back the threads that save or publish the chunk's other pages.
    fn write_over(
        &self,
        range: Range<u64>,
        write: &mut WriteAddresses<'_>,
    ) -> Result<(), GuestMemoryError> {
        if !self.has_pending() {
            return write(range);
        }
        let chunk = self.guest_start..self.guest_start + self.chunk_size;
        let page_of = |address: u64| ((address - chunk.start) >> PAGE_BITS) as usize;
        let mut at = range.start;
        while at < range.end {
            let mut state = self.lock_state();
            let is_unsaved = |state: &SaveState, address: u64| {
                chunk.contains(&address) && state.page_epoch[page_of(address)] != 0
            };
            let in_unsaved = is_unsaved(&state, at);
            let next_page = |address: u64| (address & !(PAGE_SIZE - 1)) + PAGE_SIZE;
            let mut end = next_page(at);
            while end < range.end && is_unsaved(&state, end) == in_unsaved {
                end = next_page(end);
            }
            let part = at..end.min(range.end);
            at = part.end;
            if !in_unsaved {
                drop(state);
                write(part)?;
                continue;
            }
            for page in page_of(part.start)..page_of(part.end - 1) + 1 {
                self.add_texels(&mut state, page, &part);
            }
            write(part)?;
        }
        Ok(())
    }

    /// The record of the bytes in the pages with an unsaved GPU write by now. No such write lies
    /// over the bytes, as the executor waits for the texture's save before it publishes one there.
    fn keep_written(&self, range: Range<u64>, written: &mut WrittenRuns<'_>) -> bool {
        if !self.has_pending() {
            return false;
        }
        let Some(pages) = self.guest_pages(range.start, range.end - range.start) else {
            return false;
        };
        let mut kept = false;
        let mut state = self.lock_state();
        for page in pages {
            if state.page_epoch[page] == 0 {
                continue;
            }
            kept = true;
            let start = self.page_address(page);
            let bytes = range.start.max(start)..range.end.min(start + PAGE_SIZE);
            written(bytes, &mut |texels| {
                self.add_texels(&mut state, page, &texels);
            });
        }
        kept
    }
}

/// Collects into `runs` the runs of pages of `pages` whose GPU writes completed by `completed`,
/// each copied contiguously into the readback ring after its write. False when such a page has
/// no ring copy of its latest write.
fn staged_runs(
    state: &SaveState,
    pages: Range<usize>,
    completed: u64,
    runs: &mut Vec<StagedRun>,
) -> bool {
    let mut page = pages.start;
    while page < pages.end {
        let pending = state.page_epoch[page];
        if pending == 0 || pending > completed {
            page += 1;
            continue;
        }
        let staged = state.staged[page];
        if staged.epoch < pending || staged.epoch > completed {
            return false;
        }
        let run_start = page;
        let run_ring_pos = staged.ring_pos;
        let mut run_end = page + 1;
        while run_end < pages.end {
            let next_pending = state.page_epoch[run_end];
            if next_pending == 0 || next_pending > completed {
                break;
            }
            let next_staged = state.staged[run_end];
            if next_staged.epoch < next_pending || next_staged.epoch > completed {
                return false;
            }
            let expected_pos = run_ring_pos + (((run_end - run_start) as u64) << PAGE_BITS);
            if next_staged.ring_pos != expected_pos {
                break;
            }
            run_end += 1;
        }
        runs.push(StagedRun {
            start: run_start,
            end: run_end,
            ring_pos: run_ring_pos,
        });
        page = run_end;
    }
    true
}

/// The runs of consecutive pages of `pages` that satisfy `qualifies`, as `(start, end)`.
fn spans_where(pages: Range<usize>, qualifies: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut page = pages.start;
    while page < pages.end {
        if !qualifies(page) {
            page += 1;
            continue;
        }
        let start = page;
        while page < pages.end && qualifies(page) {
            page += 1;
        }
        spans.push((start, page));
    }
    spans
}

impl SaveState {
    /// Records a GPU write of `page` at `epoch` and queues the page for proactive staging while
    /// it is hot in `current_frame`; true when it was queued.
    fn note_gpu_write(&mut self, page: usize, epoch: u64, current_frame: u64) -> bool {
        if self.page_epoch[page] == 0 {
            self.pending_count += 1;
            self.unsaved_since[page] = epoch;
        }
        self.page_epoch[page] = self.page_epoch[page].max(epoch);
        let hot_until = self.hot_until_frame[page];
        let queued = hot_until != 0
            && hot_until >= current_frame
            && self.staged[page].epoch < self.page_epoch[page];
        if queued {
            self.dirty_hot.push(page);
        }
        queued
    }

    /// Ends the unsaved GPU write of `page` when a save through `epoch` covered it, releasing
    /// its snapshot and texels; true when the page keeps a later write.
    fn end_saved_write(&mut self, page: usize, epoch: u64) -> bool {
        let written = self.page_epoch[page];
        if written == 0 || written > epoch {
            return written > epoch;
        }
        self.page_epoch[page] = 0;
        self.unreported[page] = false;
        self.pending_count -= 1;
        self.copies.release(page);
        false
    }
}

#[derive(Debug)]
enum ReadbackError {
    Vulkan(Arc<jinnxd_vulkan::Error>),
    Memory(GuestMemoryError),
}
impl std::fmt::Display for ReadbackError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vulkan(error) => write!(formatter, "driver buffer readback failed: {error}"),
            Self::Memory(error) => write!(formatter, "guest buffer writeback failed: {error}"),
        }
    }
}
impl std::error::Error for ReadbackError {}
