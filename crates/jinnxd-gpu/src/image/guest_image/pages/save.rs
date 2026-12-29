//! CPU faults and outgoing mappings save the GPU writes that own the physical bytes. The
//! executor records writes and saves pages before remaps and buffer uses; a guest thread saves
//! the pages its CPU access faults on.
use super::{
    super::ImageLoads, GuestImage, GuestImages, PAGE, Page, PageMark, PageMarks, TrackedRun,
    UPLOAD_PAGES,
};
use crate::{
    HostDriverError, TextureCacheError,
    image::{
        TextureContext,
        guest_image::{
            FinalizedPools, LoadViewKey, PoolAddress, PoolRegistration, cached_view,
            cpu_stores::StoredTexels,
            open_saves::{OpenSave, OpenSaves},
            page_read,
            raw::RawSaves,
            spans::{Spans, intersection, merged, subtract, within, without},
            write_back::for_each_texel_difference,
            write_batches::WriteBatch,
        },
        read_guest_waited, wait_for_stores,
    },
    texture_upload::Conversion,
};
use jinnxd_memory::{
    FallibleRegionSignal, HOST_DRIVER_IMAGE_RESOURCE, MultiRange, RegionFlags, RegionHandle,
};
use jinnxd_texture::{GOB_BYTES, TextureLayout};
use jinnxd_vulkan::{
    driver::{DriverRecorder, Parts},
    graphics::{ImageView, NativeImage, ViewInfo},
};
use std::{
    collections::HashMap,
    num::NonZeroU32,
    ops::Range,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

const BUCKET_SHIFT: u32 = 20;
const MAX_BUCKETED_RUN_BUCKETS: u64 = 32;
const MAX_PENDING_BYTES: u64 = UPLOAD_PAGES as u64 * PAGE;

/// The index of every CPU-visible run's save by the coarse physical buckets its span touches,
/// shared by the executor and the guest threads whose CPU faults run saves.
///
/// Invariant: process memory holds, for each byte a save writes, the data of the newest write
/// among the saves that wrote it. The lock guards the index and is held for each write of saved
/// texels into process memory, so writes of overlapping saves happen one at a time and each
/// sees the `saved` order of every save written before it. A save that left out writes also
/// copies its pages under it (`hold_storage`). GPU waits and readbacks run without it: the pending
/// stores through device addresses are waited for before the lock is taken to read the storage.
/// The executor holds it while it reads a protected run to load it: a CPU access that faults on
/// the run stores only after its save, which waits for the lock. An announced store can land
/// meanwhile and marks the run then.
#[derive(Clone, Default)]
pub(in crate::image::guest_image) struct PageFaults(Arc<Mutex<FaultIndex>>);

struct FaultEntry {
    span: Range<u64>,
    start_bucket: u64,
    save: Weak<RunPageSave>,
}

#[derive(Default)]
pub(super) struct FaultIndex {
    entries: Vec<Option<FaultEntry>>,
    free: Vec<usize>,
    buckets: HashMap<u64, Vec<usize>>,
    large: Vec<usize>,
}

fn bucket_range(span: &Range<u64>) -> Option<std::ops::RangeInclusive<u64>> {
    let first = span.start >> BUCKET_SHIFT;
    let last = (span.end - 1) >> BUCKET_SHIFT;
    (last - first < MAX_BUCKETED_RUN_BUCKETS).then_some(first..=last)
}

impl FaultIndex {
    fn insert(&mut self, save: &Arc<RunPageSave>) {
        let span = save.address..save.end();
        if span.is_empty() {
            return;
        }
        let id = self.free.pop().unwrap_or_else(|| {
            self.entries.push(None);
            self.entries.len() - 1
        });
        save.fault_slot.store(id, Ordering::Relaxed);
        let start_bucket = span.start >> BUCKET_SHIFT;
        let bucket_span = bucket_range(&span);
        self.entries[id] = Some(FaultEntry {
            span,
            start_bucket,
            save: Arc::downgrade(save),
        });
        if let Some(buckets) = bucket_span {
            for bucket in buckets {
                self.buckets.entry(bucket).or_default().push(id);
            }
        } else {
            self.large.push(id);
        }
    }

    fn remove(&mut self, save: &RunPageSave) {
        let id = save.fault_slot.swap(usize::MAX, Ordering::Relaxed);
        if id == usize::MAX {
            return;
        }
        let Some(entry) = self.entries.get_mut(id).and_then(Option::take) else {
            return;
        };
        self.free.push(id);
        if let Some(buckets) = bucket_range(&entry.span) {
            for bucket in buckets {
                let Some(ids) = self.buckets.get_mut(&bucket) else {
                    continue;
                };
                if let Some(pos) = ids.iter().position(|&entry_id| entry_id == id) {
                    ids.swap_remove(pos);
                }
                if ids.is_empty() {
                    self.buckets.remove(&bucket);
                }
            }
        } else if let Some(pos) = self.large.iter().position(|&entry_id| entry_id == id) {
            self.large.swap_remove(pos);
        }
    }
}

impl PageFaults {
    fn lock(&self) -> std::sync::MutexGuard<'_, FaultIndex> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Removes every save in `saves` under a single index lock.
    fn unindex_batch<'a>(&self, saves: impl Iterator<Item = &'a RunPageSave>) {
        let mut saves = saves.peekable();
        if saves.peek().is_none() {
            return;
        }
        let mut index = self.lock();
        for save in saves {
            index.remove(save);
        }
    }
}

fn for_each_overlapping(
    index: &FaultIndex,
    span: &Range<u64>,
    mut visit: impl FnMut(&Arc<RunPageSave>),
) {
    if span.start >= span.end {
        return;
    }
    let first_bucket = span.start >> BUCKET_SHIFT;
    let last_bucket = (span.end - 1) >> BUCKET_SHIFT;
    let bucket_span = last_bucket - first_bucket + 1;
    let mut visit_entry = |entry: &FaultEntry| {
        if entry.span.start < span.end
            && span.start < entry.span.end
            && let Some(save) = entry.save.upgrade()
        {
            visit(&save);
        }
    };
    if bucket_span > index.entries.len() as u64 {
        for entry in index.entries.iter().flatten() {
            visit_entry(entry);
        }
        return;
    }
    for bucket in first_bucket..=last_bucket {
        let Some(ids) = index.buckets.get(&bucket) else {
            continue;
        };
        for &id in ids {
            let Some(entry) = index.entries[id].as_ref() else {
                continue;
            };
            // Deduplicate multi-bucket runs by visiting each at its first bucket in range.
            if entry.start_bucket.max(first_bucket) == bucket {
                visit_entry(entry);
            }
        }
    }
    for &id in &index.large {
        if let Some(entry) = index.entries[id].as_ref() {
            visit_entry(entry);
        }
    }
}

/// What a fault reads from the image of each page save, shared by the image's saves.
struct Reader {
    context: Arc<TextureContext>,
    parts: Arc<Parts>,
    native: Arc<NativeImage>,
    base: ViewInfo,
    layout: TextureLayout,
    conversion: Conversion,
    raw: Option<RawSaves>,
    /// Whether the image's texels are the storage's, so that any of them can load alone.
    loads_texels: bool,
    loads: Arc<ImageLoads>,
    open_saves: Arc<OpenSaves>,
    mark: PageMarks,
    /// `Mapping::first_load_deferred`.
    first_load_deferred: bool,
    finalized: FinalizedPools,
    /// The views faults read the image through, made once. Faults on different runs of the image
    /// run on different guest threads; each holds the lock only to look up or make a view.
    views: Mutex<HashMap<LoadViewKey, Arc<ImageView>>>,
    /// Whether a save made a copy of a page (`SlotWrites::held`), so that the executor looks for
    /// copies only in such an image. Atomic because guest threads set it through the shared
    /// reader; the lock of `PageFaults`, held for each access, orders them.
    made_copies: AtomicBool,
    /// Whether a target of another layout holds texels of the newest writes that are not copied
    /// into the image yet. The epoch of those writes can end before, and a save then stores them
    /// as writes it left out. The executor sets it in that epoch. It clears it once the runs know
    /// the batch of the copy, and a save reads it under the lock of a run's `writes`: the save
    /// finds one or the other.
    awaits_copy: AtomicBool,
}

/// The GPU writes to a run that one batch holds, from order `first` up to the next batch's.
#[derive(Clone)]
struct RunBatch {
    first: u64,
    batch: WriteBatch,
}

/// The GPU writes to one page slot.
#[derive(Clone, Default)]
struct SlotWrites {
    /// The orders of the writes whose texels the image may hold, ascending: the newest submitted
    /// one and the newest of each later batch.
    orders: smallvec::SmallVec<[u64; 2]>,
    /// The order of the newest write whose texels came from a target of another layout in an
    /// epoch after the write's own, and the batch of that copy.
    copied: Option<(u64, WriteBatch)>,
    /// The order of the newest write the storage took completely.
    saved: u64,
    /// The order of the write that found the storage holding every earlier one.
    first_unsaved: u64,
    /// The newest texels a save wrote into the storage: the order of their write and the
    /// `held_through` of the read. They can lack later commands of the write's epoch and the
    /// bytes a load gives the image.
    stored: (u64, u64),
    /// The page's bytes in the storage as the image held them when a save left out writes. The CPU
    /// may store into the page from then on, so the next save writes only the texels that differ.
    /// The executor loads those stores into the image and the copy before the GPU writes that
    /// follow them (`cpu_stores`). The copy ends once the storage holds every GPU write to the
    /// page. A save of another image over the page ends it: the copy is not of the bytes that save
    /// wrote. So does a GPU write to a page over a plain surface's storage, or to an image that
    /// cannot load single texels (`Reader::loads_texels`): it replaces the CPU's stores also where
    /// it gives a texel the value it had, and the next save writes the whole page, stores beside
    /// the write included.
    held: Option<Box<[u8]>>,
}
impl SlotWrites {
    /// The order of the newest write; zero without one.
    fn newest(&self) -> u64 {
        self.orders.last().copied().unwrap_or(0)
    }
    fn is_unsaved(&self) -> bool {
        self.newest() > self.saved
    }
    /// The batch of the copy that brought write `order` into the image after its epoch.
    fn copy_of(&self, order: u64) -> Option<&WriteBatch> {
        let copied = self.copied.as_ref();
        copied
            .filter(|&&(copied, _)| copied == order)
            .map(|(_, batch)| batch)
    }
    /// Whether the storage holds every GPU write to the page before write `next`, which is recorded
    /// but not sent, or every one when that is zero: a store of the CPU loads the whole page.
    fn loads_whole(&self, next: u64) -> bool {
        !self.is_unsaved() || self.first_unsaved == next
    }
    /// A save wrote the texels of write `order` that an image held through `held_through`.
    fn store(&mut self, order: u64, held_through: u64) {
        self.stored = self.stored.max((order, held_through));
    }
    /// The storage lacks nothing of write `order`.
    fn complete(&mut self, order: u64) {
        self.saved = self.saved.max(order);
        if !self.is_unsaved() {
            self.held = None;
        }
    }
}

/// What a GPU write found in the slots it wrote.
#[derive(Default)]
struct WrittenSlots {
    /// The storage held every earlier write to one of them.
    any_saved: bool,
    /// One of them has a copy (`SlotWrites::held`).
    any_copied: bool,
}

/// The GPU writes to a run's page slots.
#[derive(Clone)]
struct RunWrites {
    /// The batches not known to be completed, in order. The slots' earlier writes completed.
    batches: smallvec::SmallVec<[RunBatch; 2]>,
    slots: Box<[SlotWrites]>,
}
impl RunWrites {
    /// Records write `order` of `batch` to the slots `written`.
    fn add(
        &mut self,
        written: impl Iterator<Item = usize>,
        (order, batch): (u64, &WriteBatch),
        parts: &Parts,
    ) -> WrittenSlots {
        let mut batches = self.batches.iter();
        let running = batches.position(|batch| !batch.batch.is_completed(parts));
        self.batches.drain(..running.unwrap_or(self.batches.len()));
        if !self
            .batches
            .last()
            .is_some_and(|last| last.batch.is_same(batch))
        {
            self.batches.push(RunBatch {
                first: order,
                batch: batch.clone(),
            });
        }
        let mut batches = self.batches.iter();
        let first_unsubmitted = batches
            .find(|batch| !batch.batch.is_submitted(parts))
            .map_or(order, |batch| batch.first);
        let first_of_batch = self.batches[self.batches.len() - 1].first;
        let mut found = WrittenSlots::default();
        for rel in written {
            let slot = &mut self.slots[rel];
            found.any_copied |= slot.held.is_some();
            if !slot.is_unsaved() {
                slot.first_unsaved = order;
                found.any_saved = true;
            }
            let orders = &mut slot.orders;
            if orders.last().is_some_and(|&last| last >= first_of_batch) {
                orders.pop();
            }
            let uncopied = slot
                .copied
                .as_ref()
                .filter(|(_, batch)| !batch.is_submitted(parts))
                .map(|&(order, _)| order);
            let submitted = orders
                .iter()
                .rposition(|&order| order < first_unsubmitted && Some(order) != uncopied);
            orders.drain(..submitted.unwrap_or(0));
            orders.push(order);
        }
        found
    }
    /// The batch that brings write `order` of `slot` into the image; none once it completed.
    fn batch_of<'a>(&'a self, slot: &'a SlotWrites, order: u64) -> Option<&'a WriteBatch> {
        slot.copy_of(order).or_else(|| {
            let of_order = self.batches.iter().rev().find(|batch| batch.first <= order);
            of_order.map(|batch| &batch.batch)
        })
    }
    /// Commands of `batch` copy the texels of the newest writes to the slots `written` into the
    /// image from a target of another layout. The orders stay: the copy brings no texel that is
    /// newer than another image's later write to the page.
    fn copied_from_target(&mut self, written: Range<usize>, batch: &WriteBatch) {
        for rel in written {
            let slot = &self.slots[rel];
            let order = slot.newest();
            let is_later = self
                .batch_of(slot, order)
                .is_none_or(|write| write.epoch != batch.epoch);
            if order != 0 && is_later {
                self.slots[rel].copied = Some((order, batch.clone()));
            }
        }
    }
    fn has_unsaved(&self) -> bool {
        self.slots.iter().any(SlotWrites::is_unsaved)
    }
    fn discard(&mut self) {
        for slot in &mut self.slots {
            slot.orders.clear();
            slot.held = None;
        }
    }
}

/// The `held_through` of texels that hold every command of their write's epoch.
const WHOLE_EPOCH: u64 = u64::MAX;

/// What a save can read of a page slot at one moment.
struct Readable {
    /// The order of the newest write whose texels the image certainly holds.
    write: u64,
    /// How far the image certainly holds the epoch of the write: the timeline value of the last
    /// part submitted, or `WHOLE_EPOCH`. It falls for one write only while a block target holds
    /// texels that the image lacks, and the slot stays unsaved then.
    held_through: u64,
    /// The timeline value the read waits for.
    through: u64,
    /// The physical bytes of the slot that the image holds.
    spans: Spans,
    /// Whether the image holds every command of the write and every byte of the slot, so that the
    /// storage lacks nothing of it after the save.
    complete: bool,
}

struct RawPending {
    page_index: usize,
    rel: usize,
    save: Arc<RunPageSave>,
    /// The run's `storage_loads` before `readable` was taken.
    storage_loads: u64,
    readable: Readable,
}

/// The slots of one run that a save reads together, which share every value here, with the
/// physical spans that the image holds and no newer write that a save can read covers.
struct PendingRead {
    save: Arc<RunPageSave>,
    write: u64,
    held_through: u64,
    through: u64,
    /// The run's `storage_loads` before its slots were found readable.
    storage_loads: u64,
    complete: bool,
    spans: Spans,
    rels: smallvec::SmallVec<[usize; 16]>,
}

impl PendingRead {
    /// The storage of the whole GOBs that hold `spans`: a GOB asked for in part gives no texels
    /// (`TextureLayout::texel_regions`), and a load of single texels leaves such parts. Storage
    /// and image have the same GOB boundaries.
    fn gobs(&self) -> Spans {
        let gob = GOB_BYTES as u64;
        let mut gobs = Spans::new();
        for span in &self.spans {
            let start = span.start / gob * gob;
            let end = span.end.next_multiple_of(gob).min(self.save.end());
            match gobs.last_mut() {
                Some(last) if start < last.end => last.end = end,
                _ => gobs.push(start..end),
            }
        }
        gobs
    }
    /// Whether the storage still lacks the texels read in a slot that did not lose the write. A
    /// repeated read of the same commands can add bytes that a load held back.
    fn is_needed_in(&self, slot: &SlotWrites) -> bool {
        slot.saved < self.write
            && slot.newest() >= self.write
            && slot.stored <= (self.write, self.held_through)
    }
    /// The bytes of `span` that keep their contents: those outside `spans`, slots of this read
    /// discarded, saved or stored with newer texels concurrently, and newer writes of other runs
    /// that a save stored. A newer write that no save stored yet follows this one.
    fn kept(&self, index: &FaultIndex, span: &Range<u64>) -> Spans {
        let mut kept = without(span, &self.spans);
        {
            let writes = self.save.lock_writes();
            for own_slot in self.save.slots_overlapping(span) {
                if !self.is_needed_in(&writes.slots[own_slot]) {
                    let own_bytes = self.save.slot_phys(own_slot);
                    kept.push(span.start.max(own_bytes.start)..span.end.min(own_bytes.end));
                }
            }
        }
        for_each_overlapping(index, span, |newer| {
            if Arc::ptr_eq(newer, &self.save) {
                return;
            }
            let writes = newer.lock_writes();
            for newer_slot in newer.slots_overlapping(span) {
                let (order, _) = writes.slots[newer_slot].stored;
                if order < self.write {
                    continue;
                }
                let newer_bytes = newer.slot_phys(newer_slot);
                let overlap = span.start.max(newer_bytes.start)..span.end.min(newer_bytes.end);
                if order > self.write {
                    kept.push(overlap);
                    continue;
                }
                let newer_index = newer.first_index + newer_slot;
                for own_slot in self.save.slots_overlapping(&overlap) {
                    if newer_index > self.save.first_index + own_slot {
                        let own_bytes = self.save.slot_phys(own_slot);
                        kept.push(
                            overlap.start.max(own_bytes.start)..overlap.end.min(own_bytes.end),
                        );
                    }
                }
            }
        });
        kept
    }
}

/// The save of one contiguous CPU-visible physical run's GPU writes into its physical storage.
///
/// The executor records the writes to each page slot and arms the run's fault action; a guest
/// thread's CPU access runs the action, which saves every unsaved page of the run and any
/// overlapping writes on the fault, and the memory tracker removes the action once it returns.
///
/// A save labels the texels it reads with the newest write the image certainly holds, not with the
/// newest one recorded: that one may not be submitted yet, and the texels under it can be older
/// than those another image saved.
///
/// `armed` says whether the executor installed the action. The executor adds a write under the lock
/// of `writes` and then reads `armed`; a fault stores `armed` false and then looks for unsaved
/// writes under the lock, so at least one sees the other: either the executor arms the run again
/// for its write, which waits for the fault, or the fault sees the write.
///
/// A fault lists the run (`OpenSaves`) once it cleared `armed` and before it reads the timeline,
/// so an event poll finds the run, or the fault saves the writes the event follows. The executor
/// arms the listed `incomplete` runs after it hands an epoch over and before the guest can see the
/// epoch's fence. A fault sets `incomplete` and then looks for epochs handed over since its save
/// began: either the executor sees it, or the fault sees the epoch and saves its writes. So no
/// access after a fence or a polled event finds a write before it unsaved behind an unarmed run.
pub(super) struct RunPageSave {
    reader: Arc<Reader>,
    faults: PageFaults,
    pool: PoolRegistration,
    address: u64,
    bytes_start: u64,
    first_page_bytes: u64,
    total_bytes: u64,
    first_index: usize,
    page_count: usize,
    /// Added to by the executor, read and marked saved by the saves on guest threads. Taken after
    /// the index lock, one run at a time.
    writes: Mutex<RunWrites>,
    /// Counts the loads of bytes the GPU or the CPU wrote into the storage beside the image's own
    /// unsaved writes. It changes under the index lock, after the loads began: a save that read the
    /// image before then holds older texels of those bytes and reads again.
    storage_loads: AtomicU64,
    armed: AtomicBool,
    /// Whether the last save left out writes. It keeps the executor from waiting for a save that
    /// can still store everything.
    incomplete: AtomicBool,
    listed: AtomicBool,
    /// The run's tracking, which the image's mapping owns.
    handle: Weak<RegionHandle>,
    fault_slot: AtomicUsize,
}

/// Ends what the runs over `span` other than `writer` hold of the storage, which a save of
/// another run writes.
fn forget_held(index: &FaultIndex, span: &Range<u64>, writer: Option<&RunPageSave>) {
    for_each_overlapping(index, span, |save| {
        if writer.is_some_and(|writer| std::ptr::eq(writer, &**save)) {
            return;
        }
        let mut writes = save.lock_writes();
        for rel in save.slots_overlapping(span) {
            writes.slots[rel].held = None;
        }
    });
}

impl RunPageSave {
    fn from_run(
        reader: Arc<Reader>,
        faults: PageFaults,
        run: &TrackedRun,
        writes: RunWrites,
    ) -> Arc<Self> {
        Arc::new(Self {
            reader,
            faults,
            pool: run.pool,
            address: run.phys_start,
            bytes_start: run.bytes_start,
            first_page_bytes: run.first_page_bytes,
            total_bytes: run.total_bytes,
            first_index: run.pages.start,
            page_count: writes.slots.len(),
            writes: Mutex::new(writes),
            storage_loads: AtomicU64::new(0),
            armed: AtomicBool::new(false),
            incomplete: AtomicBool::new(false),
            listed: AtomicBool::new(false),
            handle: Arc::downgrade(&run.handle),
            fault_slot: AtomicUsize::new(usize::MAX),
        })
    }

    fn lock_writes(&self) -> std::sync::MutexGuard<'_, RunWrites> {
        self.writes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Records write `order` of `batch` to the slots `written`. A save that ends later sees it and
    /// copies the storage before the CPU's store.
    fn add_write(
        &self,
        written: impl Iterator<Item = usize> + Clone,
        write: (u64, &WriteBatch),
        parts: &Parts,
    ) -> WrittenSlots {
        let mut writes = self.lock_writes();
        if !self.reader.loads_texels {
            for rel in written.clone() {
                writes.slots[rel].held = None;
            }
        }
        writes.add(written, write, parts)
    }

    fn end(&self) -> u64 {
        self.address + self.total_bytes
    }

    fn slot_phys(&self, rel: usize) -> Range<u64> {
        let start = if rel == 0 {
            0
        } else {
            self.first_page_bytes + (rel as u64 - 1) * PAGE
        };
        let end = if rel == 0 {
            self.first_page_bytes
        } else {
            (start + PAGE).min(self.total_bytes)
        };
        self.address + start..self.address + end
    }

    fn slots_overlapping(&self, span: &Range<u64>) -> Range<usize> {
        let first = span.start.max(self.address);
        let end = span.end.min(self.end());
        if first >= end {
            return 0..0;
        }
        let first_offset = first - self.address;
        let end_offset = end - self.address;
        let first_slot = if first_offset < self.first_page_bytes {
            0
        } else {
            1 + ((first_offset - self.first_page_bytes) / PAGE) as usize
        };
        let end_slot = if end_offset <= self.first_page_bytes {
            1
        } else {
            1 + (end_offset - self.first_page_bytes).div_ceil(PAGE) as usize
        };
        first_slot..end_slot.min(self.page_count)
    }

    /// What a save can read of slot `rel` once the submitted parts of its newest write's epoch and
    /// of the loads over its page completed: all but the bytes that loads still have to give the
    /// image. None when the image holds none of the slot's writes yet.
    fn readable(&self, rel: usize, writes: &RunWrites) -> Option<Readable> {
        let Reader { loads, parts, .. } = &*self.reader;
        let slot = &writes.slots[rel];
        let orders = &slot.orders;
        let newest = *orders.last()?;
        let written = writes
            .batch_of(slot, newest)
            .map_or(0, |batch| parts.submitted_through(batch.epoch));
        let (write, batch) = orders
            .iter()
            .rev()
            .map(|&order| (order, writes.batch_of(slot, order)))
            .find(|(_, batch)| batch.is_none_or(|batch| batch.is_in_image(written, parts)))?;
        let phys = self.slot_phys(rel);
        let bytes = [phys.start, phys.end].map(|at| self.bytes_start + at - self.address);
        let over = loads.over(&(bytes[0]..bytes[1]), parts);
        let pending = over.pending.iter().map(|load| {
            let [start, end] =
                [load.start, load.end].map(|at| self.address + at - self.bytes_start);
            start..end
        });
        let spans = without(&phys, &merged(pending));
        let holds_epoch = batch.is_none_or(|batch| parts.holds_epoch(written, batch.epoch))
            && !self.reader.awaits_copy.load(Ordering::Acquire);
        Some(Readable {
            write,
            held_through: if holds_epoch { WHOLE_EPOCH } else { written },
            through: written.max(over.part),
            spans,
            complete: holds_epoch && over.pending.is_empty(),
        })
    }

    fn query_spans(&self, fault: &Range<u64>) -> Spans {
        let mut spans = Spans::new();
        if fault.start < fault.end {
            spans.push(fault.clone());
        }
        for (rel, slot) in self.lock_writes().slots.iter().enumerate() {
            if slot.is_unsaved() {
                let span = self.slot_phys(rel);
                if let Some(last) = spans.last_mut()
                    && last.start <= span.end
                    && span.start <= last.end
                {
                    last.start = last.start.min(span.start);
                    last.end = last.end.max(span.end);
                } else {
                    spans.push(span);
                }
            }
        }
        if spans.len() > 1 {
            spans.sort_unstable_by_key(|span| (span.start, span.end));
            let mut merged_len = 0usize;
            for i in 0..spans.len() {
                let span = spans[i].clone();
                if merged_len > 0 && span.start <= spans[merged_len - 1].end {
                    spans[merged_len - 1].end = spans[merged_len - 1].end.max(span.end);
                } else {
                    spans[merged_len] = span;
                    merged_len += 1;
                }
            }
            spans.truncate(merged_len);
        }
        spans
    }

    fn collect_pending_slots(
        self_save: &RunPageSave,
        index: &FaultIndex,
        query_spans: &[Range<u64>],
    ) -> Vec<RawPending> {
        let mut raw_slots = Vec::new();
        let mut seen_runs: smallvec::SmallVec<[*const RunPageSave; 8]> = smallvec::SmallVec::new();
        let push_rel = |raw: &mut Vec<RawPending>,
                        (save, writes): (&Arc<RunPageSave>, &RunWrites),
                        rel: usize| {
            let storage_loads = save.storage_loads.load(Ordering::Acquire);
            let Some(readable) = save.readable(rel, writes) else {
                return;
            };
            if readable.write <= writes.slots[rel].saved {
                return;
            }
            raw.push(RawPending {
                page_index: save.first_index + rel,
                rel,
                save: save.clone(),
                storage_loads,
                readable,
            });
        };
        for query_span in query_spans {
            for_each_overlapping(index, query_span, |save| {
                let ptr = Arc::as_ptr(save);
                if seen_runs.contains(&ptr) {
                    return;
                }
                seen_runs.push(ptr);
                let writes = save.lock_writes();
                if std::ptr::eq(ptr, self_save) {
                    for rel in 0..save.page_count {
                        push_rel(&mut raw_slots, (save, &writes), rel);
                    }
                    return;
                }
                for span in query_spans {
                    for rel in save.slots_overlapping(span) {
                        let page_index = save.first_index + rel;
                        // Multiple query spans can cover disjoint slots of one run; skip if
                        // this slot already entered under an earlier span.
                        if !raw_slots.iter().any(|entry| {
                            std::ptr::eq(Arc::as_ptr(&entry.save), ptr)
                                && entry.page_index == page_index
                        }) {
                            push_rel(&mut raw_slots, (save, &writes), rel);
                        }
                    }
                }
            });
        }
        raw_slots
    }

    fn coalesce_pending_reads(raw_slots: Vec<RawPending>) -> Vec<PendingRead> {
        let mut reads: Vec<PendingRead> = Vec::new();
        let mut read_bytes = 0u64;
        for entry in raw_slots {
            let Readable {
                write,
                held_through,
                through,
                spans,
                complete,
            } = entry.readable;
            let entry_bytes: u64 = spans.iter().map(|s| s.end - s.start).sum();
            let can_merge = reads.last().is_some_and(|last| {
                Arc::ptr_eq(&last.save, &entry.save)
                    && last.storage_loads == entry.storage_loads
                    && (last.write, last.held_through) == (write, held_through)
                    && (last.through, last.complete) == (through, complete)
                    && (last.spans.is_empty() == spans.is_empty())
                    && read_bytes + entry_bytes <= MAX_PENDING_BYTES
            });
            if can_merge {
                let last = reads.last_mut().unwrap();
                for span in spans {
                    if let Some(prev) = last.spans.last_mut()
                        && prev.end == span.start
                    {
                        prev.end = span.end;
                    } else {
                        last.spans.push(span);
                    }
                }
                last.rels.push(entry.rel);
                read_bytes += entry_bytes;
            } else {
                read_bytes = entry_bytes;
                reads.push(PendingRead {
                    save: entry.save,
                    write,
                    held_through,
                    through,
                    storage_loads: entry.storage_loads,
                    complete,
                    spans,
                    rels: smallvec::smallvec![entry.rel],
                });
            }
        }
        reads
    }

    /// The pending reads across `fault` and all unsaved slots of `self`, oldest write first.
    fn pending(
        self_save: &RunPageSave,
        index: &FaultIndex,
        fault: &Range<u64>,
    ) -> Vec<PendingRead> {
        let query_spans = self_save.query_spans(fault);
        if query_spans.is_empty() {
            return Vec::new();
        }
        let mut raw_slots = Self::collect_pending_slots(self_save, index, &query_spans);
        raw_slots.sort_unstable_by_key(|entry| {
            let write = entry.readable.write;
            (write, entry.page_index, Arc::as_ptr(&entry.save))
        });
        for entry in &mut raw_slots {
            let rank = (entry.readable.write, entry.page_index);
            let slot_span = entry.save.slot_phys(entry.rel);
            for_each_overlapping(index, &slot_span, |newer| {
                if Arc::ptr_eq(newer, &entry.save) {
                    return;
                }
                let writes = newer.lock_writes();
                for n_rel in newer.slots_overlapping(&slot_span) {
                    let slot = &writes.slots[n_rel];
                    let is_newer = |order| (order, newer.first_index + n_rel) > rank;
                    if is_newer(slot.stored.0) {
                        subtract(&mut entry.readable.spans, &newer.slot_phys(n_rel));
                    } else if is_newer(slot.newest())
                        && let Some(readable) = newer.readable(n_rel, &writes)
                        && is_newer(readable.write)
                    {
                        for span in &readable.spans {
                            subtract(&mut entry.readable.spans, span);
                        }
                    }
                }
            });
        }
        Self::coalesce_pending_reads(raw_slots)
    }

    /// Waits for the submitted parts that `pending` names and reads its spans back.
    fn read(pending: &PendingRead) -> Result<Option<page_read::PageRead>, HostDriverError> {
        if pending.spans.is_empty() {
            return Ok(None);
        }
        let save = &pending.save;
        let reader = &save.reader;
        reader.parts.wait_through(pending.through)?;
        let storage = page_read::Storage {
            base: &reader.base,
            layout: &reader.layout,
            raw: reader.raw.is_some(),
            conversion: reader.conversion,
        };
        let prepared = storage.prepare_reads(
            |info| {
                let mut views = reader
                    .views
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                cached_view(&mut views, &reader.native, info)
            },
            pending.gobs().into_iter().map(|span| {
                let offset = save.bytes_start + span.start - save.address;
                let at = PoolAddress {
                    pool: save.pool,
                    address: span.start,
                };
                (at, offset..offset + span.end - span.start)
            }),
            |region| {
                reader
                    .raw
                    .as_ref()
                    .expect("a raw page")
                    .regions(region, (&reader.layout, &reader.parts))
            },
        )?;
        prepared
            .map(|prepared| {
                prepared
                    .read(|reads| Ok(reader.context.renderer.read_driver_image_regions(reads)?))
            })
            .transpose()
    }

    /// The fault action, which runs `Self::run`.
    fn action(self: &Arc<Self>) -> FallibleRegionSignal {
        let fault = self.clone();
        Arc::new(move |address, size| fault.run(address..address + size))
    }

    /// Whether the run has unsaved writes and no protection of the executor.
    fn lacks_protection(&self) -> bool {
        !self.armed.load(Ordering::Acquire) && self.lock_writes().has_unsaved()
    }

    /// Protects the run for the save of its unsaved writes, if it has any and no protection.
    fn arm_unsaved(self: &Arc<Self>) -> Result<(), HostDriverError> {
        if self.lacks_protection()
            && let Some(handle) = self.handle.upgrade()
        {
            self.armed.store(true, Ordering::Release);
            handle.register_fallible_action(Some(self.action()))?;
        }
        Ok(())
    }

    /// Whether the storage lacks a write as the parts through timeline value `through` leave it.
    fn lacks_through(&self, through: u64) -> bool {
        let parts = &self.reader.parts;
        let writes = self.lock_writes();
        writes.slots.iter().any(|slot| {
            let mut orders = slot.orders.iter().rev().copied();
            let write = orders.find(|&order| {
                let batch = writes.batch_of(slot, order);
                batch.is_none_or(|batch| batch.is_in_image(through, parts))
            });
            write.is_some_and(|write| write > slot.saved && slot.stored < (write, through))
        })
    }

    /// Saves every pending write of this run and any overlapping writes on `fault`.
    fn run(self: &Arc<Self>, fault: Range<u64>) -> Result<(), HostDriverError> {
        let Reader {
            parts, open_saves, ..
        } = &*self.reader;
        let handled = parts.newest_handled();
        self.incomplete.store(false, Ordering::SeqCst);
        self.armed.store(false, Ordering::SeqCst);
        open_saves.list(self);
        while !self.save_pending(&fault)? {}
        if !self.lock_writes().has_unsaved() {
            return Ok(());
        }
        self.hold_storage()?;
        self.incomplete.store(true, Ordering::SeqCst);
        if parts.wait_handled_after(handled)? {
            while !self.save_pending(&fault)? {}
            self.hold_storage()?;
        }
        Ok(())
    }

    /// Copies the storage of each page that keeps an unsaved write and has no copy (`held`),
    /// before the CPU access that faulted can store into it. The storage must hold every GPU
    /// write to it that precedes the image's. The executor waits for those recorded after the
    /// image's first load; before it, only a page saved since holds them.
    fn hold_storage(&self) -> Result<(), HostDriverError> {
        let deferred = self.reader.first_load_deferred;
        let lacks_copy = |slot: &SlotWrites| {
            slot.is_unsaved() && slot.held.is_none() && (!deferred || slot.saved > 0)
        };
        wait_for_stores(&self.reader.context)?;
        let ordered = self.faults.lock();
        for rel in 0..self.page_count {
            if !lacks_copy(&self.lock_writes().slots[rel]) {
                continue;
            }
            let Some(storage) = self.read_storage(&ordered, &self.slot_phys(rel))? else {
                return Ok(());
            };
            let slot = &mut self.lock_writes().slots[rel];
            if lacks_copy(slot) {
                self.reader.made_copies.store(true, Ordering::Relaxed);
                slot.held = Some(storage.into());
            }
        }
        Ok(())
    }

    /// The storage bytes `span` of the run; none once their pool is finalized. The caller waited
    /// for the pending stores before it took the index lock.
    fn read_storage(
        &self,
        _ordered: &FaultIndex,
        span: &Range<u64>,
    ) -> Result<Option<Vec<u8>>, HostDriverError> {
        let Reader {
            context, finalized, ..
        } = &*self.reader;
        let range = MultiRange::new(span.start, span.end - span.start);
        let live = finalized.hold();
        if live.finalized(self.pool) {
            return Ok(None);
        }
        Ok(Some(read_guest_waited(context, &range)?))
    }

    /// Whether a page has a copy that tells the CPU's stores.
    fn has_copies(&self) -> bool {
        self.reader.loads_texels
            && self
                .lock_writes()
                .slots
                .iter()
                .any(|slot| slot.held.is_some())
    }

    /// The slots that load whole after a store of the CPU to the run (`SlotWrites::loads_whole`).
    fn whole_slots(&self, next: u64) -> smallvec::SmallVec<[usize; 16]> {
        let writes = self.lock_writes();
        let slots = writes.slots.iter().enumerate();
        slots
            .filter(|(_, slot)| slot.loads_whole(next))
            .map(|(rel, _)| rel)
            .collect()
    }

    /// The slots to load after a store of the CPU to the run: those that load whole
    /// (`SlotWrites::loads_whole`), and those whose storage differs from their copy. Any page can
    /// hold a store, as the first one ends the protection of the whole run. The caller protected
    /// the run and waited for the pending stores. It needs no index lock: a store that lands
    /// later marks the run again, and `take_stores` compares a page again that a save changes
    /// meanwhile.
    fn find_stores(&self, next: u64) -> Result<smallvec::SmallVec<[usize; 16]>, HostDriverError> {
        let Reader {
            context, finalized, ..
        } = &*self.reader;
        let memory = context.memory.device_view();
        let mut found = smallvec::SmallVec::new();
        for rel in 0..self.page_count {
            // Locked for each page alone, as a fault on the run waits for it.
            let slot = &self.lock_writes().slots[rel];
            let has_store = match &slot.held {
                _ if slot.loads_whole(next) => true,
                Some(held) if self.reader.loads_texels => {
                    let live = finalized.hold();
                    !live.finalized(self.pool)
                        && !memory.matches_untracked(self.slot_phys(rel).start, held)?
                }
                _ => false,
            };
            if has_store {
                found.push(rel);
            }
        }
        Ok(found)
    }

    /// Adds the texels the CPU stored in the slots `found` (`find_stores`) beside GPU writes that
    /// the storage lacks to `texels`, and gives them to the copies that told them. Returns those of
    /// the slots to load whole instead.
    fn take_stores(
        &self,
        ordered: &FaultIndex,
        (found, next): (&[usize], u64),
        texels: &mut StoredTexels<'_>,
    ) -> Result<smallvec::SmallVec<[usize; 16]>, HostDriverError> {
        let mut whole = smallvec::SmallVec::new();
        for &rel in found {
            if self.lock_writes().slots[rel].loads_whole(next) {
                whole.push(rel);
                continue;
            }
            let span = self.slot_phys(rel);
            let Some(storage) = self.read_storage(ordered, &span)? else {
                continue;
            };
            if let Some(held) = &mut self.lock_writes().slots[rel].held {
                let start = self.bytes_start + span.start - self.address;
                texels.add_gobs(start as usize, [&storage, held])?;
                *held = storage.into();
            }
        }
        Ok(whole)
    }

    /// Whether a page over the storage bytes `span` has a copy.
    fn has_held(&self, span: &Range<u64>) -> bool {
        let slots = self.slots_overlapping(span);
        let writes = self.lock_writes();
        writes.slots[slots].iter().any(|slot| slot.held.is_some())
    }

    /// The copies take the storage bytes `span`, which the image loads next. An announced store that
    /// lands between the two reads loads again when it is marked, as the copies lack it.
    fn renew_held(&self, ordered: &FaultIndex, span: &Range<u64>) -> Result<(), HostDriverError> {
        if !self.has_held(span) {
            return Ok(());
        }
        let Some(storage) = self.read_storage(ordered, span)? else {
            return Ok(());
        };
        let mut writes = self.lock_writes();
        for rel in self.slots_overlapping(span) {
            let page = self.slot_phys(rel);
            if let Some(held) = &mut writes.slots[rel].held {
                let bytes = intersection(span, &page);
                let within = |from: u64| (bytes.start - from) as usize..(bytes.end - from) as usize;
                held[within(page.start)].copy_from_slice(&storage[within(span.start)]);
            }
        }
        Ok(())
    }

    /// The bytes of `span` that the image, whose bytes there are `texels`, holds as at the copies
    /// of its pages: the storage keeps them. The copies take `texels`. Adds the pages where the
    /// storage holds other bytes there, which the CPU stored, to `stored`.
    fn keep_unchanged(
        &self,
        span: &Range<u64>,
        texels: &[u8],
        stored: &mut smallvec::SmallVec<[usize; 4]>,
    ) -> Result<Spans, TextureCacheError> {
        let Reader {
            context,
            finalized,
            layout,
            ..
        } = &*self.reader;
        let memory = context.memory.device_view();
        let texel = layout.descriptor().bytes_per_block;
        let mut kept = Spans::new();
        let mut writes = self.lock_writes();
        let live = finalized.hold();
        if live.finalized(self.pool) {
            return Ok(kept);
        }
        for rel in self.slots_overlapping(span) {
            let page = self.slot_phys(rel);
            let Some(held) = &mut writes.slots[rel].held else {
                continue;
            };
            let bytes = intersection(span, &page);
            let within = |from: u64| (bytes.start - from) as usize..(bytes.end - from) as usize;
            let held = &mut held[within(page.start)];
            let texels = &texels[within(span.start)];
            let mut changed = Spans::new();
            for_each_texel_difference(texel, held, texels, |run| {
                changed.push(run.start as u64..run.end as u64);
            });
            let mut may_be_stored =
                !stored.contains(&rel) && !memory.matches_untracked(bytes.start, held)?;
            for unchanged in without(&(0..texels.len() as u64), &changed) {
                let at = bytes.start + unchanged.start..bytes.start + unchanged.end;
                let texels = &texels[unchanged.start as usize..unchanged.end as usize];
                if may_be_stored && !memory.matches_untracked(at.start, texels)? {
                    may_be_stored = false;
                    stored.push(rel);
                }
                kept.push(at);
            }
            for run in changed {
                let run = run.start as usize..run.end as usize;
                held[run.clone()].copy_from_slice(&texels[run]);
            }
        }
        Ok(kept)
    }

    /// Saves the pending writes over `fault` that no load from the storage passed while they
    /// were read. Returns whether that was all of them.
    fn save_pending(&self, fault: &Range<u64>) -> Result<bool, HostDriverError> {
        let pending = Self::pending(self, &self.faults.lock(), fault);
        let reads = pending
            .iter()
            .map(Self::read)
            .collect::<Result<Vec<_>, _>>()?;
        let mut complete = true;
        {
            let index = self.faults.lock();
            for (pending, read) in pending.iter().zip(&reads) {
                let save = &pending.save;
                if save.storage_loads.load(Ordering::Acquire) != pending.storage_loads {
                    complete = false;
                    continue;
                }
                let any_needed = {
                    let writes = save.lock_writes();
                    let mut slots = pending.rels.iter().map(|&rel| &writes.slots[rel]);
                    slots.any(|slot| pending.is_needed_in(slot))
                };
                if !any_needed {
                    continue;
                }
                let mut stored_by_cpu = smallvec::SmallVec::new();
                if let Some(read) = read {
                    let reader = &save.reader;
                    let has_copies = {
                        let writes = save.lock_writes();
                        pending
                            .rels
                            .iter()
                            .any(|&rel| writes.slots[rel].held.is_some())
                    };
                    let mut unchanged = |span: &Range<u64>, texels: &[u8]| {
                        let mut kept = Spans::new();
                        // The copies take no byte that the image lacks.
                        for bytes in within(span, &pending.spans) {
                            let at = (bytes.start - span.start) as usize
                                ..(bytes.end - span.start) as usize;
                            let stored = &mut stored_by_cpu;
                            kept.extend(save.keep_unchanged(&bytes, &texels[at], stored)?);
                        }
                        Ok(kept)
                    };
                    read.write(
                        &reader.context,
                        &reader.finalized,
                        &reader.layout,
                        |span| pending.kept(&index, span),
                        has_copies.then_some(&mut unchanged as page_read::KeepUnchanged<'_>),
                    )?;
                    for span in &pending.spans {
                        forget_held(&index, span, Some(save));
                    }
                }
                if read.is_some() || pending.complete {
                    let mut writes = save.lock_writes();
                    for &rel in &pending.rels {
                        let slot = &mut writes.slots[rel];
                        if pending.is_needed_in(slot) {
                            slot.store(pending.write, pending.held_through);
                            if pending.complete {
                                slot.complete(pending.write);
                            }
                        }
                    }
                }
                for rel in stored_by_cpu {
                    (save.reader.mark)(PageMark::StoreKept((save.first_index + rel) as u32));
                }
            }
        }
        Ok(complete)
    }
}

impl OpenSave for RunPageSave {
    fn listed(&self) -> &AtomicBool {
        &self.listed
    }
    fn is_armed(&self) -> bool {
        self.armed.load(Ordering::SeqCst)
    }
    fn lacks_writes(&self) -> bool {
        self.lock_writes().has_unsaved()
    }
    fn protect_incomplete(self: Arc<Self>) -> Result<(), HostDriverError> {
        match self.incomplete.load(Ordering::SeqCst) {
            true => self.arm_unsaved(),
            false => Ok(()),
        }
    }
    fn protect_through(self: Arc<Self>, through: u64) -> Result<(), HostDriverError> {
        if self.lacks_through(through)
            && let Some(handle) = self.handle.upgrade()
        {
            handle.register_fallible_action(Some(self.action()))?;
        }
        Ok(())
    }
}

/// A run's save and its fault action, kept as the executor installs it for each write.
struct ProtectedRun {
    save: Arc<RunPageSave>,
    action: FallibleRegionSignal,
}

impl ProtectedRun {
    fn new(save: Arc<RunPageSave>) -> Self {
        let action = save.action();
        Self { save, action }
    }
}

#[derive(Default)]
pub(super) struct MappedPages {
    runs: Vec<Option<ProtectedRun>>,
    /// Run slot tag (`slot + 1`) by page index for active runs with a `RunPageSave`.
    page_runs: Vec<Option<NonZeroU32>>,
    reader: Option<Arc<Reader>>,
}

impl MappedPages {
    /// The save of the run of page `index` and the page's slot in it.
    fn save(&self, index: usize) -> Option<(&RunPageSave, usize)> {
        let run_slot = self.page_runs.get(index)?.as_ref()?.get() as usize - 1;
        let save = &self.runs.get(run_slot)?.as_ref()?.save;
        let rel = index.checked_sub(save.first_index)?;
        (rel < save.page_count).then_some((save, rel))
    }

    /// Whether no save of page `index` wrote the GPU write `write` into the storage.
    pub(super) fn lacks_save_of(&self, index: usize, write: u64) -> bool {
        self.save(index)
            .is_none_or(|(save, rel)| save.lock_writes().slots[rel].saved < write)
    }

    /// The storage of page `index` holds the GPU write `write`.
    fn saved(&self, index: usize, write: u64) {
        if let Some((save, rel)) = self.save(index) {
            let slot = &mut save.lock_writes().slots[rel];
            slot.store(write, WHOLE_EPOCH);
            slot.complete(write);
        }
    }

    /// The image's writes to page `index` count no more.
    pub(super) fn discard_write(&self, index: usize) {
        if let Some((save, rel)) = self.save(index) {
            let slot = &mut save.lock_writes().slots[rel];
            slot.orders.clear();
            slot.held = None;
        }
    }

    /// `Reader::made_copies`.
    fn made_copies(&self, _ordered: &FaultIndex) -> bool {
        let reader = self.reader.as_ref();
        reader.is_some_and(|reader| reader.made_copies.load(Ordering::Relaxed))
    }

    pub(super) fn has_run(&self, slot: usize) -> bool {
        self.runs.get(slot).is_some_and(Option::is_some)
    }

    pub(super) fn has_unsaved(&self, index: usize) -> bool {
        self.save(index)
            .is_some_and(|(save, rel)| save.lock_writes().slots[rel].is_unsaved())
    }

    fn set_run_tag(&mut self, page_count: usize, slot: usize, pages: Range<usize>) {
        if self.page_runs.len() < page_count {
            self.page_runs.resize(page_count, None);
        }
        let tag = NonZeroU32::new(slot as u32 + 1).expect("run slot fits u32");
        self.page_runs[pages].fill(Some(tag));
    }

    fn clear_run_tag(&mut self, slot: usize, pages: Range<usize>) {
        let expected = NonZeroU32::new(slot as u32 + 1);
        let end = pages.end.min(self.page_runs.len());
        for entry in &mut self.page_runs[pages.start.min(end)..end] {
            if *entry == expected {
                *entry = None;
            }
        }
    }

    /// Gives the run `new_run`, which replaces the pages it holds of run `old_slot`, what the old
    /// run knew of its writes and saves. Returns the fault action to install when a write is
    /// unsaved. A run whose writes are all saved keeps its record too: it holds back the older
    /// writes of other images over the same bytes.
    pub(super) fn copy_surviving_save(
        &mut self,
        old_slot: usize,
        new_slot: usize,
        new_run: &TrackedRun,
        faults: &PageFaults,
        pages: &mut [Page],
    ) -> Option<FallibleRegionSignal> {
        let old = self.runs.get(old_slot)?.as_ref()?;
        let reader = self.reader.as_ref()?.clone();
        let old_first = old.save.first_index;
        let writes = {
            let old_writes = old.save.lock_writes();
            let kept = new_run.pages.start - old_first..new_run.pages.end - old_first;
            RunWrites {
                batches: old_writes.batches.clone(),
                slots: old_writes.slots[kept].into(),
            }
        };
        for (page, slot) in pages[new_run.pages.clone()].iter_mut().zip(&writes.slots) {
            page.saved = page.saved.max(slot.saved);
        }
        let is_unsaved = writes.has_unsaved();
        if !is_unsaved && writes.slots.iter().all(|slot| slot.stored.0 == 0) {
            return None;
        }
        let save = RunPageSave::from_run(reader, faults.clone(), new_run, writes);
        {
            let mut index = faults.lock();
            index.insert(&save);
        }
        save.armed.store(is_unsaved, Ordering::Release);
        let protected = ProtectedRun::new(save);
        let action = is_unsaved.then(|| protected.action.clone());
        if self.runs.len() <= new_slot {
            self.runs.resize_with(new_slot + 1, || None);
        }
        self.runs[new_slot] = Some(protected);
        self.set_run_tag(pages.len(), new_slot, new_run.pages.clone());
        action
    }

    pub(super) fn sync_surviving_saved(
        &mut self,
        old_slot: usize,
        new_slot: usize,
        range: &Range<usize>,
        pages: &mut [Page],
    ) {
        let Some(Some(old)) = self.runs.get(old_slot) else {
            return;
        };
        let old_first = old.save.first_index;
        let old_stored: smallvec::SmallVec<[(u64, (u64, u64)); 32]> = {
            let writes = old.save.lock_writes();
            let slots = &writes.slots[range.start - old_first..range.end - old_first];
            slots.iter().map(|slot| (slot.saved, slot.stored)).collect()
        };
        for (page, &(saved, _)) in pages[range.clone()].iter_mut().zip(&old_stored) {
            page.saved = page.saved.max(saved);
        }
        if let Some(Some(new)) = self.runs.get(new_slot) {
            let mut writes = new.save.lock_writes();
            let slots = &mut writes.slots[range.start - new.save.first_index..];
            for (slot, &(saved, stored)) in slots.iter_mut().zip(&old_stored) {
                slot.complete(saved);
                slot.stored = slot.stored.max(stored);
            }
        }
    }

    pub(super) fn remove_runs(
        &mut self,
        slots: impl IntoIterator<Item = usize>,
        faults: &PageFaults,
    ) {
        let mut removed: smallvec::SmallVec<[ProtectedRun; 8]> = smallvec::SmallVec::new();
        for slot in slots {
            if let Some(protected) = self.runs.get_mut(slot).and_then(Option::take) {
                protected.save.lock_writes().discard();
                let first = protected.save.first_index;
                let end = first + protected.save.page_count;
                self.clear_run_tag(slot, first..end);
                removed.push(protected);
            }
        }
        if !removed.is_empty() {
            faults.unindex_batch(removed.iter().map(|run| run.save.as_ref()));
        }
    }
}

impl Drop for MappedPages {
    fn drop(&mut self) {
        let Some(first) = self.runs.iter().flatten().next() else {
            return;
        };
        let faults = first.save.faults.clone();
        faults.unindex_batch(self.runs.iter().flatten().map(|run| run.save.as_ref()));
    }
}

impl super::Mapping {
    /// Has the saves that read the image bytes of `loads` meanwhile read them again. Call it
    /// between beginning the loads of every image over those bytes and reading the storage for
    /// them.
    pub(super) fn repeat_saves_over(
        &self,
        loads: &[(Range<u64>, PoolAddress)],
        faults: &PageFaults,
    ) {
        let ordered = faults.lock();
        let mut counted = None;
        for (bytes, at) in loads {
            forget_held(
                &ordered,
                &(at.address..at.address + bytes.end - bytes.start),
                None,
            );
            let slot = self.run_slot(((self.lead + bytes.start) / PAGE) as usize);
            if slot == counted {
                continue;
            }
            counted = slot;
            if let Some(Some(protected)) = slot.and_then(|slot| self.cpu.runs.get(slot)) {
                protected.save.storage_loads.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
}

impl GuestImage {
    /// Whether this virtual image maps any tracked CPU-mappable page.
    pub fn has_cpu_mappable_pages(&self) -> bool {
        self.pages
            .as_ref()
            .is_some_and(|state| !state.cpu_mappable_pages.is_empty())
    }

    /// The CPU-mappable runs with CPU writes the image lacks.
    pub fn cpu_written_runs(&self) -> smallvec::SmallVec<[u32; 4]> {
        let state = self.pages.as_ref().expect("a mapped image");
        let runs = state.runs.iter().enumerate();
        let mappable = runs.filter(|(_, run)| run.as_ref().is_some_and(|run| run.cpu_mappable));
        let mut written = mappable.map(|(slot, _)| slot as u32).collect();
        retain_cpu_written(state, &mut written);
        written
    }

    /// Whether a CPU access to the page at a mapped offset must save a GPU write first.
    pub fn has_unsaved_page(&self, offset: u64) -> bool {
        let state = self.pages.as_ref().expect("a mapped image");
        state
            .cpu
            .has_unsaved(((state.lead + offset) / PAGE) as usize)
    }

    /// Whether the storage of the page at a mapped offset lacks this image's last GPU write.
    pub fn is_page_ahead_of_storage(&self, offset: u64) -> bool {
        let state = self.pages.as_ref().expect("a mapped image");
        state.is_ahead_of_storage(((state.lead + offset) / PAGE) as usize)
    }

    /// Order of this image's last GPU write to a mapped offset.
    pub fn page_write(&self, offset: u64) -> u64 {
        let state = self.pages.as_ref().expect("a mapped image");
        let index = ((state.lead + offset) / PAGE) as usize;
        state.effective_write(index)
    }

    /// Ends the copies of the pages in the runs `run_slots` that GPU write `order` wrote and whose
    /// storage bytes `are_shared` finds under a plain surface with a save. That one stores texels
    /// the copies lack: a save cannot tell a texel that the write gave the value it had from one it
    /// left to that surface.
    pub fn end_page_copies(
        &self,
        (run_slots, order): (&[u32], u64),
        are_shared: impl Fn(&Range<u64>) -> bool,
    ) {
        let state = self.pages.as_ref().expect("a mapped image");
        for &slot in run_slots {
            let Some(Some(protected)) = state.cpu.runs.get(slot as usize) else {
                continue;
            };
            let save = &protected.save;
            if !are_shared(&(save.address..save.end())) {
                continue;
            }
            let mut writes = save.lock_writes();
            for (rel, slot) in writes.slots.iter_mut().enumerate() {
                let is_copied = slot.held.is_some() && slot.newest() == order;
                if is_copied && are_shared(&save.slot_phys(rel)) {
                    slot.held = None;
                }
            }
        }
    }

    /// Whether a target of another layout holds texels of the image's newest writes until
    /// `pages_copied_from_target`, which the saves of its pages then leave out.
    pub fn await_page_copy(&self, awaits: bool) {
        let reader = self
            .pages
            .as_ref()
            .and_then(|state| state.cpu.reader.as_ref());
        if let Some(reader) = reader {
            reader.awaits_copy.store(awaits, Ordering::Release);
        }
    }

    /// Commands of `batch` copy the texels of the newest writes to `range` into the image from a
    /// target of another layout. The saves of a mapped image's pages then wait for the copy, not
    /// only for the epoch of the writes.
    ///
    /// # Errors
    /// Returns the layout error of `range`.
    pub fn pages_copied_from_target(
        &self,
        range: ash::vk::ImageSubresourceRange,
        batch: &WriteBatch,
    ) -> Result<(), HostDriverError> {
        let Some(state) = self
            .pages
            .as_ref()
            .filter(|state| state.cpu.reader.is_some())
        else {
            return Ok(());
        };
        let bytes = self.written_page_offsets(range, None)?.bytes;
        let first = ((state.lead + bytes.start) / PAGE) as usize;
        let end = (state.lead + bytes.end).div_ceil(PAGE) as usize;
        for run in state.cpu.runs.iter().flatten() {
            let save = &run.save;
            let written = first.max(save.first_index)..end.min(save.first_index + save.page_count);
            if !written.is_empty() {
                let slots = written.start - save.first_index..written.end - save.first_index;
                save.lock_writes().copied_from_target(slots, batch);
            }
        }
        Ok(())
    }

    /// A newer writer supplies these physical bytes when this page loses its save.
    pub fn discard_page_write(&mut self, offset: u64) {
        let state = self.pages.as_mut().unwrap();
        state.flush_whole_write();
        let index = ((state.lead + offset) / PAGE) as usize;
        state.pages[index].write = 0;
        state.pages[index].saved = 0;
        state.cpu.discard_write(index);
    }

    /// Clears every page write order and CPU fault save before retiring this image off the
    /// executor thread, so concurrent CPU faults cannot read stale texels while teardown runs.
    pub fn discard_all_page_writes(&mut self) {
        let Some(state) = self.pages.as_mut() else {
            return;
        };
        state.whole_write = 0;
        for page in &mut state.pages {
            page.write = 0;
            page.saved = 0;
        }
        for run in state.cpu.runs.iter().flatten() {
            run.save.lock_writes().discard();
        }
    }
}

/// Arms any unarmed CPU run saves in `run_slots` after their writes were added.
fn arm_cpu_run_saves(state: &super::Mapping, run_slots: &[usize]) -> Result<(), HostDriverError> {
    let mut to_arm: smallvec::SmallVec<[(&RegionHandle, Option<FallibleRegionSignal>); 16]> =
        smallvec::SmallVec::new();
    for &slot in run_slots {
        let Some(run) = state.runs[slot].as_ref() else {
            continue;
        };
        if let Some(Some(protected)) = state.cpu.runs.get(slot)
            && !protected.save.armed.load(Ordering::Acquire)
        {
            protected.save.armed.store(true, Ordering::Release);
            to_arm.push((&*run.handle, Some(protected.action.clone())));
        }
    }
    if !to_arm.is_empty() {
        RegionHandle::register_fallible_actions_batch(to_arm)?;
    }
    Ok(())
}

/// Protects each of `runs` for the save of its unsaved GPU writes, if it has any. Returns the lock
/// that a save takes before the CPU access it runs for. A caller that reads the storage under it
/// waits for the pending stores first: the executor, which records them, finds none to wait for
/// while it holds the lock.
fn hold_protected<'a>(
    runs: &[&Arc<RunPageSave>],
    faults: &'a PageFaults,
) -> Result<std::sync::MutexGuard<'a, FaultIndex>, HostDriverError> {
    loop {
        for run in runs {
            run.arm_unsaved()?;
        }
        let ordered = faults.lock();
        if !runs.iter().any(|run| run.lacks_protection()) {
            return Ok(ordered);
        }
    }
}

/// What `GuestImages::write_mapped_pages` found under the write it recorded.
#[derive(Default)]
pub struct RecordedPageWrite {
    /// The runs with stores of the CPU that precede the write and that the image lacks, for
    /// `load_cpu_written_runs`.
    pub stored_runs: smallvec::SmallVec<[u32; 4]>,
    /// The runs with a copy of a written page, for `GuestImage::end_page_copies`.
    pub copied_runs: smallvec::SmallVec<[u32; 4]>,
}
impl RecordedPageWrite {
    fn add_run(&mut self, slot: usize, found: &WrittenSlots) {
        if found.any_saved {
            self.stored_runs.push(slot as u32);
        }
        if found.any_copied {
            self.copied_runs.push(slot as u32);
        }
    }
}

/// Whether the storage bytes `span` lack a GPU write of a run other than `own`.
fn lacks_write_of_another(
    index: &FaultIndex,
    span: &Range<u64>,
    own: Option<&RunPageSave>,
) -> bool {
    let mut lacks = false;
    for_each_overlapping(index, span, |other| {
        if own.is_some_and(|own| std::ptr::eq(own, &**other)) {
            return;
        }
        let writes = other.lock_writes();
        lacks |= writes.slots[other.slots_overlapping(span)]
            .iter()
            .any(SlotWrites::is_unsaved);
    });
    lacks
}

/// Keeps the runs of `run_slots` that the CPU wrote since they were last armed.
fn retain_cpu_written(state: &super::Mapping, run_slots: &mut smallvec::SmallVec<[u32; 4]>) {
    run_slots.retain(|slot| {
        let run = state.runs[*slot as usize].as_ref();
        run.is_some_and(|run| run.handle.dirty())
    });
}

impl GuestImages {
    /// Prepares the CPU fault saves of the runs in `run_slots` that have none.
    fn ensure_run_saves(
        &self,
        image: &mut GuestImage,
        run_slots: &[usize],
        parts: &Arc<Parts>,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_ref().expect("a paged image");
        if state.cpu.reader.is_none() {
            let mark = state.mark.clone();
            let first_load_deferred = state.first_load_deferred;
            let raw = image.converted_astc().then(|| image.page_raw_saves());
            let loads_texels = matches!(image.conversion, Conversion::Direct)
                && raw.is_none()
                && image.sample_grid.is_none();
            image.pages.as_mut().unwrap().cpu.reader = Some(Arc::new(Reader {
                context: self.context.clone(),
                parts: parts.clone(),
                native: image.storage_image().clone(),
                base: image.base.clone(),
                layout: TextureLayout::new(*image.layout.descriptor())?,
                conversion: image.conversion,
                raw,
                loads_texels,
                loads: image.loads.clone(),
                open_saves: self.open_saves.clone(),
                mark,
                first_load_deferred,
                finalized: self.finalized.clone(),
                views: Mutex::default(),
                made_copies: AtomicBool::default(),
                awaits_copy: AtomicBool::default(),
            }));
        }
        let state = image.pages.as_mut().unwrap();
        let page_count = state.pages.len();
        if state.cpu.runs.len() < state.runs.len() {
            state.cpu.runs.resize_with(state.runs.len(), || None);
        }
        let reader = state.cpu.reader.as_ref().unwrap().clone();
        let mut faults_guard = self.page_faults.lock();
        for &slot in run_slots {
            if state.cpu.runs[slot].is_some() {
                continue;
            }
            let Some(run) = state.runs[slot].as_ref() else {
                continue;
            };
            let writes = RunWrites {
                batches: smallvec::SmallVec::new(),
                slots: vec![SlotWrites::default(); run.pages.len()].into(),
            };
            let save = RunPageSave::from_run(reader.clone(), self.page_faults.clone(), run, writes);
            faults_guard.insert(&save);
            let run_pages = run.pages.clone();
            state.cpu.runs[slot] = Some(ProtectedRun::new(save));
            state.cpu.set_run_tag(page_count, slot, run_pages);
        }
        Ok(())
    }

    /// Records the write `order` of a batch to the selected pages and prepares and arms the CPU
    /// fault saves of their CPU-mappable runs.
    pub fn write_mapped_pages(
        &self,
        image: &mut GuestImage,
        bytes: Range<u64>,
        rectangle: Option<(ash::vk::ImageSubresourceRange, [u32; 4])>,
        (order, batch): (u64, &WriteBatch),
        parts: &Arc<Parts>,
    ) -> Result<RecordedPageWrite, HostDriverError> {
        let mut recorded = RecordedPageWrite::default();
        let whole = {
            let state = image.pages.as_mut().expect("a paged image");
            if rectangle.is_none() && bytes.start == 0 && bytes.end >= state.size {
                state.whole_write = state.whole_write.max(order);
                if state.cpu_mappable_pages.is_empty() {
                    return Ok(recorded);
                }
                true
            } else {
                false
            }
        };
        if whole {
            return self.write_every_mapped_run(image, (order, batch), parts);
        }
        let (missing_runs, touched_runs, written_cpu_indices) = {
            let state = image.pages.as_mut().expect("a paged image");
            let has_cpu = !state.cpu_mappable_pages.is_empty();
            let first = ((state.lead + bytes.start.min(state.size)) / PAGE) as usize;
            let end = (state.lead + bytes.end.min(state.size)).div_ceil(PAGE) as usize;
            let mut missing_runs: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::new();
            let mut touched_runs: smallvec::SmallVec<[usize; 16]> = smallvec::SmallVec::new();
            let mut written_cpu_indices: smallvec::SmallVec<[usize; 64]> =
                smallvec::SmallVec::new();
            for index in first..end {
                let page = state.pages[index];
                if page.address.is_none() {
                    continue;
                }
                if let Some((view, [x, y, width, height])) = rectangle {
                    let bytes = state.bytes(index);
                    let selected = image
                        .layout
                        .texel_regions(bytes.start as usize..bytes.end as usize)?
                        .any(|region| {
                            region.level == view.base_mip_level
                                && (view.base_array_layer..view.base_array_layer + view.layer_count)
                                    .contains(&region.layer)
                                && region.offset[0] < x + width
                                && x < region.offset[0] + region.extent[0]
                                && region.offset[1] < y + height
                                && y < region.offset[1] + region.extent[1]
                        });
                    if !selected {
                        continue;
                    }
                }
                state.pages[index].write = order;
                if has_cpu && page.cpu_mappable {
                    let Some(slot) = state.run_slot(index) else {
                        continue;
                    };
                    if touched_runs.last() != Some(&slot) {
                        if !state.cpu.has_run(slot) {
                            missing_runs.push(slot);
                        }
                        touched_runs.push(slot);
                    }
                    written_cpu_indices.push(index);
                }
            }
            (missing_runs, touched_runs, written_cpu_indices)
        };
        if touched_runs.is_empty() {
            return Ok(recorded);
        }
        if !missing_runs.is_empty() {
            self.ensure_run_saves(image, &missing_runs, parts)?;
        }
        let state = image.pages.as_ref().expect("a paged image");
        for of_run in written_cpu_indices.chunk_by(|&a, &b| state.run_slot(a) == state.run_slot(b))
        {
            if let Some((save, _)) = state.cpu.save(of_run[0]) {
                let written = of_run.iter().map(|index| index - save.first_index);
                let found = save.add_write(written, (order, batch), parts);
                if let Some(slot) = state.run_slot(of_run[0]) {
                    recorded.add_run(slot, &found);
                }
            }
        }
        arm_cpu_run_saves(state, &touched_runs)?;
        retain_cpu_written(state, &mut recorded.stored_runs);
        Ok(recorded)
    }

    /// `write_mapped_pages` for a write to the whole image.
    fn write_every_mapped_run(
        &self,
        image: &mut GuestImage,
        (order, batch): (u64, &WriteBatch),
        parts: &Arc<Parts>,
    ) -> Result<RecordedPageWrite, HostDriverError> {
        let mut recorded = RecordedPageWrite::default();
        let (missing_runs, touched_runs): (
            smallvec::SmallVec<[usize; 8]>,
            smallvec::SmallVec<[usize; 16]>,
        ) = {
            let state = image.pages.as_ref().expect("a paged image");
            let mut missing = smallvec::SmallVec::new();
            let mut touched = smallvec::SmallVec::new();
            for (slot, run) in state.runs.iter().enumerate() {
                if run.as_ref().is_some_and(|run| run.cpu_mappable) {
                    if !state.cpu.has_run(slot) {
                        missing.push(slot);
                    }
                    touched.push(slot);
                }
            }
            (missing, touched)
        };
        if touched_runs.is_empty() {
            return Ok(recorded);
        }
        if !missing_runs.is_empty() {
            self.ensure_run_saves(image, &missing_runs, parts)?;
        }
        let state = image.pages.as_ref().expect("a paged image");
        for &slot in &touched_runs {
            if let Some(Some(protected)) = state.cpu.runs.get(slot) {
                let every_slot = 0..protected.save.page_count;
                let found = protected.save.add_write(every_slot, (order, batch), parts);
                recorded.add_run(slot, &found);
            }
        }
        arm_cpu_run_saves(state, &touched_runs)?;
        retain_cpu_written(state, &mut recorded.stored_runs);
        Ok(recorded)
    }

    /// Loads the runs `run_slots` of `write_mapped_pages` in command order before GPU write `next`,
    /// which is recorded but not sent, or before the open command when that is zero, and keeps the
    /// pages' GPU writes. A save leaves out the bytes of a load not yet submitted. A page that
    /// lacks another image's GPU write keeps its texels, and its run stays marked.
    pub fn load_cpu_written_runs(
        &self,
        image: &mut GuestImage,
        (run_slots, next): (&[u32], u64),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        for &slot in run_slots {
            let slot = slot as usize;
            let whole = self.load_run_stores(image, (slot, next), recorder)?;
            if whole.is_empty() {
                continue;
            }
            let state = image.pages.as_ref().expect("a paged image");
            let run = state.runs[slot].as_ref().expect("a tracked run");
            let protected = state.cpu.runs.get(slot).and_then(Option::as_ref);
            wait_for_stores(&self.context)?;
            // Held until the storage is read. Only a service's write through the memory manager can
            // still land meanwhile, and it marks the run again.
            let to_protect = protected.map(|protected| &protected.save);
            let ordered = hold_protected(to_protect.as_slice(), &self.page_faults)?;
            let own = protected.map(|protected| &*protected.save);
            let mut loads = smallvec::SmallVec::<[(Range<u64>, PoolAddress); 16]>::new();
            for &rel in &whole {
                let bytes = state.bytes(run.pages.start + rel);
                let address = state.address(bytes.start).expect("a tracked physical page");
                let storage = address.address..address.address + bytes.end - bytes.start;
                if !lacks_write_of_another(&ordered, &storage, own) {
                    loads.push((bytes, address));
                }
            }
            if loads.len() < whole.len() {
                run.handle.force_dirty();
            }
            if let Some(own) = own {
                // A save since the write was recorded can have copied these pages.
                for (bytes, at) in &loads {
                    let storage = at.address..at.address + bytes.end - bytes.start;
                    own.renew_held(&ordered, &storage)?;
                }
            }
            self.load_in_runs(image, loads.into_iter(), recorder)?;
        }
        Ok(())
    }

    /// Marks run `slot` clean and loads the texels the CPU stored in it beside GPU writes that the
    /// storage lacks, in command order; a page without a copy of its storage loads nothing. Returns
    /// the page slots of the run to load whole (`SlotWrites::loads_whole`), ascending. They stay so
    /// until the executor records a write.
    pub(super) fn load_run_stores(
        &self,
        image: &mut GuestImage,
        (slot, next): (usize, u64),
        recorder: &mut DriverRecorder,
    ) -> Result<smallvec::SmallVec<[usize; 16]>, HostDriverError> {
        let state = image.pages.as_ref().expect("a paged image");
        let Some(run) = state.runs[slot].as_ref() else {
            return Ok(smallvec::SmallVec::new());
        };
        run.handle.reprotect(false)?;
        let Some(protected) = state.cpu.runs.get(slot).and_then(Option::as_ref) else {
            return Ok((0..run.pages.len()).collect());
        };
        protected.save.arm_unsaved()?;
        if !protected.save.has_copies() {
            return Ok(protected.save.whole_slots(next));
        }
        let save = protected.save.clone();
        wait_for_stores(&self.context)?;
        let found = save.find_stores(next)?;
        if found.is_empty() {
            return Ok(found);
        }
        let ordered = hold_protected(&[&save], &self.page_faults)?;
        let mut texels = StoredTexels::new(&save.reader.layout, recorder);
        let whole = save.take_stores(&ordered, (&found, next), &mut texels)?;
        if !texels.is_empty() {
            let load = image.begin_loads(texels.bytes().clone(), recorder);
            // A save that read the image before the load would write older texels over the stores.
            save.storage_loads.fetch_add(1, Ordering::AcqRel);
            image.load_stored(&texels, recorder)?;
            load.sent(recorder);
        }
        Ok(whole)
    }

    /// The copies of the pages of `image` (`SlotWrites::held`) take the bytes `loads`, which the
    /// GPU wrote into the storage beside the pages' own writes: a copy that a save made since the
    /// loads began can lack them. The storage holds them by now. Returns the lock to load them
    /// under, so that no CPU access that faults changes them before; none where no copy is over
    /// them.
    pub(super) fn renew_copies(
        &self,
        image: &GuestImage,
        loads: &[(Range<u64>, PoolAddress)],
    ) -> Result<Option<std::sync::MutexGuard<'_, FaultIndex>>, HostDriverError> {
        let state = image.pages.as_ref().expect("a virtual image");
        // A save reads a page and makes its copy under one hold of the lock. Taking it here lets a
        // save that read a page before the bytes were there finish its copy, which the checks below
        // then find; a later copy has the bytes. It is released before a run is protected: a thread
        // in a fault holds the run's monitor, which that takes, while it waits for this lock.
        let made_copies = state.cpu.made_copies(&self.page_faults.lock());
        if !made_copies {
            return Ok(None);
        }
        let mut runs = smallvec::SmallVec::<[_; 4]>::new();
        let mut copied = smallvec::SmallVec::<[_; 16]>::new();
        for (bytes, at) in loads {
            let storage = at.address..at.address + bytes.end - bytes.start;
            let slot = state.run_slot(((state.lead + bytes.start) / PAGE) as usize);
            if let Some(slot) = slot
                && let Some(Some(protected)) = state.cpu.runs.get(slot)
                && protected.save.has_held(&storage)
            {
                if copied.last().is_none_or(|&(last, _)| last != slot) {
                    runs.push(&protected.save);
                }
                copied.push((slot, storage));
            }
        }
        if copied.is_empty() {
            return Ok(None);
        }
        wait_for_stores(&self.context)?;
        let ordered = hold_protected(&runs, &self.page_faults)?;
        for (slot, storage) in &copied {
            let protected = state.cpu.runs[*slot].as_ref().expect("a run with a copy");
            protected.save.renew_held(&ordered, storage)?;
        }
        Ok(Some(ordered))
    }

    /// Saves selected writers before their tiles are replaced or their storage is read. A page
    /// in finalized storage takes nothing and counts as saved. The callers leave out the bytes
    /// of newer writes, so the write into process memory keeps nothing.
    pub fn store_mapped_pages(
        &self,
        image: &mut GuestImage,
        spans: &[(u64, Range<u64>)],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_ref().expect("a virtual image");
        let lead = state.lead;
        let index_of = |offset| ((lead + offset) / PAGE) as usize;
        let pages: Vec<_> = spans
            .iter()
            .filter_map(|(offset, span)| {
                let index = index_of(*offset);
                if !state.is_ahead_of_storage(index) {
                    return None;
                }
                let at = state.pages[index].address?;
                let start = state.bytes(index).start + span.start - at.address;
                let at = PoolAddress {
                    address: span.start,
                    ..at
                };
                Some((at, start..start + span.end - span.start))
            })
            .collect();
        let reads = if pages.is_empty() {
            Vec::new()
        } else {
            image.pack_sample_grid(recorder)?;
            self.read_pages(image, &pages, recorder)?
        };
        let ordered = self.page_faults.lock();
        for read in &reads {
            let kept = |_: &Range<u64>| Spans::new();
            read.write(&self.context, &self.finalized, &image.layout, kept, None)?;
        }
        for (_, span) in spans {
            forget_held(&ordered, span, None);
        }
        let state = image.pages.as_mut().unwrap();
        for (offset, _) in spans {
            let index = index_of(*offset);
            let write = state.effective_write(index);
            let page = &mut state.pages[index];
            page.saved = write;
            state.cpu.saved(index, write);
        }
        Ok(())
    }

    /// Starts non-blocking readbacks of departing pages, arming lightweight fault guards on any
    /// surviving CPU-mappable pages so guest CPU accesses wait and complete the writeback if they
    /// arrive before the GPU copy finishes.
    pub fn start_store_mapped_pages(
        &self,
        image: &mut GuestImage,
        spans: &[(u64, Range<u64>)],
        recorder: &mut DriverRecorder,
    ) -> Result<Vec<PendingEvictionSave>, HostDriverError> {
        let state = image.pages.as_ref().expect("a virtual image");
        let lead = state.lead;
        let index_of = |offset| ((lead + offset) / PAGE) as usize;
        let mut pages = Vec::new();
        let mut cpu_mappable_spans = Vec::new();
        for (offset, span) in spans {
            let index = index_of(*offset);
            if !state.is_ahead_of_storage(index) {
                continue;
            }
            let page = state.pages[index];
            let Some(at) = page.address else {
                continue;
            };
            let start = state.bytes(index).start + span.start - at.address;
            let len = span.end - span.start;
            if page.cpu_mappable {
                cpu_mappable_spans.push((span.start, len));
            }
            let at = PoolAddress {
                address: span.start,
                ..at
            };
            pages.push((at, start..start + len));
        }
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        image.pack_sample_grid(recorder)?;
        let reads = self.start_read_pages(image, &pages, recorder)?;
        let parts = recorder.parts().clone();
        let mut pending_saves = Vec::with_capacity(reads.len());
        for pending in reads {
            let epoch = pending.epoch();
            let phys_spans = pending.physical_spans();
            let inner = Arc::new(AsyncPageSaveInner {
                context: self.context.clone(),
                finalized: self.finalized.clone(),
                parts: parts.clone(),
                page_faults: self.page_faults.clone(),
                completed: AtomicBool::new(false),
                pending: Mutex::new(Some(pending)),
            });
            let mut guards = Vec::new();
            if !cpu_mappable_spans.is_empty() {
                let mut overlapping_cpu: Vec<(u64, u64)> = cpu_mappable_spans
                    .iter()
                    .copied()
                    .filter(|&(addr, len)| {
                        let end = addr + len;
                        phys_spans.iter().any(|s| addr < s.end && s.start < end)
                    })
                    .collect();
                if !overlapping_cpu.is_empty() {
                    overlapping_cpu.sort_unstable_by_key(|&(addr, len)| (addr, len));
                    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(overlapping_cpu.len());
                    for (addr, len) in overlapping_cpu {
                        if let Some(last) = merged.last_mut()
                            && last.0 + last.1 >= addr
                        {
                            last.1 = (last.0 + last.1).max(addr + len) - last.0;
                        } else {
                            merged.push((addr, len));
                        }
                    }
                    guards = self.context.memory.begin_tracking_batch(
                        &merged,
                        HOST_DRIVER_IMAGE_RESOURCE,
                        RegionFlags::NONE,
                    )?;
                    let fault_inner = inner.clone();
                    let action: FallibleRegionSignal =
                        Arc::new(move |_, _| fault_inner.finish_if_pending());
                    RegionHandle::register_fallible_actions_batch(
                        guards.iter().map(|guard| (guard, Some(action.clone()))),
                    )?;
                }
            }
            pending_saves.push(PendingEvictionSave {
                inner,
                epoch,
                spans: phys_spans,
                guards,
            });
        }
        let state = image.pages.as_mut().unwrap();
        for (offset, _) in spans {
            let index = index_of(*offset);
            let write = state.effective_write(index);
            let page = &mut state.pages[index];
            page.saved = write;
            state.cpu.saved(index, write);
        }
        Ok(pending_saves)
    }
}

struct AsyncPageSaveInner {
    context: Arc<TextureContext>,
    finalized: FinalizedPools,
    parts: Arc<Parts>,
    page_faults: PageFaults,
    completed: AtomicBool,
    pending: Mutex<Option<page_read::PendingPageRead>>,
}

impl AsyncPageSaveInner {
    /// Writes the pages back once their texels arrived, unless that happened before. Texels the
    /// game's stop left out never arrive, and the pages keep their bytes.
    fn finish_if_pending(&self) -> Result<(), HostDriverError> {
        if self.completed.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut slot = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let data = match slot.as_ref().map(|pending| pending.finish(&self.parts)) {
            None | Some(Err(jinnxd_vulkan::Error::Stopped)) => return Ok(()),
            Some(data) => data?,
        };
        if let Some(meta) = slot.take().map(page_read::PendingPageRead::into_meta) {
            let ordered = self.page_faults.lock();
            for span in meta.physical_spans() {
                forget_held(&ordered, &span, None);
            }
            meta.write(&self.context, &self.finalized, data)?;
        }
        self.completed.store(true, Ordering::Release);
        Ok(())
    }
}

/// An in-flight asynchronous departing-page writeback with optional CPU fault guards for
/// CPU-mappable pages.
pub struct PendingEvictionSave {
    inner: Arc<AsyncPageSaveInner>,
    epoch: u64,
    spans: smallvec::SmallVec<[Range<u64>; 4]>,
    guards: Vec<RegionHandle>,
}

impl PendingEvictionSave {
    /// Whether the GPU copy has finished (or a CPU fault already completed the writeback).
    pub fn is_ready(&self, parts: &Parts) -> bool {
        self.inner.completed.load(Ordering::Acquire) || parts.completed() >= self.epoch
    }

    /// Whether any physical byte range written by this save overlaps `span`.
    pub fn overlaps(&self, span: &Range<u64>) -> bool {
        self.spans
            .iter()
            .any(|s| s.start < span.end && span.start < s.end)
    }

    /// Completes the writeback if still pending and disposes its CPU fault guards on drop.
    pub fn finish(self) -> Result<(), HostDriverError> {
        self.inner.finish_if_pending()
    }
}

impl Drop for PendingEvictionSave {
    fn drop(&mut self) {
        if !self.guards.is_empty()
            && let Err(error) = RegionHandle::dispose_all(&self.guards)
        {
            log::warn!(
                target: "Gpu",
                "An eviction save's CPU fault guard did not end: {error}"
            );
        }
    }
}
