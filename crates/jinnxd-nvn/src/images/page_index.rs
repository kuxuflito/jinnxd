//! Physical byte ranges of live virtual image mappings.
use crate::virtual_pools::MAPPING_UNIT;
use jinnxd_gpu::ImagePageMapping;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::ops::Range;

/// One mapped page slot in a `MappedImage`; `size == 0` means unmapped.
#[derive(Clone, Copy, Default)]
struct PageSlot {
    address: u64,
    size: u32,
}

/// The alias record of an image with mapped pages.
pub(super) struct MappedImage {
    pub(super) address: u64,
    pub(super) size: u64,
    lead: u64,
    /// The write order through which this image has copied the writes of linked images.
    pub(super) read_through: u64,
    /// Each mapped page's physical address and size, indexed by `(lead + offset) / MAPPING_UNIT`.
    slots: Box<[PageSlot]>,
    mapped_count: usize,
    /// The pages each writer linked to this image wrote since this image last read, by writer
    /// image index. Few images link to one image, so a map holds them.
    pub(super) written: FxHashMap<u32, super::page_aliases::WrittenPages>,
    /// Number of whole physical page buckets where `PageAliases::latest_whole_page` currently
    /// records a non-zero write owned by this image.
    pub(super) live_whole_pages: u32,
    /// True if this image wrote a partial page or had an owned bucket evicted from
    /// `latest_whole_page` without being superseded by a newer whole-page write.
    pub(super) maybe_uncached_writes: bool,
    /// True if an incompatible writer overwrote at least one written page of this image since
    /// its last write.
    pub(super) superseded: bool,
    /// True while this image's id is queued in `PageAliases::superseded_queue`.
    pub(super) queued_superseded: bool,
    /// True when every mapped page of this image is a whole aligned unit and this image is
    /// currently recorded as the latest whole-page writer (with full active-writer coverage) on
    /// every one of its buckets.
    pub(super) whole_owner: bool,
    /// Whether any bucket or linked peer of this image overlapped another image when `whole_owner`
    /// was established.
    pub(super) whole_owner_overlaps: bool,
    /// Latest full-image write order recorded while `whole_owner` was true; flushed into each
    /// owned `PageBucket::latest_whole` if another image ever overwrites or remaps any bucket.
    pub(super) whole_owner_order: u64,
}
impl MappedImage {
    pub(super) fn new(address: u64, size: u64) -> Self {
        let lead = address % MAPPING_UNIT;
        let count = (lead + size).div_ceil(MAPPING_UNIT) as usize;
        Self {
            address,
            size,
            lead,
            read_through: 0,
            slots: vec![PageSlot::default(); count].into_boxed_slice(),
            mapped_count: 0,
            written: FxHashMap::default(),
            live_whole_pages: 0,
            maybe_uncached_writes: false,
            superseded: false,
            queued_superseded: false,
            whole_owner: false,
            whole_owner_overlaps: false,
            whole_owner_order: 0,
        }
    }

    #[inline]
    pub(super) fn mapped_count(&self) -> usize {
        self.mapped_count
    }

    #[inline]
    fn slot_index(&self, offset: u64) -> usize {
        ((self.lead + offset) / MAPPING_UNIT) as usize
    }

    #[inline]
    fn slot_offset(&self, index: usize) -> u64 {
        (index as u64 * MAPPING_UNIT).saturating_sub(self.lead)
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.mapped_count == 0
    }

    #[inline]
    pub(super) fn get_page(&self, offset: u64) -> Option<(u64, u64)> {
        let index = self.slot_index(offset);
        let slot = *self.slots.get(index)?;
        (slot.size != 0 && self.slot_offset(index) == offset)
            .then_some((slot.address, u64::from(slot.size)))
    }

    #[inline]
    pub(super) fn page(&self, offset: u64) -> (u64, u64) {
        self.get_page(offset).expect("a mapped page offset")
    }

    pub(super) fn iter_pages(&self) -> impl Iterator<Item = (u64, (u64, u64))> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.size != 0)
            .map(|(index, slot)| {
                (
                    self.slot_offset(index),
                    (slot.address, u64::from(slot.size)),
                )
            })
    }

    pub(super) fn range_pages(
        &self,
        bytes: Range<u64>,
    ) -> impl Iterator<Item = (u64, (u64, u64))> + '_ {
        let start = bytes.start;
        let end = bytes.end;
        let first = if start < end {
            self.slot_index(start.min(self.size))
        } else {
            self.slots.len()
        };
        let last = if start < end {
            ((self.lead + end.min(self.size)).div_ceil(MAPPING_UNIT) as usize).min(self.slots.len())
        } else {
            self.slots.len()
        };
        let range = first.min(last)..last;
        self.slots[range.clone()]
            .iter()
            .enumerate()
            .filter_map(move |(i, slot)| {
                if slot.size == 0 {
                    return None;
                }
                let offset = self.slot_offset(range.start + i);
                (offset >= start && offset < end)
                    .then_some((offset, (slot.address, u64::from(slot.size))))
            })
    }
}
#[derive(Clone, Copy)]
pub(super) struct Page {
    pub(super) image: u32,
    pub(super) offset: u64,
    pub(super) address: u64,
    pub(super) size: u64,
}
/// An un-superseded write span `(start..end)` relative to `bucket_key * MAPPING_UNIT`, covering
/// up to `2 * MAPPING_UNIT` bytes so pages starting at any 4 KiB phase within the bucket stay in
/// one coordinate frame.
#[derive(Clone, Copy)]
pub(super) struct ActiveWrite {
    pub(super) image: u32,
    pub(super) start: u32,
    pub(super) end: u32,
}
pub(super) struct PageBucket {
    pub(super) pages: SmallVec<[Page; 1]>,
    /// Mapped images in this physical bucket that hold un-superseded GPU writes.
    pub(super) active_writers: SmallVec<[ActiveWrite; 2]>,
    /// Minimum `page.address` among `pages` (`u64::MAX` when empty).
    pub(super) min_start: u64,
    /// Maximum `page.address + page.size` among `pages` (`0` when empty).
    pub(super) max_end: u64,
    /// Common physical address when every entry in `pages` covers the exact same `MAPPING_UNIT`
    /// span; `None` when empty or when entries differ in address or size.
    pub(super) uniform_address: Option<u64>,
    /// True when a page in an adjacent bucket (`key - 1` or `key + 1`) overlaps
    /// `[min_start, max_end)`.
    pub(super) neighbor_overlap: bool,
    /// Cached newest whole-page write `(order, writer, offset)` when this bucket is isolated and
    /// uniform (`is_isolated_whole`).
    pub(super) latest_whole: Option<(u64, u32, u64)>,
}
impl Default for PageBucket {
    fn default() -> Self {
        Self {
            pages: SmallVec::new(),
            active_writers: SmallVec::new(),
            min_start: u64::MAX,
            max_end: 0,
            uniform_address: None,
            neighbor_overlap: false,
            latest_whole: None,
        }
    }
}
impl PageBucket {
    /// Whether every mapped page overlapping `[address, address + size)` lives solely in this
    /// bucket and spans the exact same `MAPPING_UNIT` physical range.
    #[inline]
    pub(super) fn is_isolated_whole(&self, address: u64, size: u64) -> bool {
        size == MAPPING_UNIT && self.uniform_address == Some(address) && !self.neighbor_overlap
    }
}
/// Consecutive 64 KiB page buckets grouped into one chunk (4 MiB physical span) so sequential
/// render-target writes scan array entries instead of hashing every page.
const CHUNK_SHIFT: u32 = 6;
const CHUNK_LEN: usize = 1 << CHUNK_SHIFT;
const CHUNK_MASK: usize = CHUNK_LEN - 1;

pub(super) struct PageChunk {
    occupied: u64,
    buckets: [Option<PageBucket>; CHUNK_LEN],
}
impl Default for PageChunk {
    fn default() -> Self {
        Self {
            occupied: 0,
            buckets: std::array::from_fn(|_| None),
        }
    }
}
impl PageChunk {
    #[inline]
    pub(super) fn bucket_mut(&mut self, key: u64) -> Option<&mut PageBucket> {
        self.buckets[(key as usize) & CHUNK_MASK].as_mut()
    }
}

#[derive(Default)]
pub(super) struct PageIndex {
    chunks: FxHashMap<u64, Box<PageChunk>>,
    /// Number of buckets whose `max_end > (key + 1) * MAPPING_UNIT` (holding a page that crosses
    /// into the next bucket). When zero, no page overlaps an adjacent bucket.
    spilling_buckets: usize,
    /// Reusable scratch buffer of bucket keys whose `neighbor_overlap` may have cleared during a
    /// batch remap or page removal.
    dirty_neighbors: Vec<u64>,
}
#[derive(Clone, Copy)]
pub(super) enum Change {
    Add,
    Remove,
}
impl PageIndex {
    #[inline]
    pub(super) fn chunk_key(key: u64) -> u64 {
        key >> CHUNK_SHIFT
    }
    #[inline]
    pub(super) fn chunk_mut(&mut self, chunk_key: u64) -> Option<&mut PageChunk> {
        self.chunks.get_mut(&chunk_key).map(Box::as_mut)
    }
    pub(super) fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
    #[inline]
    pub(super) fn bucket(&self, key: u64) -> &[Page] {
        self.bucket_ref(key).map_or(&[], |b| b.pages.as_slice())
    }
    #[inline]
    pub(super) fn bucket_ref(&self, key: u64) -> Option<&PageBucket> {
        self.chunks
            .get(&(key >> CHUNK_SHIFT))
            .and_then(|chunk| chunk.buckets[(key as usize) & CHUNK_MASK].as_ref())
    }
    #[inline]
    pub(super) fn bucket_mut(&mut self, key: u64) -> Option<&mut PageBucket> {
        self.chunks
            .get_mut(&(key >> CHUNK_SHIFT))
            .and_then(|chunk| chunk.buckets[(key as usize) & CHUNK_MASK].as_mut())
    }
    fn get_or_insert_bucket(&mut self, key: u64) -> &mut PageBucket {
        let chunk = self.chunks.entry(key >> CHUNK_SHIFT).or_default();
        let idx = (key as usize) & CHUNK_MASK;
        chunk.occupied |= 1u64 << idx;
        chunk.buckets[idx].get_or_insert_with(PageBucket::default)
    }
    /// Visits pages overlapping `bytes`, stopping early when `f` returns `false`.
    /// Each page is stored only in its starting bucket `page.address / MAPPING_UNIT` and has
    /// `page.size <= MAPPING_UNIT`, so overlapping pages lie in
    /// `(bytes.start / MAPPING_UNIT).saturating_sub(1)..=(bytes.end - 1) / MAPPING_UNIT` (or
    /// starting at `bytes.start / MAPPING_UNIT` when no bucket spills past its boundary).
    #[inline]
    pub(super) fn for_each_overlapping(&self, bytes: Range<u64>, mut f: impl FnMut(Page) -> bool) {
        if bytes.start >= bytes.end {
            return;
        }
        let first_key = bytes.start / MAPPING_UNIT;
        let first = if self.spilling_buckets == 0 {
            first_key
        } else {
            first_key.saturating_sub(1)
        };
        let last = (bytes.end - 1) / MAPPING_UNIT;
        let first_chunk = first >> CHUNK_SHIFT;
        let last_chunk = last >> CHUNK_SHIFT;
        for ck in first_chunk..=last_chunk {
            let Some(chunk) = self.chunks.get(&ck) else {
                continue;
            };
            let lo = if ck == first_chunk {
                (first as usize) & CHUNK_MASK
            } else {
                0
            };
            let hi = if ck == last_chunk {
                (last as usize) & CHUNK_MASK
            } else {
                CHUNK_MASK
            };
            let mask = (u64::MAX >> (CHUNK_MASK - hi)) & (u64::MAX << lo);
            let mut bits = chunk.occupied & mask;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if let Some(bucket) = chunk.buckets[idx].as_ref() {
                    if bucket.max_end <= bytes.start || bucket.min_start >= bytes.end {
                        continue;
                    }
                    for &p in &bucket.pages {
                        if p.address < bytes.end && bytes.start < p.address + p.size && !f(p) {
                            return;
                        }
                    }
                }
            }
        }
    }
    #[inline]
    pub(super) fn has_overlapping(&self, bytes: Range<u64>) -> bool {
        let mut found = false;
        self.for_each_overlapping(bytes, |_| {
            found = true;
            false
        });
        found
    }
    pub(super) fn remove_pages(&mut self, id: u32, image: MappedImage) {
        let mut dirty_neighbors = std::mem::take(&mut self.dirty_neighbors);
        dirty_neighbors.clear();
        for (offset, (address, size)) in image.iter_pages() {
            self.remove_page(
                Page {
                    image: id,
                    offset,
                    address,
                    size,
                },
                &mut dirty_neighbors,
            );
        }
        self.flush_dirty_neighbors(&mut dirty_neighbors);
        self.dirty_neighbors = dirty_neighbors;
    }
    pub(super) fn remap(
        &mut self,
        id: u32,
        image: &mut MappedImage,
        changes: impl IntoIterator<Item = ImagePageMapping>,
        mut changed: impl FnMut(Change, Page, &mut Self, &mut SmallVec<[u32; 4]>),
        uncached_owners: &mut SmallVec<[u32; 4]>,
    ) {
        let mut dirty_neighbors = std::mem::take(&mut self.dirty_neighbors);
        dirty_neighbors.clear();
        for change in changes {
            let mut offset = change.offset;
            let end = (offset + change.size).min(image.size);
            if offset < end {
                let first = image.slot_index(offset);
                let last =
                    ((image.lead + end).div_ceil(MAPPING_UNIT) as usize).min(image.slots.len());
                for index in first..last {
                    let slot = image.slots[index];
                    if slot.size == 0 {
                        continue;
                    }
                    let page_offset = image.slot_offset(index);
                    if page_offset < offset || page_offset >= end {
                        continue;
                    }
                    image.slots[index] = PageSlot::default();
                    image.mapped_count -= 1;
                    let page = Page {
                        image: id,
                        offset: page_offset,
                        address: slot.address,
                        size: u64::from(slot.size),
                    };
                    changed(Change::Remove, page, self, uncached_owners);
                    self.remove_page(page, &mut dirty_neighbors);
                }
            }
            let Some(base) = change.address.map(|at| at.address) else {
                continue;
            };
            while offset < end {
                let size =
                    (MAPPING_UNIT - (image.address + offset) % MAPPING_UNIT).min(end - offset);
                let address = base + (offset - change.offset);
                let page = Page {
                    image: id,
                    offset,
                    address,
                    size,
                };
                changed(Change::Add, page, self, uncached_owners);
                self.insert_page(page, uncached_owners);
                let index = image.slot_index(offset);
                debug_assert_eq!(image.slots[index].size, 0);
                image.slots[index] = PageSlot {
                    address,
                    size: size as u32,
                };
                image.mapped_count += 1;
                offset += size;
            }
        }
        self.flush_dirty_neighbors(&mut dirty_neighbors);
        self.dirty_neighbors = dirty_neighbors;
    }
    fn insert_page(&mut self, page: Page, uncached_owners: &mut SmallVec<[u32; 4]>) {
        let key = page.address / MAPPING_UNIT;
        let end = page.address + page.size;
        if let Some(bucket) = self.bucket_mut(key)
            && bucket.is_isolated_whole(page.address, page.size)
        {
            bucket.pages.push(page);
            if bucket
                .latest_whole
                .is_some_and(|(write_order, _, _)| write_order == 0)
            {
                bucket.latest_whole = None;
            }
            return;
        }
        let boundary = (key + 1).saturating_mul(MAPPING_UNIT);
        let (cur_min, cur_max, became_spilling) = {
            let bucket = self.get_or_insert_bucket(key);
            let was_spilling = !bucket.pages.is_empty() && bucket.max_end > boundary;
            if bucket.pages.is_empty() {
                bucket.min_start = page.address;
                bucket.max_end = end;
                bucket.uniform_address = (page.size == MAPPING_UNIT).then_some(page.address);
                bucket.neighbor_overlap = false;
            } else {
                bucket.min_start = bucket.min_start.min(page.address);
                bucket.max_end = bucket.max_end.max(end);
                if bucket.uniform_address != Some(page.address) || page.size != MAPPING_UNIT {
                    bucket.uniform_address = None;
                    if let Some((write_order, owner, _)) = bucket.latest_whole.take()
                        && write_order != 0
                    {
                        uncached_owners.push(owner);
                    }
                } else if bucket
                    .latest_whole
                    .is_some_and(|(write_order, _, _)| write_order == 0)
                {
                    bucket.latest_whole = None;
                }
            }
            bucket.pages.push(page);
            (
                bucket.min_start,
                bucket.max_end,
                !was_spilling && bucket.max_end > boundary,
            )
        };
        if became_spilling {
            self.spilling_buckets += 1;
        }
        let mut overlaps_neighbor = false;
        if self.spilling_buckets != 0
            && key > 0
            && let Some(prev) = self.bucket_mut(key - 1)
            && prev.max_end > cur_min
        {
            prev.neighbor_overlap = true;
            if let Some((write_order, owner, _)) = prev.latest_whole.take()
                && write_order != 0
            {
                uncached_owners.push(owner);
            }
            overlaps_neighbor = true;
        }
        if cur_max > boundary
            && let Some(next) = self.bucket_mut(key + 1)
            && next.min_start < cur_max
        {
            next.neighbor_overlap = true;
            if let Some((write_order, owner, _)) = next.latest_whole.take()
                && write_order != 0
            {
                uncached_owners.push(owner);
            }
            overlaps_neighbor = true;
        }
        if overlaps_neighbor && let Some(bucket) = self.bucket_mut(key) {
            bucket.neighbor_overlap = true;
            if let Some((write_order, owner, _)) = bucket.latest_whole.take()
                && write_order != 0
            {
                uncached_owners.push(owner);
            }
        }
    }
    fn flush_dirty_neighbors(&mut self, dirty_neighbors: &mut Vec<u64>) {
        if dirty_neighbors.is_empty() {
            return;
        }
        dirty_neighbors.sort_unstable();
        dirty_neighbors.dedup();
        for &key in dirty_neighbors.iter() {
            self.recompute_neighbor_overlap(key);
        }
        dirty_neighbors.clear();
    }
    fn recompute_neighbor_overlap(&mut self, key: u64) {
        let Some((min_start, max_end)) = self.bucket_ref(key).map(|b| (b.min_start, b.max_end))
        else {
            return;
        };
        let boundary = (key + 1).saturating_mul(MAPPING_UNIT);
        let overlap_prev = self.spilling_buckets != 0
            && key > 0
            && self
                .bucket_ref(key - 1)
                .is_some_and(|b| b.max_end > min_start);
        let overlap = overlap_prev
            || (max_end > boundary
                && self
                    .bucket_ref(key + 1)
                    .is_some_and(|b| b.min_start < max_end));
        if let Some(bucket) = self.bucket_mut(key) {
            bucket.neighbor_overlap = overlap;
        }
    }
    fn remove_page(&mut self, page: Page, dirty_neighbors: &mut Vec<u64>) {
        let key = page.address / MAPPING_UNIT;
        let boundary = (key + 1).saturating_mul(MAPPING_UNIT);
        let mut recompute_neighbors = false;
        let mut stopped_spilling = false;
        let ck = key >> CHUNK_SHIFT;
        let idx = (key as usize) & CHUNK_MASK;
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.chunks.entry(ck) {
            let chunk = entry.get_mut();
            let mut remove_bucket = false;
            if let Some(bucket) = chunk.buckets[idx].as_mut() {
                let was_spilling = bucket.max_end > boundary;
                let was_neighbor_overlap = bucket.neighbor_overlap;
                let mut i = 0;
                while i < bucket.pages.len() {
                    if (bucket.pages[i].image, bucket.pages[i].offset) == (page.image, page.offset)
                    {
                        bucket.pages.swap_remove(i);
                    } else {
                        i += 1;
                    }
                }
                if bucket.pages.is_empty() {
                    stopped_spilling = was_spilling;
                    recompute_neighbors = was_neighbor_overlap;
                    remove_bucket = true;
                } else {
                    if bucket.latest_whole.is_some_and(|(_, owner, owner_offset)| {
                        owner == page.image && owner_offset == page.offset
                    }) {
                        bucket.latest_whole = None;
                    }
                    if !bucket.pages.iter().any(|p| p.image == page.image) {
                        bucket
                            .active_writers
                            .retain(|active| active.image != page.image);
                    }
                    if bucket.uniform_address != Some(page.address) || page.size != MAPPING_UNIT {
                        let first = bucket.pages[0];
                        let mut min_start = first.address;
                        let mut max_end = first.address + first.size;
                        let mut uniform = (first.size == MAPPING_UNIT).then_some(first.address);
                        for &p in &bucket.pages[1..] {
                            min_start = min_start.min(p.address);
                            max_end = max_end.max(p.address + p.size);
                            if uniform != Some(p.address) || p.size != MAPPING_UNIT {
                                uniform = None;
                            }
                        }
                        if min_start != bucket.min_start || max_end != bucket.max_end {
                            stopped_spilling = was_spilling && max_end <= boundary;
                            bucket.min_start = min_start;
                            bucket.max_end = max_end;
                            recompute_neighbors = was_neighbor_overlap;
                        }
                        bucket.uniform_address = uniform;
                    }
                }
            }
            if remove_bucket {
                chunk.buckets[idx] = None;
                chunk.occupied &= !(1u64 << idx);
                if chunk.occupied == 0 {
                    entry.remove();
                }
            }
        }
        if stopped_spilling {
            self.spilling_buckets -= 1;
        }
        if recompute_neighbors {
            dirty_neighbors.push(key);
            if key > 0 {
                dirty_neighbors.push(key - 1);
            }
            dirty_neighbors.push(key + 1);
        }
    }
}
