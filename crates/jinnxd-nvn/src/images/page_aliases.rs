//! Ordered writes through different virtual reservations of the same physical pages.
use super::{
    Host, HostImage, HostImages,
    page_index::{ActiveWrite, Change, MappedImage, Page, PageBucket, PageIndex},
};
use crate::{image_table::Rebacking, pools::HostPools};
use jinnxd_gpu::{GuestImage, HostDriverError, ImagePageMapping, WrittenLoads};
use jinnxd_vulkan::driver::DriverRecorder;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::ops::Range;

/// The most disjoint ranges kept of a writer's pages written since a reader last read; more are
/// kept as the one range that covers them.
const WRITTEN_RANGES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PairKind {
    /// Shares physical bytes, but no copy or shared native tile keeps them equal.
    Overlap,
    /// A GPU copy keeps the pair equal.
    Copy,
    /// Both pages bind one native sparse tile.
    Tile,
}

#[derive(Default)]
struct Peer {
    /// Sorted by `(writer offset, reader offset)`; each pair appears at most once.
    entries: Vec<(u64, u64, PairKind)>,
    copy_count: u32,
    tile_count: u32,
}

impl Peer {
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn find(&self, pair: (u64, u64)) -> Result<usize, usize> {
        self.entries
            .binary_search_by_key(&pair, |&(from, to, _)| (from, to))
    }

    fn sort_and_dedup(&mut self) {
        self.entries
            .sort_unstable_by_key(|&(from, to, _)| (from, to));
        // Keep the existing (higher-priority) entry when a duplicate pair was pushed during remap.
        let mut write = 0usize;
        for read in 0..self.entries.len() {
            let entry = self.entries[read];
            if write > 0
                && (self.entries[write - 1].0, self.entries[write - 1].1) == (entry.0, entry.1)
            {
                // Preserve Tile > Copy > Overlap.
                let prev = self.entries[write - 1].2;
                let keep = match (prev, entry.2) {
                    (PairKind::Tile, _) | (_, PairKind::Tile) => PairKind::Tile,
                    (PairKind::Copy, _) | (_, PairKind::Copy) => PairKind::Copy,
                    _ => PairKind::Overlap,
                };
                self.entries[write - 1].2 = keep;
            } else {
                self.entries[write] = entry;
                write += 1;
            }
        }
        self.entries.truncate(write);
        self.recount();
    }

    fn recount(&mut self) {
        let mut copies = 0u32;
        let mut tiles = 0u32;
        for &(_, _, kind) in &self.entries {
            match kind {
                PairKind::Overlap => {}
                PairKind::Copy => copies += 1,
                PairKind::Tile => tiles += 1,
            }
        }
        self.copy_count = copies;
        self.tile_count = tiles;
    }

    fn remove_batch(&mut self, removed: &mut [(u64, u64)]) {
        if removed.is_empty() || self.entries.is_empty() {
            return;
        }
        removed.sort_unstable();
        let mut r = 0usize;
        self.entries.retain(|&(from, to, _)| {
            let key = (from, to);
            while r < removed.len() && removed[r] < key {
                r += 1;
            }
            !(r < removed.len() && removed[r] == key)
        });
        self.recount();
    }

    /// Appends `entries` (all `Overlap` or `Copy`, with `copy_count` copies) to this link. When
    /// the link is empty and `entries` is already strictly sorted by `(from, to)`, moves the
    /// vector in place without sorting or deduplicating.
    fn extend_entries(&mut self, entries: Vec<(u64, u64, PairKind)>, copy_count: u32) {
        if self.entries.is_empty()
            && entries
                .windows(2)
                .all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1))
        {
            self.entries = entries;
            self.copy_count = copy_count;
            self.tile_count = 0;
            return;
        }
        self.entries.extend(entries);
        self.sort_and_dedup();
    }

    fn mark_tile(&mut self, pair: (u64, u64)) {
        if let Ok(pos) = self.find(pair)
            && self.entries[pos].2 != PairKind::Tile
        {
            if self.entries[pos].2 == PairKind::Copy {
                self.copy_count -= 1;
            }
            self.entries[pos].2 = PairKind::Tile;
            self.tile_count += 1;
        }
    }

    fn has_non_tile(&self, pair: (u64, u64)) -> bool {
        self.find(pair)
            .is_ok_and(|pos| self.entries[pos].2 != PairKind::Tile)
    }

    fn has_copy(&self, pair: (u64, u64)) -> bool {
        self.copy_count != 0
            && self
                .find(pair)
                .is_ok_and(|pos| self.entries[pos].2 == PairKind::Copy)
    }

    fn has_non_overlap(&self, pair: (u64, u64)) -> bool {
        (self.copy_count != 0 || self.tile_count != 0)
            && self
                .find(pair)
                .is_ok_and(|pos| self.entries[pos].2 != PairKind::Overlap)
    }

    fn slice_has_non_overlap(&self, pages: &Range<u64>) -> bool {
        (self.copy_count != 0 || self.tile_count != 0)
            && self
                .slice_in(pages)
                .iter()
                .any(|&(_, _, kind)| kind != PairKind::Overlap)
    }

    #[inline]
    fn slice_in(&self, pages: &Range<u64>) -> &[(u64, u64, PairKind)] {
        if self.entries.is_empty() || pages.start >= pages.end {
            return &[];
        }
        let start = self
            .entries
            .partition_point(|&(from, _, _)| from < pages.start);
        let end = start + self.entries[start..].partition_point(|&(from, _, _)| from < pages.end);
        &self.entries[start..end]
    }
}

/// A writer's page offsets written since a reader last read, sorted and disjoint: the read visits
/// only the pairs whose writer page lies in them.
#[derive(Default)]
pub(super) struct WrittenPages {
    pages: SmallVec<[Range<u64>; 2]>,
    /// The order of the oldest write the pages hold; zero for pages a remapping added.
    first_order: u64,
}
impl WrittenPages {
    fn since(first_order: u64) -> Self {
        Self {
            pages: SmallVec::new(),
            first_order,
        }
    }
    fn add(&mut self, pages: Range<u64>) {
        let written = &mut self.pages;
        let first = written.partition_point(|range| range.end < pages.start);
        let last = written.partition_point(|range| range.start <= pages.end);
        let merged = match first < last {
            true => written[first].start.min(pages.start)..written[last - 1].end.max(pages.end),
            false => pages,
        };
        written.drain(first..last);
        written.insert(first, merged);
        if written.len() > WRITTEN_RANGES {
            let covering = written[0].start..written[written.len() - 1].end;
            written.clear();
            written.push(covering);
        }
    }
}

/// Each image's links by image index, empty for an image with none. A link maps the peer
/// image's index to the pairs; links are sparse among images, so each is a map.
type Links = Vec<FxHashMap<u32, Peer>>;

/// Batched `(writer_offset, reader_offset)` removals grouped by `(from_image, to_image)`.
type PendingRemoves = FxHashMap<(u32, u32), SmallVec<[(u64, u64); 8]>>;

/// One pending writeback of departing pages: `(order, image, page_offset, physical_span)`.
type PendingStore = (u64, u32, u64, Range<u64>);

/// The links of image `id`, empty when it has none.
fn peers(links: &Links, id: u32) -> Option<&FxHashMap<u32, Peer>> {
    links.get(id as usize).filter(|peers| !peers.is_empty())
}

/// The link from image `from` to image `to`, which the caller knows exists.
fn link_mut(links: &mut Links, from: u32, to: u32) -> &mut Peer {
    links[from as usize]
        .get_mut(&to)
        .expect("a linked pair is linked both ways")
}

/// Per-image bitset recording which mapped page slots belong to CPU-mappable physical pools.
#[derive(Default)]
struct CpuPages {
    lead: u64,
    count: u32,
    bits: SmallVec<[u64; 1]>,
}

impl CpuPages {
    #[inline]
    fn is_slot_mappable(&self, slot: usize) -> bool {
        self.count != 0
            && self
                .bits
                .get(slot / 64)
                .is_some_and(|word| (word & (1u64 << (slot % 64))) != 0)
    }

    #[inline]
    fn is_offset_mappable(&self, offset: u64) -> bool {
        if self.count == 0 {
            return false;
        }
        let slot = ((self.lead + offset) / crate::virtual_pools::MAPPING_UNIT) as usize;
        self.is_slot_mappable(slot)
    }

    fn set(&mut self, slot: usize, cpu_mappable: bool) {
        let word = slot / 64;
        let mask = 1u64 << (slot % 64);
        if cpu_mappable {
            if self.bits.len() <= word {
                self.bits.resize(word + 1, 0);
            }
            if self.bits[word] & mask == 0 {
                self.bits[word] |= mask;
                self.count += 1;
            }
        } else if let Some(bits) = self.bits.get_mut(word)
            && *bits & mask != 0
        {
            *bits &= !mask;
            self.count -= 1;
        }
    }

    fn clear(&mut self) {
        self.lead = 0;
        self.count = 0;
        self.bits.clear();
    }
}

/// The physical pages that live mappings of virtual images share, and the order of the writes
/// through each image, so that a read through one image sees the newer writes through another.
#[derive(Default)]
pub(super) struct PageAliases {
    /// The alias record of each image with mapped pages, by image index.
    images: Vec<Option<MappedImage>>,
    /// Which mapped page slots of each image reside on CPU-mappable physical memory.
    cpu_mappable: Vec<CpuPages>,
    physical: PageIndex,
    links: Links,
    /// The order of the newest write through any mapped image; each write takes the next one.
    order: u64,
    /// The images that lack texels, which they take before their next read: those of a write
    /// through a linked image, or of a buffer write to a surface's storage.
    stale: FxHashSet<u32>,
    /// Counts the changes of `stale` that added an image, so a cached binding knows when to
    /// test its images again.
    stale_generation: u64,
    /// Active render target surfaces written in the current render pass; heap-wide alias copies
    /// defer copying the writes of the pass from these writers until the pass ends or a barrier
    /// runs.
    active_writers: SmallVec<[u32; 9]>,
    /// The order of the last write before the current render pass.
    pass_start_order: u64,
    /// True when `sample_heap_aliases` deferred a stale reader whose writer is in
    /// `active_writers`, so `flush_active_render_targets` must bump `stale_generation`.
    deferred_active_skip: bool,
    /// Event-driven FIFO of paged images whose written pages were overwritten by an incompatible
    /// writer, avoiding full-table eviction scans.
    superseded_queue: std::collections::VecDeque<u32>,
    /// Reusable buffer of `(offset, address, size)` pages touched by a `written` call.
    written_scratch: Vec<(u64, u64, u64)>,
    readers: Vec<u32>,
    copies: Vec<PendingCopy>,
    /// Buffers `PageAliases::remap` reuses.
    remap_batches: Vec<PeerBatch>,
    remap_peer_slots: FxHashMap<u32, usize>,
    remap_pending_removes: PendingRemoves,
    /// Buffers `save_departing_pages` and `begin_buffer_page_loads` reuse.
    departing_pages: Vec<Page>,
    save_stores: Vec<PendingStore>,
    save_superseded: Vec<(u32, u64)>,
    save_readers: FxHashSet<u32>,
    save_spans: Vec<(u64, Range<u64>)>,
}

/// Resolves the effective write order of a `PageBucket::latest_whole` entry, substituting the
/// owning image's `whole_owner_order` when it currently holds fast whole-image ownership.
#[inline]
fn effective_latest_whole(
    entry: (u64, u32, u64),
    images: &[Option<MappedImage>],
) -> (u64, u32, u64) {
    if entry.0 != 0
        && let Some(img) = images.get(entry.1 as usize).and_then(Option::as_ref)
        && img.whole_owner
    {
        return (img.whole_owner_order, entry.1, entry.2);
    }
    entry
}

struct PendingCopy {
    order: u64,
    writer: u32,
    from: u64,
    to: u64,
    bytes: Range<u64>,
}

type Spans = SmallVec<[Range<u64>; 2]>;

fn subtract(spans: &mut Spans, blocked: Range<u64>) {
    let mut remainder = Spans::new();
    for span in spans.drain(..) {
        let left = span.start..span.end.min(blocked.start);
        let right = span.start.max(blocked.end)..span.end;
        remainder.extend([left, right].into_iter().filter(|part| !part.is_empty()));
    }
    *spans = remainder;
}

/// Outcome of `PageAliases::remap`: live written peer spans for newly linked copyable pairs, and
/// sparse-tile pair candidates when the remapped image supports sparse tile sharing.
struct RemapResult {
    written_peers: SmallVec<[(u32, Range<u64>); 4]>,
    sparse_added: FxHashMap<u32, Vec<(u64, u64)>>,
}

impl PageAliases {
    pub(super) fn image(&self, id: u32) -> Option<&MappedImage> {
        self.images.get(id as usize).and_then(Option::as_ref)
    }

    /// The record of `id`, an image with mapped pages.
    fn mapped(&self, id: u32) -> &MappedImage {
        self.image(id).expect("a linked image is mapped")
    }

    fn set_latest_whole_page(
        &mut self,
        key: u64,
        entry: (u64, u32, u64),
    ) -> Option<(u64, u32, u64)> {
        let prev = self
            .physical
            .bucket_mut(key)
            .and_then(|bucket| bucket.latest_whole.replace(entry));
        let prev_owner = prev.and_then(|(write_order, img, _)| (write_order != 0).then_some(img));
        let new_owner = (entry.0 != 0).then_some(entry.1);
        if prev_owner != new_owner {
            if let Some(new_id) = new_owner
                && let Some(img) = self
                    .images
                    .get_mut(new_id as usize)
                    .and_then(Option::as_mut)
            {
                img.live_whole_pages += 1;
            }
            if let Some(old_id) = prev_owner {
                self.flush_whole_owner(old_id);
                if let Some(old_image) = self
                    .images
                    .get_mut(old_id as usize)
                    .and_then(Option::as_mut)
                {
                    old_image.live_whole_pages = old_image.live_whole_pages.saturating_sub(1);
                }
            }
        }
        prev
    }

    fn remove_latest_whole_page(&mut self, key: u64, mark_uncached: bool) {
        if let Some((write_order, old_id, _)) = self
            .physical
            .bucket_mut(key)
            .and_then(|bucket| bucket.latest_whole.take())
            && write_order != 0
        {
            self.flush_whole_owner(old_id);
            if let Some(old_image) = self
                .images
                .get_mut(old_id as usize)
                .and_then(Option::as_mut)
            {
                old_image.live_whole_pages = old_image.live_whole_pages.saturating_sub(1);
                if mark_uncached {
                    old_image.maybe_uncached_writes = true;
                }
            }
        }
    }

    fn mark_superseded(&mut self, id: u32) {
        let Some(img) = self.images.get_mut(id as usize).and_then(Option::as_mut) else {
            return;
        };
        img.superseded = true;
        if !img.queued_superseded {
            img.queued_superseded = true;
            self.superseded_queue.push_back(id);
        }
    }

    pub(super) fn superseded_len(&self) -> usize {
        self.superseded_queue.len()
    }

    pub(super) fn pop_superseded(&mut self) -> Option<u32> {
        let id = self.superseded_queue.pop_front()?;
        if let Some(img) = self.images.get_mut(id as usize).and_then(Option::as_mut) {
            img.queued_superseded = false;
        }
        Some(id)
    }

    pub(super) fn requeue_superseded(&mut self, id: u32) {
        if let Some(img) = self.images.get_mut(id as usize).and_then(Option::as_mut)
            && img.superseded
            && !img.queued_superseded
        {
            img.queued_superseded = true;
            self.superseded_queue.push_back(id);
        }
    }

    pub(super) fn is_superseded(&self, id: u32) -> bool {
        self.image(id).is_some_and(|img| img.superseded)
    }

    pub(super) fn has_no_recorded_live_writes(&self, id: u32) -> bool {
        self.image(id)
            .is_none_or(|img| !img.maybe_uncached_writes && img.live_whole_pages == 0)
    }

    /// Image `id` lacks texels its storage holds.
    pub(super) fn mark_stale_unloaded(&mut self, id: u32) {
        if self.stale.insert(id) {
            self.stale_generation += 1;
        }
    }

    /// Image `id` holds every write it lacked.
    pub(super) fn loaded(&mut self, id: u32) {
        self.stale.remove(&id);
    }

    pub(super) fn clear_stale_after_full_write(&mut self, id: u32, order: u64) {
        if let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) {
            image.written.clear();
            image.read_through = order;
        }
        self.stale.remove(&id);
    }

    fn flush_whole_owner(&mut self, id: u32) {
        let unit = crate::virtual_pools::MAPPING_UNIT;
        if let Some(img) = self.images.get_mut(id as usize).and_then(Option::as_mut)
            && img.whole_owner
        {
            img.whole_owner = false;
            let order = img.whole_owner_order;
            let mut cur_chunk_key = u64::MAX;
            let mut cur_chunk = None;
            for (offset, (address, size)) in img.iter_pages() {
                if size == unit {
                    let key = address / unit;
                    let ck = PageIndex::chunk_key(key);
                    if ck != cur_chunk_key {
                        cur_chunk_key = ck;
                        cur_chunk = self.physical.chunk_mut(ck);
                    }
                    if let Some(chunk) = cur_chunk.as_deref_mut()
                        && let Some(bucket) = chunk.bucket_mut(key)
                        && let Some(entry) = bucket.latest_whole.as_mut()
                        && entry.1 == id
                        && entry.2 == offset
                    {
                        entry.0 = order;
                    }
                }
            }
        }
    }

    /// Applies `changes` to image `id`'s pages, an image of `size` bytes at virtual address
    /// `address`, and links its pages to the compatible pages they share.
    ///
    /// The result's `written_peers` are, per newly linked peer, the span of the peer's pages
    /// whose copyable pairs already hold a live GPU write. With `collect_sparse`, its
    /// `sparse_added` are the `(peer_offset, id_offset)` pairs per peer that may share sparse
    /// tiles.
    fn remap(
        &mut self,
        id: u32,
        address: u64,
        size: u64,
        changes: &[ImagePageMapping],
        host_images: &[Option<HostImage>],
        collect_sparse: bool,
    ) -> RemapResult {
        self.flush_whole_owner(id);
        let target = aliased(host_images, id);
        let unit = crate::virtual_pools::MAPPING_UNIT;
        self.update_cpu_mappable(id, address, size, changes);
        let mut batches = std::mem::take(&mut self.remap_batches);
        batches.clear();
        let mut peer_slots = std::mem::take(&mut self.remap_peer_slots);
        peer_slots.clear();
        let mut pending_removes = std::mem::take(&mut self.remap_pending_removes);
        pending_removes.clear();
        let mut touched_peers: SmallVec<[u32; 8]> = SmallVec::new();
        if self.images.len() <= id as usize {
            self.images.resize_with(id as usize + 1, || None);
        }
        let image = self.images[id as usize].get_or_insert_with(|| MappedImage::new(address, size));
        let existing_links = &self.links;
        let cpu_mappable = &self.cpu_mappable;
        let mut uncached_owners: SmallVec<[u32; 4]> = SmallVec::new();
        let mut removed_self_whole: u32 = 0;
        self.physical.remap(
            id,
            image,
            changes.iter().copied(),
            |change, page, index, _uncached_owners| {
                let key = page.address / unit;
                let isolated_whole = index
                    .bucket_ref(key)
                    .is_some_and(|bucket| bucket.is_isolated_whole(page.address, page.size));
                if matches!(change, Change::Remove)
                    && let Some(bucket) = index.bucket_mut(key)
                    && let Some((write_order, owner, owner_offset)) = bucket.latest_whole
                    && owner == id
                    && owner_offset == page.offset
                {
                    bucket.latest_whole = None;
                    if write_order != 0 {
                        removed_self_whole += 1;
                    }
                }
                let mut handle_peer = |peer: Page| {
                    if (peer.image, peer.offset) == (page.image, page.offset) {
                        return;
                    }
                    match change {
                        Change::Add => record_remap_add(
                            (id, target, collect_sparse),
                            (page, peer),
                            host_images,
                            cpu_mappable,
                            &mut peer_slots,
                            &mut touched_peers,
                            &mut batches,
                        ),
                        Change::Remove => {
                            if !existing_links
                                .get(page.image as usize)
                                .is_some_and(|m| m.contains_key(&peer.image))
                            {
                                return;
                            }
                            for (from, to) in [(page, peer), (peer, page)] {
                                let pair = (from.offset, to.offset);
                                pending_removes
                                    .entry((from.image, to.image))
                                    .or_default()
                                    .push(pair);
                            }
                        }
                    }
                };
                if isolated_whole {
                    for &peer in index.bucket(key) {
                        handle_peer(peer);
                    }
                } else {
                    index.for_each_overlapping(page.address..page.address + page.size, |peer| {
                        handle_peer(peer);
                        true
                    });
                }
            },
            &mut uncached_owners,
        );
        // Removals apply first: a later change in the same batch may add the same pair again.
        self.apply_pending_removes(&mut pending_removes);
        let result = self.link_batches(id, &mut batches, collect_sparse);
        self.remap_batches = batches;
        self.remap_peer_slots = peer_slots;
        self.remap_pending_removes = pending_removes;
        if self.images[id as usize]
            .as_ref()
            .is_some_and(MappedImage::is_empty)
        {
            self.images[id as usize] = None;
            self.cpu_mappable[id as usize].clear();
            self.stale.remove(&id);
        }
        self.flush_remapped_owners(id, removed_self_whole, touched_peers, uncached_owners);
        self.stale
            .reserve(self.images.len().saturating_sub(self.stale.len()));
        result
    }

    /// Updates the per-slot CPU-mappable page bitmap for `id` across `changes`.
    fn update_cpu_mappable(
        &mut self,
        id: u32,
        address: u64,
        size: u64,
        changes: &[ImagePageMapping],
    ) {
        let unit = crate::virtual_pools::MAPPING_UNIT;
        if self.cpu_mappable.len() <= id as usize {
            self.cpu_mappable
                .resize_with(id as usize + 1, CpuPages::default);
        }
        if self.cpu_mappable[id as usize].count == 0
            && !changes
                .iter()
                .any(|m| m.address.is_some() && m.cpu_mappable)
        {
            return;
        }
        let lead = address % unit;
        let cpu_pages = &mut self.cpu_mappable[id as usize];
        cpu_pages.lead = lead;
        for &m in changes {
            let mut offset = m.offset;
            let end = (offset + m.size).min(size);
            let cpu = m.address.is_some() && m.cpu_mappable;
            while offset < end {
                let slot = ((lead + offset) / unit) as usize;
                cpu_pages.set(slot, cpu);
                let step = (unit - (address + offset) % unit).min(end - offset);
                offset += step;
            }
        }
    }

    /// Removes the batched pairs of the pages a remapping removed.
    fn apply_pending_removes(&mut self, pending_removes: &mut PendingRemoves) {
        for (&(from, to), pairs) in pending_removes.iter_mut() {
            if let Some(peers_map) = self.links.get_mut(from as usize)
                && let Some(peer) = peers_map.get_mut(&to)
            {
                peer.remove_batch(pairs.as_mut_slice());
                if peer.is_empty() {
                    peers_map.remove(&to);
                }
            }
        }
        pending_removes.clear();
    }

    /// Links image `id` with the peers of `batches`, and returns what `remap` returns of them.
    fn link_batches(
        &mut self,
        id: u32,
        batches: &mut Vec<PeerBatch>,
        collect_sparse: bool,
    ) -> RemapResult {
        let mut written_peers: SmallVec<[(u32, Range<u64>); 4]> = SmallVec::new();
        let mut sparse_added: FxHashMap<u32, Vec<(u64, u64)>> = FxHashMap::default();
        if !batches.is_empty() && self.links.len() <= id as usize {
            self.links.resize_with(id as usize + 1, FxHashMap::default);
        }
        for batch in batches.drain(..) {
            if batch.forward.is_empty() {
                continue;
            }
            let peer_id = batch.peer;
            if batch.min_written <= batch.max_written {
                written_peers.push((
                    peer_id,
                    batch.min_written..batch.max_written.saturating_add(1),
                ));
            }
            if collect_sparse {
                let pairs = sparse_added.entry(peer_id).or_default();
                pairs.extend(batch.reverse.iter().map(|&(from, to, _)| (from, to)));
            }
            if peer_id == id {
                let link = self.links[id as usize].entry(id).or_default();
                link.entries.extend(batch.forward);
                link.entries.extend(batch.reverse);
                link.sort_and_dedup();
            } else {
                if self.links.len() <= peer_id as usize {
                    self.links
                        .resize_with(peer_id as usize + 1, FxHashMap::default);
                }
                self.links[id as usize]
                    .entry(peer_id)
                    .or_default()
                    .extend_entries(batch.forward, batch.copy_count);
                self.links[peer_id as usize]
                    .entry(id)
                    .or_default()
                    .extend_entries(batch.reverse, batch.copy_count);
            }
        }
        if collect_sparse && !sparse_added.is_empty() {
            let links = &self.links;
            sparse_added.retain(|&peer, pairs| {
                let linked = peers(links, peer).and_then(|peers| peers.get(&id));
                pairs.sort_unstable();
                pairs.dedup();
                pairs.retain(|&pair| linked.is_some_and(|link| link.has_non_tile(pair)));
                !pairs.is_empty()
            });
        }
        RemapResult {
            written_peers,
            sparse_added,
        }
    }

    /// Flushes the whole owners a remapping of image `id` touched, and the owners whose whole
    /// pages it removed.
    fn flush_remapped_owners(
        &mut self,
        id: u32,
        removed_self_whole: u32,
        touched_peers: SmallVec<[u32; 8]>,
        uncached_owners: SmallVec<[u32; 4]>,
    ) {
        if removed_self_whole != 0 {
            self.flush_whole_owner(id);
            if let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut) {
                image.live_whole_pages = image.live_whole_pages.saturating_sub(removed_self_whole);
            }
        }
        for peer_id in touched_peers {
            self.flush_whole_owner(peer_id);
        }
        for owner in uncached_owners {
            self.flush_whole_owner(owner);
            if let Some(owner_image) = self.images.get_mut(owner as usize).and_then(Option::as_mut)
            {
                owner_image.live_whole_pages = owner_image.live_whole_pages.saturating_sub(1);
                owner_image.maybe_uncached_writes = true;
            }
        }
    }

    /// Prunes non-CPU-mappable `Overlap` pairs between `id` and `peer` after sparse tile
    /// sharing resolved eligible tiles, removing empty link entries in both directions.
    fn prune_non_cpu_overlaps(&mut self, id: u32, peer: u32) {
        let cpu_id = &self.cpu_mappable[id as usize];
        let cpu_peer = &self.cpu_mappable[peer as usize];
        for (a, b, cpu_a, cpu_b) in [(id, peer, cpu_id, cpu_peer), (peer, id, cpu_peer, cpu_id)] {
            if let Some(peers_map) = self.links.get_mut(a as usize)
                && let Some(link) = peers_map.get_mut(&b)
            {
                let before = link.entries.len();
                link.entries.retain(|&(from, to, kind)| {
                    kind != PairKind::Overlap
                        || (cpu_a.is_offset_mappable(from) && cpu_b.is_offset_mappable(to))
                });
                if link.entries.len() != before {
                    if link.entries.is_empty() {
                        peers_map.remove(&b);
                    } else {
                        link.recount();
                    }
                }
            }
            if a == b {
                break;
            }
        }
    }

    /// Forgets image `id`'s mapped pages and their links.
    pub(super) fn remove(&mut self, id: u32) {
        self.stale.remove(&id);
        if let Some(cpu) = self.cpu_mappable.get_mut(id as usize) {
            cpu.clear();
        }
        if let Some(image) = self.images.get_mut(id as usize).and_then(Option::take) {
            if let Some(peers) = self.links.get_mut(id as usize).map(std::mem::take) {
                for peer in peers.into_keys() {
                    if let Some(back) = self.links.get_mut(peer as usize) {
                        back.remove(&id);
                    }
                }
            }
            self.physical.remove_pages(id, image);
        }
    }

    fn mark_peers_stale(&mut self, id: u32, pages: Range<u64>) -> bool {
        let Some(peers) = peers(&self.links, id) else {
            return false;
        };
        let order = self.order;
        let mut overlaps = false;
        let mut invalidated = false;
        for (&reader, peer) in peers {
            if peer.copy_count == 0 && peer.tile_count == 0 {
                continue;
            }
            let slice = peer.slice_in(&pages);
            if slice.is_empty() {
                continue;
            }
            overlaps = true;
            let stale = slice.iter().any(|&(_, _, kind)| kind != PairKind::Overlap);
            if stale {
                let image = self.images[reader as usize]
                    .as_mut()
                    .expect("a linked image is mapped");
                image
                    .written
                    .entry(id)
                    .or_insert_with(|| WrittenPages::since(order))
                    .add(pages.clone());
                invalidated |= self.stale.insert(reader);
            }
        }
        self.stale_generation += u64::from(invalidated);
        overlaps
    }

    /// Records a write through image `id` to its page offsets `pages`, and marks stale each
    /// linked image that must copy the write before it reads. Returns the write's order, and
    /// whether the write reaches a page another image names.
    pub(super) fn written(&mut self, id: u32, pages: Range<u64>) -> (u64, bool) {
        self.order += 1;
        let order = self.order;
        if let Some(image) = self.images.get_mut(id as usize).and_then(Option::as_mut)
            && image.whole_owner
            && pages.start == 0
            && pages.end >= image.size
        {
            image.whole_owner_order = order;
            let overlaps = image.whole_owner_overlaps;
            let peer_overlaps = self.mark_peers_stale(id, pages);
            return (order, overlaps || peer_overlaps);
        }
        if self
            .images
            .get(id as usize)
            .and_then(Option::as_ref)
            .is_some_and(|img| img.whole_owner)
        {
            self.flush_whole_owner(id);
        }
        let Self {
            images,
            cpu_mappable,
            physical,
            links,
            written_scratch,
            ..
        } = self;
        let mut scratch = std::mem::take(written_scratch);
        scratch.clear();
        let mut full_cover = false;
        if let Some(image) = images.get_mut(id as usize).and_then(Option::as_mut) {
            image.superseded = false;
            full_cover = pages.start == 0 && pages.end >= image.size && image.mapped_count() > 0;
            scratch.extend(
                image
                    .range_pages(pages.clone())
                    .map(|(offset, (address, size))| (offset, address, size)),
            );
        }
        let id_links = peers(links, id);
        let id_cpu = cpu_mappable.get(id as usize);
        let mut effects = WriteEffects {
            all_whole: full_cover && !scratch.is_empty(),
            ..WriteEffects::default()
        };
        let unit = crate::virtual_pools::MAPPING_UNIT;
        let mut i = 0;
        while i < scratch.len() {
            let (offset, address, size) = scratch[i];
            let key = address / unit;
            let ck = PageIndex::chunk_key(key);
            if let Some(chunk) = physical.chunk_mut(ck) {
                while i < scratch.len() {
                    let (offset, address, size) = scratch[i];
                    let key = address / unit;
                    if PageIndex::chunk_key(key) != ck {
                        break;
                    }
                    if let Some(bucket) = chunk.bucket_mut(key)
                        && bucket.is_isolated_whole(address, size)
                    {
                        let page_cpu = id_cpu.is_some_and(|c| c.is_offset_mappable(offset));
                        whole_page_written(
                            bucket,
                            (id, order, offset),
                            address,
                            page_cpu,
                            id_links,
                            &mut effects,
                        );
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i < scratch.len() {
                    let (offset, address, size) = scratch[i];
                    if PageIndex::chunk_key(address / unit) == ck {
                        partial_page_written(
                            physical,
                            images,
                            (id, offset),
                            address..address + size,
                            id_links,
                            &mut effects,
                        );
                        i += 1;
                    }
                }
            } else {
                partial_page_written(
                    physical,
                    images,
                    (id, offset),
                    address..address + size,
                    id_links,
                    &mut effects,
                );
                i += 1;
            }
        }
        *written_scratch = scratch;
        self.apply_write_effects(id, order, pages, effects)
    }

    /// Applies what a write through image `id` at `order` to its page offsets `pages` did to
    /// the other images and to `id`'s whole-page ownership; returns the write's order and
    /// whether it reaches a page another image names.
    fn apply_write_effects(
        &mut self,
        id: u32,
        order: u64,
        pages: Range<u64>,
        effects: WriteEffects,
    ) -> (u64, bool) {
        let WriteEffects {
            mut overlaps,
            superseded_ids,
            maybe_uncached,
            all_whole,
            gained_whole,
            lost_whole,
            flush_owners,
        } = effects;
        for old_id in flush_owners {
            self.flush_whole_owner(old_id);
        }
        for old_id in lost_whole {
            if let Some(old_image) = self
                .images
                .get_mut(old_id as usize)
                .and_then(Option::as_mut)
            {
                old_image.live_whole_pages = old_image.live_whole_pages.saturating_sub(1);
            }
        }
        for old_id in superseded_ids {
            self.mark_superseded(old_id);
            let dead_peers: SmallVec<[u32; 4]> = peers(&self.links, old_id)
                .into_iter()
                .flat_map(|m| m.keys().copied())
                .filter(|&peer_id| {
                    peer_id != id
                        && self
                            .image(peer_id)
                            .is_some_and(|img| img.live_whole_pages == 0)
                })
                .collect();
            for peer_id in dead_peers {
                self.mark_superseded(peer_id);
            }
        }
        let peer_overlaps = self.mark_peers_stale(id, pages);
        overlaps |= peer_overlaps;
        if let Some(img) = self.images.get_mut(id as usize).and_then(Option::as_mut) {
            img.live_whole_pages += gained_whole;
            if maybe_uncached {
                img.maybe_uncached_writes = true;
            }
            if all_whole {
                img.whole_owner = true;
                img.whole_owner_overlaps = overlaps;
                img.whole_owner_order = order;
            } else {
                img.whole_owner = false;
            }
        }
        (self.order, overlaps)
    }
}

/// What one write's pages did to other images, gathered over its pages and applied once.
#[derive(Default)]
struct WriteEffects {
    /// The write reaches a page another image names.
    overlaps: bool,
    /// Unlinked images whose writes the write overwrote.
    superseded_ids: SmallVec<[u32; 8]>,
    /// The write covered part of a page.
    maybe_uncached: bool,
    /// The write covered every mapped page of the image whole.
    all_whole: bool,
    /// The whole pages the writer took over.
    gained_whole: u32,
    /// The images that lost the newest whole write of a page, once per page.
    lost_whole: SmallVec<[u32; 8]>,
    /// The whole owners to flush.
    flush_owners: SmallVec<[u32; 4]>,
}

/// Records a write through image `id` at `order` to the isolated whole page at `offset`, which
/// `bucket` holds at `address`.
fn whole_page_written(
    bucket: &mut PageBucket,
    (id, order, offset): (u32, u64, u64),
    address: u64,
    page_cpu: bool,
    id_links: Option<&FxHashMap<u32, Peer>>,
    effects: &mut WriteEffects,
) {
    let unit = crate::virtual_pools::MAPPING_UNIT;
    let key = address / unit;
    let linked_here = |other: u32, other_offset: Option<u64>| {
        let Some(peer) = id_links.and_then(|m| m.get(&other)) else {
            return false;
        };
        if page_cpu {
            return true;
        }
        match other_offset {
            Some(to) => peer.has_non_overlap((offset, to)),
            None => peer.slice_has_non_overlap(&(offset..offset + 1)),
        }
    };
    if let Some(entry) = bucket.latest_whole.as_mut() {
        let prev_owner = (entry.0 != 0).then_some((entry.1, entry.2));
        if prev_owner.map(|(owner, _)| owner) != Some(id) {
            effects.gained_whole += 1;
            if let Some((old_id, old_offset)) = prev_owner {
                effects.lost_whole.push(old_id);
                if !effects.flush_owners.contains(&old_id) {
                    effects.flush_owners.push(old_id);
                }
                if !linked_here(old_id, Some(old_offset))
                    && !effects.superseded_ids.contains(&old_id)
                {
                    effects.superseded_ids.push(old_id);
                }
            }
        }
        *entry = (order, id, offset);
    } else {
        bucket.latest_whole = Some((order, id, offset));
        effects.gained_whole += 1;
    }
    if bucket.pages.len() > 1 {
        effects.overlaps = true;
    }
    let rel_start = (address - key * unit) as u32;
    let rel_end = rel_start + unit as u32;
    let full = ActiveWrite {
        image: id,
        start: rel_start,
        end: rel_end,
    };
    if bucket.active_writers.len() != 1
        || bucket.active_writers[0].image != id
        || bucket.active_writers[0].start != rel_start
        || bucket.active_writers[0].end != rel_end
    {
        let mut has_self = false;
        let mut i = 0;
        while i < bucket.active_writers.len() {
            let active = &mut bucket.active_writers[i];
            if active.image == id {
                if !has_self {
                    active.start = rel_start;
                    active.end = rel_end;
                    has_self = true;
                    i += 1;
                } else {
                    bucket.active_writers.swap_remove(i);
                }
            } else if linked_here(active.image, None) {
                i += 1;
            } else {
                let other = active.image;
                bucket.active_writers.swap_remove(i);
                if !effects.superseded_ids.contains(&other) {
                    effects.superseded_ids.push(other);
                }
            }
        }
        if !has_self {
            bucket.active_writers.push(full);
        }
    }
}

/// Records a write through image `id` to the page at `offset`, which maps the physical bytes
/// `bytes` that other pages may share in part.
fn partial_page_written(
    physical: &mut PageIndex,
    images: &mut [Option<MappedImage>],
    (id, offset): (u32, u64),
    bytes: Range<u64>,
    id_links: Option<&FxHashMap<u32, Peer>>,
    effects: &mut WriteEffects,
) {
    let unit = crate::virtual_pools::MAPPING_UNIT;
    let (address, end) = (bytes.start, bytes.end);
    effects.maybe_uncached = true;
    effects.all_whole = false;
    let first_key = (address / unit).saturating_sub(1);
    let last_key = (end - 1) / unit;
    for bucket_key in first_key..=last_key {
        if let Some(bucket) = physical.bucket_mut(bucket_key) {
            if bucket.max_end <= address || bucket.min_start >= end {
                continue;
            }
            if let Some((old_order, old_id, _)) = bucket.latest_whole.take()
                && old_order != 0
            {
                effects.lost_whole.push(old_id);
                if !effects.flush_owners.contains(&old_id) {
                    effects.flush_owners.push(old_id);
                }
                if let Some(old_image) = images.get_mut(old_id as usize).and_then(Option::as_mut) {
                    old_image.maybe_uncached_writes = true;
                }
            }
            if !effects.overlaps
                && bucket.pages.len() > 1
                && bucket.pages.iter().any(|p| {
                    (p.image, p.offset) != (id, offset)
                        && p.address < end
                        && address < p.address + p.size
                })
            {
                effects.overlaps = true;
            }
            let base = bucket_key * unit;
            let rel_start = address.saturating_sub(base).min(2 * unit) as u32;
            let rel_end = end.min(base + 2 * unit).saturating_sub(base) as u32;
            if rel_start >= rel_end {
                continue;
            }
            let mut has_self = false;
            let mut i = 0;
            while i < bucket.active_writers.len() {
                let active = &mut bucket.active_writers[i];
                if active.image == id {
                    active.start = active.start.min(rel_start);
                    active.end = active.end.max(rel_end);
                    has_self = true;
                    i += 1;
                } else if active.start < rel_end && rel_start < active.end {
                    let other = active.image;
                    if id_links.is_some_and(|m| m.contains_key(&other)) {
                        i += 1;
                    } else {
                        bucket.active_writers.swap_remove(i);
                        if !effects.superseded_ids.contains(&other) {
                            effects.superseded_ids.push(other);
                        }
                    }
                } else {
                    i += 1;
                }
            }
            if !has_self {
                bucket.active_writers.push(ActiveWrite {
                    image: id,
                    start: rel_start,
                    end: rel_end,
                });
            }
        }
    }
}

/// The window over which pairs with the same layer-local delta give the same answer
/// (`TextureLayout::texel_positions_window`).
struct LineUpCache {
    delta: isize,
    window: Range<usize>,
    lines_up: bool,
}

/// The pairs a remapping found between the remapped image and one peer.
struct PeerBatch {
    peer: u32,
    whole_layout: bool,
    both_tiled: bool,
    can_share_tiles: bool,
    layer_stride: usize,
    line_up: Option<LineUpCache>,
    forward: Vec<(u64, u64, PairKind)>,
    reverse: Vec<(u64, u64, PairKind)>,
    copy_count: u32,
    min_written: u64,
    max_written: u64,
}
impl PeerBatch {
    /// An empty batch for peer image `peer`, whose host image `source` shares pages with the
    /// remapped image's `target`; none when the two layouts can neither copy nor share tiles.
    fn new(
        peer: u32,
        source: &GuestImage,
        target: &GuestImage,
        collect_sparse: bool,
    ) -> Option<Self> {
        let whole_layout = source.can_copy_alias(target);
        if !whole_layout && !source.can_tile_alias(target) {
            return None;
        }
        let both_tiled = source.is_tiled_virtual() && target.is_tiled_virtual();
        let can_share_tiles = collect_sparse && both_tiled && source.can_share_sparse_pages();
        Some(Self {
            peer,
            whole_layout,
            both_tiled,
            can_share_tiles,
            layer_stride: if whole_layout {
                source.alias_layer_stride()
            } else {
                0
            },
            line_up: None,
            forward: Vec::with_capacity(16),
            reverse: Vec::with_capacity(16),
            copy_count: 0,
            min_written: u64::MAX,
            max_written: 0,
        })
    }
    /// Whether the shared physical span of `peer` (in `source`) and `page` (in `target`) lines up
    /// at the same texel positions, reusing the cached mip alignment window when applicable.
    fn whole_pair_lines_up(&mut self, source: &GuestImage, page: Page, peer: Page) -> bool {
        let shared_start = peer.address.max(page.address);
        let shared_end = (peer.address + peer.size).min(page.address + page.size);
        if shared_start >= shared_end {
            return false;
        }
        let src = (peer.offset + (shared_start - peer.address)) as usize;
        let dst = (page.offset + (shared_start - page.address)) as usize;
        let len = (shared_end - shared_start) as usize;
        let (a, b) = match self.layer_stride {
            0 => (src, dst),
            stride => (src % stride, dst % stride),
        };
        if a == b {
            return true;
        }
        let delta = a as isize - b as isize;
        if let Some(cache) = &self.line_up
            && cache.delta == delta
        {
            if cache.lines_up {
                if a >= cache.window.start
                    && b >= cache.window.start
                    && a.saturating_add(len) <= cache.window.end
                    && b.saturating_add(len) <= cache.window.end
                {
                    return true;
                }
            } else if cache.window.contains(&a) && cache.window.contains(&b) {
                return false;
            }
        }
        let (lines_up, window) = source.alias_texels_line_up(a, b, len);
        if !window.is_empty() {
            self.line_up = Some(LineUpCache {
                delta,
                window,
                lines_up,
            });
        }
        lines_up
    }
    /// Adds the pair of the remapped image's `page` and the peer's `peer` page that share
    /// bytes, as a copy where their layouts line up and as an overlap otherwise. Non-copyable
    /// pairs on non-CPU-mappable pages omit overlap tracking unless sparse tile sharing can
    /// bind them.
    fn push_pair(
        &mut self,
        source: &GuestImage,
        target: &GuestImage,
        page: Page,
        peer: Page,
        both_cpu_mappable: bool,
    ) {
        let is_copy = if self.whole_layout
            && page.offset == peer.offset
            && page.address == peer.address
            && page.size == peer.size
        {
            true
        } else {
            (self.whole_layout && self.whole_pair_lines_up(source, page, peer))
                || (self.both_tiled
                    && source.can_copy_sparse_page(peer.offset, target, page.offset))
        };
        let kind = if is_copy {
            self.copy_count += 1;
            if source.page_write(peer.offset) != 0 {
                self.min_written = self.min_written.min(peer.offset);
                self.max_written = self.max_written.max(peer.offset);
            }
            PairKind::Copy
        } else {
            if !both_cpu_mappable && !self.can_share_tiles {
                return;
            }
            PairKind::Overlap
        };
        self.forward.push((page.offset, peer.offset, kind));
        self.reverse.push((peer.offset, page.offset, kind));
    }
}

/// Records one newly overlapping `(page, peer)` pair into `batches` during a remap.
#[inline]
fn record_remap_add(
    (id, target, collect_sparse): (u32, &GuestImage, bool),
    (page, peer): (Page, Page),
    host_images: &[Option<HostImage>],
    cpu_mappable: &[CpuPages],
    peer_slots: &mut FxHashMap<u32, usize>,
    touched_peers: &mut SmallVec<[u32; 8]>,
    batches: &mut Vec<PeerBatch>,
) {
    let slot = *peer_slots.entry(peer.image).or_insert_with(|| {
        if peer.image != id {
            touched_peers.push(peer.image);
        }
        let source = aliased(host_images, peer.image);
        let Some(batch) = PeerBatch::new(peer.image, source, target, collect_sparse) else {
            return usize::MAX;
        };
        batches.push(batch);
        batches.len() - 1
    });
    if slot == usize::MAX {
        return;
    }
    let source = aliased(host_images, peer.image);
    let page_cpu = cpu_mappable
        .get(id as usize)
        .is_some_and(|c| c.is_offset_mappable(page.offset));
    let peer_cpu = cpu_mappable
        .get(peer.image as usize)
        .is_some_and(|c| c.is_offset_mappable(peer.offset));
    batches[slot].push_pair(source, target, page, peer, page_cpu && peer_cpu);
}

/// The host image of `id`, an image with mapped pages.
fn aliased(images: &[Option<HostImage>], id: u32) -> &GuestImage {
    &images[id as usize]
        .as_ref()
        .and_then(|image| image.host.as_ref())
        .expect("an aliased image has a host image")
        .image
}

/// The host of `id`, an image with mapped pages.
fn aliased_host_mut(images: &mut [Option<HostImage>], id: u32) -> &mut Host {
    images[id as usize]
        .as_mut()
        .and_then(|image| image.host.as_mut())
        .expect("an aliased image has a host image")
}

/// The host images of `a` and `b`, two distinct images with mapped pages.
fn aliased_pair_mut(images: &mut [Option<HostImage>], a: u32, b: u32) -> [&mut GuestImage; 2] {
    images
        .get_disjoint_mut([a as usize, b as usize])
        .expect("distinct aliases")
        .map(|image| {
            &mut image
                .as_mut()
                .and_then(|image| image.host.as_mut())
                .expect("an aliased image has a host image")
                .image
        })
}

/// Why pages are saved: they leave their storage (a remap or a release), an LRU eviction saves
/// non-CPU-mappable pages asynchronously, or a buffer use reads or writes their storage while they
/// stay mapped.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SavePoint {
    Departure,
    Eviction,
    Buffer,
}

/// The loads of mapped pages whose storage a buffer write changes.
pub(super) enum BufferPageLoads {
    /// The written bytes of each image, while one of the pages is ahead of its storage.
    Written(Vec<(u32, WrittenLoads)>),
    /// The pages, whose storage holds all their texels.
    Whole(Vec<Page>),
}

impl HostImages {
    /// Whether every mapped page of a fresh full-coverage virtual image is already owned by a
    /// live compatible GPU writer in `page_aliases`, so initial guest-RAM upload can be deferred
    /// to `copy_alias_pages`.
    pub(super) fn can_defer_virtual_load(
        &self,
        info: &jinnxd_gpu::TextureInfo,
        address: u64,
        size: u64,
        pages: &[ImagePageMapping],
    ) -> bool {
        let unit = crate::virtual_pools::MAPPING_UNIT;
        if size == 0 || !address.is_multiple_of(unit) || pages.is_empty() {
            return false;
        }
        let Ok(descriptor) = info.layout_descriptor() else {
            return false;
        };
        let Ok(layout) = jinnxd_texture::TextureLayout::new(descriptor) else {
            return false;
        };
        if layout.guest_size() as u64 != size {
            return false;
        }
        let mut covered = 0u64;
        let mut cached_writer: Option<(u32, bool)> = None;
        for &m in pages {
            let Some(at) = m.address else {
                return false;
            };
            if m.offset != covered || m.size == 0 {
                return false;
            }
            let end = (m.offset + m.size).min(size);
            let mut offset = m.offset;
            while offset < end {
                let page_len = unit.min(end - offset);
                let physical_address = at.address + (offset - m.offset);
                if page_len != unit {
                    return false;
                }
                let Some(bucket) = self
                    .page_aliases
                    .physical
                    .bucket_ref(physical_address / unit)
                else {
                    return false;
                };
                if !bucket.is_isolated_whole(physical_address, page_len) {
                    return false;
                }
                let Some(entry) = bucket.latest_whole else {
                    return false;
                };
                let (order, writer, writer_offset) =
                    effective_latest_whole(entry, &self.page_aliases.images);
                if order == 0 || writer_offset != offset {
                    return false;
                }
                let compatible = match cached_writer {
                    Some((id, ok)) if id == writer => ok,
                    _ => {
                        let ok = self
                            .images
                            .get(writer as usize)
                            .and_then(Option::as_ref)
                            .and_then(|img| img.host.as_ref())
                            .is_some_and(|host| {
                                host.image.can_copy_alias_direct_for(info, &layout)
                            });
                        cached_writer = Some((writer, ok));
                        ok
                    }
                };
                if !compatible || aliased(&self.images, writer).page_write(writer_offset) == 0 {
                    return false;
                }
                offset += page_len;
            }
            covered = end;
        }
        covered == size
    }

    /// Links the pages of image `id`, of `size` bytes at virtual address `address`, that the
    /// applied mappings `applied` give it, to the pages they share: pairs whose shared bytes hold
    /// the same texel positions in both images keep equal by copies, and whole sparse pages share
    /// one native tile where they can. The image turns stale when a page it now names holds
    /// another image's write.
    pub(super) fn map_physical_aliases(
        &mut self,
        id: u32,
        (address, size): (u64, u64),
        applied: &[ImagePageMapping],
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.storage_changes.arrivals += 1;
        let can_share = aliased(&self.images, id).can_share_sparse_pages();
        let RemapResult {
            mut written_peers,
            sparse_added: mut added,
        } = self
            .page_aliases
            .remap(id, address, size, applied, &self.images, can_share);
        if can_share && !added.is_empty() {
            // Adopt an existing physical tile before joining repeated offsets of the new image.
            let local = added.remove(&id);
            for (peer, pairs) in added.into_iter().chain(local.map(|pairs| (id, pairs))) {
                if let Some(span) = self.share_alias_tiles(peer, id, &pairs, pools, recorder)? {
                    written_peers.push((peer, span));
                }
                self.page_aliases.prune_non_cpu_overlaps(id, peer);
            }
        }
        if !written_peers.is_empty() {
            let aliases = &mut self.page_aliases;
            let image = aliases.images[id as usize]
                .as_mut()
                .expect("a remapped image with links is mapped");
            for (writer, span) in written_peers {
                image.written.entry(writer).or_default().add(span);
            }
            image.read_through = 0;
            if self.page_aliases.stale.insert(id) {
                self.page_aliases.stale_generation += 1;
                self.writes.registration += 1;
            }
        }
        Ok(())
    }

    /// Binds the whole sparse pages of `pairs`, (peer offset, offset of `id`), to one native
    /// tile where both images can, and moves those pairs to `PairKind::Tile`. Returns the
    /// covering peer-offset range of shared pages that have a live write, if any.
    fn share_alias_tiles(
        &mut self,
        peer: u32,
        id: u32,
        pairs: &[(u64, u64)],
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<Range<u64>>, HostDriverError> {
        if !aliased(&self.images, peer).can_share_sparse_pages() {
            return Ok(None);
        }
        let both = pairs
            .iter()
            .flat_map(|&(from, to)| [(peer, from), (id, to)]);
        self.store_unsaved_pages(both, pools, recorder)?;
        let factory = self.factory.as_ref().expect("an active executor");
        if peer == id {
            let image = &mut aliased_host_mut(&mut self.images, id).image;
            factory.share_sparse_pages(None, image, pairs, recorder)?;
        } else {
            let [source, target] = aliased_pair_mut(&mut self.images, peer, id);
            factory.share_sparse_pages(Some(source), target, pairs, recorder)?;
        }
        let source = aliased(&self.images, peer);
        let target = aliased(&self.images, id);
        let mut min_from = u64::MAX;
        let mut max_from = 0u64;
        for &(from, to) in pairs {
            if source.shares_tile(from, target, to) {
                if source.page_write(from) != 0 {
                    min_from = min_from.min(from);
                    max_from = max_from.max(from);
                }
                for (a, b, pair) in [(peer, id, (from, to)), (id, peer, (to, from))] {
                    link_mut(&mut self.page_aliases.links, a, b).mark_tile(pair);
                }
            }
        }
        Ok((min_from <= max_from).then_some(min_from..max_from.saturating_add(1)))
    }

    /// Orders a write through `reader` to its page offsets `pages` after the newer writes of
    /// other images to tiles they share, which the reader has not read yet.
    pub(super) fn order_shared_write(
        &self,
        reader: u32,
        pages: &Range<u64>,
        recorder: &mut DriverRecorder,
    ) {
        if self.page_aliases.stale.is_empty() || !self.page_aliases.stale.contains(&reader) {
            return;
        }
        let aliases = &self.page_aliases;
        let through = aliases.mapped(reader).read_through;
        let target = aliased(&self.images, reader);
        let Some(peers) = peers(&aliases.links, reader) else {
            return;
        };
        if peers.iter().any(|(&writer, peer)| {
            if peer.tile_count == 0 {
                return false;
            }
            let source = aliased(&self.images, writer);
            peer.slice_in(pages).iter().any(|&(to, from, kind)| {
                kind == PairKind::Tile
                    && source.page_write(from) > through.max(target.page_write(to))
            })
        }) {
            recorder.barrier();
        }
    }

    /// Whether the surface of image `id` must copy another image's write before it is read.
    pub(crate) fn image_alias_is_stale(&self, id: u32) -> bool {
        !self.page_aliases.stale.is_empty()
            && self
                .page_aliases
                .stale
                .contains(&self.surface_of(id).surface)
    }

    /// Resolves and caches the latest whole-page writer `(order, image, offset)` for bucket `key`
    /// when every mapped entry overlapping `[address, address + MAPPING_UNIT)` lives solely in
    /// that bucket with the exact same span.
    fn cached_latest_whole_page(&mut self, key: u64, address: u64) -> Option<(u64, u32, u64)> {
        let unit = crate::virtual_pools::MAPPING_UNIT;
        let bucket = self.page_aliases.physical.bucket_ref(key)?;
        if !bucket.is_isolated_whole(address, unit) {
            return None;
        }
        if let Some(entry) = bucket.latest_whole {
            return Some(effective_latest_whole(entry, &self.page_aliases.images));
        }
        let mut best: Option<(u64, u32, u64)> = None;
        for &page in &bucket.pages {
            let write = aliased(&self.images, page.image).page_write(page.offset);
            if best.is_none_or(|(bw, bi, bo)| (write, page.offset, page.image) > (bw, bo, bi)) {
                best = Some((write, page.image, page.offset));
            }
        }
        if let Some(entry) = best {
            self.page_aliases.set_latest_whole_page(key, entry);
        }
        best
    }

    /// Whether paged image `id` still owns any non-superseded written page that would require a
    /// GPU readback before eviction.
    pub(super) fn paged_image_has_live_writes(&mut self, id: u32) -> bool {
        if self.page_aliases.has_no_recorded_live_writes(id) {
            return false;
        }
        let Some(mapped) = self.page_aliases.image(id) else {
            return false;
        };
        let host = aliased(&self.images, id);
        let unit = crate::virtual_pools::MAPPING_UNIT;
        let mut pages = SmallVec::<[(u64, u64, u64, u64); 32]>::new();
        for (offset, (address, size)) in mapped.iter_pages() {
            let order = host.page_write(offset);
            if order != 0 {
                pages.push((offset, address, size, order));
            }
        }
        for (offset, address, size, order) in pages {
            let key = address / unit;
            if size == unit
                && let Some((writer_order, writer_image, writer_offset)) =
                    self.cached_latest_whole_page(key, address)
            {
                if (writer_order, writer_offset, writer_image) > (order, offset, id) {
                    continue;
                }
                return true;
            }
            let end = address + size;
            let mut spans = smallvec::smallvec![address..end];
            self.page_aliases
                .physical
                .for_each_overlapping(address..end, |peer| {
                    if (peer.image, peer.offset) == (id, offset) {
                        return true;
                    }
                    let peer_order = aliased(&self.images, peer.image).page_write(peer.offset);
                    if (peer_order, peer.offset, peer.image) > (order, offset, id) {
                        subtract(&mut spans, peer.address..peer.address + peer.size);
                        if spans.is_empty() {
                            return false;
                        }
                    }
                    true
                });
            if !spans.is_empty() {
                return true;
            }
        }
        false
    }

    /// Saves the newest writes of the pages `changes` move off their physical storage, before
    /// the remap.
    pub(crate) fn store_outgoing_pages(
        &mut self,
        changes: &[Rebacking],
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut leaving = std::mem::take(&mut self.page_aliases.departing_pages);
        leaving.clear();
        for change in changes {
            let Some(image) = self.page_aliases.image(change.id) else {
                continue;
            };
            for mapping in &change.pages {
                for (offset, (address, size)) in
                    image.range_pages(mapping.offset..mapping.offset + mapping.size)
                {
                    if mapping
                        .address
                        .map(|base| base.address + offset - mapping.offset)
                        != Some(address)
                    {
                        leaving.push(Page {
                            image: change.id,
                            offset,
                            address,
                            size,
                        });
                    }
                }
            }
        }
        let result = self.save_departing_pages(&mut leaving, SavePoint::Departure, pools, recorder);
        self.page_aliases.departing_pages = leaving;
        result
    }

    /// Saves the newest writes of every mapped page of the released images `ids`.
    pub(crate) fn store_released_pages(
        &mut self,
        ids: impl Iterator<Item = u32>,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut leaving = std::mem::take(&mut self.page_aliases.departing_pages);
        leaving.clear();
        for id in ids {
            if let Some(image) = self.page_aliases.image(id) {
                leaving.extend(image.iter_pages().map(|(offset, (address, size))| Page {
                    image: id,
                    offset,
                    address,
                    size,
                }));
            }
        }
        let result = self.save_departing_pages(&mut leaving, SavePoint::Departure, pools, recorder);
        self.page_aliases.departing_pages = leaving;
        result
    }

    /// Saves the newest writes of every mapped page of evicted images `ids`, using non-blocking
    /// asynchronous readbacks for non-CPU-mappable pages.
    pub(super) fn store_evicted_pages(
        &mut self,
        ids: impl Iterator<Item = u32>,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut leaving = std::mem::take(&mut self.page_aliases.departing_pages);
        leaving.clear();
        for id in ids {
            if let Some(image) = self.page_aliases.image(id) {
                leaving.extend(image.iter_pages().map(|(offset, (address, size))| Page {
                    image: id,
                    offset,
                    address,
                    size,
                }));
            }
        }
        let result = self.save_departing_pages(&mut leaving, SavePoint::Eviction, pools, recorder);
        self.page_aliases.departing_pages = leaving;
        result
    }

    /// Whether a mapped page lies in the physical bytes `span`.
    pub(super) fn has_mapped_pages(&self, span: Range<u64>) -> bool {
        !self.page_aliases.physical.is_empty()
            && !span.is_empty()
            && self.page_aliases.physical.has_overlapping(span)
    }

    /// Saves the newest writes of the mapped pages in the physical bytes `span`, before a
    /// buffer use reads or writes them.
    pub(super) fn store_buffer_pages(
        &mut self,
        span: Range<u64>,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        self.flush_pending_eviction_saves_for_span(span.clone())?;
        if self.page_aliases.physical.is_empty() || span.is_empty() {
            return Ok(());
        }
        let mut pages = std::mem::take(&mut self.page_aliases.departing_pages);
        pages.clear();
        self.page_aliases
            .physical
            .for_each_overlapping(span, |page| {
                pages.push(page);
                true
            });
        let result = self.save_departing_pages(&mut pages, SavePoint::Buffer, pools, recorder);
        self.page_aliases.departing_pages = pages;
        result
    }

    /// Saves the newest writes of those of `pages`, image offsets, that a CPU access would have
    /// to save, before their tiles are replaced.
    fn store_unsaved_pages(
        &mut self,
        pages: impl Iterator<Item = (u32, u64)>,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut unsaved = std::mem::take(&mut self.page_aliases.departing_pages);
        unsaved.clear();
        for (image, offset) in pages {
            if aliased(&self.images, image).has_unsaved_page(offset)
                && let Some((address, size)) = self.page_aliases.mapped(image).get_page(offset)
            {
                unsaved.push(Page {
                    image,
                    offset,
                    address,
                    size,
                });
            }
        }
        let result = self.save_departing_pages(&mut unsaved, SavePoint::Buffer, pools, recorder);
        self.page_aliases.departing_pages = unsaved;
        result
    }

    fn save_departing_pages(
        &mut self,
        pages: &mut [Page],
        point: SavePoint,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if pages.is_empty() {
            return Ok(());
        }
        if matches!(point, SavePoint::Departure | SavePoint::Eviction) {
            self.storage_changes.departures += 1;
        }
        pages.sort_unstable_by_key(|p| (p.image, p.offset));
        let mut stores = std::mem::take(&mut self.page_aliases.save_stores);
        stores.clear();
        let mut superseded = std::mem::take(&mut self.page_aliases.save_superseded);
        superseded.clear();
        let mut readers = std::mem::take(&mut self.page_aliases.save_readers);
        readers.clear();
        let mut spans = std::mem::take(&mut self.page_aliases.save_spans);
        spans.clear();
        let result = (|| {
            let unit = crate::virtual_pools::MAPPING_UNIT;
            for &page in pages.iter() {
                let order = aliased(&self.images, page.image).page_write(page.offset);
                if order == 0 {
                    continue;
                }
                if matches!(point, SavePoint::Buffer | SavePoint::Eviction) {
                    let key = page.address / unit;
                    if let Some(bucket) = self.page_aliases.physical.bucket_ref(key)
                        && bucket.is_isolated_whole(page.address, page.size)
                        && let Some(raw_entry) = bucket.latest_whole
                    {
                        let (writer_order, writer_image, writer_offset) =
                            effective_latest_whole(raw_entry, &self.page_aliases.images);
                        if (writer_image, writer_offset) != (page.image, page.offset)
                            && (writer_order, writer_offset, writer_image)
                                > (order, page.offset, page.image)
                        {
                            continue;
                        }
                    }
                }
                let end = page.address + page.size;
                let mut page_spans = smallvec::smallvec![page.address..end];
                self.page_aliases
                    .physical
                    .for_each_overlapping(page.address..end, |peer| {
                        if (peer.image, peer.offset) == (page.image, page.offset) {
                            return true;
                        }
                        let peer_order = aliased(&self.images, peer.image).page_write(peer.offset);
                        let peer_end = peer.address + peer.size;
                        if (peer_order, peer.offset) > (order, page.offset) {
                            subtract(&mut page_spans, peer.address..peer_end);
                        }
                        if point != SavePoint::Buffer
                            && (peer_order < order || !page_spans.is_empty())
                            && pages
                                .binary_search_by_key(&(peer.image, peer.offset), |p| {
                                    (p.image, p.offset)
                                })
                                .is_err()
                        {
                            if peer_order < order && page.address <= peer.address && end >= peer_end
                            {
                                superseded.push((peer.image, peer.offset));
                            }
                            if !page_spans.is_empty()
                                && peer_order < order
                                && self.page_aliases.stale.contains(&peer.image)
                                && self
                                    .page_aliases
                                    .links
                                    .get(page.image as usize)
                                    .and_then(|m| m.get(&peer.image))
                                    .is_some_and(|link| link.has_copy((page.offset, peer.offset)))
                            {
                                readers.insert(peer.image);
                            }
                        }
                        true
                    });
                stores.extend(
                    page_spans
                        .into_iter()
                        .map(|span| (order, page.image, page.offset, span)),
                );
            }
            if !stores.is_empty() {
                stores.sort_unstable_by_key(|(order, id, offset, span)| {
                    (*order, *id, *offset, span.start)
                });
                stores.dedup();
                if !self.rendered_block_targets.is_empty() {
                    self.copy_selected_block_targets(recorder, |id| {
                        stores.iter().any(|&(_, writer, _, _)| writer == id)
                    })?;
                }
                if !self.pending_eviction_saves.is_empty() {
                    for (_, _, _, span) in &stores {
                        self.flush_pending_eviction_saves_for_span(span.clone())?;
                    }
                }
                let factory = self.factory.as_ref().expect("an active executor");
                let images = &mut self.images;
                let pending = &mut self.pending_eviction_saves;
                for group in stores.chunk_by(|a, b| a.1 == b.1) {
                    let host = aliased_host_mut(images, group[0].1);
                    spans.clear();
                    spans.extend(
                        group
                            .iter()
                            .map(|(_, _, offset, span)| (*offset, span.clone())),
                    );
                    if point == SavePoint::Eviction {
                        pending.extend(factory.start_store_mapped_pages(
                            &mut host.image,
                            &spans,
                            recorder,
                        )?);
                    } else {
                        factory.store_mapped_pages(&mut host.image, &spans, recorder)?;
                    }
                }
                if point == SavePoint::Eviction {
                    self.storage_changes.arrivals += 1;
                }
            }
            for &reader in &readers {
                self.read_page_aliases(reader, pools, recorder)?;
            }
            for &(image, offset) in &superseded {
                if let Some(mapped) = self.page_aliases.image(image)
                    && let Some((address, _)) = mapped.get_page(offset)
                {
                    let key = address / unit;
                    if self
                        .page_aliases
                        .physical
                        .bucket_ref(key)
                        .and_then(|bucket| bucket.latest_whole)
                        .is_some_and(|(_, owner, owner_offset)| {
                            owner == image && owner_offset == offset
                        })
                    {
                        self.page_aliases.remove_latest_whole_page(key, false);
                    }
                }
                aliased_host_mut(&mut self.images, image)
                    .image
                    .discard_page_write(offset);
            }
            Ok(())
        })();
        self.page_aliases.save_stores = stores;
        self.page_aliases.save_superseded = superseded;
        self.page_aliases.save_readers = readers;
        self.page_aliases.save_spans = spans;
        result
    }

    /// Begins the loads of the mapped pages in the physical bytes `span` from their storage, for a
    /// buffer write that changes it; none when no page is mapped there. While one of them is ahead
    /// of its storage, only `span` loads and every page keeps the order of its write, which ranks
    /// the page's texels against those of the other images over the same bytes. Stores through
    /// addresses are known by 4 KiB pages, so texels of such a page that the storage lacked are
    /// lost with the load.
    pub(super) fn begin_buffer_page_loads(
        &mut self,
        span: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<Option<BufferPageLoads>, HostDriverError> {
        self.flush_pending_eviction_saves_for_span(span.clone())?;
        if self.page_aliases.physical.is_empty() || span.is_empty() {
            return Ok(None);
        }
        let mut pages = std::mem::take(&mut self.page_aliases.departing_pages);
        pages.clear();
        self.page_aliases
            .physical
            .for_each_overlapping(span.clone(), |page| {
                pages.push(page);
                true
            });
        if pages.is_empty() {
            self.page_aliases.departing_pages = pages;
            return Ok(None);
        }
        pages.sort_unstable_by_key(|page| (page.image, page.offset));
        pages.dedup_by_key(|page| (page.image, page.offset));
        let factory = self.factory.as_ref().expect("an active executor");
        let ahead = pages
            .iter()
            .any(|page| aliased(&self.images, page.image).is_page_ahead_of_storage(page.offset));
        if !ahead {
            return Ok(Some(BufferPageLoads::Whole(pages)));
        }
        let mut loads = Vec::new();
        for group in pages.chunk_by(|a, b| a.image == b.image) {
            let id = group[0].image;
            let host = aliased_host_mut(&mut self.images, id);
            if host.load_state == super::VirtualLoadState::DeferredStorage {
                continue;
            }
            let written = group.iter().map(|page| {
                let start = span.start.max(page.address) - page.address;
                let end = span.end.min(page.address + page.size) - page.address;
                page.offset + start..page.offset + end
            });
            loads.push((
                id,
                factory.begin_written_loads(&host.image, written, recorder),
            ));
        }
        self.page_aliases.departing_pages = pages;
        Ok(Some(BufferPageLoads::Written(loads)))
    }

    /// Makes the loads `begin_buffer_page_loads` began for `span`.
    pub(super) fn load_buffer_pages(
        &mut self,
        span: &Range<u64>,
        loads: Option<BufferPageLoads>,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let Some(loads) = loads else {
            return Ok(());
        };
        pools.load_ready(span, recorder)?;
        let factory = self.factory.as_ref().expect("an active executor");
        let pages = match loads {
            BufferPageLoads::Written(loads) => {
                for (id, written) in loads {
                    let host = aliased_host_mut(&mut self.images, id);
                    super::block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
                    factory.load_written(&mut host.image, written, recorder)?;
                }
                return Ok(());
            }
            BufferPageLoads::Whole(pages) => pages,
        };
        let mut offsets = smallvec::SmallVec::<[u64; 16]>::new();
        for group in pages.chunk_by(|a, b| a.image == b.image) {
            let host = aliased_host_mut(&mut self.images, group[0].image);
            if host.load_state == super::VirtualLoadState::DeferredStorage {
                continue;
            }
            super::block_targets::texels_change(host, factory, recorder, &mut self.writes)?;
            offsets.clear();
            offsets.extend(group.iter().map(|page| page.offset));
            factory.reload_mapped_pages(&mut host.image, &offsets, recorder)?;
        }
        self.page_aliases.departing_pages = pages;
        Ok(())
    }

    /// A cached image binding tests for pending writes when a command uses it.
    pub(crate) fn sample_texture_alias(
        &mut self,
        image: u32,
        entry: &'static str,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if !self.page_aliases.stale.is_empty() {
            self.read_image_alias(self.surface_of(image).surface, entry, pools, recorder)?;
        }
        Ok(())
    }

    /// The count of stale-set changes while an image is stale, for a cached binding to compare;
    /// none while no image is stale.
    pub(crate) fn sampled_alias_refresh(&self) -> Option<u64> {
        (!self.page_aliases.stale.is_empty()).then_some(self.page_aliases.stale_generation)
    }

    /// Marks `image`'s surface as an active render target written in the current render pass.
    pub(crate) fn mark_render_target_active(&mut self, image: u32) {
        let surface = self.surface_of(image).surface;
        let aliases = &mut self.page_aliases;
        if aliases.active_writers.is_empty() {
            aliases.pass_start_order = aliases.order;
        }
        if !aliases.active_writers.contains(&surface) {
            aliases.active_writers.push(surface);
        }
    }

    /// Releases deferred heap-wide alias copies for render targets written in the ended pass.
    pub(crate) fn flush_active_render_targets(&mut self) {
        if !self.page_aliases.active_writers.is_empty() {
            self.page_aliases.active_writers.clear();
            if std::mem::take(&mut self.page_aliases.deferred_active_skip)
                && !self.page_aliases.stale.is_empty()
            {
                self.page_aliases.stale_generation += 1;
            }
        }
    }

    /// Copies the pending writes of each stale image among the surfaces of a sampled heap,
    /// before the draw reads them.
    pub(crate) fn sample_heap_aliases(
        &mut self,
        surfaces: &FxHashMap<u32, usize>,
        entry: &'static str,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if self.page_aliases.stale.is_empty() || surfaces.is_empty() {
            return Ok(());
        }
        let active = &self.page_aliases.active_writers;
        let pass_start_order = self.page_aliases.pass_start_order;
        let images = &self.page_aliases.images;
        let stale = &self.page_aliases.stale;
        let mut readers = std::mem::take(&mut self.page_aliases.readers);
        readers.clear();
        let mut skipped_active = false;
        let mut consider = |id: u32| {
            if active.is_empty() {
                readers.push(id);
                return;
            }
            // A surface with no mapped pages is stale from buffer writes.
            let Some(mapped) = images.get(id as usize).and_then(Option::as_ref) else {
                readers.push(id);
                return;
            };
            // Writes of the current pass through its render targets wait for the pass to end;
            // earlier writes, and writes through other images, reach the draw.
            let only_pass_writes = mapped.written.iter().all(|(writer, pages)| {
                active.contains(writer) && pages.first_order > pass_start_order
            });
            if !mapped.written.is_empty() && only_pass_writes {
                skipped_active = true;
                return;
            }
            readers.push(id);
        };
        if stale.len() <= surfaces.len() {
            for &id in stale {
                if surfaces.contains_key(&id) {
                    consider(id);
                }
            }
        } else {
            for &id in surfaces.keys() {
                if stale.contains(&id) {
                    consider(id);
                }
            }
        }
        self.page_aliases.deferred_active_skip |= skipped_active;
        let result = readers
            .iter()
            .try_for_each(|&id| self.read_image_alias(id, entry, pools, recorder));
        self.page_aliases.readers = readers;
        result
    }

    /// Brings the texels of surface `reader` up to date before a read or a partial write of it:
    /// loads the regions buffer writes changed, or copies the writes of linked images it lacks.
    pub(crate) fn read_image_alias(
        &mut self,
        reader: u32,
        entry: &'static str,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if self.page_aliases.stale.is_empty() || !self.page_aliases.stale.contains(&reader) {
            return Ok(());
        }
        if self.page_aliases.image(reader).is_some() {
            return self.copy_pending_pages(reader, pools, recorder);
        }
        // The host image a buffer write left stale can have ended since.
        self.page_aliases.loaded(reader);
        self.load_buffer_writes(reader, entry, pools, recorder)
    }

    /// Copies the writes of linked images that the paged image `reader` lacks.
    pub(super) fn read_page_aliases(
        &mut self,
        reader: u32,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if !self.page_aliases.stale.is_empty() && self.page_aliases.stale.contains(&reader) {
            self.copy_pending_pages(reader, pools, recorder)?;
        }
        Ok(())
    }

    #[cold]
    fn copy_pending_pages(
        &mut self,
        reader: u32,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let deferred_storage = self
            .images
            .get(reader as usize)
            .and_then(Option::as_ref)
            .and_then(|image| image.host.as_ref())
            .is_some_and(|host| host.load_state == super::VirtualLoadState::DeferredStorage);
        let has_written = self
            .page_aliases
            .image(reader)
            .is_some_and(|image| !image.written.is_empty());
        if has_written {
            let mut copies = std::mem::take(&mut self.page_aliases.copies);
            copies.clear();
            let shared = self.collect_alias_copies(reader, &mut copies);
            let skip_storage =
                deferred_storage && self.copies_cover_deferred_image(reader, &copies);
            let result = (|| {
                if deferred_storage && !skip_storage {
                    self.load_deferred_virtual_storage(reader, pools, recorder)?;
                }
                self.execute_alias_copies(reader, shared, &mut copies, recorder)
            })();
            self.page_aliases.copies = copies;
            result?;
        } else if deferred_storage {
            self.load_deferred_virtual_storage(reader, pools, recorder)?;
        }
        if let Some(host) = self.images[reader as usize]
            .as_mut()
            .and_then(|image| image.host.as_mut())
        {
            host.first_loaded(recorder);
        }
        let aliases = &mut self.page_aliases;
        let order = aliases.order;
        if let Some(image) = aliases
            .images
            .get_mut(reader as usize)
            .and_then(Option::as_mut)
        {
            image.written.clear();
            image.read_through = order;
        }
        aliases.stale.remove(&reader);
        Ok(())
    }

    /// Whether `copies` overwrites every mapped page of the `DeferredStorage` image `reader`
    /// with whole-page copies of the same layout from images whose texels are loaded, so that
    /// `load_deferred_virtual_storage` can be skipped. A source that is itself deferred holds
    /// only the texels it wrote, and would pass its unloaded texels on in place of storage.
    fn copies_cover_deferred_image(&self, reader: u32, copies: &[PendingCopy]) -> bool {
        let unit = crate::virtual_pools::MAPPING_UNIT;
        let Some(reader_pages) = self.page_aliases.image(reader) else {
            return false;
        };
        let count = reader_pages.mapped_count();
        let target = aliased(&self.images, reader);
        if count == 0
            || copies.len() < count
            || !reader_pages.address.is_multiple_of(unit)
            || reader_pages.size != count as u64 * unit
            || !target.can_copy_alias(target)
        {
            return false;
        }
        let mut covered: SmallVec<[u64; 1]> = smallvec::smallvec![0; count.div_ceil(64)];
        for copy in copies {
            let page = (copy.to / unit) as usize;
            let whole_page =
                copy.bytes.end - copy.bytes.start == unit && copy.to.is_multiple_of(unit);
            if copy.writer == reader || !whole_page || page >= count {
                continue;
            }
            if self.images[copy.writer as usize]
                .as_ref()
                .and_then(|image| image.host.as_ref())
                .is_none_or(|host| host.load_state != super::VirtualLoadState::Loaded)
            {
                return false;
            }
            covered[page / 64] |= 1 << (page % 64);
        }
        covered
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>()
            == count
    }

    /// Collects the pending alias copies into `copies` and returns whether any shared sparse tile
    /// requires a barrier before reading `reader`.
    fn collect_alias_copies(&mut self, reader: u32, copies: &mut Vec<PendingCopy>) -> bool {
        let aliases = &mut self.page_aliases;
        let alias_images = &aliases.images;
        let alias_links = &aliases.links;
        let alias_physical = &mut aliases.physical;
        let reader_pages = alias_images[reader as usize]
            .as_ref()
            .expect("a linked image is mapped");
        let through = reader_pages.read_through;
        let target = aliased(&self.images, reader);
        let unit = crate::virtual_pools::MAPPING_UNIT;
        let mut shared = false;
        let mut gained_whole: SmallVec<[u32; 8]> = SmallVec::new();
        for (&writer, written) in &reader_pages.written {
            let Some(peer) = peers(alias_links, writer).and_then(|peers| peers.get(&reader)) else {
                continue;
            };
            let source = aliased(&self.images, writer);
            if peer.tile_count != 0 && !shared {
                shared = written
                    .pages
                    .iter()
                    .flat_map(|pages| peer.slice_in(pages))
                    .any(|&(from, to, kind)| {
                        kind == PairKind::Tile
                            && source.page_write(from) > through.max(target.page_write(to))
                    });
            }
            if peer.copy_count == 0 {
                continue;
            }
            let writer_pages = alias_images[writer as usize]
                .as_ref()
                .expect("a linked image is mapped");
            for &(from, to, kind) in written.pages.iter().flat_map(|pages| peer.slice_in(pages)) {
                if kind != PairKind::Copy {
                    continue;
                }
                let order = source.page_write(from);
                if order <= through.max(target.page_write(to)) {
                    continue;
                }
                let (at, bytes) = reader_pages.page(to);
                let (source_at, source_bytes) = writer_pages.page(from);
                let span = at.max(source_at)..(at + bytes).min(source_at + source_bytes);
                let key = span.start / unit;
                if span.end - span.start == unit
                    && let Some(bucket) = alias_physical.bucket_mut(key)
                    && bucket.is_isolated_whole(span.start, unit)
                {
                    let cached = if let Some(entry) = bucket.latest_whole {
                        Some(effective_latest_whole(entry, alias_images))
                    } else {
                        let mut best: Option<(u64, u32, u64)> = None;
                        for &page in &bucket.pages {
                            let write = aliased(&self.images, page.image).page_write(page.offset);
                            if best.is_none_or(|(bw, bi, bo)| {
                                (write, page.offset, page.image) > (bw, bo, bi)
                            }) {
                                best = Some((write, page.image, page.offset));
                            }
                        }
                        if let Some(entry) = best {
                            bucket.latest_whole = Some(entry);
                            if entry.0 != 0 {
                                gained_whole.push(entry.1);
                            }
                        }
                        best
                    };
                    if let Some((writer_order, writer_image, writer_offset)) = cached {
                        if (writer_order, writer_offset, writer_image) == (order, from, writer) {
                            copies.push(PendingCopy {
                                order,
                                writer,
                                from,
                                to,
                                bytes: span,
                            });
                            continue;
                        }
                        if (writer_order, writer_offset, writer_image) > (order, from, writer) {
                            continue;
                        }
                    }
                }
                let mut spans = smallvec::smallvec![span.clone()];
                alias_physical.for_each_overlapping(span, |page| {
                    let write = aliased(&self.images, page.image).page_write(page.offset);
                    if (write, page.offset, page.image) > (order, from, writer) {
                        subtract(&mut spans, page.address..page.address + page.size);
                        if spans.is_empty() {
                            return false;
                        }
                    }
                    true
                });
                copies.extend(spans.into_iter().map(|bytes| PendingCopy {
                    order,
                    writer,
                    from,
                    to,
                    bytes,
                }));
            }
        }
        for owner in gained_whole {
            if let Some(img) = aliases
                .images
                .get_mut(owner as usize)
                .and_then(Option::as_mut)
            {
                img.live_whole_pages += 1;
            }
        }
        shared
    }

    fn execute_alias_copies(
        &mut self,
        reader: u32,
        shared: bool,
        copies: &mut [PendingCopy],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if shared {
            recorder.barrier();
        }
        if copies.is_empty() {
            if shared {
                self.writes.registration += 1;
            }
            return Ok(());
        }
        // A source may also be a reader. Only its own writes supply the corresponding bytes.
        copies.sort_unstable_by_key(|copy| {
            (
                copy.order,
                copy.writer,
                copy.from,
                copy.to,
                copy.bytes.start,
            )
        });
        if !self.rendered_block_targets.is_empty() {
            self.copy_selected_block_targets(recorder, |id| {
                id == reader || copies.iter().any(|copy| copy.writer == id)
            })?;
        }
        let factory = self.factory.as_ref().expect("an active executor");
        let target = aliased_host_mut(&mut self.images, reader);
        super::block_targets::texels_change(target, factory, recorder, &mut self.writes)?;
        for group in copies.chunk_by(|a, b| a.order == b.order && a.writer == b.writer) {
            self.copy_page_pairs(
                group[0].writer,
                reader,
                group
                    .iter()
                    .map(|copy| (copy.from, copy.to, copy.bytes.clone())),
                recorder,
            )?;
        }
        Ok(())
    }

    fn copy_page_pairs(
        &mut self,
        writer: u32,
        reader: u32,
        pairs: impl Iterator<Item = (u64, u64, Range<u64>)>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let (from, to) = if writer == reader {
            (&mut aliased_host_mut(&mut self.images, reader).image, None)
        } else {
            let [source, target] = aliased_pair_mut(&mut self.images, writer, reader);
            (source, Some(target))
        };
        from.alias_copy(to, pairs, recorder)
    }
}
