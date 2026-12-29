//! A virtual image's mapped pages. The guest page boundaries also delimit Vulkan residency
//! references, so unmapping part of an earlier run releases exactly the references it added.
use super::{
    DeclaredViews, GuestImage, GuestImages, ImagePageMapping, LargeLevels, PendingLoad,
    PoolAddress, PoolRegistration, host, page_read,
};
use crate::{HostDriverError, TextureCacheError, TextureInfo, image, texture_upload};
use jinnxd_memory::{
    FallibleRegionSignal, HOST_DRIVER_IMAGE_RESOURCE, MultiRange, RegionFlags, RegionHandle,
};
use jinnxd_texture::{GOB_BYTES, TexelRegion, TextureLayout};
use jinnxd_vulkan::{
    driver::{BufferImageDirection, DriverRecorder, LoadOrder},
    graphics::ImageResidency,
};
use std::{num::NonZeroU32, ops::Range, sync::Arc};

/// The mapping unit of a virtual pool.
const PAGE: u64 = 65536;
// Up to 4 MiB of contiguous guest storage per upload.
const UPLOAD_PAGES: usize = 64;
/// The capacity the page load buffer keeps between loads: one upload.
const LOAD_SCRATCH_BYTES: usize = UPLOAD_PAGES * PAGE as usize;
mod copy;
mod save;
mod shared;
pub(super) use save::PageFaults;
pub use save::PendingEvictionSave;

/// Mappings as an image applies them: a range over finalized storage is a hole.
type AppliedMappings = smallvec::SmallVec<[ImagePageMapping; 4]>;

/// Begun loads of bytes that the GPU wrote into an image's storage.
#[must_use = "the bytes of a load that is never sent are never saved"]
pub struct WrittenLoads {
    loads: smallvec::SmallVec<[(Range<u64>, PoolAddress); 16]>,
    begun: smallvec::SmallVec<[PendingLoad; 16]>,
}

/// The bounding mapped-byte span and the texel rectangle that narrows it.
#[derive(Debug)]
pub struct WrittenPages {
    pub bytes: Range<u64>,
    pub rectangle: Option<(ash::vk::ImageSubresourceRange, [u32; 4])>,
}

/// Whether initial virtual image creation loads mapped pages from guest storage immediately or
/// defers the upload until first read, partial write, or alias copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualInitialLoad {
    FromStorage,
    Deferred,
}

/// Brings the bytes an upload reads into guest memory.
type BeforeLoad<'a> = &'a mut dyn FnMut(&mut DriverRecorder) -> Result<(), HostDriverError>;

#[derive(Clone, Copy, Default)]
struct Page {
    address: Option<PoolAddress>,
    cpu_mappable: bool,
    /// A GPU write before the reservation's first tile map backed this page.
    implicit: bool,
    write: u64,
    /// The newest write already present in this backing.
    saved: u64,
}
impl Page {
    /// Whether a sparse image binds memory for the page's tiles.
    fn is_resident(self) -> bool {
        self.address.is_some() || self.implicit
    }
}

/// One tracking handle over a run of mapped pages that continue each other in one pool's
/// storage and share CPU mappability. A CPU-mappable run tracks the guest CPU's writes and the
/// managed writes. A device-only run tracks only the managed writes, for the reason
/// [`GuestImages::track_managed`] gives: a virtual image's page can map the bytes of a surface
/// the video engines write.
pub(super) struct TrackedRun {
    pub(super) pages: Range<usize>,
    pub(super) cpu_mappable: bool,
    pub(super) phys_start: u64,
    pub(super) bytes_start: u64,
    pub(super) first_page_bytes: u64,
    pub(super) total_bytes: u64,
    pub(super) pool: PoolRegistration,
    /// Shared with the run's save, which event polls protect the run through.
    pub(super) handle: Arc<RegionHandle>,
}

/// What the CPU's accesses to a paged image's storage tell the executor, by page index.
#[derive(Clone, Copy, Debug)]
pub enum PageMark {
    /// The CPU wrote the run the page starts.
    Written(u32),
    /// A save kept bytes the CPU stored into the page, which the image lacks.
    StoreKept(u32),
}
/// Sends the executor a page's mark. Any guest thread that accesses the storage calls it.
pub type PageMarks = Arc<dyn Fn(PageMark) + Send + Sync>;

pub(super) struct Mapping {
    pub(super) explicit: bool,
    tiled: bool,
    lead: u64,
    size: u64,
    /// Order of the latest whole-image GPU write across all mapped pages, zero when none or
    /// materialized into per-page `write` orders.
    whole_write: u64,
    pages: Vec<Page>,
    /// The bytes of the resident pages.
    resident_bytes: u64,
    /// Indices of currently mapped, tracked, CPU-mappable pages, sorted ascending.
    cpu_mappable_pages: Vec<usize>,
    prepared: Option<TexelRegion>,
    cpu: save::MappedPages,
    /// The tracked runs of the mapped pages. The first write to a run marks its first page.
    runs: Vec<Option<TrackedRun>>,
    free_runs: Vec<usize>,
    /// Run slot tag (`slot + 1`) by page index for tracked pages.
    page_run: Vec<Option<NonZeroU32>>,
    /// The shared native tile each page binds, by page index.
    shared: Vec<Option<shared::MappedTile>>,
    mark: PageMarks,
    /// Whether the image was made without a load of the storage and has none since, so that GPU
    /// writes recorded before could still change the storage.
    first_load_deferred: bool,
}

impl Drop for Mapping {
    fn drop(&mut self) {
        if let Err(error) = RegionHandle::dispose_all(self.tracked_handles()) {
            log::warn!(
                target: "Gpu",
                "A virtual image's page write tracking did not end: {error}"
            );
        }
    }
}

/// A mapped page: its image bytes and the physical address of its first byte.
struct MappedPage {
    bytes: Range<u64>,
    physical: u64,
}
impl MappedPage {
    /// The image byte that the physical byte `address` of the page holds.
    fn image_byte(&self, address: u64) -> u64 {
        self.bytes.start + address - self.physical
    }
}

impl GuestImage {
    /// Returns the currently mapped physical page runs of a virtual image so its host image can
    /// be evicted and recreated identically on next use.
    pub fn page_mappings(&self) -> Vec<ImagePageMapping> {
        let Some(state) = &self.pages else {
            return Vec::new();
        };
        let mut out: Vec<ImagePageMapping> = Vec::new();
        for (index, page) in state.pages.iter().enumerate() {
            let Some(address) = page.address else {
                continue;
            };
            let bytes = state.bytes(index);
            let size = bytes.end - bytes.start;
            if let Some(last) = out.last_mut()
                && last.offset + last.size == bytes.start
                && last.cpu_mappable == page.cpu_mappable
                && last.address
                    == Some(PoolAddress {
                        pool: address.pool,
                        address: address.address.wrapping_sub(last.size),
                    })
            {
                last.size += size;
            } else {
                out.push(ImagePageMapping {
                    offset: bytes.start,
                    size,
                    address: Some(address),
                    cpu_mappable: page.cpu_mappable,
                });
            }
        }
        out
    }
}

impl Mapping {
    pub(super) fn run_slot(&self, index: usize) -> Option<usize> {
        self.page_run
            .get(index)
            .and_then(|&slot| slot)
            .map(|slot| slot.get() as usize - 1)
    }
    fn tracked_run(&self, index: usize) -> Option<&TrackedRun> {
        self.run_slot(index)
            .and_then(|slot| self.runs.get(slot))
            .and_then(Option::as_ref)
    }
    fn tracked_handle(&self, index: usize) -> Option<&RegionHandle> {
        self.tracked_run(index).map(|run| &*run.handle)
    }
    fn tracked_handles(&self) -> impl Iterator<Item = &RegionHandle> {
        self.runs.iter().flatten().map(|run| &*run.handle)
    }
    fn allocate_run_slot(&mut self, run: TrackedRun) -> usize {
        let pages = run.pages.clone();
        let slot = if let Some(free) = self.free_runs.pop() {
            debug_assert!(self.runs[free].is_none());
            self.runs[free] = Some(run);
            free
        } else {
            let slot = self.runs.len();
            self.runs.push(Some(run));
            slot
        };
        let tag = NonZeroU32::new(slot as u32 + 1).expect("run slot fits u32");
        for index in pages {
            self.page_run[index] = Some(tag);
        }
        slot
    }
    fn take_run_slot(&mut self, slot: usize) -> Option<TrackedRun> {
        let run = self.runs[slot].take()?;
        let expected = NonZeroU32::new(slot as u32 + 1);
        for index in run.pages.clone() {
            if self.page_run[index] == expected {
                self.page_run[index] = None;
            }
        }
        self.free_runs.push(slot);
        Some(run)
    }
    /// Effective GPU write order of page `index`: zero for an unmapped page, otherwise the
    /// newer of `whole_write` and the page's own write order.
    #[inline]
    pub(super) fn effective_write(&self, index: usize) -> u64 {
        let page = self.pages[index];
        if page.address.is_none() {
            0
        } else {
            self.whole_write.max(page.write)
        }
    }
    /// Whether the storage of the page lacks the image's last GPU write to it.
    fn is_ahead_of_storage(&self, index: usize) -> bool {
        let write = self.effective_write(index);
        write > self.pages[index].saved && self.cpu.lacks_save_of(index, write)
    }
    /// Materializes `whole_write` into every mapped page and clears `whole_write`, so clearing,
    /// reloading or remapping individual pages does not inherit a stale whole-image order.
    pub(super) fn flush_whole_write(&mut self) {
        let whole = std::mem::take(&mut self.whole_write);
        if whole == 0 {
            return;
        }
        for page in &mut self.pages {
            if page.address.is_some() {
                page.write = page.write.max(whole);
            }
        }
    }
    /// The page at mapped offset `offset`, or None for a hole.
    fn mapped_page(&self, offset: u64) -> Option<MappedPage> {
        let index = ((self.lead + offset) / PAGE) as usize;
        let physical = self.pages[index].address?.address;
        Some(MappedPage {
            bytes: self.bytes(index),
            physical,
        })
    }
    fn bytes(&self, index: usize) -> Range<u64> {
        (PAGE * index as u64).saturating_sub(self.lead)
            ..(PAGE * (index as u64 + 1) - self.lead).min(self.size)
    }
    pub(super) fn address(&self, offset: u64) -> Option<PoolAddress> {
        if offset >= self.size {
            return None;
        }
        let index = ((self.lead + offset) / PAGE) as usize;
        self.pages[index]
            .address
            .map(|at| at.offset(offset - self.bytes(index).start))
    }
    pub(super) fn next_page(&self, offset: u64) -> u64 {
        self.bytes(((offset + self.lead) / PAGE) as usize).end
    }
    /// Contiguous runs with the requested residency, clipped to the byte span.
    pub(super) fn runs(
        &self,
        range: Range<u64>,
        mapped: bool,
    ) -> impl Iterator<Item = Range<u64>> + '_ {
        let mut offset = range.start;
        std::iter::from_fn(move || {
            while offset < range.end && self.address(offset).is_some() != mapped {
                offset = self.next_page(offset).min(range.end);
            }
            let start = offset;
            while offset < range.end && self.address(offset).is_some() == mapped {
                offset = self.next_page(offset).min(range.end);
            }
            (start < offset).then_some(start..offset)
        })
    }
}

struct Change {
    index: usize,
    bytes: Range<u64>,
    old: Page,
    new: Option<PoolAddress>,
    cpu_mappable: bool,
}

impl Mapping {
    /// The bytes of the resident pages.
    pub(super) fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
    /// The page changes the applied `mappings` make.
    fn changes(&self, mappings: &[ImagePageMapping]) -> Result<Vec<Change>, TextureCacheError> {
        let mut changes = Vec::new();
        for &m in mappings {
            let end = (m.offset + m.size).min(self.size);
            if end <= m.offset {
                continue;
            }
            let first = ((m.offset + self.lead) / PAGE) as usize;
            let last = (end + self.lead).div_ceil(PAGE) as usize;
            for index in first..last {
                let bytes = self.bytes(index);
                if bytes.start < m.offset || bytes.end > end {
                    return Err(TextureCacheError::Unsupported(
                        "virtual image mapping splits a guest page",
                    ));
                }
                let old = self.pages[index];
                let new = m.address.map(|at| at.offset(bytes.start - m.offset));
                let cpu_mappable = m.cpu_mappable;
                if old.address != new || old.implicit || old.cpu_mappable != cpu_mappable {
                    changes.push(Change {
                        index,
                        bytes,
                        old,
                        new,
                        cpu_mappable,
                    });
                }
            }
        }
        if !changes.is_sorted_by_key(|c| c.index) {
            changes.sort_by_key(|c| c.index);
        }
        if changes
            .windows(2)
            .any(|pair| pair[0].index == pair[1].index)
        {
            let mut write = 0;
            for read in 0..changes.len() {
                if read + 1 < changes.len() && changes[read].index == changes[read + 1].index {
                    continue;
                }
                changes.swap(write, read);
                write += 1;
            }
            changes.truncate(write);
        }
        Ok(changes)
    }
}
impl GuestImage {
    /// Mapped page starts that can contain a write through the view. The first page
    /// can start inside a guest page when the reservation starts at a GOB offset.
    pub fn written_page_offsets(
        &self,
        range: ash::vk::ImageSubresourceRange,
        rectangle: Option<[u32; 4]>,
    ) -> Result<WrittenPages, HostDriverError> {
        let state = self.pages.as_ref().expect("a mapped image");
        let level = range.base_mip_level;
        let first = &self.layout.mips()[level as usize];
        let last = &self.layout.mips()[(level + range.level_count - 1) as usize];
        let stride = self.layout.layer_stride();
        // A write into a 3D texture names its depth slices as the layers of
        // a 2D-array view; it reaches every slice of the level, in layer 0,
        // whose boxes the written rectangle selects.
        let volume = self.info.target == crate::TextureTarget::Texture3D;
        let written = if volume {
            ash::vk::ImageSubresourceRange {
                base_array_layer: 0,
                layer_count: 1,
                ..range
            }
        } else {
            range
        };
        let (first_layer, last_layer, depth) = if volume {
            (0, 0, first.depth)
        } else {
            let first_layer = range.base_array_layer;
            (first_layer, first_layer + range.layer_count - 1, 1)
        };
        let mip_w = (self.layout.descriptor().width >> level).max(1);
        let mip_h = (self.layout.descriptor().height >> level).max(1);
        let rectangle = rectangle.filter(|&[x, y, width, height]| {
            range.level_count == 1
                && self.sample_grid.is_none()
                && !(x == 0 && y == 0 && width >= mip_w && height >= mip_h)
        });
        let bytes = if let Some([x, y, width, height]) = rectangle {
            let region = TexelRegion {
                level,
                layer: first_layer,
                offset: [x, y, 0],
                extent: [width, height, depth],
            };
            let bytes = self.layout.enclosing_gobs(region)?;
            bytes.start..bytes.end + (last_layer - first_layer) as usize * stride
        } else {
            first_layer as usize * stride + first.guest_offset
                ..last_layer as usize * stride + last.guest_offset + last.guest_size
        };
        let page = ((state.lead + bytes.start as u64) / PAGE) as usize;
        Ok(WrittenPages {
            bytes: state.bytes(page).start..bytes.end as u64,
            rectangle: rectangle.map(|rect| (written, rect)),
        })
    }
}

impl GuestImages {
    /// Creates the image of a virtual reservation. Initial holes read zero. Large eligible
    /// images bind device memory only for tiles touched by the supplied pages. Returns the image,
    /// the mappings as it applied them, and whether initial storage upload was performed or
    /// deferred. `before_load` runs before an upload reads guest memory, never for a deferred one.
    pub fn create_virtual(
        &self,
        info: TextureInfo,
        mark: PageMarks,
        mapping: Option<&[ImagePageMapping]>,
        tiled: bool,
        (initial_load, before_load): (VirtualInitialLoad, BeforeLoad<'_>),
        recorder: &mut DriverRecorder,
    ) -> Result<(GuestImage, AppliedMappings, VirtualInitialLoad), HostDriverError> {
        let mappings = mapping.unwrap_or(&[]);
        let layout = TextureLayout::new(info.layout_descriptor()?)?;
        let size = layout.guest_size() as u64;
        let lead = info.gpu_address % PAGE;
        if !lead.is_multiple_of(GOB_BYTES as u64) {
            return Err(Box::new(TextureCacheError::Unsupported(
                "virtual image offset within a GOB",
            )));
        }
        let mapped = mappings
            .iter()
            .filter(|m| m.address.is_some())
            .map(|m| m.size.min(size.saturating_sub(m.offset)))
            .sum::<u64>();
        let coverage = if tiled
            && info.gob == jinnxd_texture::GobArrangement::Turing
            && !info.format.is_compressed()
        {
            host::RangeMapping::SparseTiles
        } else if mapped == size {
            host::RangeMapping::Whole
        } else {
            host::RangeMapping::WithHoles
        };
        let residency = if info.format.format.is_depth_or_stencil()
            && size >= host::RESERVED_SPARSE_RESIDENT_BYTES
        {
            // Large reserved depth images require sparse storage for their attachment usage.
            ImageResidency::Sparse
        } else {
            host::residency(&self.context, &info, &layout, coverage, || true)?
        };
        if !host::fits_device(&self.context, &info, &layout, residency)? {
            return Err(Box::new(TextureCacheError::Unsupported(
                "virtual image exceeds device memory without sparse residency",
            )));
        }
        let mut image = self.allocate(info, layout, (residency, DeclaredViews::Image), recorder)?;
        let pages = (size + lead).div_ceil(PAGE) as usize;
        let mut mapping = Mapping {
            explicit: mapping.is_some(),
            tiled: coverage == host::RangeMapping::SparseTiles,
            lead,
            size,
            whole_write: 0,
            prepared: None,
            cpu: save::MappedPages::default(),
            runs: Vec::new(),
            free_runs: Vec::new(),
            page_run: vec![None; pages],
            shared: std::iter::repeat_with(|| None).take(pages).collect(),
            mark,
            first_load_deferred: false,
            pages: vec![Page::default(); pages],
            resident_bytes: 0,
            cpu_mappable_pages: Vec::new(),
        };
        // A fresh sparse tile is already zero. The always-bound mip tail and a full image
        // require explicit initialization wherever there is no initial mapping.
        if mapped < size {
            let native = image.image.info();
            if residency == ImageResidency::Full
                && (native.aspect() != ash::vk::ImageAspectFlags::COLOR
                    || native.transfer_block(native.aspect())?[..2] == [1, 1])
            {
                let mut view = image.base.clone();
                view.aspect = native.aspect();
                recorder.clear_virtual_image(image.load_view(view)?);
            } else {
                let mut at = 0;
                for m in mappings.iter().filter(|m| m.address.is_some()) {
                    if at < m.offset {
                        self.clear_pages(&mut image, at..m.offset.min(size), true, recorder)?;
                    }
                    at = (m.offset + m.size).min(size);
                }
                if at < size {
                    self.clear_pages(&mut image, at..size, true, recorder)?;
                }
            }
        }
        let effective_load = if initial_load == VirtualInitialLoad::Deferred
            && mapped == size
            && !tiled
            && image.raw.is_none()
        {
            VirtualInitialLoad::Deferred
        } else {
            before_load(recorder)?;
            VirtualInitialLoad::FromStorage
        };
        mapping.first_load_deferred = effective_load == VirtualInitialLoad::Deferred;
        image.pages = Some(Box::new(mapping));
        // The commands sent above for the new image precede this load.
        let load = image.begin_whole_load(recorder);
        let applied = self.change_pages(&mut image, mappings, effective_load, recorder)?;
        if effective_load == VirtualInitialLoad::Deferred {
            image.first_load = Some(load);
        } else {
            load.sent(recorder);
        }
        Ok((image, applied, effective_load))
    }

    /// Loads every mapped page of a virtual image whose initial storage upload was deferred.
    pub fn load_virtual_storage(
        &self,
        image: &mut GuestImage,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let changes: Vec<Change> = {
            let state = image.pages.as_mut().expect("a virtual image");
            state.first_load_deferred = false;
            RegionHandle::reprotect_all_clean(state.tracked_handles())?;
            state
                .pages
                .iter()
                .enumerate()
                .filter_map(|(index, &page)| {
                    page.address.map(|at| Change {
                        index,
                        bytes: state.bytes(index),
                        old: page,
                        new: Some(at),
                        cpu_mappable: page.cpu_mappable,
                    })
                })
                .collect()
        };
        if changes.is_empty() {
            return Ok(());
        }
        self.load_mapped_changes(image, &changes, recorder)
    }

    /// Rearms tracking on a virtual page whose initial storage load is still deferred, without
    /// uploading texels until the image is actually read or partially written.
    pub fn rearm_virtual_page(
        &self,
        image: &GuestImage,
        index: u32,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_ref().expect("a virtual image");
        if let Some(tracker) = state.tracked_handle(index as usize) {
            tracker.reprotect(false)?;
        }
        Ok(())
    }

    /// Has the next `reload_virtual_page` of page `index` load its run from the storage.
    pub fn stale_virtual_page(&self, image: &GuestImage, index: u32) {
        let state = image.pages.as_ref().expect("a virtual image");
        if let Some(tracker) = state.tracked_handle(index as usize) {
            tracker.force_dirty();
        }
    }

    /// Reloads the contiguous physical run containing a page that the CPU changed. A page with a
    /// GPU write that its storage lacks loads the texels the CPU stored.
    pub fn reload_virtual_page(
        &self,
        image: &mut GuestImage,
        index: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_ref().expect("a virtual image");
        let Some(slot) = state.run_slot(index as usize) else {
            return Ok(());
        };
        let Some(run) = state.runs[slot].as_ref() else {
            return Ok(());
        };
        if !run.handle.dirty() {
            return Ok(());
        }
        let first = run.pages.start;
        let whole = self.load_run_stores(image, (slot, 0), recorder)?;
        let state = image.pages.as_ref().expect("a virtual image");
        let offsets: smallvec::SmallVec<[u64; 16]> = whole
            .into_iter()
            .map(|rel| state.bytes(first + rel).start)
            .collect();
        if offsets.is_empty() {
            return Ok(());
        }
        self.reload_mapped_pages(image, &offsets, recorder)
    }

    /// A buffer in the physical pool supplied the mapped page's bytes.
    fn reload_mapped_page(
        &self,
        image: &mut GuestImage,
        offset: u64,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_ref().expect("a virtual image");
        let index = ((state.lead + offset) / PAGE) as usize;
        self.load_mapped_page(image, index, recorder)
    }

    /// A buffer in the physical pool supplied the bytes of `offsets` (sorted, deduplicated image
    /// offsets of `image`). Uses the GPU block-linear detile pass when the reloaded pages cover
    /// the whole image, and loads contiguous physical runs of the pages in one upload each
    /// otherwise.
    pub fn reload_mapped_pages(
        &self,
        image: &mut GuestImage,
        offsets: &[u64],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if offsets.len() <= 1 {
            if let Some(&offset) = offsets.first() {
                return self.reload_mapped_page(image, offset, recorder);
            }
            return Ok(());
        }
        let mut changes = smallvec::SmallVec::<[Change; 16]>::with_capacity(offsets.len());
        {
            let state = image.pages.as_mut().expect("a virtual image");
            state.flush_whole_write();
            for &offset in offsets {
                let index = ((state.lead + offset) / PAGE) as usize;
                let bytes = state.bytes(index);
                let page = &mut state.pages[index];
                let address = page.address.expect("a tracked physical page");
                page.saved = 0;
                page.write = 0;
                state.cpu.discard_write(index);
                changes.push(Change {
                    index,
                    bytes,
                    old: Page::default(),
                    new: Some(address),
                    cpu_mappable: false,
                });
            }
        }
        if self.try_load_whole_on_gpu(image, &changes, recorder)? {
            return Ok(());
        }
        let loads = changes
            .into_iter()
            .map(|change| (change.bytes, change.new.expect("a tracked physical page")));
        self.load_in_runs(image, loads, recorder)
    }

    /// The GPU wrote the image bytes `written` of the storage, each range within one mapped page
    /// and in ascending order. Begins their loads, rounded to whole GOBs. A save that reads the
    /// bytes meanwhile reads them again. Begin the loads of every image over the written bytes
    /// before reading any of them, or a save of another image can still replace them.
    pub fn begin_written_loads(
        &self,
        image: &GuestImage,
        written: impl Iterator<Item = Range<u64>>,
        recorder: &DriverRecorder,
    ) -> WrittenLoads {
        let gob = GOB_BYTES as u64;
        let state = image.pages.as_ref().expect("a virtual image");
        let loads: smallvec::SmallVec<[(Range<u64>, PoolAddress); 16]> = written
            .map(|bytes| {
                let start = bytes.start / gob * gob;
                let end = bytes.end.next_multiple_of(gob).min(state.size);
                let address = state.address(start).expect("a tracked physical page");
                (start..end, address)
            })
            .collect();
        let begun = loads
            .iter()
            .map(|(bytes, _)| image.begin_load(bytes.clone(), recorder))
            .collect();
        state.repeat_saves_over(&loads, &self.page_faults);
        WrittenLoads { loads, begun }
    }

    /// Loads the bytes of `written` and keeps the pages' own writes: a page ahead of its storage
    /// holds texels the storage lacks. Call it once the storage holds the bytes.
    pub fn load_written(
        &self,
        image: &mut GuestImage,
        written: WrittenLoads,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let ordered = self.renew_copies(image, &written.loads)?;
        self.load_in_runs(image, written.loads.into_iter(), recorder)?;
        drop(ordered);
        for load in written.begun {
            load.sent(recorder);
        }
        Ok(())
    }

    /// Loads image bytes from their storage, ranges that continue each other in one upload.
    fn load_in_runs(
        &self,
        image: &mut GuestImage,
        loads: impl Iterator<Item = (Range<u64>, PoolAddress)>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let max_run = (UPLOAD_PAGES as u64) * PAGE;
        let mut run: Option<(Range<u64>, PoolAddress)> = None;
        for (bytes, address) in loads {
            if let Some((ref mut run_bytes, run_addr)) = run {
                let run_len = run_bytes.end - run_bytes.start;
                let next_len = bytes.end - run_bytes.start;
                if run_bytes.end == bytes.start
                    && run_addr.pool == address.pool
                    && run_addr.address + run_len == address.address
                    && next_len <= max_run
                {
                    run_bytes.end = bytes.end;
                    continue;
                }
                let (bytes, addr) = run.take().unwrap();
                self.load_page(image, bytes, addr, recorder)?;
            }
            run = Some((bytes, address));
        }
        if let Some((bytes, addr)) = run {
            self.load_page(image, bytes, addr, recorder)?;
        }
        Ok(())
    }

    fn load_mapped_page(
        &self,
        image: &mut GuestImage,
        index: usize,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_mut().unwrap();
        state.flush_whole_write();
        let bytes = state.bytes(index);
        let page = &mut state.pages[index];
        let address = page.address.expect("a tracked physical page");
        page.saved = 0;
        page.write = 0;
        state.cpu.discard_write(index);
        self.load_page(image, bytes, address, recorder)
    }

    /// Replaces mapped ranges in command order. GPU-written outgoing pages reach their old
    /// physical addresses before incoming texels replace them. Returns the mappings as the
    /// image applied them, for every other record of the same mapping.
    pub fn map_virtual(
        &self,
        image: &mut GuestImage,
        mappings: &[ImagePageMapping],
        recorder: &mut DriverRecorder,
    ) -> Result<AppliedMappings, HostDriverError> {
        image.pages.as_mut().expect("a virtual image").explicit = true;
        self.change_pages(image, mappings, VirtualInitialLoad::FromStorage, recorder)
    }

    /// Applies `mappings` to the image's pages. One hold of the finalized-pool record decides
    /// which ranges are holes; the returned mappings carry that decision to the caller's other
    /// records, so a finalize between them cannot make them disagree.
    fn change_pages(
        &self,
        image: &mut GuestImage,
        mappings: &[ImagePageMapping],
        initial_load: VirtualInitialLoad,
        recorder: &mut DriverRecorder,
    ) -> Result<AppliedMappings, HostDriverError> {
        let state = image.pages.as_ref().ok_or(TextureCacheError::Unsupported(
            "page mapping of a nonvirtual image",
        ))?;
        let applied: AppliedMappings = {
            let held = self.finalized.hold();
            mappings.iter().map(|&m| held.applied(m)).collect()
        };
        let changes = state.changes(&applied)?;
        if changes.is_empty() {
            return Ok(applied);
        }
        let sparse = image.image.info().residency == ImageResidency::Sparse;
        let mut adds = Vec::new();
        let mut removes = Vec::new();
        let mut unshare = Vec::new();
        if sparse {
            for c in &changes {
                if let Some(tile) = &state.shared[c.index] {
                    unshare.push(jinnxd_vulkan::driver::TileBinding {
                        region: tile.region,
                        backing: None,
                    });
                    if c.new.is_some() {
                        adds.push(tile.region);
                    }
                    continue;
                }
                let regions = match (c.old.is_resident(), c.new.is_some()) {
                    (false, true) => &mut adds,
                    (true, false) => &mut removes,
                    _ => continue,
                };
                image::texture_tiles::page_regions(&image.layout, c.bytes.clone(), regions)?;
            }
        }
        if sparse {
            recorder.bind_shared_tiles(&image.image, unshare)?;
            recorder.map_image_regions(&image.image, adds, removes)?;
        }
        let state = image.pages.as_mut().expect("a virtual image");
        let mut affected_runs: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::new();
        for change in &changes {
            state.shared[change.index] = None;
            if let Some(slot) = state.run_slot(change.index)
                && affected_runs.last() != Some(&slot)
            {
                affected_runs.push(slot);
            }
        }
        if affected_runs.len() > 1 && !affected_runs.is_sorted() {
            affected_runs.sort_unstable();
            affected_runs.dedup();
        }
        let specs = plan_run_specs(state, &changes, &affected_runs);
        let InstalledRuns {
            new_clean_slots,
            mut dirty_marks,
            handoffs,
        } = self.install_tracked_runs(state, specs)?;
        self.retire_affected_runs(state, &affected_runs, &handoffs, &mut dirty_marks)?;
        if !new_clean_slots.is_empty() {
            RegionHandle::reprotect_all_clean(
                new_clean_slots
                    .iter()
                    .filter_map(|&slot| state.runs[slot].as_ref().map(|run| &*run.handle)),
            )?;
        }
        if initial_load == VirtualInitialLoad::FromStorage {
            self.load_mapped_changes(image, &changes, recorder)?;
        }
        let state = image.pages.as_mut().unwrap();
        state.flush_whole_write();
        let mut cpu_mappable_changed = false;
        for c in &changes {
            cpu_mappable_changed |= c.old.cpu_mappable || c.cpu_mappable;
            let bytes = c.bytes.end - c.bytes.start;
            match (c.old.is_resident(), c.new.is_some()) {
                (false, true) => state.resident_bytes += bytes,
                (true, false) => state.resident_bytes -= bytes,
                _ => {}
            }
            state.pages[c.index] = Page {
                address: c.new,
                implicit: false,
                cpu_mappable: c.cpu_mappable,
                write: 0,
                saved: 0,
            };
        }
        if cpu_mappable_changed {
            state.cpu_mappable_pages.clear();
            for (index, page) in state.pages.iter().enumerate() {
                if page.address.is_some() && page.cpu_mappable && state.run_slot(index).is_some() {
                    state.cpu_mappable_pages.push(index);
                }
            }
        }
        for page_index in dirty_marks {
            (state.mark)(PageMark::Written(page_index));
        }
        Ok(applied)
    }

    fn install_tracked_runs(
        &self,
        state: &mut Mapping,
        specs: Vec<RunSpec>,
    ) -> Result<InstalledRuns, HostDriverError> {
        let mut result = InstalledRuns::default();
        if specs.is_empty() {
            return Ok(result);
        }
        let handles = self.begin_run_tracking(&specs)?;
        // Tracking starts without the finalized record lock. A new run whose pool was finalized
        // since `changes` were built drops its handle and skips tracking.
        let mut discarded_finalized = Vec::new();
        let mut installed = Vec::new();
        {
            let held = self.finalized.hold();
            for (spec, handle) in specs.into_iter().zip(handles) {
                if matches!(spec.kind, RunKind::New) && held.finalized(spec.pool) {
                    discarded_finalized.push(handle);
                    continue;
                }
                let mark = state.mark.clone();
                let rep = spec.pages.start as u32;
                handle.register_dirty_event(Arc::new(move || mark(PageMark::Written(rep))));
                installed.push((spec, Arc::new(handle)));
            }
        }
        if !discarded_finalized.is_empty() {
            RegionHandle::dispose_all(&discarded_finalized)?;
        }
        let mut to_arm: smallvec::SmallVec<[Arc<RegionHandle>; 4]> = smallvec::SmallVec::new();
        let mut arm_actions: smallvec::SmallVec<[Option<FallibleRegionSignal>; 4]> =
            smallvec::SmallVec::new();
        for (spec, handle) in installed {
            match spec.kind {
                RunKind::New => {
                    let slot = state.allocate_run_slot(TrackedRun {
                        pages: spec.pages,
                        cpu_mappable: spec.cpu_mappable,
                        phys_start: spec.phys_start,
                        bytes_start: spec.bytes_start,
                        first_page_bytes: spec.first_page_bytes,
                        total_bytes: spec.total_bytes,
                        pool: spec.pool,
                        handle,
                    });
                    result.new_clean_slots.push(slot);
                }
                RunKind::Surviving { old_slot } => {
                    // Arm the replacement handle clean while the old run still tracks writes;
                    // `retire_affected_runs` propagates any write captured by `old_run` after
                    // disposing it so no concurrent CPU write can fall between the two handles.
                    handle.reprotect(false)?;
                    let new_slot = state.allocate_run_slot(TrackedRun {
                        pages: spec.pages.clone(),
                        cpu_mappable: spec.cpu_mappable,
                        phys_start: spec.phys_start,
                        bytes_start: spec.bytes_start,
                        first_page_bytes: spec.first_page_bytes,
                        total_bytes: spec.total_bytes,
                        pool: spec.pool,
                        handle: handle.clone(),
                    });
                    if let Some(action) = state.cpu.copy_surviving_save(
                        old_slot,
                        new_slot,
                        state.runs[new_slot].as_ref().unwrap(),
                        &self.page_faults,
                        &mut state.pages,
                    ) {
                        to_arm.push(handle);
                        arm_actions.push(Some(action));
                    }
                    result.handoffs.push(RunHandoff {
                        old_slot,
                        new_slot,
                        pages: spec.pages,
                    });
                }
            }
        }
        if !to_arm.is_empty() {
            let to_arm = to_arm.iter().map(|handle| &**handle);
            RegionHandle::register_fallible_actions_batch(to_arm.zip(arm_actions))?;
        }
        Ok(result)
    }

    /// Starts one tracking handle per run in `specs`, in their order: device-only runs track
    /// only managed writes.
    fn begin_run_tracking(&self, specs: &[RunSpec]) -> Result<Vec<RegionHandle>, HostDriverError> {
        let begin = |cpu_mappable: bool, flags: RegionFlags| {
            let ranges: Vec<(u64, u64)> = specs
                .iter()
                .filter(|spec| spec.cpu_mappable == cpu_mappable)
                .map(|spec| (spec.phys_start, spec.total_bytes))
                .collect();
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            self.context
                .memory
                .begin_tracking_batch(&ranges, HOST_DRIVER_IMAGE_RESOURCE, flags)
        };
        let mut cpu = begin(true, RegionFlags::MARKED_ON_LANDING)?.into_iter();
        let mut device_only = begin(
            false,
            RegionFlags::MARKED_ON_LANDING | RegionFlags::MANAGED_ONLY,
        )?
        .into_iter();
        Ok(specs
            .iter()
            .map(|spec| {
                let handles = if spec.cpu_mappable {
                    &mut cpu
                } else {
                    &mut device_only
                };
                handles.next().expect("one handle per run")
            })
            .collect())
    }

    fn retire_affected_runs(
        &self,
        state: &mut Mapping,
        affected_runs: &[usize],
        handoffs: &[RunHandoff],
        dirty_marks: &mut smallvec::SmallVec<[u32; 4]>,
    ) -> Result<(), HostDriverError> {
        if affected_runs.is_empty() {
            return Ok(());
        }
        let old_runs: smallvec::SmallVec<[(usize, TrackedRun); 8]> = affected_runs
            .iter()
            .filter_map(|&old_slot| Some((old_slot, state.take_run_slot(old_slot)?)))
            .collect();
        let armed_old: smallvec::SmallVec<[(&RegionHandle, Option<FallibleRegionSignal>); 8]> =
            old_runs
                .iter()
                .filter(|(old_slot, _)| state.cpu.has_run(*old_slot))
                .map(|(_, run)| (&*run.handle, None))
                .collect();
        if !armed_old.is_empty() {
            RegionHandle::register_fallible_actions_batch(armed_old)?;
        }
        for handoff in handoffs {
            state.cpu.sync_surviving_saved(
                handoff.old_slot,
                handoff.new_slot,
                &handoff.pages,
                &mut state.pages,
            );
        }
        state.cpu.remove_runs(
            old_runs.iter().map(|(old_slot, _)| *old_slot),
            &self.page_faults,
        );
        RegionHandle::dispose_all(old_runs.iter().map(|(_, run)| &*run.handle))?;
        for (old_slot, old_run) in &old_runs {
            if old_run.handle.dirty() {
                for handoff in handoffs.iter().filter(|h| h.old_slot == *old_slot) {
                    if let Some(new_run) = state.runs[handoff.new_slot].as_ref() {
                        new_run.handle.reprotect(true)?;
                        dirty_marks.push(handoff.pages.start as u32);
                    }
                }
            }
        }
        Ok(())
    }

    /// Uploads (or clears) the mapped page changes from guest storage into `image`.
    fn load_mapped_changes(
        &self,
        image: &mut GuestImage,
        changes: &[Change],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if self.try_load_whole_on_gpu(image, changes, recorder)? {
            return Ok(());
        }
        // Adjacent guest pages make one upload while their physical addresses continue.
        // Keep the temporary host buffer bounded even for a mapping of the whole atlas.
        for group in changes.chunks(UPLOAD_PAGES) {
            let mut pages = group.iter().peekable();
            while let Some(first) = pages.next() {
                let mut bytes = first.bytes.clone();
                while let Some(next) = pages.peek()
                    && bytes.end == next.bytes.start
                    && next.new == first.new.map(|at| at.offset(bytes.end - bytes.start))
                {
                    bytes.end = next.bytes.end;
                    pages.next();
                }
                if let Some(at) = first.new {
                    self.load_page(image, bytes, at, recorder)?;
                } else {
                    self.clear_pages(image, bytes, false, recorder)?;
                }
            }
        }
        Ok(())
    }

    /// Discards copies written to unbacked bytes sharing a host allocation with mapped pages.
    pub fn discard_unmapped_write(
        &self,
        image: &mut GuestImage,
        region: TexelRegion,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_ref().expect("a virtual image");
        let bytes = image.layout.region_bytes(region)?;
        let mut erase = smallvec::SmallVec::<[TexelRegion; 4]>::new();
        for gap in state.runs(bytes.start as u64..bytes.end as u64, false) {
            let mut at = gap.start;
            while at < gap.end {
                let end = (at + 4 * 1024 * 1024).min(gap.end);
                for part in image.layout.texel_regions(at as usize..end as usize)? {
                    erase.extend(super::blocks::intersection(region, part));
                }
                at = end;
            }
        }
        for part in erase {
            let upload = texture_upload::clear_region(&image.image.info(), image.conversion, part)?;
            image.record(
                upload,
                (LoadOrder::InCommandOrder, LargeLevels::Convert),
                recorder,
            )?;
        }
        Ok(())
    }

    /// Backs the texels of a GPU write made before a virtual reservation's first explicit map.
    /// A resident page takes one tile reference for the lifetime of that initial backing.
    pub fn prepare_virtual_write(
        &self,
        image: &mut GuestImage,
        region: TexelRegion,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let state = image.pages.as_mut().expect("a reserved image");
        if state.prepared == Some(region) {
            return Ok(());
        }
        let bytes = image.layout.region_bytes(region)?;
        let first = (bytes.start as u64 + state.lead) / PAGE;
        let end = (bytes.end as u64 + state.lead).div_ceil(PAGE);
        let sparse = image.image.info().residency == ImageResidency::Sparse;
        let mut add = Vec::new();
        for index in first as usize..end as usize {
            if state.pages[index].is_resident() {
                continue;
            }
            let bytes = state.bytes(index);
            let selected = image
                .layout
                .texel_regions(bytes.start as usize..bytes.end as usize)?
                .any(|part| super::blocks::intersection(part, region).is_some());
            if selected {
                state.pages[index].implicit = true;
                state.resident_bytes += bytes.end - bytes.start;
                if sparse {
                    image::texture_tiles::page_regions(&image.layout, bytes, &mut add)?;
                }
            }
        }
        if !add.is_empty() {
            recorder.map_image_regions(&image.image, add, Vec::new())?;
        }
        state.prepared = Some(region);
        Ok(())
    }

    /// Reload a completed buffer write over ordinary texture storage at `address`; finalized
    /// storage loads nothing. Common block-linear layouts need only its containing GOBs,
    /// including the untouched bytes around the write.
    pub fn reload_storage(
        &self,
        image: &mut GuestImage,
        address: PoolAddress,
        bytes: Range<u64>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let layout = image.layout.descriptor();
        let partial = matches!(
            image.conversion,
            texture_upload::Conversion::Direct
                | texture_upload::Conversion::DepthStencil(_)
                | texture_upload::Conversion::Astc(_)
                | texture_upload::Conversion::AstcBc7(_)
        ) && !image.layout.is_3d()
            && matches!(
                layout.memory_layout,
                jinnxd_texture::MemoryLayout::BlockLinear { .. }
            )
            && jinnxd_texture::GOB_ROW_BYTES.is_multiple_of(layout.bytes_per_block as usize)
            && image.image.info().samples == ash::vk::SampleCountFlags::TYPE_1
            && image.sample_grid.is_none();
        if partial {
            let gob = GOB_BYTES as u64;
            let mut at = bytes.start / gob * gob;
            let end = bytes
                .end
                .next_multiple_of(gob)
                .min(image.layout.guest_size() as u64);
            while at < end {
                let next = (at + PAGE).min(end);
                self.load_page(image, at..next, address.offset(at), recorder)?;
                at = next;
            }
        } else {
            let regions: smallvec::SmallVec<[_; 2]> = image
                .layout
                .regions()
                .enumerate()
                .filter_map(|(index, range)| {
                    ((range.start as u64) < bytes.end && bytes.start < range.end as u64)
                        .then_some(index as u32)
                })
                .collect();
            for region in regions {
                self.reload(image, address, (region, LargeLevels::Convert), recorder)?;
            }
        }
        Ok(())
    }

    /// Loads a whole direct 2D block-linear virtual image (contiguous or multi-run physical
    /// mappings covering `0..guest_size`) by copying each physical run sequentially into the
    /// staging and deswizzling on the GPU (`load_block_linear`).
    fn try_load_whole_on_gpu(
        &self,
        image: &mut GuestImage,
        changes: &[Change],
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        let Some(plan) = whole_gpu_load(image, changes, recorder) else {
            return Ok(false);
        };
        self.load_whole_on_gpu(image, plan, recorder)?;
        Ok(true)
    }

    /// Uploads the runs of a whole-image GPU load and records its GPU loads, then loads its CPU
    /// regions.
    fn load_whole_on_gpu(
        &self,
        image: &mut GuestImage,
        WholeGpuLoad {
            runs,
            gpu_slices,
            cpu_ranges,
            staged_end,
        }: WholeGpuLoad,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        recorder.reserve_staging(staged_end)?;
        let staged = {
            let held = self.finalized.hold_to_read(&self.context)?;
            if runs.iter().all(|(_, _, at)| held.finalized(at.pool)) {
                return Ok(());
            }
            recorder.stage_with(staged_end as usize, |out| -> Result<(), HostDriverError> {
                for &(start, end, at) in &runs {
                    if start >= staged_end {
                        break;
                    }
                    let slice_end = end.min(staged_end);
                    let dst = &mut out[start as usize..slice_end as usize];
                    if held.finalized(at.pool) {
                        dst.fill(0);
                    } else {
                        let span = MultiRange::new(at.address, slice_end - start);
                        image::read_into_waited(&self.context, &span, dst)?;
                    }
                }
                Ok(())
            })?
        };
        let load = image.begin_whole_load(recorder);
        let storage = image.image.info();
        let base = image.base.clone();
        let target = texture_upload::UploadTarget {
            image: &storage,
            base: &base,
        };
        for gpu_slice in gpu_slices {
            let (layer, level) = gpu_slice.layer_level;
            let (view_info, _) = texture_upload::slice_target(target, layer, level);
            let view = image.load_view(view_info)?;
            let (start, size) = gpu_slice.span;
            recorder.load_block_linear(
                (view, [0; 3]),
                staged.slice(start..start + size),
                gpu_slice.slice,
                LoadOrder::InCommandOrder,
            );
        }
        if !cpu_ranges.is_empty() {
            // Loads on the CPU the tail mip regions whose rows are narrower than the 16-byte
            // segment of the GPU load.
            for range in &cpu_ranges {
                for &(start, end, at) in &runs {
                    let clip_start = range.start.max(start);
                    let clip_end = range.end.min(end);
                    if clip_start < clip_end {
                        self.load_page(
                            image,
                            clip_start..clip_end,
                            at.offset(clip_start - start),
                            recorder,
                        )?;
                    }
                }
            }
        }
        load.sent(recorder);
        Ok(())
    }

    /// Loads image bytes `bytes` from their storage at `address`; finalized storage loads
    /// nothing.
    fn load_page(
        &self,
        image: &mut GuestImage,
        bytes: Range<u64>,
        address: PoolAddress,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let regions: smallvec::SmallVec<[_; 4]> = image
            .layout
            .texel_regions(bytes.start as usize..bytes.end as usize)?
            .collect();
        if regions.is_empty() {
            return Ok(());
        }
        if self.try_gpu_load_page(image, &bytes, address, &regions, recorder)? {
            return Ok(());
        }
        let mut scratch = self.load_scratch.borrow_mut();
        let loaded = self.load_page_on_cpu(image, bytes, address, &regions, &mut scratch, recorder);
        if scratch.capacity() > LOAD_SCRATCH_BYTES {
            scratch.truncate(LOAD_SCRATCH_BYTES);
            scratch.shrink_to(LOAD_SCRATCH_BYTES);
        }
        loaded
    }

    /// Reads image bytes `bytes` from their storage at `address` into `scratch` and uploads the
    /// texels of `regions`; finalized storage loads nothing.
    fn load_page_on_cpu(
        &self,
        image: &mut GuestImage,
        bytes: Range<u64>,
        address: PoolAddress,
        regions: &[TexelRegion],
        scratch: &mut Vec<u8>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let start = bytes.start as usize;
        let len = (bytes.end - bytes.start) as usize;
        if scratch.len() < len {
            scratch
                .try_reserve(len - scratch.len())
                .map_err(|_| TextureCacheError::HostMemory)?;
            scratch.resize(len, 0);
        }
        let guest = &mut scratch[..len];
        {
            let held = self.finalized.hold_to_read(&self.context)?;
            if held.finalized(address.pool) {
                return Ok(());
            }
            image::read_into_waited(
                &self.context,
                &MultiRange::new(address.address, bytes.end - bytes.start),
                guest,
            )?;
        }
        let guest: &[u8] = guest;
        let load = image.begin_load(bytes.clone(), recorder);
        image.reload_raw(
            bytes.start as usize..bytes.end as usize,
            Some(guest),
            recorder,
        )?;
        for &texels in regions {
            let size = image.layout.region_size(texels);
            if matches!(image.conversion, texture_upload::Conversion::Direct) {
                let staged = recorder.stage_with(size, |out| -> Result<(), HostDriverError> {
                    Ok(image.layout.linearize_region(texels, start, guest, out)?)
                })?;
                let (target, offset, extent) =
                    texture_upload::region_target(&image.image.info(), texels);
                let view = image.load_view(target)?;
                recorder.copy_buffer_image(
                    staged,
                    &view,
                    (offset, extent),
                    (0, 0),
                    BufferImageDirection::IntoImage,
                );
                continue;
            }
            let blocks = texture_upload::upload_bytes(size, |host| {
                Ok(image.layout.linearize_region(texels, start, guest, host)?)
            })?;
            let upload = texture_upload::upload_region(
                self.context.renderer.device(),
                &image.image.info(),
                (image.conversion, self.context.astc_converter()),
                texels,
                blocks,
            )?;
            image.record(
                upload,
                (LoadOrder::InCommandOrder, LargeLevels::Convert),
                recorder,
            )?;
        }
        load.sent(recorder);
        Ok(())
    }

    /// Reads `bytes` directly into staging and detiles `regions` on the GPU when every
    /// region fits a 2D direct block-linear pass; finalized storage loads nothing and returns
    /// `true`.
    fn try_gpu_load_page(
        &self,
        image: &mut GuestImage,
        bytes: &Range<u64>,
        address: PoolAddress,
        regions: &[TexelRegion],
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        let len = (bytes.end - bytes.start) as usize;
        if !matches!(image.conversion, texture_upload::Conversion::Direct)
            || image.layout.is_3d()
            || image.sample_grid.is_some()
            || image.image.info().samples != ash::vk::SampleCountFlags::TYPE_1
            || image.raw.is_some()
            || !recorder.block_linear_ready()
            || len as u64 > recorder.max_staged_bytes()
        {
            return Ok(false);
        }
        let start = bytes.start as usize;
        let mut gpu_slices = smallvec::SmallVec::<
            [(TexelRegion, jinnxd_vulkan::graphics::BlockLinearSlice); 4],
        >::with_capacity(regions.len());
        for &region in regions {
            let Some(slice) = gpu_region_slice(&image.layout, start, region) else {
                return Ok(false);
            };
            if !slice.fits(len as u64) {
                return Ok(false);
            }
            gpu_slices.push((region, slice));
        }
        recorder.reserve_staging(len as u64)?;
        let staged = {
            let held = self.finalized.hold_to_read(&self.context)?;
            if held.finalized(address.pool) {
                return Ok(true);
            }
            recorder.stage_with(len, |out| -> Result<(), HostDriverError> {
                Ok(image::read_into_waited(
                    &self.context,
                    &MultiRange::new(address.address, bytes.end - bytes.start),
                    out,
                )?)
            })?
        };
        let load = image.begin_load(bytes.clone(), recorder);
        let storage = image.image.info();
        for (region, slice) in gpu_slices {
            let (target, offset, _) = texture_upload::region_target(&storage, region);
            let view = image.load_view(target)?;
            recorder.load_block_linear(
                (view, offset),
                staged.clone(),
                slice,
                LoadOrder::InCommandOrder,
            );
        }
        load.sent(recorder);
        Ok(true)
    }
    fn clear_pages(
        &self,
        image: &mut GuestImage,
        bytes: Range<u64>,
        fresh: bool,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let load = image.begin_load(bytes.clone(), recorder);
        image.reload_raw(bytes.start as usize..bytes.end as usize, None, recorder)?;
        let mut regions = Vec::new();
        image::texture_tiles::page_regions(&image.layout, bytes, &mut regions)?;
        let first = if fresh { image.image.tiled_levels() } else { 0 };
        for region in regions.into_iter().filter(|r| r.level >= first) {
            let upload = texture_upload::clear_region(
                &image.image.info(),
                image.conversion,
                image::texture_tiles::texel_region(region),
            )?;
            image.record(
                upload,
                (LoadOrder::InCommandOrder, LargeLevels::Convert),
                recorder,
            )?;
        }
        load.sent(recorder);
        Ok(())
    }
    /// Reads back the texels of `pages`, each a storage address and the image bytes stored
    /// there, in command order.
    fn read_pages(
        &self,
        image: &mut GuestImage,
        pages: &[(PoolAddress, Range<u64>)],
        recorder: &mut DriverRecorder,
    ) -> Result<Vec<page_read::PageRead>, HostDriverError> {
        prepare_page_reads(image, pages, |prepared, _| {
            prepared.read(|reads| Ok(recorder.read_image_regions(reads)?))
        })
    }
    /// Starts asynchronous readbacks of `pages` in command order without waiting for completion.
    fn start_read_pages(
        &self,
        image: &mut GuestImage,
        pages: &[(PoolAddress, Range<u64>)],
        recorder: &mut DriverRecorder,
    ) -> Result<Vec<page_read::PendingPageRead>, HostDriverError> {
        prepare_page_reads(image, pages, |prepared, layout| {
            prepared.start(
                layout,
                |reads| Ok(recorder.start_read_image_regions(reads)?),
            )
        })
    }
}

/// Prepares the reads of `pages` of `image`, each a storage address and the image bytes stored
/// there, in batches of `UPLOAD_PAGES`, and reads each batch with `read`, which takes the image's
/// layout.
fn prepare_page_reads<T>(
    image: &mut GuestImage,
    pages: &[(PoolAddress, Range<u64>)],
    mut read: impl FnMut(page_read::PreparedRead, &TextureLayout) -> Result<T, HostDriverError>,
) -> Result<Vec<T>, HostDriverError> {
    let raw = image.converted_astc() && image.raw.is_some();
    let mut views = std::mem::take(&mut image.load_views);
    let native = image.storage_image();
    let target = page_read::Storage {
        base: &image.base,
        layout: &image.layout,
        raw,
        conversion: image.conversion,
    };
    let mut reads = Vec::new();
    for batch in pages.chunks(UPLOAD_PAGES) {
        let prepared = target.prepare_reads(
            |info| super::cached_view(&mut views, native, info),
            batch.iter().cloned(),
            |r| image.raw_regions(r),
        )?;
        if let Some(prepared) = prepared {
            reads.push(read(prepared, &image.layout)?);
        }
    }
    image.load_views = views;
    Ok(reads)
}

/// Builds the GPU block-linear slice parameters for one `region` produced by
/// `TextureLayout::texel_regions` over a guest upload starting at image byte `start`.
fn gpu_region_slice(
    layout: &TextureLayout,
    start: usize,
    region: TexelRegion,
) -> Option<jinnxd_vulkan::graphics::BlockLinearSlice> {
    let descriptor = layout.descriptor();
    let jinnxd_texture::MemoryLayout::BlockLinear { gob, .. } = descriptor.memory_layout else {
        return None;
    };
    let mip = layout.mips().get(region.level as usize)?;
    let bpp = descriptor.bytes_per_block;
    if !jinnxd_texture::GOB_ROW_BYTES.is_multiple_of(bpp as usize) {
        return None;
    }
    let gob_blocks_y = mip.gob_blocks_y;
    if gob_blocks_y == 0 || mip.gob_blocks_z != 1 {
        return None;
    }
    let blocks_per_col = (jinnxd_texture::GOB_ROW_BYTES / bpp as usize) as u32;
    let block_col = region.offset[0] / descriptor.block_width;
    let block_row_y = region.offset[1] / descriptor.block_height;
    if !block_col.is_multiple_of(blocks_per_col)
        || !block_row_y.is_multiple_of(jinnxd_texture::GOB_ROWS as u32)
    {
        return None;
    }
    let gob_col = block_col / blocks_per_col;
    let gob_row = block_row_y / jinnxd_texture::GOB_ROWS as u32;
    let block_row = gob_row / gob_blocks_y;
    let first_gob = gob_row % gob_blocks_y;
    let col_end = (region.offset[0] + region.extent[0]).div_ceil(descriptor.block_width);
    let row_end = (region.offset[1] + region.extent[1]).div_ceil(descriptor.block_height);
    let column_blocks = col_end - block_col;
    let row_blocks = row_end - block_row_y;
    let raw_row_bytes = u64::from(column_blocks) * u64::from(bpp);
    if (gob_col != 0 || first_gob != 0)
        && row_blocks > (gob_blocks_y - first_gob) * jinnxd_texture::GOB_ROWS as u32
    {
        return None;
    }
    if first_gob != 0 && raw_row_bytes > jinnxd_texture::GOB_ROW_BYTES as u64 {
        return None;
    }
    let gob_block = GOB_BYTES * gob_blocks_y as usize * mip.gob_blocks_z as usize;
    let guest_byte = region.layer as usize * layout.layer_stride()
        + mip.guest_offset
        + block_row as usize * mip.row_of_gobs
        + gob_col as usize * gob_block
        + first_gob as usize * GOB_BYTES;
    let offset_in_upload = guest_byte.checked_sub(start)?;
    let segment = jinnxd_texture::SEGMENT_BYTES;
    if !offset_in_upload.is_multiple_of(segment) {
        return None;
    }
    let segment_bytes = segment as u64;
    let (row_bytes, row_length) = if raw_row_bytes.is_multiple_of(segment_bytes) {
        (raw_row_bytes, 0)
    } else if segment_bytes.is_multiple_of(u64::from(bpp)) {
        let padded = raw_row_bytes.next_multiple_of(segment_bytes);
        let texels = (padded / u64::from(bpp)) * u64::from(descriptor.block_width);
        (padded, u32::try_from(texels).ok()?)
    } else {
        (raw_row_bytes, 0)
    };
    Some(jinnxd_vulkan::graphics::BlockLinearSlice {
        base: u32::try_from(offset_in_upload).ok()?,
        rows: row_blocks,
        row_bytes: u32::try_from(row_bytes).ok()?,
        row_length,
        gob_height: gob_blocks_y,
        row_of_gobs: u32::try_from(mip.row_of_gobs).ok()?,
        column_stride: u32::try_from(gob_block).ok()?,
        arrangement: gob,
        extent: [region.extent[0], region.extent[1], 1],
    })
}

/// A whole-image GPU load: the coalesced physical runs covering the image, the slices the GPU
/// loads, the regions loaded on the CPU and the bytes uploaded.
struct WholeGpuLoad {
    runs: smallvec::SmallVec<[(u64, u64, PoolAddress); 8]>,
    gpu_slices: smallvec::SmallVec<[super::GpuSlice; 8]>,
    cpu_ranges: smallvec::SmallVec<[Range<u64>; 4]>,
    staged_end: u64,
}

/// The whole-image GPU load of `image` for `changes`, when the image can take one: a direct,
/// single-sample 2D image whose changes map all of it, with at least one slice the GPU loads.
fn whole_gpu_load(
    image: &GuestImage,
    changes: &[Change],
    recorder: &DriverRecorder,
) -> Option<WholeGpuLoad> {
    if !matches!(image.conversion, texture_upload::Conversion::Direct)
        || image.layout.is_3d()
        || image.sample_grid.is_some()
        || image.image.info().samples != ash::vk::SampleCountFlags::TYPE_1
        || image.raw.is_some()
        || !recorder.block_linear_ready()
    {
        return None;
    }
    let first = changes.first()?;
    let total_size = image.layout.guest_size() as u64;
    if first.bytes.start != 0 || total_size == 0 {
        return None;
    }
    // Coalesce contiguous physical runs covering 0..total_size with no holes.
    let mut runs = smallvec::SmallVec::<[(u64, u64, PoolAddress); 8]>::new();
    let mut covered = 0u64;
    for change in changes {
        let at = change.new?;
        if change.bytes.start != covered {
            return None;
        }
        if let Some(last) = runs.last_mut()
            && last.2.pool == at.pool
            && last.2.address + (last.1 - last.0) == at.address
        {
            last.1 = change.bytes.end;
        } else {
            runs.push((change.bytes.start, change.bytes.end, at));
        }
        covered = change.bytes.end;
    }
    if covered != total_size {
        return None;
    }
    let region_count = image.layout.regions().count();
    let mut gpu_slices = smallvec::SmallVec::<[super::GpuSlice; 8]>::with_capacity(region_count);
    let mut cpu_ranges = smallvec::SmallVec::<[Range<u64>; 4]>::new();
    let mut staged_end = 0u64;
    let max_staged = recorder.max_staged_bytes();
    for region in 0..region_count as u32 {
        if let Some(gpu_slice) = super::gpu_slice(&image.layout, 0, region)
            && gpu_slice.slice.fits(gpu_slice.span.1)
            && gpu_slice.span.0 + gpu_slice.span.1 <= total_size
            && gpu_slice.span.0 + gpu_slice.span.1 <= max_staged
        {
            staged_end = staged_end.max(gpu_slice.span.0 + gpu_slice.span.1);
            gpu_slices.push(gpu_slice);
        } else if let Some(range) = image.layout.region(region as usize) {
            cpu_ranges.push(range.start as u64..range.end as u64);
        } else {
            return None;
        }
    }
    if gpu_slices.is_empty() {
        return None;
    }
    Some(WholeGpuLoad {
        runs,
        gpu_slices,
        cpu_ranges,
        staged_end,
    })
}

#[derive(Clone, Copy)]
enum RunKind {
    New,
    Surviving { old_slot: usize },
}

struct RunSpec {
    pages: Range<usize>,
    cpu_mappable: bool,
    phys_start: u64,
    bytes_start: u64,
    first_page_bytes: u64,
    total_bytes: u64,
    pool: PoolRegistration,
    kind: RunKind,
}

struct RunHandoff {
    old_slot: usize,
    new_slot: usize,
    pages: Range<usize>,
}

#[derive(Default)]
struct InstalledRuns {
    new_clean_slots: smallvec::SmallVec<[usize; 8]>,
    dirty_marks: smallvec::SmallVec<[u32; 4]>,
    handoffs: smallvec::SmallVec<[RunHandoff; 4]>,
}

/// Groups the surviving sub-runs of modified tracked runs, and the newly mapped pages of
/// `changes` into runs (see [`TrackedRun`]).
fn plan_run_specs(state: &Mapping, changes: &[Change], affected_runs: &[usize]) -> Vec<RunSpec> {
    let mut specs = Vec::new();
    for &old_slot in affected_runs {
        let old_run = state.runs[old_slot].as_ref().expect("a live tracked run");
        let old_pages = old_run.pages.clone();
        let pool = old_run.pool;
        let cpu_mappable = old_run.cpu_mappable;
        let mut push_surviving = |pages: Range<usize>| {
            let phys_start = state.pages[pages.start]
                .address
                .expect("a surviving tracked page")
                .address;
            let first_bytes = state.bytes(pages.start);
            let last_bytes = state.bytes(pages.end - 1);
            specs.push(RunSpec {
                pages,
                cpu_mappable,
                phys_start,
                bytes_start: first_bytes.start,
                first_page_bytes: first_bytes.end - first_bytes.start,
                total_bytes: last_bytes.end - first_bytes.start,
                pool,
                kind: RunKind::Surviving { old_slot },
            });
        };
        let mut sub_start = old_pages.start;
        let mut pos = changes.partition_point(|c| c.index < old_pages.start);
        while pos < changes.len() && changes[pos].index < old_pages.end {
            let changed_index = changes[pos].index;
            if sub_start < changed_index {
                push_surviving(sub_start..changed_index);
            }
            sub_start = changed_index + 1;
            pos += 1;
        }
        if sub_start < old_pages.end {
            push_surviving(sub_start..old_pages.end);
        }
    }
    let mut index = 0;
    while index < changes.len() {
        let first = &changes[index];
        let Some(first_at) = first.new else {
            index += 1;
            continue;
        };
        let start_page = first.index;
        let mut end_page = start_page + 1;
        let mut total_bytes = first.bytes.end - first.bytes.start;
        let first_page_bytes = total_bytes;
        let bytes_start = first.bytes.start;
        while let Some(next) = changes.get(index + 1)
            && next.index == end_page
            && next.cpu_mappable == first.cpu_mappable
            && let Some(next_at) = next.new
            && next_at.pool == first_at.pool
            && first_at.address + total_bytes == next_at.address
        {
            total_bytes += next.bytes.end - next.bytes.start;
            end_page += 1;
            index += 1;
        }
        specs.push(RunSpec {
            pages: start_page..end_page,
            cpu_mappable: first.cpu_mappable,
            phys_start: first_at.address,
            bytes_start,
            first_page_bytes,
            total_bytes,
            pool: first_at.pool,
            kind: RunKind::New,
        });
        index += 1;
    }
    specs
}

#[cfg(test)]
#[path = "../../../tests/common/mod.rs"]
mod test_common;
#[cfg(test)]
#[path = "../../../tests/common/gal.rs"]
mod test_gal;

#[cfg(test)]
mod tests {
    use super::{test_common as common, test_gal as gal, *};
    use crate::{
        DepthStencilMode, FinalizedPools, OpenSaves, ReplacedTexels, SwizzleComponent,
        TextureTarget, UnsentWrites, color_format,
    };
    use jinnxd_memory::PAGE_SIZE;
    use jinnxd_vulkan::{Device, Instance, driver::Parts};
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    struct VirtualTestEnv {
        images: GuestImages,
        recorder: DriverRecorder,
        stopping: Arc<AtomicBool>,
        marks: Arc<Mutex<Vec<u32>>>,
        cpu: u64,
        pool: PoolRegistration,
        _resources: crate::test_support::Resources,
        memory: common::ProcessMemory,
        _native: gal::Native,
        _instance: Arc<Instance>,
    }

    impl VirtualTestEnv {
        fn new(virtual_pages: u64) -> Self {
            let instance = Instance::new(&[], true).unwrap();
            let (device, queue) = Device::headless(&instance).unwrap();
            let mut native = gal::Native::new(device, queue);
            let (memory, cpu) = common::process(virtual_pages * (PAGE / PAGE_SIZE));
            let resources = crate::test_support::Resources::new(
                native.take_producer(),
                memory.retained_owner(),
            )
            .unwrap();
            let context = Arc::new(resources.textures.context().for_host_driver());
            let finalized = FinalizedPools::default();
            let pool = PoolRegistration {
                id: 1,
                number: finalized.new_number(),
            };
            finalized.register(pool);
            let stopping = Arc::<AtomicBool>::default();
            let recorder =
                DriverRecorder::new(&context.renderer, Box::new(|| {}), stopping.clone()).unwrap();
            let images = GuestImages {
                context,
                page_faults: Default::default(),
                finalized,
                storage_stores: Default::default(),
                open_saves: {
                    let open_saves = Arc::new(OpenSaves::default());
                    open_saves.start(recorder.parts());
                    open_saves
                },
                load_scratch: Default::default(),
                levels_wait: false,
            };
            Self {
                images,
                recorder,
                stopping,
                marks: Arc::default(),
                cpu,
                pool,
                _resources: resources,
                memory,
                _native: native,
                _instance: instance,
            }
        }

        fn block_linear_2d_info(width: i32, height: i32) -> TextureInfo {
            TextureInfo {
                gpu_address: 0x1_0000_0000,
                width,
                height,
                depth_or_layers: 1,
                levels: 1,
                samples_in_x: 1,
                samples_in_y: 1,
                stride: 0,
                is_linear: false,
                gob_blocks_y: 2,
                gob_blocks_z: 1,
                gob_blocks_tile_x: 1,
                gob: jinnxd_texture::GobArrangement::Turing,
                target: TextureTarget::Texture2D,
                format: color_format(0xd5),
                depth_stencil_mode: DepthStencilMode::Depth,
                swizzle: [
                    SwizzleComponent::Red,
                    SwizzleComponent::Green,
                    SwizzleComponent::Blue,
                    SwizzleComponent::Alpha,
                ],
                layer_stride: 0,
                invalid_format: None,
            }
        }

        fn mark_callback(&self) -> PageMarks {
            let marks = self.marks.clone();
            Arc::new(move |mark| {
                if let PageMark::Written(page) = mark {
                    marks.lock().unwrap().push(page);
                }
            })
        }

        /// An image over the first pages of the CPU's memory.
        fn mapped_image(&mut self, pages: u64) -> GuestImage {
            let mapping = [self.mapping_slice(0..pages, true)];
            let (image, _, _) = self
                .images
                .create_virtual(
                    Self::block_linear_2d_info(256, 512),
                    self.mark_callback(),
                    Some(&mapping),
                    false,
                    (VirtualInitialLoad::FromStorage, &mut |_| Ok(())),
                    &mut self.recorder,
                )
                .unwrap();
            image
        }

        /// Records the clear of `image` to zero.
        fn clear(&mut self, image: &mut GuestImage) {
            let view = image.load_view(image.base.clone()).unwrap();
            self.recorder.clear_virtual_image(view);
        }

        /// Registers GPU write `order` to `pages` of `image`.
        fn write_pages(
            &mut self,
            image: &mut GuestImage,
            pages: Range<u64>,
            order: u64,
            unsent: &mut UnsentWrites,
        ) {
            let batch = unsent.batch(self.recorder.epoch());
            let bytes = pages.start * PAGE..pages.end * PAGE;
            self.images
                .write_mapped_pages(image, bytes, None, (order, batch), self.recorder.parts())
                .unwrap();
        }

        /// What the CPU reads at the start of its memory, whose storage holds other bytes until a
        /// save writes there.
        fn read_storage(&self) -> [u8; 4] {
            let device = self.memory.device_view();
            device.write_untracked(self.cpu, &[0x11; 4]).unwrap();
            let mut read = [0xff; 4];
            device.read_tracked(self.cpu, &mut read).unwrap();
            read
        }

        /// Waits until a part of the open epoch, which the recorder submits while the GPU is idle,
        /// was submitted.
        fn wait_for_part(&mut self) {
            self.recorder.publish();
            let epoch = self.recorder.epoch();
            let parts = self.recorder.parts();
            let start = std::time::Instant::now();
            while parts.submitted_through(epoch) <= Parts::end_of(epoch - 1) {
                assert!(start.elapsed().as_secs() < 10, "no part was submitted");
                std::thread::yield_now();
            }
        }

        /// Ends the epoch and waits until the GPU completed it.
        fn finish(&mut self) {
            let handed = self.recorder.hand_over_signalled().unwrap();
            self.recorder.parts().wait(handed).unwrap();
        }

        /// Announces a store of 16 bytes of ones at the start of the CPU's memory, which reach it
        /// after `handle_marks` ran once. Returns the 32 bytes the CPU reads there after the epoch.
        fn land_announced_store(&mut self, mut handle_marks: impl FnMut(&mut Self)) -> [u8; 32] {
            let memory = self.memory.clone();
            let device = memory.device_view();
            device.notify_write(self.cpu, 16).unwrap();
            handle_marks(self);
            device.write_untracked(self.cpu, &[1; 16]).unwrap();
            device.landed(self.cpu, 16).unwrap();
            handle_marks(self);
            self.finish();
            let mut read = [0xff; 32];
            device.read_tracked(self.cpu, &mut read).unwrap();
            read
        }

        fn mapping_slice(&self, pages: Range<u64>, cpu_mappable: bool) -> ImagePageMapping {
            ImagePageMapping {
                cpu_mappable,
                offset: pages.start * PAGE,
                size: (pages.end - pages.start) * PAGE,
                address: Some(PoolAddress {
                    pool: self.pool,
                    address: self.cpu + pages.start * PAGE,
                }),
            }
        }
    }

    #[test]
    #[ignore = "requires headless Vulkan"]
    fn device_only_virtual_pages_track_managed_writes_unprotected() {
        let mut env = VirtualTestEnv::new(8);
        let info = VirtualTestEnv::block_linear_2d_info(256, 512);
        let mapping = [
            env.mapping_slice(0..2, false),
            env.mapping_slice(2..6, true),
            env.mapping_slice(6..8, false),
        ];
        let (mut image, _, _) = env
            .images
            .create_virtual(
                info,
                env.mark_callback(),
                Some(&mapping),
                false,
                (VirtualInitialLoad::FromStorage, &mut |_| Ok(())),
                &mut env.recorder,
            )
            .unwrap();
        let epoch = env.recorder.epoch();
        let parts = env.recorder.parts().clone();
        env.images
            .write_mapped_pages(
                &mut image,
                0..8 * PAGE,
                None,
                (1, UnsentWrites::default().batch(epoch)),
                &parts,
            )
            .unwrap();

        // Only the CPU-mappable pages are protected for the save of the GPU write.
        let device = env.images.context.memory.device_view();
        for page in 0..8 {
            assert_eq!(
                device
                    .read_signals_tracking(env.cpu + page * PAGE, PAGE)
                    .unwrap(),
                (2..6).contains(&page)
            );
        }
        // A managed write to a device-only page marks the first page of its run.
        device.write(env.cpu + 7 * PAGE, &[0u8; 4]).unwrap();
        device.write(env.cpu + PAGE, &[0u8; 4]).unwrap();
        assert_eq!(*env.marks.lock().unwrap(), vec![6, 0]);
    }

    /// The CPU reads the write another image completed over the same pages while this image's next
    /// write is recorded but not submitted.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn saves_rank_texels_by_the_write_the_image_holds() {
        const PAGES: u64 = 8;
        let mut env = VirtualTestEnv::new(PAGES);
        let memory = env.memory.clone();
        let device = memory.device_view();
        let bytes = (PAGES * PAGE) as usize;
        device.write_untracked(env.cpu, &vec![0x44; bytes]).unwrap();
        let [mut loaded, mut cleared] = [(); 2].map(|()| env.mapped_image(PAGES));
        let mut unsent = UnsentWrites::default();
        env.write_pages(&mut loaded, 0..PAGES, 1, &mut unsent);
        env.finish();
        env.clear(&mut cleared);
        env.write_pages(&mut cleared, 0..PAGES, 2, &mut unsent);
        env.finish();
        env.write_pages(&mut loaded, 0..PAGES, 3, &mut unsent);

        device.write_untracked(env.cpu, &vec![0x11; bytes]).unwrap();
        device.read_tracked(env.cpu, &mut [0; 4]).unwrap();
        let mut saved = vec![0xff; bytes];
        device.read_untracked(env.cpu, &mut saved).unwrap();
        assert!(saved.iter().all(|&byte| byte == 0));
    }

    /// The CPU reads a page inside the epoch of its write, which goes on, and again after the epoch
    /// completed and another page of the run was written.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn a_write_saved_inside_its_epoch_is_saved_again_after_it() {
        const PAGES: u64 = 8;
        let mut env = VirtualTestEnv::new(PAGES);
        let pattern = vec![0x44; (PAGES * PAGE) as usize];
        env.memory
            .device_view()
            .write_untracked(env.cpu, &pattern)
            .unwrap();
        let mut image = env.mapped_image(PAGES);
        let mut unsent = UnsentWrites::default();
        env.write_pages(&mut image, 0..1, 1, &mut unsent);
        unsent.send(&mut env.recorder);
        env.wait_for_part();
        assert_eq!(env.read_storage(), [0x44; 4]);
        env.clear(&mut image);
        env.finish();
        env.write_pages(&mut image, 1..2, 2, &mut unsent);
        assert_eq!(env.read_storage(), [0; 4]);
    }

    /// The CPU reads a completed write under a copy from another image that is recorded but not
    /// submitted, as is the image's next write.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn a_completed_write_is_saved_under_a_recorded_copy() {
        const PAGES: u64 = 8;
        let mut env = VirtualTestEnv::new(PAGES);
        let [mut target, mut source] = [(); 2].map(|()| env.mapped_image(PAGES));
        let mut unsent = UnsentWrites::default();
        env.clear(&mut target);
        env.write_pages(&mut target, 0..1, 1, &mut unsent);
        env.finish();
        env.write_pages(&mut source, 0..1, 2, &mut unsent);
        let page = [(0, 0, env.cpu..env.cpu + PAGE)];
        source
            .alias_copy(Some(&mut target), page.into_iter(), &mut env.recorder)
            .unwrap();
        env.write_pages(&mut target, 0..1, 3, &mut unsent);

        assert_eq!(env.read_storage(), [0; 4]);
    }

    /// The CPU reads a page whose write-back the stop of the game left out.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn a_read_after_the_stop_finds_the_old_bytes() {
        const PAGES: u64 = 8;
        // The submit thread can meet the stop while the write-back is still handed over, which
        // then fails and leaves nothing to read.
        let (env, saves) = (0..10)
            .find_map(|_| {
                let mut env = VirtualTestEnv::new(PAGES);
                let mut image = env.mapped_image(PAGES);
                env.clear(&mut image);
                env.write_pages(&mut image, 0..1, 1, &mut UnsentWrites::default());
                env.finish();
                env.stopping.store(true, Ordering::Release);
                let page = [(0, env.cpu..env.cpu + PAGE)];
                let started =
                    env.images
                        .start_store_mapped_pages(&mut image, &page, &mut env.recorder);
                started.ok().map(|saves| (env, saves))
            })
            .expect("a write-back handed over before the stop was met");
        assert_eq!(saves.len(), 1);

        assert_eq!(env.read_storage(), [0x11; 4]);
    }

    /// The CPU stores twice into a GOB while the load of an earlier store there is recorded but not
    /// submitted, and the image's last write completed. A save after that load keeps every store.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn stores_beside_a_recorded_load_stay() {
        const PAGES: u64 = 8;
        const STORE: u64 = 16;
        let mut env = VirtualTestEnv::new(PAGES);
        let memory = env.memory.clone();
        let device = memory.device_view();
        let mut image = env.mapped_image(PAGES);
        let mut unsent = UnsentWrites::default();
        let storage = env.cpu;
        let store = |place: u64| {
            let bytes = [place as u8 + 1; STORE as usize];
            device.write(storage + place * STORE, &bytes).unwrap();
        };
        env.clear(&mut image);
        env.write_pages(&mut image, 0..1, 1, &mut unsent);
        env.finish();
        env.write_pages(&mut image, 0..1, 2, &mut unsent);
        store(0);
        env.finish();
        env.images
            .reload_virtual_page(&mut image, 0, &mut env.recorder)
            .unwrap();
        for place in [1, 2] {
            store(place);
            env.images.open_saves().protect_incomplete().unwrap();
        }
        env.finish();

        let mut read = [0xff; 4 * STORE as usize];
        device.read_tracked(env.cpu, &mut read).unwrap();
        let expected = [1, 2, 3, 0].map(|byte| [byte; STORE as usize]).concat();
        assert_eq!(read[..], expected);
    }

    /// An announced store lands without a fault in a page whose clear is recorded but not
    /// submitted, after the executor protected the page again and handled the announcement's mark.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn an_announced_store_beside_a_page_write_stays() {
        const PAGES: u64 = 8;
        let mut env = VirtualTestEnv::new(PAGES);
        let mut image = env.mapped_image(PAGES);
        env.finish();
        env.clear(&mut image);
        env.write_pages(&mut image, 0..1, 1, &mut UnsentWrites::default());

        let read = env.land_announced_store(|env| {
            env.images.open_saves().protect_incomplete().unwrap();
            env.images
                .reload_virtual_page(&mut image, 0, &mut env.recorder)
                .unwrap();
        });
        assert_eq!(read[..], [[1; 16], [0; 16]].concat());
    }

    /// `an_announced_store_beside_a_page_write_stays` in the storage of a plain image.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn an_announced_store_beside_a_plain_write_stays() {
        let mut env = VirtualTestEnv::new(8);
        let info = VirtualTestEnv::block_linear_2d_info(256, 512);
        let formats = [info.format];
        let views = DeclaredViews::Formats(&formats);
        let mut image = env.images.create(info, views, &mut env.recorder).unwrap();
        let address = PoolAddress {
            pool: env.pool,
            address: env.cpu,
        };
        let parts = env.recorder.parts().clone();
        let save = env
            .images
            .surface_save(&image, address, parts, Box::new(|| {}))
            .unwrap()
            .expect("an image with the storage's texels");
        save.storage_complete();
        let tracking = env.images.track(&image, env.cpu, Arc::new(|_| {})).unwrap();
        let tracking = Arc::new(tracking);
        tracking.arm_every().unwrap();
        env.clear(&mut image);
        let mut unsent = UnsentWrites::default();
        let write = (unsent.batch(env.recorder.epoch()), 1);
        save.written(write, 0..1, ReplacedTexels::All);
        tracking.protect(&save).unwrap();

        let read = env.land_announced_store(|env| {
            if !save.is_armed() {
                tracking.protect(&save).unwrap();
            }
            if tracking.is_written(0) {
                tracking.arm(0).unwrap();
                let recorder = &mut env.recorder;
                assert!(save.load_stores(&mut image, 0, recorder).unwrap());
                tracking.protect_region(0, &save).unwrap();
            }
        });
        assert_eq!(read[..], [[1; 16], [0; 16]].concat());
    }

    /// The CPU reads a completed write to one page after a later write to another page.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn a_completed_page_write_is_saved_after_a_later_one() {
        const PAGES: u64 = 8;
        let mut env = VirtualTestEnv::new(PAGES);
        let mut image = env.mapped_image(PAGES);
        let mut unsent = UnsentWrites::default();
        env.clear(&mut image);
        env.write_pages(&mut image, 0..1, 1, &mut unsent);
        env.finish();
        env.write_pages(&mut image, 1..2, 2, &mut unsent);

        assert_eq!(env.read_storage(), [0; 4]);
    }

    #[test]
    #[ignore = "requires headless Vulkan"]
    fn contiguous_run_tracking_splits_preserving_dirty_and_saves() {
        let mut env = VirtualTestEnv::new(8);
        let info = VirtualTestEnv::block_linear_2d_info(256, 512);
        let initial_bytes = vec![0x44u8; (8 * PAGE) as usize];
        env.memory
            .device_view()
            .write_untracked(env.cpu, &initial_bytes)
            .unwrap();

        let initial = [env.mapping_slice(0..8, true)];
        let (mut image, _, _) = env
            .images
            .create_virtual(
                info,
                env.mark_callback(),
                Some(&initial),
                false,
                (VirtualInitialLoad::FromStorage, &mut |_| Ok(())),
                &mut env.recorder,
            )
            .unwrap();
        assert_eq!(
            image.pages.as_ref().unwrap().runs.iter().flatten().count(),
            1
        );

        let handed = env.recorder.hand_over_signalled().unwrap();
        env.recorder.parts().wait(handed).unwrap();

        // Clobber guest RAM untracked, record a real GPU clear (writing zeroes), submit, and
        // write one page to verify the single run save restores all eight pages before turning
        // dirty.
        let stale = vec![0x11u8; (8 * PAGE) as usize];
        env.memory
            .device_view()
            .write_untracked(env.cpu, &stale)
            .unwrap();
        let clear_view = image.load_view(image.base.clone()).unwrap();
        env.recorder.clear_virtual_image(clear_view);
        let epoch1 = env.recorder.epoch();
        let parts = env.recorder.parts().clone();
        env.images
            .write_mapped_pages(
                &mut image,
                0..8 * PAGE,
                None,
                (1, UnsentWrites::default().batch(epoch1)),
                &parts,
            )
            .unwrap();
        let handed = env.recorder.hand_over_signalled().unwrap();
        parts.wait(handed).unwrap();

        let device = env.images.context.memory.device_view();
        for p in 0..8 {
            assert!(
                device
                    .read_signals_tracking(env.cpu + p * PAGE, PAGE)
                    .unwrap()
            );
        }
        device.write(env.cpu + PAGE, &[0x55u8; 4]).unwrap();
        let mut verify = vec![0u8; PAGE as usize];
        device.read_untracked(env.cpu + PAGE, &mut verify).unwrap();
        assert_eq!(&verify[..4], &[0x55u8; 4]);
        assert_eq!(&verify[4..], &vec![0x00u8; PAGE as usize - 4][..]);
        device
            .read_untracked(env.cpu + 6 * PAGE, &mut verify)
            .unwrap();
        assert_eq!(verify, vec![0x00u8; PAGE as usize]);
        for p in [1u64, 6] {
            assert!(
                !device
                    .read_signals_tracking(env.cpu + p * PAGE, PAGE)
                    .unwrap()
            );
        }

        // Upload 0x44 to GPU, record a second GPU write while the run is already dirty, overwrite
        // guest RAM untracked with 0x22, then unmap middle pages [3..5). Both surviving halves
        // must keep dirty reload marks and armed saves.
        device.write_untracked(env.cpu, &initial_bytes).unwrap();
        let pool_addr = PoolAddress {
            pool: env.pool,
            address: env.cpu,
        };
        env.images
            .load_page(&mut image, 0..8 * PAGE, pool_addr, &mut env.recorder)
            .unwrap();
        let overwrite = vec![0x22u8; (8 * PAGE) as usize];
        device.write_untracked(env.cpu, &overwrite).unwrap();
        let epoch2 = env.recorder.epoch();
        env.images
            .write_mapped_pages(
                &mut image,
                0..8 * PAGE,
                None,
                (2, UnsentWrites::default().batch(epoch2)),
                &parts,
            )
            .unwrap();
        let handed = env.recorder.hand_over_signalled().unwrap();
        parts.wait(handed).unwrap();
        env.marks.lock().unwrap().clear();

        let unmap = [ImagePageMapping {
            cpu_mappable: false,
            offset: 3 * PAGE,
            size: 2 * PAGE,
            address: None,
        }];
        env.images
            .map_virtual(&mut image, &unmap, &mut env.recorder)
            .unwrap();
        {
            let state = image.pages.as_ref().unwrap();
            let runs: Vec<Range<usize>> = state
                .runs
                .iter()
                .flatten()
                .map(|r| r.pages.clone())
                .collect();
            assert_eq!(runs, vec![0..3, 5..8]);
            assert!(state.runs.iter().flatten().all(|r| r.handle.dirty()));
        }
        let queued = std::mem::take(&mut *env.marks.lock().unwrap());
        assert_eq!(queued, vec![0, 5]);
        for p in [0u64, 2, 5, 7] {
            assert!(
                device
                    .read_signals_tracking(env.cpu + p * PAGE, PAGE)
                    .unwrap()
            );
        }
        for p in 3..5 {
            assert!(
                !device
                    .read_signals_tracking(env.cpu + p * PAGE, PAGE)
                    .unwrap()
            );
            env.marks.lock().unwrap().clear();
            device.write(env.cpu + p * PAGE, &[0u8; 4]).unwrap();
            assert!(env.marks.lock().unwrap().is_empty());
        }

        // Faulting on [5..8) saves only [5..8) while [0..3) remains protected until read.
        let mut probe = [0u8; 4];
        device.read_tracked(env.cpu + 6 * PAGE, &mut probe).unwrap();
        device
            .read_untracked(env.cpu + 6 * PAGE, &mut verify)
            .unwrap();
        assert_eq!(verify, vec![0x44u8; PAGE as usize]);
        assert!(
            !device
                .read_signals_tracking(env.cpu + 5 * PAGE, PAGE)
                .unwrap()
        );
        assert!(device.read_signals_tracking(env.cpu, PAGE).unwrap());

        device.read_tracked(env.cpu, &mut probe).unwrap();
        device.read_untracked(env.cpu, &mut verify).unwrap();
        assert_eq!(verify, vec![0x44u8; PAGE as usize]);
        assert!(!device.read_signals_tracking(env.cpu, PAGE).unwrap());

        for region in queued {
            env.images
                .reload_virtual_page(&mut image, region, &mut env.recorder)
                .unwrap();
        }
        assert!(
            image
                .pages
                .as_ref()
                .unwrap()
                .runs
                .iter()
                .flatten()
                .all(|r| !r.handle.dirty())
        );
    }

    /// A block copy out of and back into a converted ASTC image goes through
    /// its raw tiles, whose regions are boxes one slice deep.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn astc_block_copies_use_raw_tiles() {
        let mut env = VirtualTestEnv::new(4);
        let mut info = VirtualTestEnv::block_linear_2d_info(256, 256);
        info.format = crate::lookup_texture_format(0x24940, false).unwrap();
        let mapping = [env.mapping_slice(0..4, false)];
        let (mut image, _, _) = env
            .images
            .create_virtual(
                info,
                env.mark_callback(),
                Some(&mapping),
                false,
                (VirtualInitialLoad::FromStorage, &mut |_| Ok(())),
                &mut env.recorder,
            )
            .unwrap();
        // A device with ASTC samples the guest blocks and keeps no raw tiles.
        if !image.converted_astc() {
            return;
        }
        let region = TexelRegion {
            layer: 0,
            level: 0,
            offset: [64, 32, 0],
            extent: [128, 96, 1],
        };
        let address = mapping[0].address;
        let blocks = env
            .images
            .read_astc_blocks(&mut image, region, address, &mut env.recorder)
            .unwrap();
        env.images
            .write_astc_blocks(&mut image, blocks, region, address, &mut env.recorder)
            .unwrap();
    }
}
