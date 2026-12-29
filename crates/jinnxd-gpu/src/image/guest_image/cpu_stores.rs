//! Loads of the texels that the CPU stored beside GPU writes the storage lacks.
//!
//! A save that left out GPU writes leaves a copy of the storage as the image held it, and the CPU
//! may store into the storage from then on. The game can submit another GPU write after such a
//! store, which must win where it writes, also where it gives a texel the value of the copy. The
//! executor therefore loads the stores when it handles their mark, at the start of the next
//! submission: in command order after the GPU writes the storage lacks and before those the game
//! submits after the store.
//!
//! The rest of the storage is older than the image, so only the texels that differ from the copy
//! load. The storage is protected for the image's save before they are read, and the copy takes the
//! bytes that load, which makes it the storage as the image holds it again. A store the comparison
//! did not see differs from the copy, stays through the next save and marks the storage again.
//!
//! The protection does not stop every store. A write announced to the tracker, such as that of a
//! service or an engine, runs the save and marks the storage at once, but lands later without a
//! fault and marks it again then. The executor can protect the storage and handle the first mark in
//! between, and finds no store. The copy therefore outlasts the loads and the GPU writes to the
//! image: it ends once the storage holds all of these, or when a GPU write to the storage or
//! another image over it ends it. An image has at most one copy, or one for each of its pages, made
//! by a save that left out writes and kept until a save leaves out none.
//!
//! A whole region loads instead where the storage lacks no GPU write to the image. It also does so
//! over the GPU writes the storage lacks, where no copy tells the stores from them:
//!
//! - The storage could lack a GPU write of its own at the save (`lacks_storage_writes`), or a GPU
//!   write to the storage ended the copy since.
//! - Another surface over the storage saved texels there, which differ from the copy too, or had
//!   older texels to save when the GPU wrote the image, which ends the copy. So does a GPU write
//!   over the pages of a virtual image, whose saves do not tell this one what they store.
//! - The image keeps converted ASTC blocks (`raw`).
//!
//! A plain image has a save only when its texels are the storage's or it keeps converted ASTC
//! blocks, and it has one sample (`GuestImages::surface_save`). A plain multisampled, depth-stencil
//! or otherwise converted texture has no save, and a store of the CPU beside a GPU write that its
//! storage lacks does not load.
//!
//! A page of a virtual image loads nothing without a copy, and a GPU write to an image that
//! converts its texels, or whose samples are packed, ends the copies of its pages. A GPU write to a
//! page over the storage of a plain image with a save ends the page's copy.
//!
//! A GPU write to the storage or the save of another surface can end a copy while the executor has
//! a mark left to handle, and a save can read the copy anew then. That one holds the marked stores,
//! which the image lacks: they do not load, and the save of the GPU writes replaces them.
use super::{
    GuestImage, SurfaceSave, region_slices,
    spans::{Spans, intersection, merged},
    write_back::for_each_texel_difference,
};
use crate::{
    host_driver::HostDriverError,
    image::{TextureCacheError, read_into_waited, wait_for_stores},
    texture_upload,
};
use jinnxd_memory::MultiRange;
use jinnxd_texture::{GOB_ROW_BYTES, MemoryLayout, TexelRegion, TextureLayout};
use jinnxd_vulkan::driver::{DriverRecorder, PackedTexels};
use std::ops::Range;

/// The bytes of storage read and compared at once to find the CPU's stores.
const COMPARED_BYTES: usize = 0x1_0000;

/// The texels that differ between an image's storage and a copy of it.
pub(super) struct StoredTexels<'a> {
    layout: &'a TextureLayout,
    /// The most bytes one upload takes.
    staged_bytes: usize,
    /// Their bytes in the storage, apart and in ascending order.
    bytes: Spans,
    /// Rectangles of one slice that hold them all, and the bytes of each in `packed`.
    rectangles: Vec<(TexelRegion, Range<usize>)>,
    /// The storage's texels, tight in each rectangle, which starts at a multiple of four texels:
    /// a copy to an image starts at a multiple of four bytes and of the texel.
    packed: Vec<u8>,
}

impl<'a> StoredTexels<'a> {
    pub(super) fn new(layout: &'a TextureLayout, recorder: &DriverRecorder) -> Self {
        let texel = layout.descriptor().bytes_per_block;
        Self {
            layout,
            staged_bytes: recorder.max_staged_texel_bytes(texel) as usize,
            bytes: Spans::new(),
            rectangles: Vec::new(),
            packed: Vec::new(),
        }
    }
    pub(super) fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    /// Their bytes in the storage.
    pub(super) fn bytes(&self) -> &Spans {
        &self.bytes
    }
    /// Adds the bytes that differ between `storage` and `copy`, both the bytes of the image's
    /// storage from `start` on. Returns whether any does.
    fn compare(&mut self, start: usize, [storage, copy]: [&[u8]; 2]) -> bool {
        if storage == copy {
            return false;
        }
        let before = self.bytes.len();
        let texel = self.layout.descriptor().bytes_per_block;
        for_each_texel_difference(texel, storage, copy, |bytes| {
            self.bytes
                .push((start + bytes.start) as u64..(start + bytes.end) as u64);
        });
        self.bytes.len() > before
    }
    /// Whether each GOB of the storage holds whole texels. Rows of 12-byte texels cross those of
    /// GOBs.
    fn has_gob_texels(&self) -> bool {
        let descriptor = self.layout.descriptor();
        matches!(descriptor.memory_layout, MemoryLayout::BlockLinear { .. })
            && GOB_ROW_BYTES.is_multiple_of(descriptor.bytes_per_block as usize)
    }
    /// The parts of the region at `region` that `add_region` takes to add the texels in `changed`,
    /// apart and in ascending order: rows of GOB blocks, or the region where texels cross them.
    fn parts_over(&self, region: &Range<usize>, changed: &[Range<u64>]) -> Spans {
        let region = region.start as u64..region.end as u64;
        if changed.is_empty() {
            return Spans::new();
        }
        if !self.has_gob_texels() {
            return smallvec::smallvec![region];
        }
        let rows = gob_block_rows(self.layout, changed).into_iter();
        rows.map(|rows| intersection(&rows, &region)).collect()
    }
    /// Adds the differing texels of a part (`parts_over`) of region `region` of the surface, as
    /// `ImageTracking` numbers them, whose bytes start at `start`.
    fn add_region(
        &mut self,
        region: u32,
        start: usize,
        versions: [&[u8]; 2],
    ) -> Result<(), TextureCacheError> {
        if self.has_gob_texels() {
            return self.add_gobs(start, versions);
        }
        let descriptor = self.layout.descriptor();
        if !self.compare(start, versions) {
            return Ok(());
        }
        let (slices, level) = region_slices(self.layout, region);
        let mip = &self.layout.mips()[level as usize];
        let extent = [descriptor.width, descriptor.height].map(|size| (size >> level).max(1));
        let mut linear = [(); 2].map(|()| vec![0; mip.host_slice_stride]);
        for slice in slices {
            let (layer, z) = if self.layout.is_3d() {
                (0, slice)
            } else {
                (slice, 0)
            };
            for (linear, bytes) in linear.iter_mut().zip(versions) {
                self.layout
                    .linearize_slice(level, layer, z, start, bytes, linear)?;
            }
            let whole = TexelRegion {
                layer,
                level,
                offset: [0, 0, z],
                extent: [extent[0], extent[1], 1],
            };
            self.add_slice(whole, mip.host_row_stride, [&linear[0], &linear[1]]);
        }
        Ok(())
    }
    /// Adds the differing texels of whole GOBs of block-linear storage, whose bytes start at
    /// `start`, from the rows of GOB blocks that hold any.
    pub(super) fn add_gobs(
        &mut self,
        start: usize,
        versions: [&[u8]; 2],
    ) -> Result<(), TextureCacheError> {
        let before = self.bytes.len();
        if !self.compare(start, versions) {
            return Ok(());
        }
        let layout = self.layout;
        let compared = start as u64..(start + versions[0].len()) as u64;
        for rows in gob_block_rows(layout, &self.bytes[before..]) {
            let rows = intersection(&rows, &compared);
            for region in layout.texel_regions(rows.start as usize..rows.end as usize)? {
                let mut linear = [(); 2].map(|()| vec![0; layout.region_size(region)]);
                for (linear, bytes) in linear.iter_mut().zip(versions) {
                    layout.linearize_region(region, start, bytes, linear)?;
                }
                let slice_bytes = linear[0].len() / region.extent[2] as usize;
                let rows = region.extent[1].div_ceil(layout.descriptor().block_height) as usize;
                let [storage, copy] = &linear;
                let slices = storage
                    .chunks_exact(slice_bytes)
                    .zip(copy.chunks_exact(slice_bytes));
                for (z, (storage, copy)) in (region.offset[2]..).zip(slices) {
                    let slice = TexelRegion {
                        offset: [region.offset[0], region.offset[1], z],
                        extent: [region.extent[0], region.extent[1], 1],
                        ..region
                    };
                    self.add_slice(slice, slice_bytes / rows, [storage, copy]);
                }
            }
        }
        Ok(())
    }
    /// Adds the differing texels of `slice`, whose rows of blocks lie `stride` bytes apart in
    /// both versions: one rectangle for each run of them that successive rows share.
    fn add_slice(&mut self, slice: TexelRegion, stride: usize, [storage, copy]: [&[u8]; 2]) {
        let descriptor = self.layout.descriptor();
        let texel = descriptor.bytes_per_block as usize;
        let columns = slice.extent[0].div_ceil(descriptor.block_width) as usize;
        let rows = slice.extent[1].div_ceil(descriptor.block_height) as usize;
        let most_rows = (self.staged_bytes / (columns * texel)).max(1);
        let mut shared = Vec::new();
        let mut first = 0;
        let mut runs = Vec::new();
        for row in 0..rows {
            let bytes = row * stride..row * stride + columns * texel;
            runs.clear();
            differing_columns(texel, [&storage[bytes.clone()], &copy[bytes]], &mut runs);
            if runs != shared || row - first == most_rows {
                self.add_rectangles(slice, (first..row, &shared), (storage, stride));
                first = row;
                std::mem::swap(&mut runs, &mut shared);
            }
        }
        self.add_rectangles(slice, (first..rows, &shared), (storage, stride));
    }
    /// Adds the block columns `runs` of the block rows `rows` of `slice`.
    fn add_rectangles(
        &mut self,
        slice: TexelRegion,
        (rows, runs): (Range<usize>, &[Range<usize>]),
        (storage, stride): (&[u8], usize),
    ) {
        let descriptor = self.layout.descriptor();
        let texel = descriptor.bytes_per_block as usize;
        let [x, y, z] = slice.offset;
        let [width, height, _] = slice.extent;
        for run in runs {
            let start = self.packed.len().next_multiple_of(4 * texel);
            self.packed.resize(start, 0);
            for row in rows.clone() {
                let row = &storage[row * stride..];
                self.packed
                    .extend_from_slice(&row[run.start * texel..run.end * texel]);
            }
            let block = [descriptor.block_width, descriptor.block_height];
            let from = [run.start as u32 * block[0], rows.start as u32 * block[1]];
            let to = [
                (run.end as u32 * block[0]).min(width),
                (rows.end as u32 * block[1]).min(height),
            ];
            let rectangle = TexelRegion {
                offset: [x + from[0], y + from[1], z],
                extent: [to[0] - from[0], to[1] - from[1], 1],
                ..slice
            };
            self.rectangles.push((rectangle, start..self.packed.len()));
        }
    }
}

/// The rows of GOB blocks of block-linear storage of `layout` that hold `bytes`, which ascend.
fn gob_block_rows(layout: &TextureLayout, bytes: &[Range<u64>]) -> Spans {
    let stride = layout.layer_stride().max(1);
    let mut rows = Spans::new();
    let mut end = 0;
    for bytes in bytes {
        let mut at = end.max(bytes.start as usize);
        while at < bytes.end as usize {
            let layer = at / stride * stride;
            let mut levels = layout.mips().iter();
            let level = levels.find(|mip| at < layer + mip.guest_offset + mip.guest_size);
            end = layer + stride;
            if let Some(level) = level {
                let start = layer + level.guest_offset;
                let row = at.saturating_sub(start) / level.row_of_gobs * level.row_of_gobs;
                end = start + (row + level.row_of_gobs).min(level.guest_size);
                rows.push((start + row) as u64..end as u64);
            }
            at = end;
        }
    }
    merged(rows)
}

/// Adds the columns of `texel` bytes that differ between two versions of a row to `columns`.
fn differing_columns(texel: usize, [first, second]: [&[u8]; 2], columns: &mut Vec<Range<usize>>) {
    for_each_texel_difference(texel as u32, first, second, |bytes| {
        let run = bytes.start / texel..bytes.end.div_ceil(texel);
        match columns.last_mut() {
            // Texels that compare byte by byte can differ in several runs.
            Some(last) if run.start <= last.end => last.end = run.end,
            _ => columns.push(run),
        }
    });
}

impl GuestImage {
    /// Loads `texels` in command order. The caller began their load.
    pub(super) fn load_stored(
        &mut self,
        texels: &StoredTexels<'_>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut rest = texels.rectangles.as_slice();
        while let Some((first, packed)) = rest.first() {
            let start = packed.start;
            let fits = |(rectangle, bytes): &&(TexelRegion, Range<usize>)| {
                (rectangle.layer, rectangle.level) == (first.layer, first.level)
                    && bytes.end - start <= texels.staged_bytes
            };
            let count = rest.iter().take_while(fits).count();
            let (together, after) = rest.split_at(count);
            rest = after;
            let end = together.last().map_or(start, |(_, bytes)| bytes.end);
            let texel = texels.layout.descriptor().bytes_per_block;
            let source = recorder.stage_texels(&texels.packed[start..end], texel)?;
            let (target, ..) = texture_upload::region_target(&self.image.info(), *first);
            let view = self.load_view(target)?;
            let copies = together
                .iter()
                .map(|(rectangle, bytes)| PackedTexels {
                    start: (bytes.start - start) as u64,
                    offset: rectangle.offset,
                    extent: rectangle.extent,
                })
                .collect();
            recorder.load_packed_texels(source, view, copies);
        }
        self.forget_reloads();
        Ok(())
    }
}

impl SurfaceSave {
    /// Loads the CPU's stores into region `region` of `image`, the save's image, in command order
    /// and leaves the GPU writes that the storage lacks. The newest staged texels reach the
    /// storage first, as in `reload_with`. Returns false where the storage lacks no GPU write or
    /// nothing tells the stores from those writes: the whole region has to load.
    ///
    /// # Errors
    /// Returns the error of the write-back, the memory error when the storage cannot be read, or
    /// the device error of the upload.
    pub fn load_stores(
        &self,
        image: &mut GuestImage,
        region: u32,
        recorder: &mut DriverRecorder,
    ) -> Result<bool, HostDriverError> {
        let mut copy = self.lock_saving();
        self.write_newest_staged(&mut copy)?;
        if self.is_saved() {
            return Ok(false);
        }
        let (Some(snapshot), None) = (self.current_snapshot(&mut copy), &self.raw) else {
            return Ok(false);
        };
        let Some(range) = self.layout.region(region as usize) else {
            return Ok(true);
        };
        let mut texels = StoredTexels::new(&self.layout, recorder);
        wait_for_stores(&self.context)?;
        let read = self.order.read_unshared(|| {
            let held = self.finalized.hold();
            if held.finalized(self.address.pool) {
                return Ok(false);
            }
            let read = |bytes: Range<usize>, into: &mut [u8]| {
                let address = self.address.address + bytes.start as u64;
                let span = MultiRange::new(address, bytes.len() as u64);
                read_into_waited(&self.context, &span, into)
            };
            let mut storage = vec![0; COMPARED_BYTES.min(range.len())];
            let mut changed = Spans::new();
            for start in range.clone().step_by(COMPARED_BYTES) {
                let bytes = start..(start + COMPARED_BYTES).min(range.end);
                let storage = &mut storage[..bytes.len()];
                read(bytes.clone(), storage)?;
                if *storage != snapshot[bytes.clone()] {
                    changed.push(bytes.start as u64..bytes.end as u64);
                }
            }
            for part in texels.parts_over(&range, &changed) {
                let bytes = part.start as usize..part.end as usize;
                storage.resize(bytes.len(), 0);
                read(bytes.clone(), &mut storage)?;
                let snapshot = &mut snapshot[bytes.clone()];
                texels.add_region(region, bytes.start, [&storage, snapshot])?;
                snapshot.copy_from_slice(&storage);
            }
            Ok::<_, TextureCacheError>(true)
        });
        match read.transpose()? {
            None => return Ok(false),
            Some(false) => return Ok(true),
            Some(true) => {}
        }
        if texels.is_empty() {
            return Ok(true);
        }
        let load = image.begin_loads(texels.bytes().clone(), recorder);
        image.load_stored(&texels, recorder)?;
        load.sent(recorder);
        Ok(true)
    }
}
