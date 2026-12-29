//! Original ASTC blocks for image copies between different host representations. Only the
//! reached parts of a mip and layer own storage. The host's decoded colors cannot recover an
//! original ASTC block when a copy or a mapping change needs its bytes.
use super::{
    FinalizedPools, GuestImage, GuestImages, PoolAddress, SentPart,
    blocks::intersection,
    spans::{Spans, subtract},
    storage_order::bytes_beside,
};
use crate::{HostDriverError, TextureCacheError, image, texture_upload};
use ash::vk;
use jinnxd_memory::{INVALID_ADDRESS, MemoryRange, MultiRange};
use jinnxd_texture::TexelRegion;
use jinnxd_vulkan::{
    driver::{DriverRecorder, PartState, Parts},
    graphics::{ImageInfo, ImageResidency, ImageView, ViewFormats, ViewInfo},
};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex},
};

/// A tile holds at most 1 MiB of 16-byte guest blocks.
const TILE: u32 = 256;
mod buffer;
mod original;
mod residency;
use buffer::{RawBlockSource, RawBuffer, RawStorage};
type TileKey = (u32, u32, [u32; 2]);
#[derive(Default)]
pub(super) struct RawTiles {
    tiles: HashMap<TileKey, RawTile>,
    /// CPU memory faults may save original block writes on a guest thread.
    pub(super) saves: RawSaves,
    publish_pages: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TileAccess {
    Cached,
    Written,
}

struct RawTile {
    storage: RawStorage,
    /// The part of the tile's first write; none while only loads wrote it.
    first_write: Option<SentPart>,
}

/// A written tile.
struct SavedTile {
    region: TexelRegion,
    storage: RawStorage,
    /// The part of the tile's first write: a save leaves the tile out until it is submitted, as
    /// the tile has no blocks before.
    first_write: SentPart,
}

/// A fault may need a tile built after the fault action was registered. Only the first
/// write into each tile publishes its storage; subsequent copies hold no lock.
#[derive(Clone, Default)]
pub(super) struct RawSaves(Arc<Mutex<SavedTiles>>);

type SavedTiles = HashMap<TileKey, SavedTile>;

fn tile_regions<T>(
    region: TexelRegion,
    footprint: [u32; 2],
    mut lookup: impl FnMut(TileKey) -> Option<(TexelRegion, T)>,
) -> Vec<(T, TexelRegion, [u32; 2])> {
    let mut result = Vec::new();
    let first: [u32; 2] = std::array::from_fn(|i| region.offset[i] / footprint[i] / TILE);
    let end: [u32; 2] = std::array::from_fn(|i| {
        (region.offset[i] + region.extent[i]).div_ceil(footprint[i] * TILE)
    });
    for y in first[1]..end[1] {
        for x in first[0]..end[0] {
            let origin = [x * TILE, y * TILE];
            if let Some((tile, view)) = lookup((region.level, region.layer, origin))
                && let Some(part) = intersection(tile, region)
            {
                result.push((
                    view,
                    part,
                    std::array::from_fn(|i| part.offset[i] / footprint[i] - origin[i]),
                ));
            }
        }
    }
    result
}
impl SavedTile {
    fn is_submitted(&self, parts: &Parts) -> bool {
        self.first_write.state(parts).1 != PartState::Unsubmitted
    }
}
impl RawSaves {
    pub(super) fn regions(
        &self,
        region: TexelRegion,
        (layout, parts): (&jinnxd_texture::TextureLayout, &Parts),
    ) -> Vec<(Arc<ImageView>, TexelRegion, [u32; 3])> {
        let desc = layout.descriptor();
        let tiles = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tile_regions(region, [desc.block_width, desc.block_height], |key| {
            let tile = tiles.get(&key)?;
            match &tile.storage {
                RawStorage::Image(view) if tile.is_submitted(parts) => {
                    Some((tile.region, view.clone()))
                }
                _ => None,
            }
        })
        .into_iter()
        .map(|(view, part, [x, y])| (view, part, [x, y, 0]))
        .collect()
    }

    /// The tiles whose original blocks were written by submitted commands.
    pub(super) fn submitted(&self, parts: &Parts) -> Vec<SubmittedTile> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .filter(|tile| tile.is_submitted(parts))
            .map(|tile| SubmittedTile {
                region: tile.region,
                storage: tile.storage.clone(),
            })
            .collect()
    }

    /// Stores the original blocks written and submitted.
    pub(super) fn store(
        &self,
        (context, layout, parts): (
            &image::TextureContext,
            &jinnxd_texture::TextureLayout,
            &Parts,
        ),
        address: PoolAddress,
        finalized: &FinalizedPools,
    ) -> Result<(), TextureCacheError> {
        for tile in self.submitted(parts) {
            let bytes = layout.region_bytes(tile.region)?;
            let span = MultiRange::new(address.address + bytes.start as u64, bytes.len() as u64);
            let storage = address.address + bytes.start as u64..address.address + bytes.end as u64;
            let kept = match image::chunk_writes_reach(context, &storage) {
                true => bytes_beside(
                    layout,
                    (bytes.start, bytes.len()),
                    std::iter::once(tile.region),
                )?,
                false => Spans::new(),
            };
            finalized.writeback(context, address.pool, &span, &kept, |guest| {
                tile.fill(context, layout, (bytes.start, guest))
            })?;
        }
        Ok(())
    }
}

/// A tile's original blocks, which submitted commands wrote.
pub(super) struct SubmittedTile {
    region: TexelRegion,
    storage: RawStorage,
}
impl SubmittedTile {
    /// Writes the blocks into `guest`, the storage's bytes from offset `start`.
    pub(super) fn fill(
        &self,
        context: &image::TextureContext,
        layout: &jinnxd_texture::TextureLayout,
        (start, guest): (usize, &mut [u8]),
    ) -> Result<(), TextureCacheError> {
        match &self.storage {
            RawStorage::Image(view) => {
                let info = jinnxd_vulkan::gal::TextureInfo {
                    image: view.image().info(),
                    format: jinnxd_vulkan::Format::R32G32B32A32Uint,
                    samples: 1,
                };
                context.renderer.with_driver_image_slices(
                    view.clone(),
                    &info,
                    |_, linear| layout.swizzle_region(self.region, start, linear, guest),
                )??;
            }
            RawStorage::Buffer(buffer) => {
                let mut linear = texture_upload::zeroed_bytes(layout.region_size(self.region))?;
                context
                    .renderer
                    .get_buffer_data(&buffer.buffer, 0, &mut linear)?;
                layout.swizzle_region(self.region, start, &linear, guest)?;
            }
        }
        Ok(())
    }
}

/// The storage's bytes that `tiles` do not cover, and those in `pending`.
pub(super) fn unwritten(
    tiles: &[SubmittedTile],
    layout: &jinnxd_texture::TextureLayout,
    pending: &[Range<u64>],
) -> Result<Spans, TextureCacheError> {
    let mut unwritten: Spans = smallvec::smallvec![0..layout.guest_size() as u64];
    for tile in tiles {
        let bytes = layout.region_bytes(tile.region)?;
        subtract(&mut unwritten, &(bytes.start as u64..bytes.end as u64));
    }
    unwritten.extend(pending.iter().cloned());
    Ok(unwritten)
}

impl GuestImage {
    pub fn has_raw_blocks(&self) -> bool {
        self.raw.is_some()
    }

    pub fn converted_astc(&self) -> bool {
        matches!(
            self.conversion,
            texture_upload::Conversion::Astc(_) | texture_upload::Conversion::AstcBc7(_)
        )
    }

    fn footprint(&self) -> [u32; 2] {
        let d = self.layout.descriptor();
        [d.block_width, d.block_height]
    }

    fn tile(&self, level: u32, layer: u32, at: [u32; 2]) -> (TileKey, TexelRegion) {
        let footprint = self.footprint();
        let origin = at.map(|n| n / TILE * TILE);
        let dims = [self.info.width, self.info.height].map(|n| (n as u32 >> level).max(1));
        let [x, y] = std::array::from_fn(|i| origin[i] * footprint[i]);
        let [width, height] =
            std::array::from_fn(|i| (TILE * footprint[i]).min(dims[i] - [x, y][i]));
        (
            (level, layer, origin),
            TexelRegion {
                level,
                layer,
                offset: [x, y, 0],
                extent: [width, height, 1],
            },
        )
    }

    pub(super) fn block_extent(&self, region: TexelRegion) -> [u32; 2] {
        let f = self.footprint();
        std::array::from_fn(|i| region.extent[i].div_ceil(f[i]))
    }

    /// Targets with no retained raw tile in this region keep their original guest bytes.
    pub(super) fn raw_regions(
        &self,
        region: TexelRegion,
    ) -> Vec<(Arc<ImageView>, TexelRegion, [u32; 3])> {
        self.raw_tile_regions(region, TileAccess::Written)
            .into_iter()
            .filter_map(|(storage, region, [x, y])| match storage {
                RawStorage::Image(view) => Some((view, region, [x, y, 0])),
                RawStorage::Buffer(_) => None,
            })
            .collect()
    }

    fn raw_tile_regions(
        &self,
        region: TexelRegion,
        access: TileAccess,
    ) -> Vec<(RawStorage, TexelRegion, [u32; 2])> {
        let Some(tiles) = &self.raw else {
            return Vec::new();
        };
        tile_regions(region, self.footprint(), |key| {
            let tile = tiles.tiles.get(&key)?;
            (tile.first_write.is_some() || access == TileAccess::Cached)
                .then(|| (self.tile(key.0, key.1, key.2).1, tile.storage.clone()))
        })
    }

    pub(super) fn page_raw_saves(&mut self) -> RawSaves {
        let tiles = self.raw.get_or_insert_with(Default::default);
        tiles.publish_pages = true;
        let saves = tiles.saves.clone();
        let mut published = saves
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (&key, tile) in &self.raw.as_ref().unwrap().tiles {
            if let Some(first_write) = &tile.first_write {
                published.insert(
                    key,
                    SavedTile {
                        region: self.tile(key.0, key.1, key.2).1,
                        storage: tile.storage.clone(),
                        first_write: first_write.clone(),
                    },
                );
            }
        }
        drop(published);
        saves
    }

    pub(super) fn reload_raw(
        &self,
        bytes: std::ops::Range<usize>,
        guest: Option<&[u8]>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if self.raw.is_none() {
            return Ok(());
        }
        for r in self.layout.texel_regions(bytes.clone())? {
            for (storage, part, xy) in self.raw_tile_regions(r, TileAccess::Cached) {
                let n = self.block_extent(part);
                let data = texture_upload::upload_bytes(self.layout.region_size(part), |out| {
                    if let Some(input) = guest {
                        self.layout
                            .linearize_region(part, bytes.start, input, out)?;
                    }
                    Ok(())
                })?;
                storage.load(data, xy, n, recorder)?;
            }
        }
        Ok(())
    }
}

/// The original ASTC blocks of one image level and layer, in pieces held until the copy ends.
pub struct RawBlockCopy {
    pieces: smallvec::SmallVec<[RawBlockPiece; 1]>,
}

type RawBlockPiece = (RawBlockSource, [u32; 2], [u32; 2]);

impl RawBlockCopy {
    /// The native view's texels each contain one guest ASTC block.
    pub fn from_view(source: Arc<ImageView>, offset: [u32; 2], extent: [u32; 2]) -> Self {
        Self {
            pieces: smallvec::smallvec![(
                RawBlockSource::Tile(RawStorage::Image(source), offset),
                [0; 2],
                extent
            )],
        }
    }
    /// Materializes these exact blocks in a native, one-texel-per-block render target.
    pub fn copy_to_view(
        self,
        target: &Arc<ImageView>,
        offset: [u32; 2],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        for (source, delta, size) in self.pieces {
            source.copy_into_image(
                target,
                [offset[0] + delta[0], offset[1] + delta[1]],
                size,
                recorder,
            )?;
        }
        Ok(())
    }
}

fn raw_image(
    [width, height]: [u32; 2],
    recorder: &mut DriverRecorder,
) -> Result<Arc<ImageView>, HostDriverError> {
    let native = recorder.create_image(
        ImageInfo {
            kind: vk::ImageType::TYPE_2D,
            cube: false,
            format: vk::Format::R32G32B32A32_UINT,
            extent: [width, height, 1],
            mip_levels: 1,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            residency: ImageResidency::Full,
        },
        &[],
        ViewFormats::Listed,
    )?;
    Ok(native.view(ViewInfo {
        kind: vk::ImageViewType::TYPE_2D,
        aspect: vk::ImageAspectFlags::COLOR,
        mips: 0..1,
        layers: 0..1,
        components: vk::ComponentMapping::default(),
    })?)
}

impl GuestImages {
    fn raw_band(
        &self,
        image: &GuestImage,
        span: &Range<usize>,
        address: Option<PoolAddress>,
    ) -> Result<Vec<u8>, HostDriverError> {
        // Finalized storage reads as a hole: zeros.
        let held = self.finalized.hold_to_read(&self.context)?;
        let range = if let Some(pages) = &image.pages {
            let mut ranges: Vec<MemoryRange> = Vec::new();
            let mut offset = span.start as u64;
            while offset < span.end as u64 {
                let end = pages.next_page(offset).min(span.end as u64);
                let physical = pages
                    .address(offset)
                    .filter(|at| !held.finalized(at.pool))
                    .map_or(INVALID_ADDRESS, |at| at.address);
                let size = end - offset;
                if let Some(last) = ranges.last_mut()
                    && ((last.is_unmapped() && physical == INVALID_ADDRESS)
                        || (!last.is_unmapped() && last.end_address() == physical))
                {
                    last.size += size
                } else {
                    ranges.push(MemoryRange::new(physical, size));
                }
                offset = end;
            }
            MultiRange::from_ranges(ranges)
        } else {
            let base = address.ok_or(TextureCacheError::Unsupported(
                "original ASTC blocks of a GPU-written surface",
            ))?;
            let start = if held.finalized(base.pool) {
                INVALID_ADDRESS
            } else {
                base.address + span.start as u64
            };
            MultiRange::new(start, span.len() as u64)
        };
        Ok(image::read_range_waited(&self.context, &range)?)
    }

    fn raw_tile(
        &self,
        image: &mut GuestImage,
        region: TexelRegion,
        address: Option<PoolAddress>,
        load: bool,
        band: &mut Option<(Range<usize>, Vec<u8>)>,
        recorder: &mut DriverRecorder,
    ) -> Result<RawStorage, HostDriverError> {
        let f = image.footprint();
        let at = std::array::from_fn(|i| region.offset[i] / f[i]);
        let (key, tile) = image.tile(region.level, region.layer, at);
        if let Some(tile) = image.raw.as_ref().and_then(|r| r.tiles.get(&key)) {
            return Ok(tile.storage.clone());
        }
        let extent = image.block_extent(tile);
        let span = image.layout.region_bytes(tile)?;
        let storage = if image.pages.is_some() {
            // The mapped-page readback and block target use the tile's image view.
            RawStorage::Image(raw_image(extent, recorder)?)
        } else {
            RawStorage::Buffer(Arc::new(RawBuffer::new(&self.context.renderer, extent)?))
        };
        if load {
            if band.as_ref().is_none_or(|(old, _)| *old != span) {
                *band = Some((span.clone(), self.raw_band(image, &span, address)?));
            }
            let (_, bytes) = band.as_ref().expect("loaded guest GOB rows");
            let upload = texture_upload::upload_bytes(image.layout.region_size(tile), |out| {
                Ok(image
                    .layout
                    .linearize_region(tile, span.start, bytes, out)?)
            })?;
            storage.load(upload, [0, 0], extent, recorder)?;
        }
        image.raw.get_or_insert_with(Default::default).tiles.insert(
            key,
            RawTile {
                storage: storage.clone(),
                first_write: None,
            },
        );
        Ok(storage)
    }

    /// Selects source blocks in command order. An ordinary surface's address supplies its
    /// original bytes until a writer has placed them in a retained raw tile.
    pub fn read_astc_blocks(
        &self,
        image: &mut GuestImage,
        region: TexelRegion,
        address: Option<PoolAddress>,
        recorder: &mut DriverRecorder,
    ) -> Result<RawBlockCopy, HostDriverError> {
        let f = image.footprint();
        let start: [u32; 2] = std::array::from_fn(|i| region.offset[i] / f[i]);
        let size = image.block_extent(region);
        let mut pieces = smallvec::SmallVec::new();
        let mut y = 0;
        while y < size[1] {
            let mut band = None;
            let sy = (start[1] + y) % TILE;
            let rows = (TILE - sy).min(size[1] - y);
            let mut x = 0;
            while x < size[0] {
                let sx = (start[0] + x) % TILE;
                let cols = (TILE - sx).min(size[0] - x);
                let (_, tile) =
                    image.tile(region.level, region.layer, [start[0] + x, start[1] + y]);
                let storage = self.raw_tile(image, tile, address, true, &mut band, recorder)?;
                pieces.push((
                    RawBlockSource::Tile(storage, [sx, sy]),
                    [x, y],
                    [cols, rows],
                ));
                x += cols;
            }
            y += rows;
        }
        Ok(RawBlockCopy { pieces })
    }

    /// Copies the source's exact blocks into the selected destination and converts them for sampling.
    pub fn write_astc_blocks(
        &self,
        image: &mut GuestImage,
        mut src: RawBlockCopy,
        region: TexelRegion,
        address: Option<PoolAddress>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if let Some(parts) = self.astc_write_regions(image, region, recorder)? {
            src.keep_regions(image.footprint(), region, &parts);
        }
        self.write_astc_pieces(image, src, region, address, &mut None, recorder)
    }

    fn write_astc_pieces(
        &self,
        image: &mut GuestImage,
        src: RawBlockCopy,
        region: TexelRegion,
        address: Option<PoolAddress>,
        band: &mut Option<(Range<usize>, Vec<u8>)>,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if src.pieces.is_empty() {
            return Ok(());
        }
        let f = image.footprint();
        let mut level = image.base.clone();
        level.mips = region.level..region.level + 1;
        level.layers = region.layer..region.layer + 1;
        let decoded = image.load_view(level)?;
        for (source, delta, size) in src.pieces {
            let at: [u32; 2] = std::array::from_fn(|i| region.offset[i] / f[i] + delta[i]);
            let mut y = 0;
            while y < size[1] {
                let dy = (at[1] + y) % TILE;
                let rows = (TILE - dy).min(size[1] - y);
                let mut x = 0;
                while x < size[0] {
                    let dx = (at[0] + x) % TILE;
                    let cols = (TILE - dx).min(size[0] - x);
                    let (key, tile) =
                        image.tile(region.level, region.layer, [at[0] + x, at[1] + y]);
                    let offset = [(at[0] + x) * f[0], (at[1] + y) * f[1]];
                    let extent: [u32; 2] = std::array::from_fn(|i| {
                        ([cols, rows][i] * f[i])
                            .min(region.offset[i] + region.extent[i] - offset[i])
                    });
                    let part = TexelRegion {
                        offset: [offset[0], offset[1], region.offset[2]],
                        extent: [extent[0], extent[1], region.extent[2]],
                        ..region
                    };
                    let raw = self.raw_tile(image, tile, address, part != tile, band, recorder)?;
                    source.copy_into(&raw, [dx, dy], [x, y], [cols, rows], recorder)?;
                    let cache = image.raw.as_mut().expect("raw tile created");
                    let first_write = &mut cache
                        .tiles
                        .get_mut(&key)
                        .expect("raw tile created")
                        .first_write;
                    if first_write.is_none() {
                        let part = SentPart::of_last_command(recorder);
                        *first_write = Some(part.clone());
                        if image.pages.is_none() || cache.publish_pages {
                            cache
                                .saves
                                .0
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .insert(
                                    key,
                                    SavedTile {
                                        region: tile,
                                        storage: raw.clone(),
                                        first_write: part,
                                    },
                                );
                        }
                    }
                    // One BC7 block can cover texels from two ASTC blocks. Include the
                    // neighboring original blocks when the copied edge bisects a BC7 block.
                    let mut area = part;
                    if matches!(image.conversion, texture_upload::Conversion::AstcBc7(_)) {
                        for (axis, footprint) in f.into_iter().enumerate() {
                            if footprint.is_multiple_of(4) {
                                continue;
                            }
                            let align =
                                footprint * (if footprint.is_multiple_of(2) { 2 } else { 4 });
                            let end = (offset[axis] + extent[axis])
                                .next_multiple_of(align)
                                .min(tile.offset[axis] + tile.extent[axis]);
                            area.offset[axis] = offset[axis] / align * align;
                            area.extent[axis] = end - area.offset[axis];
                        }
                    }
                    let strips = texture_upload::aligned_block_strips(
                        self.context.renderer.device(),
                        image.conversion,
                        [area.offset[0], area.offset[1], 0],
                        [area.extent[0], area.extent[1]],
                    )
                    .ok_or(TextureCacheError::Unsupported(
                        "ASTC block copy conversion footprint",
                    ))?;
                    let origin: [u32; 2] =
                        std::array::from_fn(|i| (area.offset[i] - tile.offset[i]) / f[i]);
                    for (plane, first) in strips {
                        raw.convert([origin[0], origin[1] + first], &decoded, plane, recorder)?;
                    }
                    x += cols;
                }
                y += rows;
            }
        }
        Ok(())
    }
}
