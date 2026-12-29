//! Sparse-resident textures, whose host images take memory tile by tile: the
//! guest pages of each that are resident and loaded, the loads of mapped
//! pages, the release of unmapped ones and the residency GPU writes need.
use super::{TextureCache, TextureId, sparse_blocks::MemoryIndex, texture_group::mapped_parts};
use crate::TextureCacheError;
use jinnxd_memory::{MultiRange, PAGE_SIZE};
use jinnxd_texture::{TexelRegion, TextureLayout};
use jinnxd_vulkan::graphics::ImageRegion;
use std::ops::Range;

/// What the host holds of one guest page of a sparse-resident texture.
#[derive(Clone, Copy, Default)]
pub(super) struct Page {
    /// The page's regions are resident: one make-resident of them is not
    /// released yet.
    pub(super) resident: bool,
    /// The page's texels hold the bytes it maps.
    loaded: bool,
}

/// The guest pages of a sparse-resident texture. Its bytes split at the GPU
/// page boundaries, so each page is wholly mapped or wholly unmapped.
pub(crate) struct TileResidency {
    /// The texture's first byte's offset in its GPU page.
    lead: u64,
    size: u64,
    pub(super) pages: Vec<Page>,
    /// The texture's mapped memory, for copies that find it by memory.
    pub(super) memory: MemoryIndex,
    /// The address space revision the range was last brought up to date
    /// at.
    pub(super) revision: Option<u64>,
}

impl TileResidency {
    pub(super) fn new(
        gpu_address: u64,
        size: u64,
        range: &MultiRange,
    ) -> Result<Self, TextureCacheError> {
        let lead = gpu_address % PAGE_SIZE;
        let count = usize::try_from((lead + size).div_ceil(PAGE_SIZE))
            .map_err(|_| TextureCacheError::HostLimit)?;
        let mut pages = Vec::new();
        pages.try_reserve_exact(count)?;
        pages.resize(count, Page::default());
        Ok(Self {
            lead,
            size,
            pages,
            memory: MemoryIndex::new(range),
            revision: None,
        })
    }

    /// The pages holding bytes of the texture bytes `range`.
    pub(super) fn pages(&self, range: Range<u64>) -> Range<usize> {
        ((range.start + self.lead) / PAGE_SIZE) as usize
            ..(range.end + self.lead).div_ceil(PAGE_SIZE) as usize
    }

    /// The texture bytes of `pages`.
    pub(super) fn bytes(&self, pages: Range<usize>) -> Range<u64> {
        page_bytes((self.lead, self.size), pages)
    }

    /// The pages of `range` no longer hold the bytes they map.
    fn unload(&mut self, range: Range<u64>) {
        let pages = self.pages(range);
        for page in &mut self.pages[pages] {
            page.loaded = false;
        }
    }
}

/// The bytes of `pages` of a texture of `size` bytes that starts `lead`
/// bytes into its first page.
fn page_bytes((lead, size): (u64, u64), pages: Range<usize>) -> Range<u64> {
    (pages.start as u64 * PAGE_SIZE).saturating_sub(lead)
        ..(pages.end as u64 * PAGE_SIZE - lead).min(size)
}

/// Appends the regions of the texture bytes `bytes` to `regions`.
pub(super) fn page_regions(
    layout: &TextureLayout,
    bytes: Range<u64>,
    regions: &mut Vec<ImageRegion>,
) -> Result<(), TextureCacheError> {
    let bytes = bytes.start as usize..bytes.end as usize;
    regions.extend(layout.texel_regions(bytes)?.map(image_region));
    Ok(())
}

/// The texel region of `region`, one of [`page_regions`].
pub(super) fn texel_region(region: ImageRegion) -> TexelRegion {
    TexelRegion {
        layer: region.first_layer,
        level: region.level,
        offset: region.offset,
        extent: region.extent,
    }
}

fn image_region(region: TexelRegion) -> ImageRegion {
    ImageRegion {
        level: region.level,
        first_layer: region.layer,
        layer_count: 1,
        offset: region.offset,
        extent: region.extent,
    }
}

/// The texture bytes where `old` and `new` translate differently, each with
/// whether `new` leaves it unmapped.
fn changed_parts(old: &MultiRange, new: &MultiRange) -> Vec<(Range<u64>, bool)> {
    let (mut old_parts, mut new_parts) = (old.sub_ranges(), new.sub_ranges());
    let (mut old_part, mut new_part) = (old_parts.next(), new_parts.next());
    let (mut old_start, mut new_start, mut offset) = (0u64, 0u64, 0u64);
    let mut changed = Vec::new();
    while let (Some(left), Some(right)) = (old_part, new_part) {
        let end = (old_start + left.size).min(new_start + right.size);
        let address = |part: jinnxd_memory::MemoryRange, start: u64| {
            (!part.is_unmapped()).then(|| part.address + (offset - start))
        };
        if address(left, old_start) != address(right, new_start) {
            changed.push((offset..end, right.is_unmapped()));
        }
        offset = end;
        if end == old_start + left.size {
            old_start = end;
            old_part = old_parts.next();
        }
        if end == new_start + right.size {
            new_start = end;
            new_part = new_parts.next();
        }
    }
    changed
}

/// The operations on sparse-resident textures.
impl TextureCache {
    /// Loads the mapped pages of `texture` that the CPU wrote or a remap
    /// mapped since they last loaded. Pages new to the host are made
    /// resident first, in one change before the uploads.
    pub(super) fn synchronize_tiles(
        &mut self,
        texture: TextureId,
    ) -> Result<(), TextureCacheError> {
        let context = self.context().clone();
        let entry = self.texture(texture)?;
        let group = entry.group.clone().ok_or(TextureCacheError::MissingGroup)?;
        let range = entry.range.clone();
        let layout = entry.shared.layout().clone();
        let (mut written, mut modified) = (Vec::new(), Vec::new());
        self.take_tile_writes(&group, &range, &mut written, &mut modified)?;
        let entry = self.texture_mut(texture)?;
        let host = entry.require_host_texture()?.texture().clone();
        let conversion = entry.conversion;
        let tiles = entry
            .tiles
            .as_deref_mut()
            .ok_or(TextureCacheError::Unsupported(
                "tiles of a fully resident texture",
            ))?;
        for bytes in written {
            tiles.unload(bytes);
        }
        // Pages new to the host, and runs of pages to load, with their
        // bytes and CPU address; their flags change once the change and each
        // load succeed.
        let (mut new_pages, mut resident) = (Vec::new(), Vec::new());
        let mut loads = Vec::new();
        let extent = (tiles.lead, tiles.size);
        for (bytes, cpu) in mapped_parts(&range) {
            // Parts start and end at page boundaries, or at the texture's
            // ends, so the bytes of a part's pages lie in the part.
            let mut stretch: Option<Range<usize>> = None;
            let load = |pages: Range<usize>, loads: &mut Vec<_>| {
                let load = page_bytes(extent, pages.clone());
                let address = cpu + (load.start - bytes.start);
                loads.push((pages, load, address));
            };
            for index in tiles.pages(bytes.clone()) {
                let page = tiles.pages[index];
                if !page.resident {
                    new_pages.push(index);
                    page_regions(&layout, tiles.bytes(index..index + 1), &mut resident)?;
                }
                if page.loaded {
                    if let Some(pages) = stretch.take() {
                        load(pages, &mut loads);
                    }
                } else {
                    stretch =
                        Some(stretch.map_or(index..index + 1, |pages| pages.start..index + 1));
                }
            }
            if let Some(pages) = stretch {
                load(pages, &mut loads);
            }
        }
        if !resident.is_empty() {
            context.renderer.make_texture_resident(&host, &resident)?;
        }
        for index in new_pages {
            tiles.pages[index].resident = true;
        }
        for (pages, bytes, cpu) in loads {
            load_part(
                &context,
                (&host, &layout, conversion),
                bytes,
                cpu,
                &modified,
            )?;
            for page in &mut tiles.pages[pages] {
                page.loaded = true;
            }
        }
        let entry = self.texture_mut(texture)?;
        entry.has_data = true;
        Ok(())
    }

    /// Before the range of `texture` becomes `new`: clears and releases the
    /// regions of the resident pages `new` leaves unmapped, and marks the
    /// pages whose translation changes as not loaded. A cleared page reads
    /// zero, as a sparse page does, while a neighbour keeps its tile bound.
    pub(super) fn release_changed_tiles(
        &mut self,
        texture: TextureId,
        new: &MultiRange,
    ) -> Result<(), TextureCacheError> {
        let context = self.context().clone();
        let entry = self.texture_mut(texture)?;
        let layout = entry.shared.layout().clone();
        let (old, host, conversion) = (&entry.range, entry.host_texture.as_ref(), entry.conversion);
        let Some(tiles) = entry.tiles.as_deref_mut() else {
            return Ok(());
        };
        let mut released = Vec::new();
        for (bytes, unmapped) in changed_parts(old, new) {
            let pages = tiles.pages(bytes);
            for index in pages {
                let page = &mut tiles.pages[index];
                page.loaded = false;
                if unmapped && page.resident {
                    page.resident = false;
                    page_regions(&layout, tiles.bytes(index..index + 1), &mut released)?;
                }
            }
        }
        if let Some(host) = host
            && !released.is_empty()
        {
            for &region in &released {
                crate::texture_upload::clear_region(
                    &host.texture_info().image,
                    conversion,
                    texel_region(region),
                )?
                .publish(&context.renderer, host.texture())?;
            }
            context
                .renderer
                .release_texture_regions(host.texture(), &released)?;
        }
        Ok(())
    }

    /// Makes the pages of the storage of `texture` that hold `written`
    /// resident, when it is sparse-resident, before a GPU command writes
    /// them. They stay resident until they unmap after a map, or until the
    /// texture is deleted.
    pub(crate) fn prepare_write(
        &mut self,
        texture: TextureId,
        written: WrittenTexels,
    ) -> Result<(), TextureCacheError> {
        let storage = self.texture(texture)?.view_storage.unwrap_or(texture);
        let context = self.context().clone();
        let entry = self.texture_mut(storage)?;
        let layout = entry.shared.layout().clone();
        let (Some(tiles), Some(host)) = (entry.tiles.as_deref_mut(), entry.host_texture.as_ref())
        else {
            return Ok(());
        };
        let d = layout.descriptor();
        let level = |layer, level| TexelRegion {
            layer,
            level,
            offset: [0, 0, 0],
            extent: [(d.width >> level).max(1), (d.height >> level).max(1), 1],
        };
        let texels: Vec<_> = match written {
            WrittenTexels::All => (0..d.layers)
                .flat_map(|layer| (0..d.levels).map(move |index| level(layer, index)))
                .collect(),
            WrittenTexels::FirstLevel => (0..d.layers).map(|layer| level(layer, 0)).collect(),
            // A command may address texels past the level, which it drops.
            WrittenTexels::Rectangle(offset, extent) => {
                let end = [
                    offset[0].saturating_add(extent[0]).min(d.width),
                    offset[1].saturating_add(extent[1]).min(d.height),
                ];
                if end[0] <= offset[0] || end[1] <= offset[1] {
                    return Ok(());
                }
                vec![TexelRegion {
                    layer: 0,
                    level: 0,
                    offset: [offset[0], offset[1], 0],
                    extent: [end[0] - offset[0], end[1] - offset[1], 1],
                }]
            }
        };
        let mut new_pages = Vec::new();
        for texels in texels {
            let bytes = layout.region_bytes(texels)?;
            let pages = tiles.pages(bytes.start as u64..bytes.end as u64);
            new_pages.extend(pages.filter(|&index| !tiles.pages[index].resident));
        }
        if new_pages.is_empty() {
            return Ok(());
        }
        new_pages.sort_unstable();
        new_pages.dedup();
        let mut regions = Vec::new();
        for &index in &new_pages {
            page_regions(&layout, tiles.bytes(index..index + 1), &mut regions)?;
        }
        context
            .renderer
            .make_texture_resident(host.texture(), &regions)?;
        for index in new_pages {
            tiles.pages[index].resident = true;
        }
        Ok(())
    }
}

/// The texels of a sparse-resident texture that a GPU command writes.
#[derive(Clone, Copy)]
pub(crate) enum WrittenTexels {
    /// Every layer and level, as a whole-texture copy writes.
    All,
    /// Every layer of the first level, as a render target or storage image
    /// binding writes.
    FirstLevel,
    /// A rectangle of the first layer and level, from its offset and of its
    /// extent.
    Rectangle([u32; 2], [u32; 2]),
}

/// Uploads the regions of the texture bytes `bytes`, which start at CPU
/// address `cpu`, from those bytes alone. Regions of a layer and level whose
/// handle holds GPU writes, which start in `modified`, keep the GPU's data.
fn load_part(
    context: &super::TextureContext,
    (host, layout, conversion): (
        &jinnxd_vulkan::gal::Texture,
        &TextureLayout,
        crate::texture_upload::Conversion,
    ),
    bytes: Range<u64>,
    cpu: u64,
    modified: &[Range<u64>],
) -> Result<(), TextureCacheError> {
    let mut guest = crate::texture_upload::zeroed_bytes((bytes.end - bytes.start) as usize)?;
    super::read_mapped(context, cpu, &mut guest)?;
    let start = bytes.start as usize;
    for region in layout.texel_regions(start..bytes.end as usize)? {
        let first = (region.layer as usize * layout.layer_stride()
            + layout.mips()[region.level as usize].guest_offset) as u64;
        if modified.iter().any(|span| span.contains(&first)) {
            continue;
        }
        let blocks = crate::texture_upload::upload_bytes(layout.region_size(region), |blocks| {
            Ok(layout.linearize_region(region, start, &guest, blocks)?)
        })?;
        crate::texture_upload::upload_region(
            context.renderer.device(),
            &host.info().image,
            (conversion, context.astc_converter()),
            region,
            blocks,
        )?
        .publish(&context.renderer, host)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "texture_tiles_tests.rs"]
mod tests;
