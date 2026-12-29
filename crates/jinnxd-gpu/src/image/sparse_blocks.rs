//! Copies of compressed blocks into sparse-resident textures: a copy engine
//! writes the blocks as texels of their size, into the texture or, before it
//! exists, into a texture of the surface that the sparse-resident texture
//! adopts when it is created.
use super::{
    TextureCache, TextureId,
    texture_group::mapped_parts,
    texture_tiles::{page_regions, texel_region},
};
use crate::TextureCacheError;
use jinnxd_memory::{MultiRange, PAGE_SIZE};
use jinnxd_texture::{BlockSurface, TexelRegion, TextureLayout};
use std::ops::Range;

/// The mapped parts of a sparse-resident texture's range in CPU address
/// order, so that a copy finds the texture byte its memory backs by binary
/// search.
pub(super) struct MemoryIndex {
    parts: Vec<IndexedPart>,
}
struct IndexedPart {
    cpu: u64,
    bytes: Range<u64>,
    /// The highest CPU end of this part and every part before it.
    reach: u64,
}
impl MemoryIndex {
    pub(super) fn new(range: &MultiRange) -> Self {
        let mut parts: Vec<_> = mapped_parts(range)
            .map(|(bytes, cpu)| IndexedPart {
                cpu,
                bytes,
                reach: 0,
            })
            .collect();
        parts.sort_unstable_by_key(|part| (part.cpu, part.bytes.start));
        let mut reach = 0;
        for part in &mut parts {
            reach = reach.max(part.cpu + (part.bytes.end - part.bytes.start));
            part.reach = reach;
        }
        Self { parts }
    }

    /// The first texture byte that the CPU address `cpu` backs.
    fn byte_at(&self, cpu: u64) -> Option<u64> {
        let end = self.parts.partition_point(|part| part.cpu <= cpu);
        // Parts before the last that starts at or below `cpu` can hold it
        // only while their reach passes it.
        self.parts[..end]
            .iter()
            .rev()
            .take_while(|part| part.reach > cpu)
            .filter(|part| cpu - part.cpu < part.bytes.end - part.bytes.start)
            .map(|part| part.bytes.start + (cpu - part.cpu))
            .min()
    }

    /// Whether the pages of the texture bytes `bytes` are the pages
    /// `translate` gives for the same bytes counted from `offset`: a surface
    /// whose memory is the texture's, page for page, though its GPU
    /// addresses are others. Games map one tile's memory at the addresses of
    /// several textures.
    fn same_pages(
        &self,
        bytes: Range<u64>,
        offset: u64,
        translate: impl Fn(u64) -> Option<u64>,
    ) -> bool {
        let first = bytes.start - bytes.start % PAGE_SIZE;
        (first..bytes.end).step_by(PAGE_SIZE as usize).all(|page| {
            let byte = page.max(bytes.start);
            translate(byte - offset).and_then(|cpu| self.byte_at(cpu)) == Some(byte)
        })
    }
}

/// The sparse-resident texture region a copy surface writes: the texture's
/// layout, the surface's start in its bytes and its geometry.
fn surface_region(
    layout: &TextureLayout,
    offset: u64,
    (width, height, gob_blocks_y, gob): (u32, u32, u32, jinnxd_texture::GobArrangement),
    bytes_per_block: u32,
    blocks: [u32; 4],
) -> Option<TexelRegion> {
    layout.surface_region(
        BlockSurface {
            offset: usize::try_from(offset).ok()?,
            width_bytes: width as usize * bytes_per_block as usize,
            height,
            gob_blocks_y,
            gob,
        },
        bytes_per_block,
        blocks,
    )
}

impl TextureCache {
    /// The sparse-resident texture and the region of it whose blocks the
    /// blocks `blocks` (column, row, columns, rows) of the block-linear
    /// `surface` are, as a copy engine addresses them: the surface lies in
    /// the texture's bytes with the layout of one of its levels, and blocks
    /// of `bytes_per_block` bytes, as the texture's. A copy writes such
    /// blocks into the texture instead of into a texture of the surface.
    ///
    /// The texture is found by GPU address: a copy into pages the guest has
    /// just mapped comes before the remap that adds them to the texture's
    /// CPU range.
    pub(crate) fn find_sparse_blocks(
        &mut self,
        maps: &crate::GpuAddressSpace,
        surface: &crate::CopySurface,
        bytes_per_block: u32,
        blocks: [i32; 4],
    ) -> Result<Option<(TextureId, TexelRegion)>, TextureCacheError> {
        // Every sparse-resident format has blocks of 16 bytes or fewer, and
        // a copy of them uses texels of their size.
        if surface.linear || surface.depth != 1 || blocks.iter().any(|n| *n < 0) {
            return Ok(None);
        }
        // An id whose texture was deleted, or reused by another, leaves.
        let mut sparse = std::mem::take(&mut self.sparse);
        sparse.retain(|id| {
            self.get(*id)
                .is_some_and(super::Texture::is_sparse_resident)
        });
        self.sparse = sparse;
        let geometry = (surface.width, surface.height, surface.gob_y, surface.gob);
        let blocks = blocks.map(|n| n as u32);
        let by_address = self.sparse.iter().find_map(|&id| {
            let texture = self.get(id)?;
            let offset = surface.address.checked_sub(texture.info.gpu_address)?;
            let region = surface_region(
                texture.shared.layout(),
                offset,
                geometry,
                bytes_per_block,
                blocks,
            )?;
            Some((id, region))
        });
        if by_address.is_some() {
            return Ok(by_address);
        }
        // Another mapping of the texture's memory, page for page, as the
        // texture's latest mapping has it.
        let Ok(cpu) = maps.translate(surface.address) else {
            return Ok(None);
        };
        let find = |cache: &Self| {
            cache.sparse.iter().find_map(|&id| {
                let texture = cache.get(id)?;
                let memory = &texture.tiles.as_deref()?.memory;
                let layout = texture.shared.layout();
                let offset = memory.byte_at(cpu)?;
                let region = surface_region(layout, offset, geometry, bytes_per_block, blocks)?;
                let bytes = layout.region_bytes(region).ok()?;
                memory
                    .same_pages(bytes.start as u64..bytes.end as u64, offset, |at| {
                        maps.translate(surface.address + at).ok()
                    })
                    .then_some((id, region))
            })
        };
        if let Some(found) = find(self) {
            return Ok(Some(found));
        }
        // The copy can follow the mapping that adds its memory to a
        // texture's range at once. Only textures of its block size can hold
        // its blocks, and only a range older than the address space can
        // change.
        let mut stale = false;
        for index in 0..self.sparse.len() {
            let id = self.sparse[index];
            if u32::from(self.texture(id)?.info.format.bytes_per_block) == bytes_per_block {
                stale |= self.update_sparse_range(maps, id)?;
            }
        }
        Ok(if stale { find(self) } else { None })
    }

    /// Brings the range of the sparse-resident `texture` up to date with the
    /// address space, as the remap the guest's latest mappings queued for
    /// it would: the pool's later remap then finds the range unchanged.
    /// Nothing is translated again while the address space has not changed
    /// since the last time. True when the range changed.
    fn update_sparse_range(
        &mut self,
        maps: &crate::GpuAddressSpace,
        texture: TextureId,
    ) -> Result<bool, TextureCacheError> {
        let revision = maps.revision();
        let entry = self.texture(texture)?;
        if entry.tiles.as_deref().and_then(|tiles| tiles.revision) == Some(revision) {
            return Ok(false);
        }
        let address = entry.info.gpu_address;
        let range = self.update_partially_mapped(maps, address, texture)?;
        let changed = range != self.texture(texture)?.range;
        if changed {
            self.update_mapping(texture, range)?;
        }
        if let Some(tiles) = self.texture_mut(texture)?.tiles.as_deref_mut() {
            tiles.revision = Some(revision);
        }
        Ok(changed)
    }

    /// Writes into `region` of the sparse-resident `texture` the blocks a GPU
    /// command wrote into `source`, one block per texel from `source_offset`,
    /// on the device. The texture is synchronized first, so every mapped
    /// page is resident and loaded; the written pages stay loaded, as guest
    /// memory never holds the blocks. Texels the write leaves in unmapped
    /// pages are cleared, as their tiles read zero. False when the source is
    /// scaled, multisampled or depth, or the region cannot convert on the
    /// device.
    pub(crate) fn write_sparse_blocks(
        &mut self,
        maps: &crate::GpuAddressSpace,
        (texture, region): (TextureId, TexelRegion),
        (source, source_offset): (TextureId, [u32; 2]),
        owner: &crate::host_sync::SyncRegistry,
    ) -> Result<bool, TextureCacheError> {
        let Some(source) = self.block_source(source)? else {
            return Ok(false);
        };
        // The pages the copy writes are then resident and loaded, and the
        // pool's later remap loads nothing over the written blocks.
        self.update_sparse_range(maps, texture)?;
        self.synchronize_memory(texture, owner)?;
        self.write_blocks_into((texture, region), (source, source_offset))
    }

    /// Writes into `region` of the synchronized sparse-resident `texture`
    /// the blocks of the host view `source` from `source_offset`, and clears
    /// what the write leaves in unmapped pages. False when the region cannot
    /// convert on the device.
    fn write_blocks_into(
        &mut self,
        (texture, region): (TextureId, TexelRegion),
        (source, source_offset): (jinnxd_vulkan::gal::TextureViewId, [u32; 2]),
    ) -> Result<bool, TextureCacheError> {
        let context = self.context().clone();
        let entry = self.texture(texture)?;
        let layout = entry.shared.layout().clone();
        let host = entry.require_host_texture()?.texture().clone();
        let conversion = entry.conversion;
        let d = layout.descriptor();
        let blocks = [
            (region.offset[0] + region.extent[0]).div_ceil(d.block_width)
                - region.offset[0] / d.block_width,
            (region.offset[1] + region.extent[1]).div_ceil(d.block_height)
                - region.offset[1] / d.block_height,
        ];
        if !crate::texture_upload::write_blocks(
            &context.renderer,
            (&host, conversion),
            (region, blocks),
            (source, source_offset),
        )? {
            return Ok(false);
        }
        let bytes = layout.region_bytes(region)?;
        let tiles = entry
            .tiles
            .as_deref()
            .ok_or(TextureCacheError::Unsupported(
                "tiles of a fully resident texture",
            ))?;
        let mut unmapped = Vec::new();
        for index in tiles.pages(bytes.start as u64..bytes.end as u64) {
            if !tiles.pages[index].resident {
                page_regions(&layout, tiles.bytes(index..index + 1), &mut unmapped)?;
            }
        }
        for region in unmapped {
            crate::texture_upload::clear_region(
                &host.info().image,
                conversion,
                texel_region(region),
            )?
            .publish(&context.renderer, &host)?;
        }
        Ok(true)
    }

    /// The host view of `source` when its texels can be the blocks of a
    /// copy: unscaled, single-sample colour.
    fn block_source(
        &self,
        source: TextureId,
    ) -> Result<Option<jinnxd_vulkan::gal::TextureViewId>, TextureCacheError> {
        let source = self.texture(source)?;
        let info = source.info();
        if source.scale_factor() != 1.0
            || info.samples_in_x * info.samples_in_y != 1
            || info.format.format.is_depth_or_stencil()
        {
            return Ok(None);
        }
        Ok(Some(source.require_host_texture()?.id()))
    }

    /// Writes into `texture`, a sparse-resident texture just created and
    /// loaded, the blocks GPU commands wrote into the textures over its
    /// bytes before it existed: textures of one level, holding GPU data in
    /// texels of the texture's block size, whose surface addresses a level of
    /// it. They write oldest first, so later copies win, and then leave the
    /// cache with their data discarded: a write-back of theirs would make the
    /// texture reload pages from guest memory without the blocks of the
    /// others.
    pub(super) fn adopt_block_copies(
        &mut self,
        texture: TextureId,
    ) -> Result<(), TextureCacheError> {
        let entry = self.texture(texture)?;
        let range = entry.range.clone();
        let layout = entry.shared.layout().clone();
        let mut overlaps = Vec::new();
        self.find_overlaps(&range, &mut overlaps);
        let memory = &self
            .texture(texture)?
            .tiles
            .as_deref()
            .ok_or(TextureCacheError::Unsupported(
                "tiles of a fully resident texture",
            ))?
            .memory;
        let mut copies = Vec::new();
        for id in overlaps {
            if id == texture {
                continue;
            }
            let Some(copy) = self.get(id) else {
                continue;
            };
            let info = copy.info();
            if copy.is_sparse_resident()
                || info.levels != 1
                || info.depth_or_layers != 1
                || info.is_linear
                || info.format.is_compressed()
                || !self.holds_gpu_data(id)
            {
                continue;
            }
            let geometry = (
                info.width as u32,
                info.height as u32,
                info.gob_blocks_y,
                info.gob,
            );
            let bytes_per_block = u32::from(info.format.bytes_per_block);
            // The copy's bytes are the texture's from `offset`, page for
            // page, by their memory: its GPU addresses can be others.
            let Some(offset) = mapped_parts(copy.range())
                .next()
                .and_then(|(_, cpu)| memory.byte_at(cpu))
            else {
                continue;
            };
            let parts: Vec<_> = mapped_parts(copy.range()).collect();
            if !memory.same_pages(offset..offset + copy.size(), offset, |at| {
                let part = &parts[parts.partition_point(|(bytes, _)| bytes.end <= at)..];
                let (bytes, cpu) = part.first().filter(|(bytes, _)| bytes.contains(&at))?;
                Some(cpu + (at - bytes.start))
            }) {
                continue;
            }
            // The level and first row the surface starts at; a surface that
            // runs past the level holds bytes that are not its blocks.
            let Some(first) =
                surface_region(&layout, offset, geometry, bytes_per_block, [0, 0, 1, 1])
            else {
                continue;
            };
            let mip = &layout.mips()[first.level as usize];
            let first_row = first.offset[1] / layout.descriptor().block_height;
            if geometry.0 > mip.width_blocks || first_row + geometry.1 > mip.height_blocks {
                continue;
            }
            let blocks = [0, 0, geometry.0, geometry.1];
            let Some(region) = surface_region(&layout, offset, geometry, bytes_per_block, blocks)
            else {
                continue;
            };
            let sequence = copy
                .group
                .as_ref()
                .map_or(0, |group| group.modified_sequence());
            copies.push((sequence, id, region));
        }
        copies.sort_unstable_by_key(|(sequence, ..)| *sequence);
        for (_, copy, region) in copies {
            let Some(source) = self.block_source(copy)? else {
                continue;
            };
            if self.write_blocks_into((texture, region), (source, [0, 0]))? {
                self.retire_block_copy(copy)?;
            }
        }
        Ok(())
    }

    /// Retires `copy`, whose blocks a sparse-resident texture took: its GPU
    /// writes are forgotten and its data discarded, so nothing writes them
    /// back, and it leaves the cache's lookups and the pools. The cache's
    /// own reference keeps it alive for a caller that holds it until the
    /// cache evicts it.
    fn retire_block_copy(&mut self, copy: TextureId) -> Result<(), TextureCacheError> {
        self.check_modified(copy, true)?;
        self.discard_data(copy)?;
        self.remove_texture_from_cache(copy);
        self.remove_from_pools(copy)
    }
}
