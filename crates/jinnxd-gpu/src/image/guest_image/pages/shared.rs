//! Whole guest pages that both sparse images address as the same native tile.
use super::{GuestImage, GuestImages, HostDriverError, PAGE};
use crate::texture_upload::{Conversion, region_target};
use jinnxd_texture::TexelRegion;
use jinnxd_vulkan::{
    driver::{BufferImageDirection, DriverRange, DriverRecorder, SharedTile, TileBinding},
    graphics::{ImageRegion, ImageResidency},
};
use std::{collections::BTreeMap, sync::Arc};

/// A page's binding to a shared tile. The allocation is counted because no one image owns it:
/// every sparse image bound to it holds it, and the recorder's sparse binder keeps it until the
/// sparse bind that unbinds it has completed, after the last image that names it. `TileBinding`
/// takes it counted for that reason. Two pages share a tile when they hold the same allocation.
pub(super) struct MappedTile {
    pub(super) region: ImageRegion,
    backing: Arc<SharedTile>,
}

struct PageTile {
    index: usize,
    address: u64,
    region: TexelRegion,
}

impl GuestImage {
    /// Native sharing requires Vulkan tiles in the guest format.
    pub fn can_share_sparse_pages(&self) -> bool {
        self.image.info().residency == ImageResidency::Sparse
            && matches!(self.conversion, Conversion::Direct)
            && self.sample_grid.is_none()
    }

    /// Whether `self` and `other` can share tiled alias copies or native sparse tiles.
    pub fn can_tile_alias(&self, other: &Self) -> bool {
        matches!(
            (self.conversion, other.conversion),
            (Conversion::Direct, Conversion::Direct)
        ) && self.info.format == other.info.format
            && self.info.gob == other.info.gob
            && ((self.pages.as_ref().is_some_and(|p| p.tiled)
                && other.pages.as_ref().is_some_and(|p| p.tiled))
                || (self.can_share_sparse_pages() && other.can_share_sparse_pages()))
    }

    fn whole_page(&self, offset: u64) -> Option<PageTile> {
        let mapping = self.pages.as_ref()?;
        let index = ((offset + mapping.lead) / PAGE) as usize;
        let bytes = mapping.bytes(index);
        if bytes.start != offset || bytes.end - offset != PAGE {
            return None;
        }
        let address = mapping.pages[index].address?.address;
        let mut regions = self
            .layout
            .texel_regions(bytes.start as usize..bytes.end as usize)
            .ok()?;
        let region = regions.next()?;
        (regions.next().is_none() && self.layout.region_size(region) == PAGE as usize).then_some(
            PageTile {
                index,
                address,
                region,
            },
        )
    }

    /// The two guest names project the same whole tile of texels.
    pub fn can_copy_sparse_page(&self, from: u64, target: &Self, to: u64) -> bool {
        self.pages.as_ref().is_some_and(|pages| pages.tiled)
            && target.pages.as_ref().is_some_and(|pages| pages.tiled)
            && self.compatible_page_tiles(from, target, to).is_some()
    }

    fn compatible_page_tiles(&self, from: u64, target: &Self, to: u64) -> Option<[PageTile; 2]> {
        if !matches!(
            (self.conversion, target.conversion),
            (Conversion::Direct, Conversion::Direct)
        ) || self.info.format != target.info.format
            || self.info.gob != target.info.gob
        {
            return None;
        }
        let source = self.whole_page(from)?;
        let destination = target.whole_page(to)?;
        let a = source.region;
        let b = destination.region;
        let ma = &self.layout.mips()[a.level as usize];
        let mb = &target.layout.mips()[b.level as usize];
        let rows = ma.gob_blocks_y
            * jinnxd_texture::GOB_ROWS as u32
            * self.layout.descriptor().block_height;
        let y = a.offset[1] % rows;
        // The row stride outside a tile is immaterial within one GOB block row.
        (source.address == destination.address
            && a.extent == b.extent
            && super::super::blocks::same_slab_order((&a, ma), (&b, mb))
            && ma.gob_blocks_y == mb.gob_blocks_y
            && y == b.offset[1] % rows
            && (ma.row_of_gobs == mb.row_of_gobs || a.extent[1] <= rows - y))
            .then_some([source, destination])
    }
}

/// The image of a page pair whose page fills the pair's new shared tile.
#[derive(Clone, Copy)]
enum Side {
    Source,
    Target,
}

/// The shared tiles a sharing binds and the copies that fill them.
struct SharePlan {
    /// The tiles each image binds anew, by page index: index 0 for the other image, 1 for the
    /// target. In page order, consecutive tiles mostly bind consecutive memory.
    additions: [BTreeMap<usize, MappedTile>; 2],
    /// One copy per new tile: the image whose page fills it, that page's region and the target
    /// region the copy loads.
    uploads: Vec<(Side, TexelRegion, TexelRegion)>,
}

/// Plans the tiles of `pages`, pairs of `source` and `target` offsets, that both images can bind
/// to one allocation. `source_side` is the `additions` index of the source's tiles.
fn plan_shared_tiles(
    source: &GuestImage,
    target: &GuestImage,
    source_side: usize,
    pages: &[(u64, u64)],
    recorder: &mut DriverRecorder,
) -> Result<SharePlan, HostDriverError> {
    let mut plan = SharePlan {
        additions: [BTreeMap::new(), BTreeMap::new()],
        uploads: Vec::new(),
    };
    for &(from, to) in pages {
        let Some([source_tile, target_tile]) = source.compatible_page_tiles(from, target, to)
        else {
            continue;
        };
        let (src, a) = (source_tile.index, source_tile.region);
        let (dst, b) = (target_tile.index, target_tile.region);
        let native = |r: TexelRegion| ImageRegion {
            level: r.level,
            first_layer: r.layer,
            layer_count: 1,
            offset: r.offset,
            extent: r.extent,
        };
        let regions = [native(a), native(b)];
        if !recorder.can_share_tile((&source.image, regions[0]), (&target.image, regions[1])) {
            continue;
        }
        let existing = |side: usize, image: &GuestImage, index: usize| {
            image.pages.as_ref().unwrap().shared[index]
                .as_ref()
                .or_else(|| plan.additions[side].get(&index))
                .map(|tile| tile.backing.clone())
        };
        let old = [existing(source_side, source, src), existing(1, target, dst)];
        let backing = match &old {
            [Some(_), Some(_)] => continue,
            [Some(backing), None] => backing.clone(),
            [None, Some(backing)] => {
                if source.page_write(from) > target.page_write(to) {
                    plan.uploads.push((Side::Source, a, b));
                }
                backing.clone()
            }
            [None, None] => {
                let Some(tile) = recorder.allocate_shared_tile(&source.image)? else {
                    break;
                };
                // The page written last holds the texels both names read once they share.
                if target.page_write(to) > source.page_write(from) {
                    plan.uploads.push((Side::Target, b, b));
                } else {
                    plan.uploads.push((Side::Source, a, b));
                }
                tile
            }
        };
        for (side, index) in [src, dst].into_iter().enumerate() {
            if old[side].is_none() {
                plan.additions[if side == 0 { source_side } else { 1 }].insert(
                    index,
                    MappedTile {
                        region: regions[side],
                        backing: backing.clone(),
                    },
                );
            }
        }
    }
    Ok(plan)
}

/// The staging range of upload `index`, one page per upload.
fn upload_range(staging: &DriverRange, index: usize) -> DriverRange {
    DriverRange {
        offset: index as u64 * PAGE,
        size: PAGE,
        ..*staging
    }
}

/// Copies the page of each upload out of its private tile, before the tile's binding ends.
fn stage_uploads(
    source: &GuestImage,
    target: &GuestImage,
    uploads: &[(Side, TexelRegion, TexelRegion)],
    recorder: &mut DriverRecorder,
) -> Result<Option<DriverRange>, HostDriverError> {
    if uploads.is_empty() {
        return Ok(None);
    }
    let staging = recorder.transfer_scratch(uploads.len() as u64 * PAGE);
    for (index, &(side, region, _)) in uploads.iter().enumerate() {
        let image = match side {
            Side::Source => &source.image,
            Side::Target => &target.image,
        };
        let (view, offset, extent) = region_target(&image.info(), region);
        let view = image.view(view)?;
        recorder.copy_buffer_image(
            upload_range(&staging, index),
            &view,
            (offset, extent),
            (0, 0),
            BufferImageDirection::OutOfImage,
        );
    }
    Ok(Some(staging))
}

/// Loads the staged pages into the target's shared tiles.
fn load_uploads(
    target: &GuestImage,
    staging: &DriverRange,
    uploads: Vec<(Side, TexelRegion, TexelRegion)>,
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    for (index, (_, _, region)) in uploads.into_iter().enumerate() {
        let (view, offset, extent) = region_target(&target.image.info(), region);
        let view = target.image.view(view)?;
        recorder.copy_buffer_image(
            upload_range(staging, index),
            &view,
            (offset, extent),
            (0, 0),
            BufferImageDirection::IntoImage,
        );
    }
    Ok(())
}

impl GuestImages {
    /// Moves a private tile's texels into a shared allocation before its private binding ends.
    /// Later names bind the existing allocation. The storage holds every GPU write that a CPU
    /// access to the pages must see: until the tiles are bound, a save leaves the pages out.
    pub fn share_sparse_pages(
        &self,
        other: Option<&mut GuestImage>,
        target: &mut GuestImage,
        pages: &[(u64, u64)],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        // With one image both offsets index the same set of pending native bindings.
        let source_side = usize::from(other.is_none());
        let source = other.as_deref().unwrap_or(target);
        if !target.can_share_sparse_pages() || !source.can_share_sparse_pages() {
            return Ok(());
        }
        let SharePlan { additions, uploads } =
            plan_shared_tiles(source, target, source_side, pages, recorder)?;
        let staging = stage_uploads(source, target, &uploads, recorder)?;
        let mut loads = Vec::new();
        for (image, added) in [other, Some(&mut *target)].into_iter().zip(additions) {
            let Some(image) = image else { continue };
            if added.is_empty() {
                continue;
            }
            let pages = image.pages.as_ref().expect("a mapped image");
            loads.extend(
                added
                    .keys()
                    .map(|&index| image.begin_load(pages.bytes(index), recorder)),
            );
            let private = added.values().map(|t| t.region).collect();
            let binds = added
                .values()
                .map(|t| TileBinding {
                    region: t.region,
                    backing: Some(t.backing.clone()),
                })
                .collect();
            recorder.map_image_regions(&image.image, Vec::new(), private)?;
            recorder.bind_shared_tiles(&image.image, binds)?;
            let shared = &mut image.pages.as_mut().unwrap().shared;
            for (index, tile) in added {
                shared[index] = Some(tile);
            }
        }
        if let Some(staging) = staging {
            load_uploads(target, &staging, uploads, recorder)?;
        }
        if !loads.is_empty() {
            // The tiles hold their texels from a part after the binds on.
            recorder.open_part();
        }
        for load in loads {
            load.sent(recorder);
        }
        Ok(())
    }
}

impl GuestImage {
    /// Whether both guest offsets currently read a single native allocation.
    pub fn shares_tile(&self, offset: u64, other: &Self, at: u64) -> bool {
        fn tile(image: &GuestImage, offset: u64) -> Option<&Arc<SharedTile>> {
            let state = image.pages.as_ref()?;
            state.shared[((state.lead + offset) / PAGE) as usize]
                .as_ref()
                .map(|t| &t.backing)
        }
        tile(self, offset)
            .zip(tile(other, at))
            .is_some_and(|(a, b)| Arc::ptr_eq(a, b))
    }
}
