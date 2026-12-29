//! Rectangular readback of physical pages, used by mapped CPU access and virtual remaps. The
//! readback and the write into process memory are separate steps, so a caller can wait for the
//! GPU and read back without the lock that orders the writes.
use super::{
    FinalizedPools, PoolAddress,
    finalized::ExistingBytes,
    spans::Spans,
    storage_order::{StoreTurn, bytes_beside},
};
use crate::{HostDriverError, TextureCacheError, image, texture_upload::Conversion};
use jinnxd_memory::MultiRange;
use jinnxd_texture::{TexelRegion, TextureLayout};
use jinnxd_vulkan::{
    driver::{ImageRegionRead, PendingImageRead},
    graphics::{ImageView, PlanarGuestMode, ViewInfo},
};
use std::{ops::Range, sync::Arc};

pub(super) struct Storage<'a> {
    pub base: &'a ViewInfo,
    pub layout: &'a TextureLayout,
    pub raw: bool,
    pub conversion: Conversion,
}
fn block_extent(layout: &TextureLayout, r: TexelRegion) -> [u32; 3] {
    let d = layout.descriptor();
    [
        r.extent[0].div_ceil(d.block_width),
        r.extent[1].div_ceil(d.block_height),
        r.extent[2],
    ]
}
/// Where the texels read back for some pages go: the plane mode, each texel region with the
/// ranges of the read bytes holding its planes, and each page's storage, its image bytes and the
/// range of `pieces` it is made of.
struct PageTexels {
    planar: Option<PlanarGuestMode>,
    pieces: Vec<(TexelRegion, smallvec::SmallVec<[Range<usize>; 2]>)>,
    destinations: Vec<(PoolAddress, Range<u64>, Range<usize>)>,
}

/// The process bytes of a span that a write leaves as they are, from the span and the bytes the
/// texels give it.
pub(super) type KeepUnchanged<'a> =
    &'a mut dyn FnMut(&Range<u64>, &[u8]) -> Result<Spans, TextureCacheError>;

/// Texels read back for some pages of process memory, not yet written there.
pub(super) struct PageRead {
    data: Vec<u8>,
    texels: PageTexels,
}

/// Metadata needed to swizzle and write back an asynchronous readback once its bytes arrive.
pub(super) struct PendingPageReadMeta {
    layout: TextureLayout,
    texels: PageTexels,
}

impl PendingPageReadMeta {
    /// The process bytes the texels go to.
    pub(super) fn physical_spans(&self) -> smallvec::SmallVec<[Range<u64>; 4]> {
        self.texels
            .destinations
            .iter()
            .map(|(address, bytes, _)| address.address..address.address + (bytes.end - bytes.start))
            .collect()
    }

    pub(super) fn write(
        self,
        context: &image::TextureContext,
        finalized: &FinalizedPools,
        data: Vec<u8>,
    ) -> Result<(), HostDriverError> {
        let completed = PageRead {
            data,
            texels: self.texels,
        };
        completed.write(context, finalized, &self.layout, |_| Spans::new(), None)
    }
}

/// An in-flight asynchronous readback of departing virtual-image pages into guest storage.
pub(super) struct PendingPageRead {
    read: PendingImageRead,
    meta: PendingPageReadMeta,
}

impl PendingPageRead {
    pub(super) fn epoch(&self) -> u64 {
        self.read.epoch()
    }

    pub(super) fn physical_spans(&self) -> smallvec::SmallVec<[Range<u64>; 4]> {
        self.meta.physical_spans()
    }

    /// Waits for the texels and returns them.
    pub(super) fn finish(
        &self,
        parts: &jinnxd_vulkan::driver::Parts,
    ) -> jinnxd_vulkan::Result<Vec<u8>> {
        self.read.finish(parts)
    }

    pub(super) fn into_meta(self) -> PendingPageReadMeta {
        self.meta
    }
}

/// The region reads of some pages and where their texels go, before the read.
pub(super) struct PreparedRead {
    reads: Vec<ImageRegionRead>,
    texels: PageTexels,
}

impl PreparedRead {
    /// Reads the regions back with `read`, waiting for them.
    pub(super) fn read(
        self,
        read: impl FnOnce(&[ImageRegionRead]) -> Result<Vec<u8>, HostDriverError>,
    ) -> Result<PageRead, HostDriverError> {
        Ok(PageRead {
            data: read(&self.reads)?,
            texels: self.texels,
        })
    }

    /// Starts reading the regions back with `start`, without waiting for GPU completion; the
    /// texels are written by `layout` once they arrive.
    pub(super) fn start(
        self,
        layout: &TextureLayout,
        start: impl FnOnce(&[ImageRegionRead]) -> Result<PendingImageRead, HostDriverError>,
    ) -> Result<PendingPageRead, HostDriverError> {
        Ok(PendingPageRead {
            read: start(&self.reads)?,
            meta: PendingPageReadMeta {
                layout: TextureLayout::new(*layout.descriptor())?,
                texels: self.texels,
            },
        })
    }
}

impl Storage<'_> {
    /// The region reads of the texels of `pages`, each a storage address and the image bytes
    /// stored there, through the views `view` gives. None when the pages hold no texels.
    pub(super) fn prepare_reads(
        &self,
        mut view: impl FnMut(ViewInfo) -> Result<Arc<ImageView>, HostDriverError>,
        pages: impl IntoIterator<Item = (PoolAddress, Range<u64>)>,
        mut raw_regions: impl FnMut(TexelRegion) -> Vec<(Arc<ImageView>, TexelRegion, [u32; 3])>,
    ) -> Result<Option<PreparedRead>, HostDriverError> {
        let Self {
            base,
            layout,
            raw,
            conversion,
        } = *self;
        let planar = match conversion {
            Conversion::Direct => None,
            Conversion::DepthStencil(mode) => Some(mode),
            _ if raw => None,
            _ => {
                return Err(Box::new(TextureCacheError::Unsupported(
                    "virtual page writeback of converted color texels",
                )));
            }
        };
        let mut reads = Vec::new();
        let mut pieces = Vec::new();
        let mut destinations = Vec::new();
        let mut end = 0usize;
        for (address, bytes) in pages {
            let first = pieces.len();
            let regions = layout.texel_regions(bytes.start as usize..bytes.end as usize)?;
            for region in regions {
                if raw {
                    for (view, part, offset) in raw_regions(region) {
                        let start = end;
                        end += layout.region_size(part);
                        reads.push(ImageRegionRead {
                            view,
                            offset,
                            extent: block_extent(layout, part),
                            destination: start..end,
                        });
                        pieces.push((part, smallvec::smallvec![start..end]));
                    }
                    continue;
                }
                let count = region.extent.iter().map(|&n| n as usize).product::<usize>();
                let mut planes = smallvec::SmallVec::new();
                let mut read = |aspect, length| -> Result<(), HostDriverError> {
                    let mut info = base.clone();
                    info.layers = region.layer..region.layer + 1;
                    info.mips = region.level..region.level + 1;
                    info.aspect = aspect;
                    let start = end.next_multiple_of(16);
                    end = start + length;
                    reads.push(ImageRegionRead {
                        view: view(info)?,
                        offset: region.offset,
                        extent: region.extent,
                        destination: start..end,
                    });
                    planes.push(start..end);
                    Ok(())
                };
                if let Some(mode) = planar {
                    read(ash::vk::ImageAspectFlags::DEPTH, count * 4)?;
                    if mode != PlanarGuestMode::NativeD24 {
                        read(ash::vk::ImageAspectFlags::STENCIL, count)?;
                    }
                } else {
                    read(base.aspect, layout.region_size(region))?;
                }
                pieces.push((region, planes));
            }
            destinations.push((address, bytes, first..pieces.len()));
        }
        if reads.is_empty() {
            return Ok(None);
        }
        Ok(Some(PreparedRead {
            reads,
            texels: PageTexels {
                planar,
                pieces,
                destinations,
            },
        }))
    }
}

impl PageRead {
    /// Writes the texels into process memory, swizzled by `layout`, the image's layout.
    /// `kept` names the process bytes of a page's span that are not written, and `unchanged`
    /// more of them once the texels are known. Finalized storage takes nothing.
    pub(super) fn write(
        &self,
        context: &image::TextureContext,
        finalized: &FinalizedPools,
        layout: &TextureLayout,
        mut kept: impl FnMut(&Range<u64>) -> Spans,
        mut unchanged: Option<KeepUnchanged<'_>>,
    ) -> Result<(), HostDriverError> {
        let mut packed = Vec::new();
        for (address, bytes, indices) in &self.texels.destinations {
            let size = bytes.end - bytes.start;
            let span = MultiRange::new(address.address, size);
            let storage = address.address..address.address + size;
            let from_start = |mut spans: Spans| {
                for range in &mut spans {
                    *range = range.start - storage.start..range.end - storage.start;
                }
                spans
            };
            let mut kept = from_start(kept(&storage));
            let pieces = &self.texels.pieces[indices.clone()];
            let covered: usize = pieces
                .iter()
                .map(|(region, _)| layout.region_size(*region))
                .sum();
            let covers_span = covered as u64 == size && regions_disjoint(layout, pieces);
            if !covers_span && image::chunk_writes_reach(context, &storage) {
                let place = (bytes.start as usize, size as usize);
                let regions = pieces.iter().map(|&(region, _)| region);
                kept.extend(bytes_beside(layout, place, regions)?);
            }
            let mut project = |guest: &mut [u8]| -> Result<(), TextureCacheError> {
                for (region, planes) in pieces {
                    let texels = &self.data[planes[0].clone()];
                    let pixels = if let Some(mode) = self.texels.planar {
                        let stencil = planes.get(1).map(|p| &self.data[p.clone()]);
                        packed.clear();
                        packed.reserve(layout.region_size(*region));
                        let size = if mode == PlanarGuestMode::Z32S8 { 8 } else { 4 };
                        for (i, word) in texels.chunks_exact(4).enumerate() {
                            let depth = u32::from_le_bytes(word.try_into().unwrap());
                            packed.extend_from_slice(
                                &mode
                                    .pack_word(depth, stencil.map_or(0, |s| s[i]))
                                    .to_le_bytes()[..size],
                            );
                        }
                        &packed[..]
                    } else {
                        texels
                    };
                    layout.swizzle_region(*region, bytes.start as usize, pixels, guest)?;
                }
                Ok(())
            };
            let existing = match covers_span {
                true => ExistingBytes::Overwrite,
                false => ExistingBytes::Preserve,
            };
            finalized.writeback_with(context, address.pool, &span, existing, |guest| {
                project(guest)?;
                if let Some(unchanged) = &mut unchanged {
                    kept.extend(from_start(unchanged(&storage, guest)?));
                }
                Ok(StoreTurn::leaving(&kept))
            })?;
        }
        Ok(())
    }
}

/// Whether `pieces` occupy pairwise disjoint block boxes so their `swizzle_region` writes
/// never touch the same guest byte twice.
fn regions_disjoint(
    layout: &TextureLayout,
    pieces: &[(TexelRegion, smallvec::SmallVec<[Range<usize>; 2]>)],
) -> bool {
    let descriptor = layout.descriptor();
    let [block_width, block_height] = [descriptor.block_width, descriptor.block_height];
    // The block columns, rows and slices of a region.
    let blocks = |region: &TexelRegion| {
        let [x, y, z] = region.offset;
        let [width, height, depth] = region.extent;
        [
            x / block_width..(x + width).div_ceil(block_width),
            y / block_height..(y + height).div_ceil(block_height),
            z..z + depth,
        ]
    };
    let overlap = |a: &Range<u32>, b: &Range<u32>| a.start < b.end && b.start < a.end;
    for (index, (first, _)) in pieces.iter().enumerate() {
        let axes = blocks(first);
        for (second, _) in &pieces[index + 1..] {
            if first.layer != second.layer || first.level != second.level {
                continue;
            }
            let other = blocks(second);
            if axes.iter().zip(&other).all(|(a, b)| overlap(a, b)) {
                return false;
            }
        }
    }
    true
}
