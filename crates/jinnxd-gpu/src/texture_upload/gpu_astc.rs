//! Uploads whose ASTC blocks convert in compute passes on the render thread
//! (`AstcConverter::Gpu`). They write the same texels as the CPU conversion;
//! an upload the GPU passes cannot take converts on the CPU instead.
use super::{
    AstcConverter, Conversion, ConversionCache, ConversionKey, Converted, DeviceLevel, PlaneData,
    TextureUpload, UploadPlane, UploadTarget,
};
use crate::TextureCacheError;
use jinnxd_texture::TextureLayout;
use jinnxd_vulkan::{
    Device,
    gal::{BufferAccess, BufferRange, ThreadedRenderer, UploadBytes},
    graphics::{AstcOutput, AstcPlane, AstcSource, AstcTarget, ImageInfo, ResultState, ViewInfo},
};

/// Alignment of each level's converted bytes in a stored result: the
/// largest `minStorageBufferOffsetAlignment` Vulkan allows, which the last
/// pass's output binding needs, and a multiple of every texel block size,
/// which the copy into the texture needs.
const OUTPUT_ALIGNMENT: u64 = 256;
/// Texels along each side of a BC7 block.
const BC7_FOOTPRINT: u32 = 4;

/// The footprint and target of an upload that converts on the GPU.
#[derive(Clone, Copy)]
pub(super) struct GpuAstc {
    footprint: [u32; 2],
    target: AstcTarget,
}

impl GpuAstc {
    /// The GPU conversion of `conversion` with `converter`. Multisampled
    /// textures keep the CPU path, whose bytes their 1x upload adapts.
    pub(super) fn select(
        conversion: Conversion,
        converter: AstcConverter,
        multisample: bool,
    ) -> Option<Self> {
        if converter != AstcConverter::Gpu || multisample {
            return None;
        }
        let (format, target) = match conversion {
            Conversion::Astc(format) => (format, AstcTarget::Rgba8),
            Conversion::AstcBc7(format) => (format, AstcTarget::Bc7),
            _ => return None,
        };
        Some(Self {
            footprint: [format.block_width(), format.block_height()],
            target,
        })
    }

    /// Whether a rectangle of whole blocks starts and ends at blocks of the
    /// target wherever it lies in a level: BC7 blocks are four texels wide
    /// and high, so only footprints that are multiples of four hold them
    /// whole.
    pub(super) fn aligns_every_block(self) -> bool {
        self.target != AstcTarget::Bc7
            || self
                .footprint
                .iter()
                .all(|n| n.is_multiple_of(BC7_FOOTPRINT))
    }

    /// The planes of `extent` texels at `offset` of the level's view, at
    /// depth slice `offset[2]` for a 3D image, in strips of whole block rows
    /// each within the device's limits, with the block row of the rectangle
    /// each starts at. Strips of a BC7 target meet at texel rows that are
    /// multiples of four from the rectangle's top, so no BC7 block lies in
    /// two strips. The caller passes a rectangle that starts and ends at BC7
    /// blocks or at the mip's edge: whole slices from the origin by `fits`,
    /// regions by GOB alignment, `write_blocks` by `aligns_every_block`. None
    /// when the shortest strip exceeds the limits.
    pub(super) fn strips(
        self,
        device: &Device,
        offset: [u32; 3],
        extent: [u32; 2],
    ) -> Option<Vec<(AstcPlane, u32)>> {
        let block_height = self.footprint[1];
        // A strip ends every `step` block rows: for a BC7 target the fewest
        // whose texel rows are a multiple of four, otherwise one.
        let step = match (self.target, block_height % BC7_FOOTPRINT) {
            (AstcTarget::Rgba8, _) | (AstcTarget::Bc7, 0) => 1,
            (AstcTarget::Bc7, 2) => 2,
            (AstcTarget::Bc7, _) => BC7_FOOTPRINT,
        };
        let rows = extent[1].div_ceil(block_height);
        let plane = |first: u32, count: u32| {
            let top = first * block_height;
            AstcPlane::new(
                device,
                self.footprint,
                self.target,
                [extent[0], (count * block_height).min(extent[1] - top), 1],
                1,
                [offset[0], offset[1] + top, offset[2]],
            )
        };
        let mut strip = rows;
        while plane(0, strip).is_none() {
            if strip <= step {
                return None;
            }
            strip = strip.div_ceil(2).next_multiple_of(step);
        }
        (0..rows)
            .step_by(strip as usize)
            .map(|first| plane(first, strip.min(rows - first)).map(|plane| (plane, first)))
            .collect()
    }

    /// Adds to `upload` the planes of the rectangle of `extent` texels at
    /// `offset` written to `target`, the level's view, at depth slice
    /// `offset[2]` for a 3D image, from the blocks from `start` on, the
    /// rectangle's blocks row by row with no padding: one plane per strip,
    /// each converting its own block rows. Returns the offset of the first
    /// block after the rectangle's: none when the strips exceed the device's
    /// limits or fewer blocks follow `start`.
    pub(super) fn upload_region(
        self,
        device: &Device,
        upload: &mut TextureUpload,
        target: ViewInfo,
        (offset, extent): ([u32; 3], [u32; 2]),
        (blocks, start): (&UploadBytes, usize),
    ) -> Result<Option<usize>, TextureCacheError> {
        let Some(strips) = self.strips(device, offset, extent) else {
            return Ok(None);
        };
        let size: u64 = strips.iter().map(|(plane, _)| plane.block_bytes()).sum();
        if start as u64 + size > blocks.len() as u64 {
            return Ok(None);
        }
        upload.planes.try_reserve(strips.len())?;
        let mut start = start;
        for (plane, _) in strips {
            let range = start..start + plane.block_bytes() as usize;
            start = range.end;
            upload.planes.push(UploadPlane {
                target: target.clone(),
                data: PlaneData::Astc {
                    source: AstcSource {
                        blocks: blocks.clone(),
                        range,
                        plane,
                    },
                    output: None,
                },
            });
        }
        Ok(Some(start))
    }

    /// Whether texels of `extent` at the origin can be written into a
    /// destination mip of `image_extent`. A guest level smaller than the host
    /// mip writes its texels and leaves the rest of the mip as it is. For a
    /// BC7 target such a level ends at BC7 blocks along width and height: a
    /// copy into a block-compressed image ends at blocks or at the mip's
    /// edge.
    fn fits(self, image_extent: [u32; 3], extent: [u32; 3]) -> bool {
        let whole_blocks =
            |n: u32| self.target != AstcTarget::Bc7 || n.is_multiple_of(BC7_FOOTPRINT);
        let [width, height, depth] = extent;
        let [mip_width, mip_height, mip_depth] = image_extent;
        (width == mip_width || (width < mip_width && whole_blocks(width)))
            && (height == mip_height || (height < mip_height && whole_blocks(height)))
            && depth <= mip_depth
    }

    /// The plane of mip `level` with all its layers of a whole-texture
    /// upload into `target`, when it fits the destination mip and the
    /// device's limits.
    fn level_plane(
        self,
        device: &Device,
        target: UploadTarget<'_>,
        layout: &TextureLayout,
        level: u32,
    ) -> Option<AstcPlane> {
        let d = layout.descriptor();
        let extent = level_extent(layout, level);
        let image_extent = image_mip_extent(target.image, target.base.mips.start + level);
        self.fits(image_extent, extent)
            .then(|| {
                AstcPlane::new(
                    device,
                    self.footprint,
                    self.target,
                    extent,
                    d.layers,
                    [0; 3],
                )
            })
            .flatten()
    }

    /// Every level of `linear`, the texture's linear blocks, into `target`,
    /// with the levels' blocks one after another as the CPU decoder reads
    /// them: one plane per level when every level fits the device's limits,
    /// otherwise each layer or depth slice in strips. With `store` and one
    /// plane per level, the converted bytes stay in device memory the
    /// renderer creates, stored under the key when the cache admits them.
    /// None when a level cannot convert on the GPU.
    pub(super) fn upload(
        self,
        device: &Device,
        target: UploadTarget<'_>,
        layout: &TextureLayout,
        linear: &UploadBytes,
        store: Option<(ConversionKey, &ThreadedRenderer, &mut ConversionCache)>,
    ) -> Result<Option<TextureUpload>, TextureCacheError> {
        let levels = layout.descriptor().levels;
        let mut size = 0u64;
        let mut output_size = 0u64;
        for level in 0..levels {
            let Some(plane) = self.level_plane(device, target, layout, level) else {
                return self.upload_slices(device, target, layout, linear);
            };
            size += plane.block_bytes();
            output_size = output_size.next_multiple_of(OUTPUT_ALIGNMENT) + plane.output_bytes();
        }
        if size > linear.len() as u64 {
            return Ok(None);
        }
        // An unwritten result also keeps the blocks.
        let stored_size = output_size + linear.len() as u64;
        let mut output = match store {
            Some((key, renderer, conversions)) if conversions.admits(stored_size) => Some(
                Output::new(renderer, key, conversions, output_size, levels)?,
            ),
            _ => None,
        };
        let mut upload = TextureUpload::default();
        upload.planes.try_reserve_exact(levels as usize)?;
        let mut offset = 0;
        for level in 0..levels {
            let plane = self
                .level_plane(device, target, layout, level)
                .ok_or(TextureCacheError::Unsupported("GPU ASTC level"))?;
            let source = AstcSource {
                blocks: linear.clone(),
                range: offset..offset + plane.block_bytes() as usize,
                plane,
            };
            offset = source.range.end;
            let level_output = output.as_mut().map(|output| output.level(&source));
            upload.planes.push(UploadPlane {
                target: super::level_view(target, layout.descriptor().layers, level),
                data: PlaneData::Astc {
                    source,
                    output: level_output,
                },
            });
        }
        if let Some(output) = output {
            output.store();
        }
        Ok(Some(upload))
    }

    /// Every level of `linear` into `target` one layer or depth slice at a
    /// time, each in strips within the device's limits. None when a level
    /// exceeds the destination mip, a strip exceeds the limits or `linear`
    /// holds fewer blocks.
    fn upload_slices(
        self,
        device: &Device,
        target: UploadTarget<'_>,
        layout: &TextureLayout,
        linear: &UploadBytes,
    ) -> Result<Option<TextureUpload>, TextureCacheError> {
        let d = layout.descriptor();
        let mut upload = TextureUpload::default();
        let mut start = 0;
        for level in 0..d.levels {
            let extent = level_extent(layout, level);
            let image_extent = image_mip_extent(target.image, target.base.mips.start + level);
            if !self.fits(image_extent, extent) {
                return Ok(None);
            }
            let [width, height, depth] = extent;
            for slice in 0..depth * d.layers {
                let (view, region) = super::slice_target(target, slice, level);
                let offset = region.map_or([0; 3], |(offset, _, _)| offset);
                let rectangle = (offset, [width, height]);
                let Some(next) =
                    self.upload_region(device, &mut upload, view, rectangle, (linear, start))?
                else {
                    return Ok(None);
                };
                start = next;
            }
        }
        Ok(Some(upload))
    }

    /// One slice, `linear`, written to `slice` of `target`'s image at texel
    /// `offset`, in strips within the device's limits. None when the slice
    /// exceeds the destination mip or the strips exceed the limits.
    pub(super) fn upload_slice(
        self,
        device: &Device,
        target: UploadTarget<'_>,
        layout: &TextureLayout,
        level: u32,
        (slice, offset): (ViewInfo, [u32; 3]),
        linear: &UploadBytes,
    ) -> Result<Option<TextureUpload>, TextureCacheError> {
        let [width, height, _] = level_extent(layout, level);
        let image_extent = image_mip_extent(target.image, slice.mips.start);
        if !self.fits(image_extent, [width, height, 1]) {
            return Ok(None);
        }
        let mut upload = TextureUpload::default();
        let rectangle = (offset, [width, height]);
        let converted = self.upload_region(device, &mut upload, slice, rectangle, (linear, 0))?;
        Ok(converted.map(|_| upload))
    }
}

/// The device buffer a conversion's levels are kept in, and where the next
/// level goes.
struct Output<'a> {
    key: ConversionKey,
    conversions: &'a mut ConversionCache,
    buffer: jinnxd_vulkan::gal::OwnedBuffer,
    levels: Vec<DeviceLevel>,
    state: ResultState,
    offset: u64,
}

impl<'a> Output<'a> {
    fn new(
        renderer: &ThreadedRenderer,
        key: ConversionKey,
        conversions: &'a mut ConversionCache,
        size: u64,
        levels: u32,
    ) -> Result<Self, TextureCacheError> {
        let size = i32::try_from(size).map_err(|_| TextureCacheError::HostLimit)?;
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(levels as usize)?;
        Ok(Self {
            key,
            conversions,
            buffer: renderer.create_owned_buffer(size, BufferAccess::DEVICE_MEMORY)?,
            levels: ranges,
            state: ResultState::new(levels),
            offset: 0,
        })
    }

    /// Where the converted bytes of `source` go, after the earlier levels.
    fn level(&mut self, source: &AstcSource) -> AstcOutput {
        let plane = &source.plane;
        let offset = self.offset.next_multiple_of(OUTPUT_ALIGNMENT);
        self.offset = offset + plane.output_bytes();
        // The levels together fit the buffer's i32 size.
        let range = BufferRange {
            buffer: *self.buffer,
            offset: offset as i32,
            size: plane.output_bytes() as i32,
            write: true,
        };
        self.levels.push(DeviceLevel {
            range,
            source: Some(source.clone()),
        });
        AstcOutput {
            range,
            state: self.state.clone(),
        }
    }

    fn store(self) {
        self.conversions.insert(
            self.key,
            Converted::Device {
                buffer: self.buffer,
                levels: self.levels,
                unwritten: Some(self.state),
            },
        );
    }
}

/// The extent of mip `mip_level` of `image`.
fn image_mip_extent(image: &ImageInfo, mip_level: u32) -> [u32; 3] {
    image.extent.map(|n| (n >> mip_level).max(1))
}

/// Texels of mip `level` of `layout` along each axis, as the CPU converters
/// compute them.
fn level_extent(layout: &TextureLayout, level: u32) -> [u32; 3] {
    let d = layout.descriptor();
    [d.width, d.height, d.depth].map(|n| level_size(n, level))
}

/// A level's size from the base size, as the CPU converters compute it.
fn level_size(size: u32, level: u32) -> u32 {
    size.checked_shr(level).unwrap_or(0).max(1)
}
