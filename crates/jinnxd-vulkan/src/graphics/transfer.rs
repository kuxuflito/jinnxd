use super::{BufferRange, ImageView};
use crate::{Error, Result};
use ash::vk;
use std::sync::Arc;

// Vulkan buffer/image transfers use blocks for compressed formats and texels
// otherwise. Combined depth/stencil transfers are separate aspect operations.
pub(crate) fn block(format: vk::Format) -> Result<[u32; 3]> {
    super::image_format::block(format)
}
pub(crate) fn copy_size(view: &ImageView) -> Result<u64> {
    if view.range.level_count != 1
        || view.range.aspect_mask.as_raw().count_ones() != 1
        || view.image.info.samples != vk::SampleCountFlags::TYPE_1
    {
        return Err(Error::Message(
            "image transfer requires one mip/aspect and single samples".into(),
        ));
    }
    let [w, h, bytes] = aspect_bytes(view)?;
    let [x, y, z] = view.extent();
    u64::from(x.div_ceil(w))
        .checked_mul(u64::from(y.div_ceil(h)))
        .and_then(|n| n.checked_mul(u64::from(z)))
        .and_then(|n| n.checked_mul(u64::from(view.range.layer_count)))
        .and_then(|n| n.checked_mul(u64::from(bytes)))
        .ok_or_else(|| Error::Message("image transfer byte count overflows".into()))
}
pub(crate) fn copy_region(view: &ImageView) -> vk::BufferImageCopy {
    let [width, height, mut depth] = view.extent();
    if view.depth_slices() {
        depth = view.range.layer_count;
    }
    vk::BufferImageCopy::default()
        .image_subresource(subresource(
            view,
            view.range.aspect_mask,
            0,
            view.range.layer_count,
        ))
        .image_offset(vk::Offset3D {
            x: 0,
            y: 0,
            z: slice_offset(view),
        })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth,
        })
}

/// One-aspect storage-byte copy into the buffer, with pitches in texels.
pub(crate) fn image_to_buffer(
    source: &ImageView,
    destination: &BufferRange,
    offset: [u32; 3],
    size: [u32; 3],
    row_length: u32,
    image_height: u32,
) -> Result<vk::BufferImageCopy> {
    buffer_image_region(
        source,
        destination,
        offset,
        size,
        row_length,
        image_height,
        vk::ImageUsageFlags::TRANSFER_SRC,
    )
}

/// One-aspect storage-byte upload from an existing retained buffer.
pub(crate) fn buffer_to_image(
    source: &BufferRange,
    destination: &ImageView,
    offset: [u32; 3],
    size: [u32; 3],
    row_length: u32,
    image_height: u32,
) -> Result<vk::BufferImageCopy> {
    buffer_image_region(
        destination,
        source,
        offset,
        size,
        row_length,
        image_height,
        vk::ImageUsageFlags::TRANSFER_DST,
    )
}

// Both directions share exact selected geometry, physical Z, block alignment
// and pitches. Only the last touched byte must fit the retained buffer range.
fn buffer_image_region(
    image: &ImageView,
    buffer: &BufferRange,
    offset: [u32; 3],
    size: [u32; 3],
    row_length: u32,
    image_height: u32,
    image_usage: vk::ImageUsageFlags,
) -> Result<vk::BufferImageCopy> {
    copy_size(image)?;
    buffer.buffer.range(buffer.offset, buffer.size)?;
    buffer.buffer.require_ready()?;
    buffer
        .buffer
        .require_usage(if image_usage == vk::ImageUsageFlags::TRANSFER_SRC {
            vk::BufferUsageFlags::TRANSFER_DST
        } else {
            vk::BufferUsageFlags::TRANSFER_SRC
        })?;
    if !std::sync::Arc::ptr_eq(image.image.device(), buffer.buffer.device())
        || !image.image.info.usage.contains(image_usage)
        || size.contains(&0)
    {
        return Err(Error::Message(
            "buffer/image device, usage or extent".into(),
        ));
    }
    image_byte_region(
        image,
        buffer.offset,
        buffer.size,
        offset,
        size,
        row_length,
        image_height,
        image_usage,
    )
}

pub(crate) fn upload_image_region(
    image: &ImageView,
    bytes: u64,
    offset: [u32; 3],
    size: [u32; 3],
    row_length: u32,
) -> Result<vk::BufferImageCopy> {
    image_byte_region(
        image,
        0,
        bytes,
        offset,
        size,
        row_length,
        0,
        vk::ImageUsageFlags::TRANSFER_DST,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "buffer-image copy validation combines the byte span, image region and Vulkan row pitches"
)]
fn image_byte_region(
    image: &ImageView,
    buffer_offset: u64,
    buffer_size: u64,
    offset: [u32; 3],
    size: [u32; 3],
    row_length: u32,
    image_height: u32,
    image_usage: vk::ImageUsageFlags,
) -> Result<vk::BufferImageCopy> {
    copy_size(image)?;
    if !image.image.info.usage.contains(image_usage) || size.contains(&0) {
        return Err(Error::Message("image upload usage or extent".into()));
    }
    let [bw, bh, bytes] = aspect_bytes(image)?;
    let volume = image.image.info.kind == vk::ImageType::TYPE_3D;
    let mut bounds = image.extent();
    if image.depth_slices() {
        bounds[2] = image.range.layer_count;
    }
    if (!volume && (offset[2] != 0 || size[2] != 1))
        || offset
            .into_iter()
            .zip(size)
            .zip(bounds)
            .any(|((o, n), b)| o > i32::MAX as u32 || o.checked_add(n).is_none_or(|end| end > b))
        || (image.image.info.kind == vk::ImageType::TYPE_1D && (offset[1] != 0 || size[1] != 1))
        || !offset[0].is_multiple_of(bw)
        || !offset[1].is_multiple_of(bh)
        || (!size[0].is_multiple_of(bw) && offset[0] + size[0] != bounds[0])
        || (!size[1].is_multiple_of(bh) && offset[1] + size[1] != bounds[1])
        || (row_length != 0 && (row_length < size[0] || !row_length.is_multiple_of(bw)))
        || (image_height != 0 && (image_height < size[1] || !image_height.is_multiple_of(bh)))
        || !buffer_offset.is_multiple_of(u64::from(
            if image.range.aspect_mask == vk::ImageAspectFlags::COLOR {
                bytes
            } else {
                4
            },
        ))
    {
        return Err(Error::Message(
            "buffer/image bounds, blocks or pitch alignment".into(),
        ));
    }
    let row = u64::from(if row_length == 0 { size[0] } else { row_length }.div_ceil(bw))
        .checked_mul(u64::from(bytes))
        .ok_or(Error::Unsupported("buffer/image pitch overflow"))?;
    let rows = u64::from(
        if image_height == 0 {
            size[1]
        } else {
            image_height
        }
        .div_ceil(bh),
    );
    let count = u64::from(if volume {
        size[2]
    } else {
        image.range.layer_count
    });
    let touched = row
        .checked_mul(rows)
        .and_then(|slice| slice.checked_mul(count - 1))
        .and_then(|n| {
            row.checked_mul(u64::from(size[1].div_ceil(bh) - 1))
                .and_then(|tail| n.checked_add(tail))
        })
        .and_then(|n| n.checked_add(u64::from(size[0].div_ceil(bw)) * u64::from(bytes)))
        .ok_or(Error::Unsupported("buffer/image byte count overflow"))?;
    if row > i32::MAX as u64 || touched > buffer_size {
        return Err(Error::Message(
            "buffer/image buffer or row exceeds bounds".into(),
        ));
    }
    let z = offset[2]
        .checked_add(if image.depth_slices() {
            image.range.base_array_layer
        } else {
            0
        })
        .filter(|z| *z <= i32::MAX as u32)
        .ok_or(Error::Unsupported("buffer/image physical Z overflow"))?;
    Ok(vk::BufferImageCopy::default()
        .buffer_offset(buffer_offset)
        .buffer_row_length(row_length)
        .buffer_image_height(image_height)
        .image_subresource(subresource(
            image,
            image.range.aspect_mask,
            0,
            image.range.layer_count,
        ))
        .image_offset(vk::Offset3D {
            x: offset[0] as i32,
            y: offset[1] as i32,
            z: z as i32,
        })
        .image_extent(vk::Extent3D {
            width: size[0],
            height: size[1],
            depth: size[2],
        }))
}

fn aspect_bytes(view: &ImageView) -> Result<[u32; 3]> {
    view.transfer_block()
}

fn subresource(
    view: &ImageView,
    aspect: vk::ImageAspectFlags,
    level: u32,
    layers: u32,
) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(aspect)
        .mip_level(view.range.base_mip_level + level)
        .base_array_layer(if view.image.info.kind == vk::ImageType::TYPE_3D {
            0
        } else {
            view.range.base_array_layer
        })
        .layer_count(if view.image.info.kind == vk::ImageType::TYPE_3D {
            1
        } else {
            layers
        })
}
fn slice_offset(view: &ImageView) -> i32 {
    if view.depth_slices() {
        view.range.base_array_layer as i32
    } else {
        0
    }
}
fn slices(view: &ImageView, level: u32) -> u32 {
    if view.image.info.kind == vk::ImageType::TYPE_3D && !view.depth_slices() {
        extent(view, level)[2]
    } else {
        view.range.layer_count
    }
}
fn extent(view: &ImageView, level: u32) -> [u32; 3] {
    view.extent().map(|n| (n >> level).max(1))
}
fn aspects(mask: vk::ImageAspectFlags) -> impl Iterator<Item = vk::ImageAspectFlags> {
    [
        vk::ImageAspectFlags::COLOR,
        vk::ImageAspectFlags::DEPTH,
        vk::ImageAspectFlags::STENCIL,
    ]
    .into_iter()
    .filter(move |a| mask.contains(*a))
}
/// Whether a copy between `source` and `destination` pairs D32_SFLOAT with an R32 colour
/// format, which `VK_KHR_maintenance8` copies texel for texel; the recorder checks the
/// device has it.
pub(super) fn depth_colour_pair(source: vk::Format, destination: vk::Format) -> bool {
    let r32 = |format| {
        matches!(
            format,
            vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT
        )
    };
    (source == vk::Format::D32_SFLOAT && r32(destination))
        || (destination == vk::Format::D32_SFLOAT && r32(source))
}
fn transfer_usage(source: &ImageView, destination: &ImageView) -> Result<()> {
    image_transfer_usage(
        &source.image,
        source.range.aspect_mask,
        &destination.image,
        destination.range.aspect_mask,
    )
}
fn image_transfer_usage(
    source: &super::NativeImage,
    source_aspect: vk::ImageAspectFlags,
    destination: &super::NativeImage,
    destination_aspect: vk::ImageAspectFlags,
) -> Result<()> {
    if !source
        .info
        .usage
        .contains(vk::ImageUsageFlags::TRANSFER_SRC)
        || !destination
            .info
            .usage
            .contains(vk::ImageUsageFlags::TRANSFER_DST)
        || (source_aspect != destination_aspect
            && !depth_colour_pair(source.info.format, destination.info.format))
    {
        return Err(Error::Message(
            "image transfer requires matching aspects and transfer usage".into(),
        ));
    }
    Ok(())
}
fn separate_views(source: &ImageView, destination: &ImageView) -> Result<()> {
    if !Arc::ptr_eq(&source.image, &destination.image) {
        return Ok(());
    }
    let first_mip = source
        .range
        .base_mip_level
        .max(destination.range.base_mip_level);
    let last_mip = (source.range.base_mip_level + source.range.level_count)
        .min(destination.range.base_mip_level + destination.range.level_count);
    let overlaps = if source.image.info.kind == vk::ImageType::TYPE_3D {
        (first_mip..last_mip).any(|mip| {
            let selected = |view: &ImageView| {
                if view.depth_slices() {
                    (
                        view.range.base_array_layer,
                        view.range.base_array_layer + view.range.layer_count,
                    )
                } else {
                    (0, (view.image.info.extent[2] >> mip).max(1))
                }
            };
            let (src_start, src_end) = selected(source);
            let (dst_start, dst_end) = selected(destination);
            src_start < dst_end && dst_start < src_end
        })
    } else {
        source.range.base_array_layer
            < destination.range.base_array_layer + destination.range.layer_count
            && destination.range.base_array_layer
                < source.range.base_array_layer + source.range.layer_count
    };
    if source.range.base_mip_level
        < destination.range.base_mip_level + destination.range.level_count
        && destination.range.base_mip_level < source.range.base_mip_level + source.range.level_count
        && overlaps
    {
        return Err(Error::Message("image transfer subresources overlap".into()));
    }
    Ok(())
}

/// The native commands of an image copy: image copy regions, and buffer
/// copies for the mips that no image copy region expresses.
#[derive(Default)]
pub(crate) struct ImageCopies {
    pub(crate) direct: Vec<vk::ImageCopy>,
    pub(crate) staged: StagedCopies,
}
impl ImageCopies {
    pub(super) fn source_subresources(&self) -> impl Iterator<Item = vk::ImageSubresourceLayers> {
        let staged = self
            .staged
            .reads
            .iter()
            .map(|region| region.image_subresource);
        let direct = self.direct.iter().map(|region| region.src_subresource);
        direct.chain(staged)
    }
    pub(super) fn destination_subresources(
        &self,
    ) -> impl Iterator<Item = vk::ImageSubresourceLayers> {
        let staged = self
            .staged
            .writes
            .iter()
            .map(|region| region.image_subresource);
        let direct = self.direct.iter().map(|region| region.dst_subresource);
        direct.chain(staged)
    }
    /// Adds `copy` as one image copy region per aspect when, on each image,
    /// its extent ends within the mip and is whole blocks or ends at the mip
    /// edge. Otherwise the copy is staged.
    fn push(
        &mut self,
        views: [&ImageView; 2],
        blocks: [[u32; 3]; 2],
        copy: &MipCopy,
    ) -> Result<()> {
        let converted =
            converted_extent([copy.extent[0], copy.extent[1], 1], blocks[0], blocks[1])?;
        let extents = [copy.extent, [converted[0], converted[1]]];
        let expressible = (0..2).all(|side| {
            let mip = extent(views[side], copy.level);
            (0..2).all(|axis| {
                let size = extents[side][axis];
                let end = copy.offsets[side][axis] + size;
                end <= mip[axis] && (size.is_multiple_of(blocks[side][axis]) || end == mip[axis])
            })
        });
        if !expressible {
            return self.staged.push(views, blocks, copy);
        }
        let [source, destination] = views;
        let volume =
            [source, destination].map(|view| view.image.info.kind == vk::ImageType::TYPE_3D);
        // A depth and colour pair has one aspect on each side.
        let crossed = source.range.aspect_mask != destination.range.aspect_mask;
        for aspect in aspects(source.range.aspect_mask) {
            let destination_aspect = if crossed {
                destination.range.aspect_mask
            } else {
                aspect
            };
            self.direct.push(
                vk::ImageCopy::default()
                    .src_subresource(copy.subresource(source, aspect, volume[0]))
                    .dst_subresource(copy.subresource(destination, destination_aspect, volume[1]))
                    .src_offset(image_offset(source, copy.offsets[0]))
                    .dst_offset(image_offset(destination, copy.offsets[1]))
                    .extent(vk::Extent3D {
                        width: copy.extent[0],
                        height: copy.extent[1],
                        depth: if volume[0] || volume[1] {
                            copy.slices
                        } else {
                            1
                        },
                    }),
            );
        }
        Ok(())
    }
}

/// One mip of each view to copy: `extent` source texels in X and Y, from
/// `offsets[0]` in the source to `offsets[1]` in the destination, over
/// `slices` array layers or depth slices. The extent ends within the source
/// mip and, converted to destination texels, within the last block of the
/// destination mip.
struct MipCopy {
    level: u32,
    offsets: [[u32; 3]; 2],
    extent: [u32; 2],
    slices: u32,
}
impl MipCopy {
    fn subresource(
        &self,
        view: &ImageView,
        aspect: vk::ImageAspectFlags,
        volume: bool,
    ) -> vk::ImageSubresourceLayers {
        subresource(
            view,
            aspect,
            self.level,
            if volume { 1 } else { self.slices },
        )
    }
}

/// Copies that no image copy region expresses. An image copy extent must
/// end within both mips and, on each image, be whole blocks or end at the
/// mip edge; a buffer copy extent needs this on its own image only. A staged
/// copy covers the whole blocks its extent touches: the source writes them
/// to a buffer and the destination reads the same bytes back, each region
/// clamped to its own mip edge.
#[derive(Default)]
pub(crate) struct StagedCopies {
    /// Source regions into the buffer, packed from offset zero.
    pub(super) reads: Vec<vk::BufferImageCopy>,
    /// The same buffer bytes into the destination regions.
    pub(super) writes: Vec<vk::BufferImageCopy>,
    /// Buffer bytes the regions cover.
    pub(crate) bytes: u64,
}
impl StagedCopies {
    fn push(
        &mut self,
        views: [&ImageView; 2],
        blocks: [[u32; 3]; 2],
        copy: &MipCopy,
    ) -> Result<()> {
        // Size-compatible formats pair blocks one to one, so both images
        // copy the same columns and rows of blocks.
        let copied_blocks = [
            copy.extent[0].div_ceil(blocks[0][0]),
            copy.extent[1].div_ceil(blocks[0][1]),
        ];
        let bytes = u64::from(copied_blocks[0])
            .checked_mul(u64::from(copied_blocks[1]))
            .and_then(|n| n.checked_mul(u64::from(copy.slices)))
            .and_then(|n| n.checked_mul(u64::from(blocks[0][2])))
            .ok_or_else(|| Error::Message("staged image copy byte count overflows".into()))?;
        let region = |side: usize| {
            let (view, block, offset) = (views[side], blocks[side], copy.offsets[side]);
            let mip = extent(view, copy.level);
            let whole_blocks = [copied_blocks[0] * block[0], copied_blocks[1] * block[1]];
            let volume = view.image.info.kind == vk::ImageType::TYPE_3D;
            vk::BufferImageCopy::default()
                .buffer_offset(self.bytes)
                .buffer_row_length(whole_blocks[0])
                .buffer_image_height(whole_blocks[1])
                .image_subresource(copy.subresource(view, view.range.aspect_mask, volume))
                .image_offset(image_offset(view, offset))
                .image_extent(vk::Extent3D {
                    width: whole_blocks[0].min(mip[0] - offset[0]),
                    height: whole_blocks[1].min(mip[1] - offset[1]),
                    depth: if volume { copy.slices } else { 1 },
                })
        };
        let (read, write) = (region(0), region(1));
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::Message("staged image copy byte count overflows".into()))?;
        self.reads.push(read);
        self.writes.push(write);
        Ok(())
    }
}

/// Whole-view copies clamp to both views, accounting for compressed texels.
/// Depth and stencil are copied separately, as Vulkan requires.
pub(crate) fn image_copies(source: &ImageView, destination: &ImageView) -> Result<ImageCopies> {
    let mut copies = ImageCopies::default();
    if Arc::ptr_eq(&source.image, &destination.image)
        && source.range.base_mip_level == destination.range.base_mip_level
        && source.range.base_array_layer == destination.range.base_array_layer
    {
        transfer_usage(source, destination)?;
        // Whole-view copies pair matching relative mips and layers. With
        // the same storage origin, every copied texel is its own destination.
        return Ok(copies);
    }
    separate_views(source, destination)?;
    let blocks @ [sb, db] = copy_blocks(source, destination)?;
    for level in 0..source.range.level_count.min(destination.range.level_count) {
        let se = extent(source, level);
        let de = extent(destination, level);
        // The source texels both mips hold, a blocked destination mip
        // counted in whole blocks.
        let held = |axis: usize| {
            se[axis].min(if sb[axis] == db[axis] {
                de[axis]
            } else {
                de[axis].div_ceil(db[axis]).saturating_mul(sb[axis])
            })
        };
        let copy = MipCopy {
            level,
            offsets: [[0; 3]; 2],
            extent: [held(0), held(1)],
            slices: slices(source, level).min(slices(destination, level)),
        };
        copies.push([source, destination], blocks, &copy)?;
    }
    Ok(copies)
}

/// Borrowed transfer metadata; aliases replace storage without creating views.
pub(crate) struct BlitImage<'a> {
    view: &'a ImageView,
    pub(super) image: &'a super::NativeImage,
    range: &'a vk::ImageSubresourceRange,
}
impl<'a> BlitImage<'a> {
    pub(crate) fn ordinary(view: &'a ImageView) -> Result<Self> {
        if view.format() != view.image.info.format {
            return Err(Error::Unsupported(
                "raw image blit requires storage-format views",
            ));
        }
        Ok(Self {
            view,
            image: &view.image,
            range: &view.range,
        })
    }
    pub(super) fn alias(
        view: &'a ImageView,
        image: &'a super::NativeImage,
        range: &'a vk::ImageSubresourceRange,
    ) -> Self {
        Self { view, image, range }
    }
    fn extent(&self) -> [u32; 3] {
        self.view.extent()
    }
}

/// Checks native format, usage, sample, filter and geometry requirements.
/// Sampled/write nonoverlap remains the native caller's precondition.
fn blit_filter(
    source: &BlitImage<'_>,
    destination: &BlitImage<'_>,
    source_region: [[i32; 2]; 2],
    destination_region: [[i32; 2]; 2],
    linear: bool,
) -> Result<vk::Filter> {
    image_transfer_usage(
        source.image,
        source.range.aspect_mask,
        destination.image,
        destination.range.aspect_mask,
    )?;
    if source.image.info.samples != vk::SampleCountFlags::TYPE_1
        || destination.image.info.samples != vk::SampleCountFlags::TYPE_1
    {
        return Err(Error::Unsupported("multisampled image blit"));
    }
    let source_volume = source.image.info.kind == vk::ImageType::TYPE_3D;
    let destination_volume = destination.image.info.kind == vk::ImageType::TYPE_3D;
    if source_volume != destination_volume && !source.image.device().capabilities().maintenance8 {
        // Without maintenance8 the array participant of a volume blit must start at layer zero.
        let array = if source_volume { destination } else { source };
        if array.range.base_array_layer != 0
            || slices(source.view, 0).min(slices(destination.view, 0)) > 1
        {
            return Err(Error::Unsupported(
                "mixed 3D and array blit beyond layer zero without maintenance8",
            ));
        }
    }
    for (view, region) in [(source, source_region), (destination, destination_region)] {
        if view.image.info.kind == vk::ImageType::TYPE_1D
            && (region[0][1] != 0 || region[1][1] != 1)
        {
            return Err(Error::Message(
                "1D blit requires canonical Y endpoints 0 and 1".into(),
            ));
        }
    }
    let depth = source.range.aspect_mask != vk::ImageAspectFlags::COLOR;
    let integer = source.image.info.integer_color() || destination.image.info.integer_color();
    if (depth && source.image.info.format != destination.image.info.format)
        || (integer
            && (source.image.info.integer_color() != destination.image.info.integer_color()
                || signed_integer(source.image.info.format)
                    != signed_integer(destination.image.info.format)))
    {
        return Err(Error::Unsupported("image blit format classes"));
    }
    let filter = if linear && destination.range.aspect_mask == vk::ImageAspectFlags::COLOR {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    for (view, required) in [
        (source, vk::FormatFeatureFlags::BLIT_SRC),
        (destination, vk::FormatFeatureFlags::BLIT_DST),
    ] {
        let features = view.image.format_features;
        if !features.contains(required)
            || (std::ptr::eq(view, source)
                && filter == vk::Filter::LINEAR
                && !features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
        {
            return Err(Error::Unsupported("native image blit format features"));
        }
    }
    Ok(filter)
}

pub(crate) fn image_blits(
    source: &BlitImage<'_>,
    destination: &BlitImage<'_>,
    source_region: [[i32; 2]; 2],
    destination_region: [[i32; 2]; 2],
    linear: bool,
) -> Result<(Vec<vk::ImageBlit>, vk::Filter)> {
    let filter = blit_filter(
        source,
        destination,
        source_region,
        destination_region,
        linear,
    )?;
    let offsets = |region: [[i32; 2]; 2],
                   base: [u32; 3],
                   mip: [u32; 3],
                   level: u32,
                   one_dimensional: bool| {
        region.map(|p| vk::Offset3D {
            x: ((p[0].clamp(0, base[0] as i32) as u32) >> level).min(mip[0]) as i32,
            y: if one_dimensional {
                p[1]
            } else {
                ((p[1].clamp(0, base[1] as i32) as u32) >> level).min(mip[1]) as i32
            },
            z: 0,
        })
    };
    let mut regions = Vec::new();
    for level in 0..source.range.level_count.min(destination.range.level_count) {
        let mut src = offsets(
            source_region,
            source.extent(),
            extent(source.view, level),
            level,
            source.image.info.kind == vk::ImageType::TYPE_1D,
        );
        let mut dst = offsets(
            destination_region,
            destination.extent(),
            extent(destination.view, level),
            level,
            destination.image.info.kind == vk::ImageType::TYPE_1D,
        );
        if dst[0].x == dst[1].x || dst[0].y == dst[1].y {
            continue;
        }
        let source_volume = source.image.info.kind == vk::ImageType::TYPE_3D;
        let destination_volume = destination.image.info.kind == vk::ImageType::TYPE_3D;
        let count = slices(source.view, level).min(slices(destination.view, level));
        let span = if source_volume != destination_volume {
            1
        } else {
            count
        };
        for first in (0..count).step_by(span as usize) {
            let slice = |view: &ImageView, volume: bool, offsets: &mut [vk::Offset3D; 2]| {
                offsets[0].z = if volume {
                    slice_offset(view) + first as i32
                } else {
                    0
                };
                offsets[1].z = offsets[0].z + if volume { span as i32 } else { 1 };
            };
            slice(source.view, source_volume, &mut src);
            slice(destination.view, destination_volume, &mut dst);
            for aspect in aspects(source.range.aspect_mask) {
                let layers = |view: &ImageView, volume: bool| {
                    let mut layers = subresource(view, aspect, level, span);
                    if !volume {
                        layers.base_array_layer += first;
                    }
                    layers
                };
                regions.push(
                    vk::ImageBlit::default()
                        .src_subresource(layers(source.view, source_volume))
                        .src_offsets(src)
                        .dst_subresource(layers(destination.view, destination_volume))
                        .dst_offsets(dst),
                );
            }
        }
    }
    Ok((regions, filter))
}

pub(super) fn signed_integer(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8_SINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8_SINT
            | vk::Format::B8G8R8_SINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::B8G8R8A8_SINT
            | vk::Format::A8B8G8R8_SINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16_SINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R64_SINT
            | vk::Format::R64G64_SINT
            | vk::Format::R64G64B64_SINT
            | vk::Format::R64G64B64A64_SINT
    )
}

pub(crate) fn image_region_copies(
    source: &ImageView,
    destination: &ImageView,
    source_offset: [u32; 3],
    destination_offset: [u32; 3],
    size: [u32; 3],
) -> Result<ImageCopies> {
    let blocks @ [sb, db] = copy_blocks(source, destination)?;
    if source.range.level_count != 1 || destination.range.level_count != 1 || size.contains(&0) {
        return Err(Error::Message(
            "image region copy requires one mip and nonzero extents".into(),
        ));
    }
    let source_3d = source.image.info.kind == vk::ImageType::TYPE_3D;
    let destination_3d = destination.image.info.kind == vk::ImageType::TYPE_3D;
    let layers = if source_3d || destination_3d {
        size[2]
    } else {
        source.range.layer_count.min(destination.range.layer_count)
    };
    for (view, offset, blocks, source_side, is_3d) in [
        (source, source_offset, sb, true, source_3d),
        (destination, destination_offset, db, false, destination_3d),
    ] {
        let mut bounds = view.extent();
        if view.depth_slices() {
            bounds[2] = view.range.layer_count;
        }
        // A source region ends within its mip. A destination extent converted
        // from source texels covers whole destination blocks, the last one
        // possibly past the mip edge, where a staged copy clamps it.
        let mut limits = bounds;
        if !source_side {
            for axis in 0..2 {
                limits[axis] = limits[axis].next_multiple_of(blocks[axis]);
            }
        }
        let mut converted = if source_side {
            size
        } else {
            converted_extent(size, sb, db)?
        };
        if !is_3d {
            converted[2] = 1;
        }
        if (!is_3d
            && (offset[2] != 0
                || (source_3d == destination_3d && size[2] != 1)
                || layers > view.range.layer_count))
            || offset
                .into_iter()
                .zip(converted)
                .zip(limits)
                .any(|((o, n), b)| o > i32::MAX as u32 || o.checked_add(n).is_none_or(|v| v > b))
            || (0..2).any(|axis| !offset[axis].is_multiple_of(blocks[axis]))
        {
            return Err(Error::Message(format!(
                "image region copy from {:?} mip {} to {:?} mip {} exceeds a mip or \
                 layer range, or starts inside a block, on the {} side: offset {offset:?}, \
                 extent {converted:?}, mip extent {bounds:?}, block {}x{}, \
                 layers {layers} of {}",
                source.image.info.format,
                source.range.base_mip_level,
                destination.image.info.format,
                destination.range.base_mip_level,
                if source_side { "source" } else { "destination" },
                blocks[0],
                blocks[1],
                view.range.layer_count,
            )));
        }
    }
    if Arc::ptr_eq(&source.image, &destination.image)
        && source.range.base_mip_level == destination.range.base_mip_level
    {
        let physical =
            |view: &ImageView, [x, y, z]: [u32; 3]| [x, y, view.range.base_array_layer + z];
        let from = physical(source, source_offset);
        let to = physical(destination, destination_offset);
        if from == to {
            return Ok(ImageCopies::default());
        }
        if [size[0], size[1], layers]
            .into_iter()
            .enumerate()
            .all(|(axis, length)| from[axis].abs_diff(to[axis]) < length)
        {
            return Err(Error::Message("image copy regions overlap".into()));
        }
    }
    let mut copies = ImageCopies::default();
    let copy = MipCopy {
        level: 0,
        offsets: [source_offset, destination_offset],
        extent: [size[0], size[1]],
        slices: layers,
    };
    copies.push([source, destination], blocks, &copy)?;
    Ok(copies)
}

/// A copy offset within the view's mip, its Z on the view's first depth
/// slice when it selects slices of a 3D image.
fn image_offset(view: &ImageView, offset: [u32; 3]) -> vk::Offset3D {
    vk::Offset3D {
        x: offset[0] as i32,
        y: offset[1] as i32,
        z: offset[2] as i32 + slice_offset(view),
    }
}

fn copy_blocks(source: &ImageView, destination: &ImageView) -> Result<[[u32; 3]; 2]> {
    transfer_usage(source, destination)?;
    if source.image.info.kind != destination.image.info.kind
        && (source.image.info.kind == vk::ImageType::TYPE_1D
            || destination.image.info.kind == vk::ImageType::TYPE_1D)
    {
        return Err(Error::Unsupported(
            "1D copies between image types without maintenance5",
        ));
    }
    // Resolve a multisampled image into a single-sample destination;
    // a native resolve requires one color format.
    if source.image.info.samples != destination.image.info.samples
        && (destination.image.info.samples != vk::SampleCountFlags::TYPE_1
            || source.range.aspect_mask != vk::ImageAspectFlags::COLOR
            || source.image.info.format != destination.image.info.format)
    {
        return Err(Error::Message("image copy sample counts differ".into()));
    }
    if depth_colour_pair(source.image.info.format, destination.image.info.format) {
        // Four-byte texels, one per block, on both sides.
        return Ok([[1, 1, 4]; 2]);
    }
    let depth = source.range.aspect_mask != vk::ImageAspectFlags::COLOR;
    if depth && source.image.info.format != destination.image.info.format {
        return Err(Error::Unsupported("depth/stencil copies between formats"));
    }
    let sb = if depth {
        [1, 1, 0]
    } else {
        block(source.image.info.format)?
    };
    let db = if depth {
        [1, 1, 0]
    } else {
        block(destination.image.info.format)?
    };
    if sb[2] != db[2] {
        return Err(Error::Unsupported(
            "image copy between different texel byte sizes",
        ));
    }
    Ok([sb, db])
}

fn converted_extent(
    size: [u32; 3],
    source_block: [u32; 3],
    destination_block: [u32; 3],
) -> Result<[u32; 3]> {
    let mut converted = size;
    for axis in 0..2 {
        if source_block[axis] != destination_block[axis] {
            converted[axis] = size[axis]
                .div_ceil(source_block[axis])
                .checked_mul(destination_block[axis])
                .ok_or_else(|| Error::Message("image copy extent overflows".into()))?;
        }
    }
    Ok(converted)
}

#[cfg(test)]
mod tests {
    use crate::{
        Device, Error, Instance, Queue,
        graphics::{ImageInfo, ImageView, NativeImage, RenderBatch, RenderCommand, ViewInfo},
    };
    use ash::vk;
    use std::{ops::Range, sync::Arc};

    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn whole_image_self_copy_preserves_pixels() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let image =
            crate::image_fixture::create(&queue, ImageInfo::color([32, 32]), &[], false).unwrap();
        let source = image.full_view().unwrap();
        let destination = image.full_view().unwrap();
        let bytes: Vec<u8> = (0..32 * 32 * 4).map(|i| (i * 37) as u8).collect();
        let mut batch = RenderBatch::new(device.clone());
        batch.commands = vec![
            RenderCommand::UploadImage {
                view: source.clone(),
                bytes: bytes.clone().into(),
            },
            RenderCommand::CopyImage {
                source,
                destination: destination.clone(),
            },
        ];
        batch.readbacks = vec![destination];
        let result = batch.submit(&mut queue).unwrap().wait().unwrap();
        assert_eq!(result.readbacks[0], bytes);
        drop((result, image, queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    /// Resolves a multisampled color image with
    /// `vkCmdResolveImage`, for whole-image and region copies alike.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn multisampled_copies_resolve_into_single_sample() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let multisampled = crate::image_fixture::create(
            &queue,
            ImageInfo {
                samples: vk::SampleCountFlags::TYPE_4,
                ..ImageInfo::color([2, 2])
            },
            &[],
            false,
        )
        .unwrap()
        .full_view()
        .unwrap();
        let resolved = crate::image_fixture::create(&queue, ImageInfo::color([2, 2]), &[], false)
            .unwrap()
            .full_view()
            .unwrap();
        let region = crate::image_fixture::create(&queue, ImageInfo::color([2, 2]), &[], false)
            .unwrap()
            .full_view()
            .unwrap();
        let mut batch = RenderBatch::new(device.clone());
        batch.commands = vec![
            RenderCommand::ClearColor {
                view: multisampled.clone(),
                color: vk::ClearColorValue {
                    float32: [1.0, 0.0, 1.0, 1.0],
                },
            },
            RenderCommand::CopyImage {
                source: multisampled.clone(),
                destination: resolved.clone(),
            },
            RenderCommand::CopyImageRegion {
                source: multisampled,
                destination: region.clone(),
                source_offset: [0, 0, 0],
                destination_offset: [0, 0, 0],
                extent: [2, 2, 1],
            },
        ];
        batch.readbacks = vec![resolved, region];
        let results = batch.submit(&mut queue).unwrap().wait().unwrap();
        assert_eq!(results.readbacks[0], [255, 0, 255, 255].repeat(4));
        assert_eq!(results.readbacks[1], [255, 0, 255, 255].repeat(4));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    /// A BC1 image `width` by 64 texels with three mips. A 56 texel wide
    /// image's third mip is 14 texels wide, ending inside its last block.
    fn bc1_mips(queue: &Queue, width: u32) -> Arc<NativeImage> {
        let info = ImageInfo {
            format: vk::Format::BC1_RGBA_UNORM_BLOCK,
            mip_levels: 3,
            usage: vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            ..ImageInfo::color([width, 64])
        };
        crate::image_fixture::create(queue, info, &[], false).unwrap()
    }

    fn mips(image: &Arc<NativeImage>, mips: Range<u32>) -> Arc<ImageView> {
        image
            .view(ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            })
            .unwrap()
    }

    /// Whole views of BC1 images 56 and 64 texels wide: the first two mips
    /// copy directly, the third (14 against 16 texels) through a buffer. In
    /// both directions every block both mips hold is copied, and the
    /// destination keeps its other blocks.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn whole_view_copy_between_mips_differing_inside_a_block() {
        const BLOCK_BYTES: usize = 8;
        const KEPT: u8 = 0xee;
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        for [source_width, destination_width] in [[56, 64], [64, 56]] {
            let source = bc1_mips(&queue, source_width);
            let destination = bc1_mips(&queue, destination_width);
            let mut batch = RenderBatch::new(device.clone());
            let mut expected = Vec::new();
            for level in 0..3 {
                let row_bytes = |width: u32| (width >> level).div_ceil(4) as usize * BLOCK_BYTES;
                let (source_row, destination_row) =
                    (row_bytes(source_width), row_bytes(destination_width));
                let rows = 16 >> level;
                let bytes: Vec<u8> = (0..source_row * rows)
                    .map(|i| (i * 7 + level as usize + 1) as u8)
                    .collect();
                let mut copied = vec![KEPT; destination_row * rows];
                let shared = source_row.min(destination_row);
                for (row, output) in copied.chunks_exact_mut(destination_row).enumerate() {
                    output[..shared].copy_from_slice(&bytes[row * source_row..][..shared]);
                }
                let destination_level = mips(&destination, level..level + 1);
                batch.commands.push(RenderCommand::UploadImage {
                    view: mips(&source, level..level + 1),
                    bytes: bytes.into(),
                });
                batch.commands.push(RenderCommand::UploadImage {
                    view: destination_level.clone(),
                    bytes: vec![KEPT; destination_row * rows].into(),
                });
                batch.readbacks.push(destination_level);
                expected.push(copied);
            }
            batch.commands.push(RenderCommand::CopyImage {
                source: mips(&source, 0..3),
                destination: mips(&destination, 0..3),
            });
            let result = batch.submit(&mut queue).unwrap().wait().unwrap();
            assert_eq!(
                result.readbacks, expected,
                "{source_width} into {destination_width} texels"
            );
        }
        drop((queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    /// A region ends within the source mip, even inside its last block: the
    /// 14 texel wide mip holds no 16 texel region.
    #[test]
    #[ignore = "requires Vulkan and Khronos validation"]
    fn region_copy_past_the_source_mip_edge_is_rejected() {
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, mut queue) = Device::headless(&instance).unwrap();
        let (narrow, wide) = (bc1_mips(&queue, 56), bc1_mips(&queue, 64));
        let mut batch = RenderBatch::new(device.clone());
        batch.commands = vec![RenderCommand::CopyImageRegion {
            source: mips(&narrow, 2..3),
            destination: mips(&wide, 2..3),
            source_offset: [0; 3],
            destination_offset: [0; 3],
            extent: [16, 16, 1],
        }];
        assert!(matches!(batch.submit(&mut queue), Err(Error::Message(_))));
        drop((narrow, wide, queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
