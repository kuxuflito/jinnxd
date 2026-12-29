//! Format, layout and size rules for texture identity, views and copy-only use.
use crate::{
    TextureInfo, TextureTarget,
    texture_upload::{Conversion, select_format},
};
use jinnxd_texture::{MemoryLayout, TextureDescriptor as StorageDescriptor, mip_gob_blocks};
use jinnxd_vulkan::{Device, Format};

/// Linear stride alignment in bytes.
pub(crate) const STRIDE_ALIGNMENT: i32 = 32;
/// Block-linear row alignment: one GOB in bytes.
pub(crate) const GOB_ALIGNMENT: i32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum TextureMatchQuality {
    NoMatch,
    FormatAlias,
    Perfect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum TextureViewCompatibility {
    Incompatible,
    LayoutIncompatible,
    CopyOnly,
    FormatAlias,
    Full,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TextureSearchFlags(u8);
impl TextureSearchFlags {
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const FOR_SAMPLER: Self = Self(1 << 1);
    pub(crate) const FOR_COPY: Self = Self(1 << 2);
    pub(crate) const DEPTH_ALIAS: Self = Self(1 << 3);
    pub(crate) const WITH_UPSCALE: Self = Self(1 << 4);
    pub(crate) const NO_CREATE: Self = Self(1 << 5);
    pub(crate) const DISCARD_DATA: Self = Self(1 << 6);

    pub(crate) fn contains(self, flag: Self) -> bool {
        self.0 & flag.0 == flag.0
    }
}
impl std::ops::BitOr for TextureSearchFlags {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}
impl std::ops::BitOrAssign for TextureSearchFlags {
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FormatClass {
    Unclassified,
    Bc1Rgba,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6,
    Bc7,
    Etc2Rgb,
    Etc2Rgba,
    Astc4x4,
    Astc5x4,
    Astc5x5,
    Astc6x5,
    Astc6x6,
    Astc8x5,
    Astc8x6,
    Astc8x8,
    Astc10x5,
    Astc10x6,
    Astc10x8,
    Astc10x10,
    Astc12x10,
    Astc12x12,
}

fn format_class(format: Format) -> FormatClass {
    use Format as F;
    use FormatClass as C;
    match format {
        F::Bc1RgbaSrgb | F::Bc1RgbaUnorm => C::Bc1Rgba,
        F::Bc2Srgb | F::Bc2Unorm => C::Bc2,
        F::Bc3Srgb | F::Bc3Unorm => C::Bc3,
        F::Bc4Snorm | F::Bc4Unorm => C::Bc4,
        F::Bc5Snorm | F::Bc5Unorm => C::Bc5,
        F::Bc6HSfloat | F::Bc6HUfloat => C::Bc6,
        F::Bc7Srgb | F::Bc7Unorm => C::Bc7,
        F::Etc2RgbSrgb | F::Etc2RgbUnorm => C::Etc2Rgb,
        F::Etc2RgbaSrgb | F::Etc2RgbaUnorm => C::Etc2Rgba,
        F::Astc4x4Srgb | F::Astc4x4Unorm => C::Astc4x4,
        F::Astc5x4Srgb | F::Astc5x4Unorm => C::Astc5x4,
        F::Astc5x5Srgb | F::Astc5x5Unorm => C::Astc5x5,
        F::Astc6x5Srgb | F::Astc6x5Unorm => C::Astc6x5,
        F::Astc6x6Srgb | F::Astc6x6Unorm => C::Astc6x6,
        F::Astc8x5Srgb | F::Astc8x5Unorm => C::Astc8x5,
        F::Astc8x6Srgb | F::Astc8x6Unorm => C::Astc8x6,
        F::Astc8x8Srgb | F::Astc8x8Unorm => C::Astc8x8,
        F::Astc10x5Srgb | F::Astc10x5Unorm => C::Astc10x5,
        F::Astc10x6Srgb | F::Astc10x6Unorm => C::Astc10x6,
        F::Astc10x8Srgb | F::Astc10x8Unorm => C::Astc10x8,
        F::Astc10x10Srgb | F::Astc10x10Unorm => C::Astc10x10,
        F::Astc12x10Srgb | F::Astc12x10Unorm => C::Astc12x10,
        F::Astc12x12Srgb | F::Astc12x12Unorm => C::Astc12x12,
        _ => C::Unclassified,
    }
}

/// The host stores the texture in a different format than the guest's, so
/// the guest's bytes are converted on upload and cannot be read back.
pub(crate) fn is_format_host_incompatible(device: &Device, info: &TextureInfo) -> bool {
    !matches!(
        select_format(device, info),
        Ok((_, Conversion::Direct | Conversion::DepthStencil(_)))
    )
}

pub(crate) fn can_texture_flush(device: &Device, info: &TextureInfo) -> bool {
    !is_format_host_incompatible(device, info) && !is_multisample(info.target)
}

pub(crate) fn is_multisample(target: TextureTarget) -> bool {
    matches!(
        target,
        TextureTarget::Texture2DMultisample | TextureTarget::Texture2DMultisampleArray
    )
}

pub(crate) fn format_matches(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    for_sampler: bool,
    depth_alias: bool,
) -> TextureMatchQuality {
    let (left, right) = (lhs.format.format, rhs.format.format);
    if is_valid_depth_as_color_alias(left, right) && (for_sampler || depth_alias) {
        return TextureMatchQuality::FormatAlias;
    }
    if depth_alias
        && matches!(
            (left, right),
            (Format::S8Uint, Format::R8Unorm)
                | (
                    Format::D24UnormS8Uint | Format::S8UintD24Unorm | Format::X8UintD24Unorm,
                    Format::B8G8R8A8Unorm
                )
                | (Format::D32FloatS8Uint, Format::R32G32Float)
        )
    {
        return TextureMatchQuality::FormatAlias;
    }
    if left == right {
        TextureMatchQuality::Perfect
    } else {
        TextureMatchQuality::NoMatch
    }
}

pub(crate) fn layout_matches(lhs: &TextureInfo, rhs: &TextureInfo) -> bool {
    if lhs.is_linear != rhs.is_linear {
        return false;
    }
    if rhs.is_linear {
        lhs.stride == rhs.stride
    } else {
        lhs.gob_blocks_y == rhs.gob_blocks_y
            && lhs.gob_blocks_z == rhs.gob_blocks_z
            && lhs.gob == rhs.gob
    }
}

pub(crate) fn propagate_view_compatibility(
    first: TextureViewCompatibility,
    second: TextureViewCompatibility,
) -> TextureViewCompatibility {
    first.min(second)
}

fn align_up(value: i32, alignment: i32) -> i32 {
    (value + alignment - 1) & -alignment
}

fn linear_stride(info: &TextureInfo, level: i32) -> i32 {
    align_up(((info.stride as i32) >> level).max(1), STRIDE_ALIGNMENT)
}

pub(crate) fn copy_size_matches(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    lhs_level: i32,
    rhs_level: i32,
) -> bool {
    let size = aligned_size(lhs, lhs_level);
    let other = aligned_size(rhs, rhs_level);
    if size[0] == other[0] && size[1] == other[1] {
        true
    } else if lhs.is_linear && rhs.is_linear {
        linear_stride(lhs, lhs_level) == rhs.stride as i32
    } else {
        false
    }
}

pub(crate) fn view_size_matches(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    exact: bool,
    level: i32,
) -> TextureViewCompatibility {
    use TextureViewCompatibility as C;
    let lhs_aligned = aligned_size(lhs, level);
    let rhs_aligned = aligned_size(rhs, 0);
    let lhs_size = size_in_blocks(lhs, level);
    let rhs_size = size_in_blocks(rhs, 0);
    let mut aligned_width_matches = lhs_aligned[0] == rhs_aligned[0];
    let (lhs_bpp, rhs_bpp) = (
        i32::from(lhs.format.bytes_per_block),
        i32::from(rhs.format.bytes_per_block),
    );
    if lhs_bpp != rhs_bpp && is_incompatible_format_aliasing_allowed(lhs, rhs) {
        let alignment = lhs_bpp.max(rhs_bpp);
        aligned_width_matches = align_up(lhs_size[0] * lhs_bpp, alignment)
            == align_up(rhs_size[0] * rhs_bpp, alignment);
    }
    aligned_width_matches &= same_row_gobs(lhs, level, rhs);
    let mut result = C::Full;
    if rhs.target == TextureTarget::Texture3D && lhs_size[2] != rhs_size[2] {
        result = C::CopyOnly;
    }
    if aligned_width_matches && lhs_size[1] == rhs_size[1] {
        // The host view's extent is the level's, so the level covers the
        // request's texels, not only its blocks; an exact match has the
        // level's texel size.
        if !covers_texels(lhs, level, rhs)
            || exact && texel_size(lhs, level)[..2] != texel_size(rhs, 0)[..2]
        {
            C::CopyOnly
        } else {
            result
        }
    } else if lhs.is_linear && rhs.is_linear && lhs_size[1] == rhs_size[1] {
        if linear_stride(lhs, level) == rhs.stride as i32 {
            C::CopyOnly
        } else {
            C::LayoutIncompatible
        }
    } else if is_multisample(lhs.target) != is_multisample(rhs.target)
        && aligned_width_matches
        && lhs_aligned[1] == rhs_aligned[1]
    {
        C::CopyOnly
    } else {
        C::LayoutIncompatible
    }
}

pub(crate) fn view_sub_images_in_bounds(
    parent: &TextureInfo,
    child: &TextureInfo,
    layer: i32,
    level: i32,
) -> TextureViewCompatibility {
    if level + child.levels <= parent.levels && layer + child.slices() <= parent.slices() {
        TextureViewCompatibility::Full
    } else {
        TextureViewCompatibility::LayoutIncompatible
    }
}

/// Whether texture `lhs` has the size a request `rhs` asks for. An exact
/// match has the same texel size: a sampler's normalised coordinates, size
/// queries, edge texels and mip sizes follow the host image's size, which is
/// the texture's own. Without `exact`, `lhs` covers the request's texels in as
/// many rows of blocks and can be wider in the same GOBs.
pub(crate) fn size_matches(lhs: &TextureInfo, rhs: &TextureInfo, exact: bool) -> bool {
    if lhs.layers() != rhs.layers() {
        return false;
    }
    if exact {
        return texel_size(lhs, 0) == texel_size(rhs, 0);
    }
    let lhs_size = size_in_blocks(lhs, 0);
    let rhs_size = size_in_blocks(rhs, 0);
    if lhs.is_linear || rhs.is_linear {
        lhs_size == rhs_size && covers_texels(lhs, 0, rhs)
    } else {
        aligned_size(lhs, 0)[0] == aligned_size(rhs, 0)[0]
            && same_row_gobs(lhs, 0, rhs)
            && covers_texels(lhs, 0, rhs)
            && lhs_size[1] == rhs_size[1]
            && lhs_size[2] == rhs_size[2]
    }
}

/// Whether block-linear rows of `lhs` at `level` and of `rhs` at level zero,
/// whose aligned widths match, take as many GOBs; rows of different GOB
/// counts hold their texels in different bytes. For power-of-two texel sizes
/// the aligned width is a whole number of GOBs, or of sparse tiles, so a match
/// already means the same bytes. Twelve-byte texels are rounded by mask
/// instead: 4 and 8 of them align alike in one and two GOBs.
fn same_row_gobs(lhs: &TextureInfo, level: i32, rhs: &TextureInfo) -> bool {
    let whole_gobs = |info: &TextureInfo| info.format.bytes_per_block.is_power_of_two();
    let row_gobs = |info: &TextureInfo, level: i32| {
        div_round_up(
            size_in_blocks(info, level)[0] * i32::from(info.format.bytes_per_block),
            GOB_ALIGNMENT,
        )
    };
    lhs.is_linear
        || rhs.is_linear
        || (whole_gobs(lhs) && whole_gobs(rhs))
        || row_gobs(lhs, level) == row_gobs(rhs, 0)
}

/// Mip size in blocks, padded according to the guest layout.
fn aligned_size(info: &TextureInfo, level: i32) -> [i32; 3] {
    StorageDescriptor {
        width: (info.width >> level).max(1) as u32,
        height: (info.height >> level).max(1) as u32,
        depth: (info.depth() >> level).max(1) as u32,
        levels: 1,
        layers: 1,
        block_width: u32::from(info.format.block_width),
        block_height: u32::from(info.format.block_height),
        bytes_per_block: u32::from(info.format.bytes_per_block),
        memory_layout: if info.is_linear {
            MemoryLayout::Pitch {
                stride: info.stride,
            }
        } else {
            MemoryLayout::BlockLinear {
                gob_blocks_y: info.gob_blocks_y,
                gob_blocks_z: info.gob_blocks_z,
                gob_blocks_x: info.gob_blocks_tile_x,
                layer_stride: info.layer_stride,
                gob: info.gob,
            }
        },
    }
    .aligned_size(0)
    .map(|size| size as i32)
}

fn div_round_up(value: i32, divisor: i32) -> i32 {
    (value + divisor - 1) / divisor
}

fn texel_size(info: &TextureInfo, level: i32) -> [i32; 3] {
    [info.width, info.height, info.depth()].map(|size| (size >> level).max(1))
}

/// Whether level `level` of `lhs` is at least as wide and as high in texels
/// as level zero of `rhs`. Compressed sizes can differ inside a block.
fn covers_texels(lhs: &TextureInfo, level: i32, rhs: &TextureInfo) -> bool {
    let (lhs, rhs) = (texel_size(lhs, level), texel_size(rhs, 0));
    lhs[0] >= rhs[0] && lhs[1] >= rhs[1]
}

fn size_in_blocks(info: &TextureInfo, level: i32) -> [i32; 3] {
    let [width, height, depth] = texel_size(info, level);
    [
        div_round_up(width, i32::from(info.format.block_width)),
        div_round_up(height, i32::from(info.format.block_height)),
        depth,
    ]
}

fn mip_gobs(info: &TextureInfo, level: i32) -> (u32, u32) {
    let height = (info.height >> level).max(1) as u32;
    let depth = (info.depth() >> level).max(1) as u32;
    mip_gob_blocks(
        height,
        depth,
        u32::from(info.format.block_height),
        info.gob_blocks_y,
        info.gob_blocks_z,
        level as u32,
    )
}

/// Checks the view's layout at `level` of `lhs`.
pub(crate) fn view_layout_compatible(lhs: &TextureInfo, rhs: &TextureInfo, level: i32) -> bool {
    if lhs.is_linear != rhs.is_linear {
        return false;
    }
    if rhs.is_linear {
        linear_stride(lhs, level) == rhs.stride as i32
    } else {
        mip_gobs(lhs, level) == (rhs.gob_blocks_y, rhs.gob_blocks_z)
    }
}

pub(crate) fn view_layout_compatible_levels(
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    lhs_level: i32,
    rhs_level: i32,
) -> bool {
    if lhs.is_linear != rhs.is_linear {
        return false;
    }
    if rhs.is_linear {
        linear_stride(lhs, lhs_level) == linear_stride(rhs, rhs_level)
    } else {
        mip_gobs(lhs, lhs_level) == mip_gobs(rhs, rhs_level)
    }
}

pub(crate) fn view_format_compatible(
    device: &Device,
    lhs: &TextureInfo,
    rhs: &TextureInfo,
    flags: TextureSearchFlags,
) -> TextureViewCompatibility {
    use TextureViewCompatibility as C;
    let (left, right) = (lhs.format, rhs.format);
    if left.format.is_depth_or_stencil() || right.format.is_depth_or_stencil() {
        return match format_matches(
            lhs,
            rhs,
            flags.contains(TextureSearchFlags::FOR_SAMPLER),
            flags.contains(TextureSearchFlags::DEPTH_ALIAS),
        ) {
            TextureMatchQuality::Perfect => C::Full,
            TextureMatchQuality::FormatAlias => C::FormatAlias,
            TextureMatchQuality::NoMatch
                if is_valid_color_as_depth_alias(left.format, right.format)
                    || is_valid_depth_as_color_alias(left.format, right.format) =>
            {
                C::CopyOnly
            }
            TextureMatchQuality::NoMatch => C::Incompatible,
        };
    }
    if is_format_host_incompatible(device, lhs) || is_format_host_incompatible(device, rhs) {
        return if left.format == right.format {
            C::Full
        } else {
            C::Incompatible
        };
    }
    if left.is_compressed() && right.is_compressed() {
        if format_class(left.format) == format_class(right.format) {
            C::Full
        } else {
            C::Incompatible
        }
    } else if left.bytes_per_block == right.bytes_per_block {
        if left.is_compressed() == right.is_compressed() {
            C::Full
        } else {
            C::CopyOnly
        }
    } else if is_incompatible_format_aliasing_allowed(lhs, rhs) {
        C::CopyOnly
    } else {
        C::Incompatible
    }
}

fn is_valid_color_as_depth_alias(lhs: Format, rhs: Format) -> bool {
    matches!(
        (lhs, rhs),
        (Format::R32Float, Format::D32Float) | (Format::R16Unorm, Format::D16Unorm)
    )
}

fn is_valid_depth_as_color_alias(lhs: Format, rhs: Format) -> bool {
    matches!(
        (lhs, rhs),
        (Format::D32Float, Format::R32Float) | (Format::D16Unorm, Format::R16Unorm)
    )
}

/// Games alias a few formats of different texel sizes whose rows have the
/// same byte width.
fn is_incompatible_format_aliasing_allowed(lhs: &TextureInfo, rhs: &TextureInfo) -> bool {
    let (mut small, mut large) = (lhs.format, rhs.format);
    if large.bytes_per_block < small.bytes_per_block {
        std::mem::swap(&mut small, &mut large);
    }
    matches!(
        (small.format, large.format),
        (Format::R8G8B8A8Unorm, Format::R32G32B32A32Float)
            | (Format::R8Unorm, Format::R8G8B8A8Unorm)
            | (Format::R8Unorm, Format::R32Uint)
    )
}

pub(crate) fn view_target_compatible(
    device: &Device,
    lhs: &TextureInfo,
    rhs: &TextureInfo,
) -> TextureViewCompatibility {
    use TextureTarget as T;
    use TextureViewCompatibility as C;
    let cubemap_view = || {
        if device.capabilities().cubemap_view {
            C::Full
        } else {
            C::CopyOnly
        }
    };
    let result = match lhs.target {
        T::Texture2D => matches!(rhs.target, T::Texture2D | T::Texture2DArray),
        T::Texture2DArray => {
            if matches!(rhs.target, T::Cubemap | T::CubemapArray) {
                return cubemap_view();
            }
            matches!(rhs.target, T::Texture2D | T::Texture2DArray)
        }
        T::Cubemap | T::CubemapArray => {
            if matches!(rhs.target, T::Texture2D | T::Texture2DArray) {
                return cubemap_view();
            }
            matches!(rhs.target, T::Cubemap | T::CubemapArray)
        }
        T::Texture2DMultisample | T::Texture2DMultisampleArray => {
            if matches!(rhs.target, T::Texture2D | T::Texture2DArray) {
                return C::CopyOnly;
            }
            matches!(
                rhs.target,
                T::Texture2DMultisample | T::Texture2DMultisampleArray
            )
        }
        T::Texture3D => {
            if rhs.target == T::Texture2D {
                return C::CopyOnly;
            }
            rhs.target == T::Texture3D
        }
        T::TextureBuffer => false,
    };
    if result { C::Full } else { C::Incompatible }
}

pub(crate) fn sampler_params_match(lhs: &TextureInfo, rhs: &TextureInfo) -> bool {
    lhs.depth_stencil_mode == rhs.depth_stencil_mode && lhs.swizzle == rhs.swizzle
}

pub(crate) fn target_and_samples_compatible(lhs: &TextureInfo, rhs: &TextureInfo) -> bool {
    lhs.target == rhs.target
        && lhs.samples_in_x == rhs.samples_in_x
        && lhs.samples_in_y == rhs.samples_in_y
}

/// The view's size as a level of `parent`, using the parent's format when
/// `parent_format` is set. A fully compatible view has the parent's block
/// size and a target compatible with the parent's, so its size is the
/// level's in texels.
pub(crate) fn info_for_level_view(
    info: &TextureInfo,
    parent: &TextureInfo,
    first_level: i32,
    parent_format: bool,
) -> TextureInfo {
    let depth_or_layers = if info.target == TextureTarget::Texture3D {
        (parent.depth_or_layers >> first_level).max(1)
    } else {
        info.depth_or_layers
    };
    TextureInfo {
        width: (parent.width >> first_level).max(1),
        height: (parent.height >> first_level).max(1),
        depth_or_layers,
        format: if parent_format {
            parent.format
        } else {
            info.format
        },
        ..info.clone()
    }
}
