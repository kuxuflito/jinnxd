//! Mip-chain extents and size arithmetic shared by the software decoders.

use crate::LayoutError;

/// Texel extent of a decoded mip chain; each level halves width, height and
/// depth down to one. `depth` counts the slices of level zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureExtent {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
}

pub(crate) fn require(actual: usize, required: usize) -> Result<(), LayoutError> {
    if actual < required {
        Err(LayoutError::BufferTooSmall { required, actual })
    } else {
        Ok(())
    }
}

pub(crate) fn mul(a: usize, b: usize) -> Result<usize, LayoutError> {
    a.checked_mul(b)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(LayoutError::SizeOverflow)
}

/// Width, height and depth of `level`.
pub(crate) fn level_extent(extent: TextureExtent, level: u32) -> (usize, usize, usize) {
    let shrink = |n: u32| n.checked_shr(level).unwrap_or(0).max(1) as usize;
    (
        shrink(extent.width),
        shrink(extent.height),
        shrink(extent.depth),
    )
}

/// Sums `slice_size` over every slice of every level after validating `extent`.
pub(crate) fn sum_levels(
    extent: TextureExtent,
    slice_size: impl Fn(usize, usize) -> Result<usize, LayoutError>,
) -> Result<usize, LayoutError> {
    let TextureExtent {
        width,
        height,
        depth,
        levels,
        layers,
    } = extent;
    if [width, height, depth, levels, layers].contains(&0) {
        return Err(LayoutError::InvalidGeometry);
    }
    let mut total = 0usize;
    for level in 0..levels {
        let (w, h, d) = level_extent(extent, level);
        let level_size = mul(mul(slice_size(w, h)?, d)?, layers as usize)?;
        total = total
            .checked_add(level_size)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(LayoutError::SizeOverflow)?;
    }
    Ok(total)
}
