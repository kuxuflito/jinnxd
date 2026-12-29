//! Build-linked block-linear NvRmSurface size rules, read in the 3.5.1 driver.
use std::ops::RangeInclusive;

pub(crate) enum SurfaceSize {
    /// The host's texture-storage size where the driver's size rule is not read.
    TextureStorage,
    /// Round height for the colour classes `color_alignment` names, then to
    /// `8 << block_height_log2`. The size field holds a 32-bit product of pitch and height.
    PitchTimesHeight {
        color_alignment: Option<ColorClassAlignment>,
        overflow: SurfaceSizeOverflow,
    },
}

/// The height alignment `height` of the colour classes `classes` (format bits 37..32).
pub(crate) struct ColorClassAlignment {
    pub(crate) classes: RangeInclusive<u8>,
    pub(crate) height: u32,
}

/// The size field's value when pitch times height exceeds 32 bits.
pub(crate) enum SurfaceSizeOverflow {
    Wrap,
    Zero,
}
