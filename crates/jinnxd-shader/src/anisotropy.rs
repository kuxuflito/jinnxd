//! Which textures take the anisotropy level that the Texture filtering setting forces on their
//! samplers. The emulated GPU applies [`takes_forced_anisotropy`] to the texture it pairs with a
//! sampler. The host driver applies it on the CPU to the texture of a combined binding it
//! resolves, and its translated programs evaluate it on the GPU from the sampled image
//! (`crate::spirv`) for the textures they index from pools, where the pairing exists only in the
//! program. Both host driver uses take the texture's shape from [`shape_takes_forced_anisotropy`].

/// The mip levels a 2D or 2D array texture needs to take the forced level, unless its full mip
/// chain is shorter.
pub(crate) const FORCED_ANISOTROPY_LEVELS: u32 = 5;

/// Whether a 2D or 2D array texture whose base level is `width` by `height` texels, with `levels`
/// mip levels, takes the forced anisotropy level: it has [`FORCED_ANISOTROPY_LEVELS`] levels or
/// its full mip chain. A texture with fewer levels, such as a render target or a lookup table,
/// keeps the sampler's own level.
pub fn takes_forced_anisotropy(width: u32, height: u32, levels: u32) -> bool {
    levels >= FORCED_ANISOTROPY_LEVELS.min(full_chain_levels(width, height))
}

/// Whether textures of shader dimensions `shape` can take the forced anisotropy level: 2D and
/// 2D array, not multisampled.
pub fn shape_takes_forced_anisotropy(shape: crate::TextureShape) -> bool {
    shape.dimension == rspirv::spirv::Dim::Dim2D && !shape.multisample
}

/// The mip levels of a full chain from a base level of `width` by `height` texels.
fn full_chain_levels(width: u32, height: u32) -> u32 {
    u32::BITS - width.max(height).max(1).leading_zeros()
}
