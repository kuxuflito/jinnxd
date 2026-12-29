#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TextureScaleMode {
    Eligible,
    Scaled,
    Blacklisted,
    Undesired,
}

/// Scaled size: `ceil(extent * factor)`.
pub(crate) fn scaled_extent(extent: u32, factor: f32) -> Result<u32, crate::TextureCacheError> {
    let scaled = ((extent as f32) * factor).ceil();
    if !scaled.is_finite() || scaled < 1.0 || f64::from(scaled) > f64::from(u32::MAX) {
        return Err(crate::TextureCacheError::HostLimit);
    }
    Ok(scaled as u32)
}
