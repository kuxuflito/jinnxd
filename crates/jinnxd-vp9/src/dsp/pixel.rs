//! Sample arithmetic shared by the prediction and loop filter kernels.
//!
//! Frames hold 8-bit samples: the decoder decodes every frame at 8-bit depth.
//! Unscaled kernels may use SIMD arithmetic with packed saturation.

/// Clamps a computed value to the sample range.
pub(crate) fn clip_pixel(value: i32) -> i32 {
    value.clamp(0, i32::from(u8::MAX))
}

pub(crate) fn round_power_of_two(value: i32, n: u32) -> i32 {
    (value + (1 << (n - 1))) >> n
}
