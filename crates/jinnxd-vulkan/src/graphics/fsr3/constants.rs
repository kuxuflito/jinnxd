//! The constant buffers of the FSR passes and the values they are computed from.
//!
//! The guest's DLSS parameters carry no sharpness, frame time or camera description, so those
//! FSR inputs are fixed here.

/// RCAS sharpness in `[0.0, 1.0]`. DLSS's sharpening flag has no strength.
const RCAS_SHARPNESS: f32 = 0.25;
/// Seconds between frames. The luma pyramid uses it as the adaptation rate of auto exposure.
const FRAME_TIME_SECONDS: f32 = 16.666_666 / 1000.0;
/// The camera's near and far plane distances and vertical field of view in radians. They set
/// the depth-to-view-space factors with which the passes compare depths in metres when they
/// detect disocclusion and build the reactive masks.
const CAMERA_NEAR: f32 = 0.1;
const CAMERA_FAR: f32 = 1000.0;
const CAMERA_FOV_Y: f32 = std::f32::consts::FRAC_PI_3;

/// Texels in the Lanczos2 lookup table.
pub(super) const LANCZOS_LUT_WIDTH: usize = 128;
/// Words of `cbFSR3Upscaler`: the 37 the passes read, padded to a multiple of four.
const UPSCALER_WORDS: usize = 40;

/// The inputs of `cbFSR3Upscaler`.
pub(super) struct UpscalerInputs {
    pub(super) render_size: [u32; 2],
    pub(super) previous_render_size: [u32; 2],
    pub(super) output_size: [u32; 2],
    pub(super) previous_output_size: [u32; 2],
    pub(super) max_render_size: [u32; 2],
    pub(super) max_output_size: [u32; 2],
    pub(super) depth_inverted: bool,
    pub(super) jitter: [f32; 2],
    pub(super) previous_jitter: [f32; 2],
    pub(super) motion_vector_scale: [f32; 2],
    pub(super) motion_vector_jitter_cancel: [f32; 2],
    pub(super) jitter_phase_count: f32,
    pub(super) delta_pre_exposure: f32,
    pub(super) frame_index: f32,
}

/// Packs `cbFSR3Upscaler` in the order of the compiled passes' constant buffer.
pub(super) fn upscaler_words(inputs: &UpscalerInputs) -> [u32; UPSCALER_WORDS] {
    let [render_width, render_height] = inputs.render_size;
    let aspect = render_width as f32 / render_height as f32;
    let device_to_view = device_to_view_depth(aspect, inputs.depth_inverted);
    let downscale = [
        render_width as f32 / inputs.output_size[0] as f32,
        render_height as f32 / inputs.output_size[1] as f32,
    ];
    let tan_half_fov = (0.5 * CAMERA_FOV_Y).tan() * aspect;
    [
        render_width,
        render_height,
        inputs.previous_render_size[0],
        inputs.previous_render_size[1],
        inputs.output_size[0],
        inputs.output_size[1],
        inputs.previous_output_size[0],
        inputs.previous_output_size[1],
        inputs.max_render_size[0],
        inputs.max_render_size[1],
        inputs.max_output_size[0],
        inputs.max_output_size[1],
        device_to_view[0].to_bits(),
        device_to_view[1].to_bits(),
        device_to_view[2].to_bits(),
        device_to_view[3].to_bits(),
        inputs.jitter[0].to_bits(),
        inputs.jitter[1].to_bits(),
        inputs.previous_jitter[0].to_bits(),
        inputs.previous_jitter[1].to_bits(),
        inputs.motion_vector_scale[0].to_bits(),
        inputs.motion_vector_scale[1].to_bits(),
        downscale[0].to_bits(),
        downscale[1].to_bits(),
        inputs.motion_vector_jitter_cancel[0].to_bits(),
        inputs.motion_vector_jitter_cancel[1].to_bits(),
        tan_half_fov.to_bits(),
        inputs.jitter_phase_count.to_bits(),
        FRAME_TIME_SECONDS.to_bits(),
        inputs.delta_pre_exposure.to_bits(),
        // View space to metres.
        1.0_f32.to_bits(),
        inputs.frame_index.to_bits(),
        // Velocity, reactiveness and shading change scales.
        1.0_f32.to_bits(),
        1.0_f32.to_bits(),
        1.0_f32.to_bits(),
        // Accumulation added per frame and minimum disocclusion accumulation.
        (1.0_f32 / 3.0).to_bits(),
        (-1.0_f32 / 3.0).to_bits(),
        0,
        0,
        0,
    ]
}

/// `fDeviceToViewDepth` for the fixed camera, as `setupDeviceDepthToViewSpaceDepthParams`
/// computes it for a finite far plane.
fn device_to_view_depth(aspect: f32, inverted: bool) -> [f32; 4] {
    let (near, far) = if inverted {
        (CAMERA_FAR, CAMERA_NEAR)
    } else {
        (CAMERA_NEAR, CAMERA_FAR)
    };
    let q = far / (near - far);
    let cot_half_fov = (0.5 * CAMERA_FOV_Y).cos() / (0.5 * CAMERA_FOV_Y).sin();
    [-q, q * near, aspect / cot_half_fov, 1.0 / cot_half_fov]
}

/// The Halton jitter phase count `ffxFsr3UpscalerGetJitterPhaseCount` recommends.
pub(super) fn jitter_phase_count(render_width: u32, output_width: u32) -> i32 {
    let ratio = output_width as f32 / render_width.max(1) as f32;
    ((8.0 * ratio * ratio) as i32).max(1)
}

/// The workgroup counts of the pyramid passes and `cbSPD`, as `ffxSpdSetup` computes them.
pub(super) fn pyramid_words(render_size: [u32; 2]) -> ([u32; 2], [u32; 8]) {
    let groups = render_size.map(|extent| extent.div_ceil(64).max(1));
    let mips = render_size[0].max(render_size[1]).max(1).ilog2().min(12);
    (
        groups,
        [
            mips,
            groups[0] * groups[1],
            0,
            0,
            render_size[0],
            render_size[1],
            0,
            0,
        ],
    )
}

/// `cbRCAS` as `FsrRcasCon` computes it: the sharpening scale as a float and as two halves.
pub(super) fn sharpening_words() -> [u32; 4] {
    let stops = 2.0 - 2.0 * RCAS_SHARPNESS;
    let scale = (-stops).exp2();
    let half = u32::from(half::f16::from_f32(scale).to_bits());
    [scale.to_bits(), half | (half << 16), 0, 0]
}

/// The `R16_SNORM` Lanczos2 lookup table `ffx_fsr3upscaler.cpp` builds.
pub(super) fn lanczos2_lut_bytes() -> [u8; LANCZOS_LUT_WIDTH * 2] {
    let mut bytes = [0u8; LANCZOS_LUT_WIDTH * 2];
    for (index, texel) in bytes.chunks_exact_mut(2).enumerate() {
        let x = 2.0 * index as f32 / (LANCZOS_LUT_WIDTH - 1) as f32;
        let y = if x.abs() < f32::EPSILON {
            1.0
        } else {
            let pi_x = std::f32::consts::PI * x;
            let half = 0.5 * pi_x;
            (pi_x.sin() / pi_x) * (half.sin() / half)
        };
        let quantized = (y * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        texel.copy_from_slice(&quantized.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_to_view_depth_handles_standard_and_inverted() {
        let aspect = 1280.0 / 720.0;
        let view_depth =
            |factors: [f32; 4], device_depth: f32| factors[1] / (device_depth - factors[0]);
        let standard = device_to_view_depth(aspect, false);
        assert!((view_depth(standard, 0.0) - CAMERA_NEAR).abs() < 1e-3);
        assert!((view_depth(standard, 1.0) - CAMERA_FAR).abs() < CAMERA_FAR * 0.01);
        let inverted = device_to_view_depth(aspect, true);
        assert!((view_depth(inverted, 1.0) - CAMERA_NEAR).abs() < 1e-3);
        assert!((view_depth(inverted, 0.0) - CAMERA_FAR).abs() < CAMERA_FAR * 0.01);
    }
}
