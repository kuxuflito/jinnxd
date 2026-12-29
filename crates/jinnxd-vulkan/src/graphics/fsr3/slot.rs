//! One temporal history slot: its surfaces, staging and the state one evaluation carries to
//! the next.
use super::{
    super::{ImageView, RenderCommand},
    Fsr3Commands, Fsr3Parameters,
    constants::{self, UpscalerInputs},
    passes::FrameConstants,
    surfaces::{FrameViews, SlotSurfaces, Staging},
};
use crate::Result;
use ash::vk;
use std::sync::Arc;

/// Evaluations after which the frame index, and with it the surface pairs' parity, repeats.
const MAX_QUEUED_FRAMES: u32 = 16;

/// The history of one evaluation index of one network.
pub(super) struct Slot {
    pub(super) max_render: [u32; 2],
    pub(super) max_output: [u32; 2],
    pub(super) surfaces: SlotSurfaces,
    pub(super) staging: Staging,
    /// The history holds nothing yet: the next evaluation clears the surface pairs and starts
    /// afresh.
    pub(super) fresh: bool,
    previous: Previous,
}

/// What one evaluation carries to the next.
#[derive(Clone, Copy)]
pub(super) struct Previous {
    frame_index: u32,
    temporal_frame_index: f32,
    render_size: [u32; 2],
    output_size: [u32; 2],
    jitter: [f32; 2],
    jitter_for_cancel: [f32; 2],
    pre_exposure: f32,
    jitter_phase_count: f32,
}

impl Slot {
    pub(super) fn new(max_render: [u32; 2], max_output: [u32; 2], surfaces: SlotSurfaces) -> Self {
        Self {
            max_render,
            max_output,
            surfaces,
            staging: Staging::default(),
            fresh: true,
            previous: Previous {
                frame_index: 0,
                temporal_frame_index: 0.0,
                render_size: [0, 0],
                output_size: [0, 0],
                jitter: [0.0, 0.0],
                jitter_for_cancel: [0.0, 0.0],
                pre_exposure: 1.0,
                jitter_phase_count: 0.0,
            },
        }
    }

    /// Whether this evaluation reads the second surface of each pair.
    pub(super) fn odd_frame(&self) -> bool {
        self.previous.frame_index & 1 != 0
    }

    /// Clears what the passes expect cleared: the surface pairs of a fresh history, the
    /// history this evaluation reads when `reset`, and the per-frame accumulators.
    pub(super) fn clear(
        &self,
        commands: &mut dyn Fsr3Commands,
        views: &FrameViews,
        reset: bool,
        depth_inverted: bool,
    ) -> Result<()> {
        let surfaces = &self.surfaces;
        let zero = vk::ClearColorValue { float32: [0.0; 4] };
        let mut clear = |view: &Arc<ImageView>, color| {
            commands.record(RenderCommand::ClearColor {
                view: view.clone(),
                color,
            })
        };
        if self.fresh {
            for pair in [
                &surfaces.accumulation,
                &surfaces.luma,
                &surfaces.luma_history,
                &surfaces.upscaled,
            ] {
                clear(&pair[0], zero)?;
                clear(&pair[1], zero)?;
            }
        }
        if reset {
            clear(&views.accumulation_read, zero)?;
            clear(&views.previous_luma, zero)?;
            let unknown_exposure = vk::ClearColorValue {
                float32: [-1.0, 1.0, 0.0, 0.0],
            };
            clear(&surfaces.frame_info, unknown_exposure)?;
        }
        let far_depth = vk::ClearColorValue {
            uint32: [if depth_inverted { 0 } else { 1.0_f32.to_bits() }; 4],
        };
        clear(&surfaces.reconstructed_previous_nearest_depth, far_depth)?;
        clear(
            &surfaces.pyramid_atomic,
            vk::ClearColorValue { uint32: [0; 4] },
        )?;
        clear(&surfaces.pyramid, zero)
    }

    /// Stages the constant buffers of an evaluation of `parameters` and returns them with the
    /// state the evaluation carries to the next.
    pub(super) fn frame_constants(
        &self,
        commands: &mut dyn Fsr3Commands,
        parameters: &Fsr3Parameters,
        reset: bool,
    ) -> Result<(FrameConstants, Previous)> {
        let previous = &self.previous;
        let render_size = [parameters.render_rect[2], parameters.render_rect[3]];
        let output_size = [parameters.output_rect[2], parameters.output_rect[3]];
        let or_current = |previous: [u32; 2], current| {
            if previous[0] == 0 { current } else { previous }
        };
        let jitter = parameters.jitter_offset.map(|value| finite_or(value, 0.0));
        let pre_exposure = match parameters.pre_exposure {
            value if value.is_finite() && value > 0.0 => value,
            _ => 1.0,
        };
        let motion_vector_target = if parameters.config.low_res_motion_vectors {
            render_size
        } else {
            output_size
        };
        let motion_vector_scale = [0, 1].map(|axis| {
            finite_or(parameters.motion_vector_scale[axis], 1.0) / motion_vector_target[axis] as f32
        });
        let (motion_vector_jitter_cancel, jitter_for_cancel) = if reset {
            ([0.0, 0.0], jitter)
        } else if parameters.config.jittered_motion_vectors {
            let cancel = [0, 1].map(|axis| {
                (previous.jitter_for_cancel[axis] - jitter[axis])
                    / motion_vector_target[axis] as f32
            });
            (cancel, jitter)
        } else {
            ([0.0, 0.0], previous.jitter_for_cancel)
        };
        // The phase count steps by one towards the recommended count each frame.
        let target_phase_count = constants::jitter_phase_count(render_size[0], output_size[0]);
        let jitter_phase_count = if reset || previous.jitter_phase_count == 0.0 {
            target_phase_count as f32
        } else {
            let step = (target_phase_count - previous.jitter_phase_count as i32).signum();
            previous.jitter_phase_count + step as f32
        };
        let temporal_frame_index = if reset {
            0.0
        } else {
            previous.temporal_frame_index + 1.0
        };
        let upscaler = constants::upscaler_words(&UpscalerInputs {
            render_size,
            previous_render_size: or_current(previous.render_size, render_size),
            output_size,
            previous_output_size: or_current(previous.output_size, output_size),
            max_render_size: self.max_render,
            max_output_size: self.max_output,
            depth_inverted: parameters.config.depth_inverted,
            jitter,
            previous_jitter: previous.jitter,
            motion_vector_scale,
            motion_vector_jitter_cancel,
            jitter_phase_count,
            delta_pre_exposure: if previous.pre_exposure > 0.0 {
                pre_exposure / previous.pre_exposure
            } else {
                1.0
            },
            frame_index: temporal_frame_index,
        });
        let (pyramid_groups, pyramid) = constants::pyramid_words(render_size);
        let constants = FrameConstants {
            upscaler: commands.parameters(&upscaler)?,
            pyramid: commands.parameters(&pyramid)?,
            sharpening: commands.parameters(&constants::sharpening_words())?,
            pyramid_groups,
        };
        let next = Previous {
            frame_index: (previous.frame_index + 1) % MAX_QUEUED_FRAMES,
            temporal_frame_index,
            render_size,
            output_size,
            jitter,
            jitter_for_cancel,
            pre_exposure,
            jitter_phase_count,
        };
        Ok((constants, next))
    }

    /// Records that an evaluation completed with `next` as its carried state.
    pub(super) fn advance(&mut self, next: Previous) {
        self.fresh = false;
        self.previous = next;
    }
}

fn finite_or(value: f32, default: f32) -> f32 {
    if value.is_finite() { value } else { default }
}
