//! AMD FidelityFX Super Resolution 3.1.6 temporal upscaling: the host's implementation of the
//! guest's DLSS evaluations.
//!
//! Each evaluation runs the FSR compute passes (input preparation, the luma and shading change
//! pyramids, shading change, reactivity, luma instability, accumulation and, with sharpening,
//! RCAS) from the SPIR-V under `shaders/fsr3/spv/`, with history kept per network and
//! evaluation index.
mod constants;
mod passes;
mod slot;
mod surfaces;

use super::{
    CopyToRegions, HelperBinding, HelperCommands, ImageView, MemoryAllocationDomain, NativeImage,
    NativeSampler, SamplerInfo, ShaderProgram, rect_corners,
};
use crate::{Device, Error, Format, Result};
use ash::vk;
use passes::{PassInputs, Programs};
use slot::Slot;
use std::{collections::HashMap, sync::Arc};
use surfaces::{FrameInputs, SharedViews, SlotSurfaces};

/// The options of an evaluation, from the guest's DLSS network flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fsr3Config {
    /// The color input is high dynamic range.
    pub hdr: bool,
    /// Depth is reversed: `1.0` near, `0.0` far.
    pub depth_inverted: bool,
    /// The motion vectors are at the render size rather than the output size.
    pub low_res_motion_vectors: bool,
    /// The motion vectors include the camera jitter, which the passes cancel.
    pub jittered_motion_vectors: bool,
    /// The passes estimate exposure from the luma pyramid.
    pub auto_exposure: bool,
    /// RCAS sharpens the accumulated output.
    pub enable_sharpening: bool,
}

/// The guest images an evaluation reads and writes.
pub struct Fsr3Images {
    pub color: Arc<ImageView>,
    pub depth: Arc<ImageView>,
    pub motion_vectors: Arc<ImageView>,
    pub output: Arc<ImageView>,
    pub exposure: Option<Arc<ImageView>>,
    pub reactive: Option<Arc<ImageView>>,
}

/// The plain-data parameters of an evaluation.
#[derive(Clone, Copy, Debug)]
pub struct Fsr3Parameters {
    /// The DLSS network instance whose history the evaluation uses.
    pub network_instance: u32,
    /// The evaluation index within the network: each index has its own history.
    pub evaluation_index: u32,
    pub config: Fsr3Config,
    /// The render subrectangle `[x, y, width, height]` of `color`.
    pub render_rect: [u32; 4],
    /// The origin of the render subrectangle in `depth`.
    pub depth_base: [u32; 2],
    /// The origin of the motion vectors' subrectangle in `motion_vectors`.
    pub motion_vector_base: [u32; 2],
    /// The origin of the render subrectangle in `reactive`.
    pub reactive_base: [u32; 2],
    /// The output subrectangle `[x, y, width, height]` of `output`.
    pub output_rect: [u32; 4],
    /// The camera jitter in render pixels.
    pub jitter_offset: [f32; 2],
    /// The scale from the motion vectors' values to pixels.
    pub motion_vector_scale: [f32; 2],
    /// The exposure `color` was multiplied by.
    pub pre_exposure: f32,
    /// The evaluation discards the history.
    pub reset: bool,
}

/// The commands an upscaler records with: allocation, initialization, copies and dispatches.
pub(crate) trait Fsr3Commands: HelperCommands {
    fn image_domain(&self) -> &Arc<MemoryAllocationDomain>;
    fn initialize_image(&mut self, image: Arc<NativeImage>) -> Result<()>;
    fn copy_scaled(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    ) -> Result<()>;
    /// Records a dispatch of `program` with `bindings` of set 0, sorted by binding.
    fn dispatch(
        &mut self,
        program: &Arc<ShaderProgram>,
        bindings: &[(u32, HelperBinding<'_>)],
        groups: [u32; 3],
    ) -> Result<()>;
}

/// The key of a history slot: the network instance and the evaluation index.
type SlotKey = (u32, u32);

/// An upscaler's programs, the views every slot samples and the history slots.
pub(crate) struct Fsr3Upscaler {
    device: Arc<Device>,
    linear_sampler: Arc<NativeSampler>,
    programs: Programs,
    shared: Option<SharedViews>,
    slots: HashMap<SlotKey, Slot>,
}

impl Fsr3Upscaler {
    pub(crate) fn new(device: Arc<Device>) -> Result<Self> {
        let linear_sampler = NativeSampler::new(
            device.clone(),
            &SamplerInfo {
                min: vk::Filter::LINEAR,
                mag: vk::Filter::LINEAR,
                mipmap: vk::SamplerMipmapMode::LINEAR,
                address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
                lod: [0.0, vk::LOD_CLAMP_NONE],
                ..Default::default()
            },
        )?;
        Ok(Self {
            programs: Programs::new(device.clone()),
            device,
            linear_sampler,
            shared: None,
            slots: HashMap::new(),
        })
    }

    /// Whether `device` has the feature and formats every evaluation needs.
    pub(crate) fn device_supports(device: &Device) -> bool {
        device
            .enabled_features()
            .shader_storage_image_write_without_format
            && surfaces::device_supports(device)
    }

    /// Whether `device` can run an evaluation of `images` with `parameters`: non-empty
    /// rectangles in the coordinate range, single-layer sampled 2D inputs, inputs at an
    /// offset that copies can read, a 2D color output of a known format, and the storage
    /// and filtering the passes need.
    pub(crate) fn supports(
        device: &Device,
        images: &Fsr3Images,
        parameters: &Fsr3Parameters,
    ) -> bool {
        let readable_at = |view: &ImageView, base: [u32; 2]| {
            base == [0, 0] || view.usage().contains(vk::ImageUsageFlags::TRANSFER_SRC)
        };
        let usable = |rect: [u32; 4]| rect[2] != 0 && rect[3] != 0 && rect_corners(rect).is_some();
        let [render_x, render_y, ..] = parameters.render_rect;
        let output = &images.output;
        usable(parameters.render_rect)
            && usable(parameters.output_rect)
            && Self::can_sample(&images.color)
            && Self::can_sample(&images.depth)
            && Self::can_sample(&images.motion_vectors)
            && images.color.range.aspect_mask == vk::ImageAspectFlags::COLOR
            && images
                .depth
                .range
                .aspect_mask
                .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::COLOR)
            && images.motion_vectors.range.aspect_mask == vk::ImageAspectFlags::COLOR
            && output.kind == vk::ImageViewType::TYPE_2D
            && output.range.layer_count == 1
            && output.range.aspect_mask == vk::ImageAspectFlags::COLOR
            && readable_at(&images.color, [render_x, render_y])
            && readable_at(&images.depth, parameters.depth_base)
            && readable_at(&images.motion_vectors, parameters.motion_vector_base)
            && Format::from_vulkan(output.format()).is_some()
            && Self::device_supports(device)
    }

    /// Drops the history of every evaluation index of `network_instance`.
    pub(crate) fn drop_network(&mut self, network_instance: u32) {
        self.slots
            .retain(|&(network, _), _| network != network_instance);
    }

    /// Starts the history of every evaluation index of `network_instance` afresh.
    pub(crate) fn reset_network(&mut self, network_instance: u32) {
        for (_, slot) in self
            .slots
            .iter_mut()
            .filter(|((network, _), _)| *network == network_instance)
        {
            slot.fresh = true;
        }
    }

    /// Records an evaluation that `supports` accepts.
    pub(crate) fn record(
        &mut self,
        commands: &mut dyn Fsr3Commands,
        images: &Fsr3Images,
        parameters: &Fsr3Parameters,
    ) -> Result<()> {
        let render_size = [parameters.render_rect[2], parameters.render_rect[3]];
        let output_size = [parameters.output_rect[2], parameters.output_rect[3]];
        if self.shared.is_none() {
            self.shared = Some(SharedViews::upload(commands)?);
        }
        let Self {
            device,
            linear_sampler,
            programs,
            shared,
            slots,
        } = self;
        let shared = shared.as_ref().unwrap();
        let key = (parameters.network_instance, parameters.evaluation_index);
        let slot = slot_for(commands, slots, key, render_size, output_size)?;
        let views = slot.staging.frame_views(
            commands,
            &FrameInputs {
                device,
                images,
                parameters,
                shared,
                surfaces: &slot.surfaces,
                max_output: slot.max_output,
                odd: slot.odd_frame(),
            },
        )?;
        let reset = parameters.reset || slot.fresh;
        slot.clear(commands, &views, reset, parameters.config.depth_inverted)?;
        let (constants, next) = slot.frame_constants(commands, parameters, reset)?;
        let passes = PassInputs {
            surfaces: &slot.surfaces,
            views: &views,
            constants: &constants,
            linear_sampler,
            config: parameters.config,
            render_size,
            output_size,
        };
        passes.record_analysis(commands, programs)?;
        passes.record_resolve(commands, programs, shared)?;
        if views.staged_output(images) {
            copy_staged_output(commands, views.output.clone(), images, parameters)?;
        }
        slot.advance(next);
        commands.finish_helper();
        Ok(())
    }

    fn can_sample(view: &ImageView) -> bool {
        view.kind == vk::ImageViewType::TYPE_2D
            && view.range.layer_count == 1
            && view.image().info().samples == vk::SampleCountFlags::TYPE_1
            && view.usage().contains(vk::ImageUsageFlags::SAMPLED)
    }
}

/// The slot of `key`. A new slot, or one the sizes outgrow, gets surfaces for the largest
/// sizes seen and a fresh history.
fn slot_for<'a>(
    commands: &mut dyn Fsr3Commands,
    slots: &'a mut HashMap<SlotKey, Slot>,
    key: SlotKey,
    render_size: [u32; 2],
    output_size: [u32; 2],
) -> Result<&'a mut Slot> {
    let grown = match slots.get(&key) {
        Some(slot) => {
            let max_render = [0, 1].map(|axis| slot.max_render[axis].max(render_size[axis]));
            let max_output = [0, 1].map(|axis| slot.max_output[axis].max(output_size[axis]));
            (max_render != slot.max_render || max_output != slot.max_output)
                .then_some((max_render, max_output))
        }
        None => Some((render_size, output_size)),
    };
    if let Some((max_render, max_output)) = grown {
        let surfaces = SlotSurfaces::allocate(commands, max_render, max_output)?;
        slots.insert(key, Slot::new(max_render, max_output, surfaces));
    }
    Ok(slots.get_mut(&key).unwrap())
}

/// Copies the staged output into the guest's output subrectangle.
fn copy_staged_output(
    commands: &mut dyn Fsr3Commands,
    staged: Arc<ImageView>,
    images: &Fsr3Images,
    parameters: &Fsr3Parameters,
) -> Result<()> {
    let [_, _, width, height] = parameters.output_rect;
    let format = |view: &ImageView| {
        Format::from_vulkan(view.format()).ok_or(Error::Unsupported("an FSR output format"))
    };
    let corners = |rect| {
        rect_corners(rect).ok_or(Error::Unsupported(
            "an FSR output past the coordinate range",
        ))
    };
    let regions = CopyToRegions {
        source: corners([0, 0, width, height])?,
        destination: corners(parameters.output_rect)?,
        linear: false,
        samples: [&staged, &images.output].map(|view| view.image().info().samples.as_raw()),
        formats: [format(&staged)?, format(&images.output)?],
    };
    commands.copy_scaled(staged, images.output.clone(), regions)
}
