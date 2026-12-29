//! The images of an upscaler: the history and intermediate surfaces of each slot, the views
//! every slot samples, and the staging that gives the passes the guest's images in the shape
//! they read and write.
use super::{
    super::{ImageInfo, ImageView, NativeImage, RenderCommand, ViewInfo, views_overlap},
    Fsr3Commands, Fsr3Images, Fsr3Parameters, Fsr3Upscaler,
    constants::{LANCZOS_LUT_WIDTH, lanczos2_lut_bytes},
};
use crate::{Device, Format, Result};
use ash::vk;
use std::sync::Arc;

/// How a surface's extent follows the slot's largest render and output sizes.
#[derive(Clone, Copy)]
enum Extent {
    Render,
    Output,
    HalfRender,
    Texel,
}

/// A history or intermediate surface: its storage format and extent.
#[derive(Clone, Copy)]
struct Surface {
    format: Format,
    extent: Extent,
}

const ACCUMULATION: Surface = Surface {
    format: Format::R8Unorm,
    extent: Extent::Render,
};
const LUMA: Surface = Surface {
    format: Format::R16Float,
    extent: Extent::Render,
};
const LUMA_HISTORY: Surface = Surface {
    format: Format::R16G16B16A16Float,
    extent: Extent::Render,
};
const UPSCALED: Surface = Surface {
    format: Format::R16G16B16A16Float,
    extent: Extent::Output,
};
const INTERMEDIATE_FP16X1: Surface = Surface {
    format: Format::R16Float,
    extent: Extent::Render,
};
const SHADING_CHANGE: Surface = Surface {
    format: Format::R8Unorm,
    extent: Extent::HalfRender,
};
const NEW_LOCKS: Surface = Surface {
    format: Format::R8Unorm,
    extent: Extent::Output,
};
const FARTHEST_DEPTH_MIP1: Surface = Surface {
    format: Format::R16Float,
    extent: Extent::HalfRender,
};
const PYRAMID_ATOMIC: Surface = Surface {
    format: Format::R32Uint,
    extent: Extent::Texel,
};
const DILATED_REACTIVE_MASKS: Surface = Surface {
    format: Format::R8G8B8A8Unorm,
    extent: Extent::Render,
};
const FRAME_INFO: Surface = Surface {
    format: Format::R32G32B32A32Float,
    extent: Extent::Texel,
};
const DILATED_DEPTH: Surface = Surface {
    format: Format::R32Float,
    extent: Extent::Render,
};
const DILATED_MOTION_VECTORS: Surface = Surface {
    format: Format::R16G16Float,
    extent: Extent::Render,
};
const RECONSTRUCTED_PREVIOUS_NEAREST_DEPTH: Surface = Surface {
    format: Format::R32Uint,
    extent: Extent::Render,
};
/// The shading change pyramid, with its full mip chain.
const PYRAMID: Surface = Surface {
    format: Format::R16G16Float,
    extent: Extent::HalfRender,
};

/// Every surface a slot allocates; the passes write each through a storage view.
const SURFACES: [Surface; 15] = [
    ACCUMULATION,
    LUMA,
    LUMA_HISTORY,
    UPSCALED,
    INTERMEDIATE_FP16X1,
    SHADING_CHANGE,
    NEW_LOCKS,
    FARTHEST_DEPTH_MIP1,
    PYRAMID_ATOMIC,
    DILATED_REACTIVE_MASKS,
    FRAME_INFO,
    DILATED_DEPTH,
    DILATED_MOTION_VECTORS,
    RECONSTRUCTED_PREVIOUS_NEAREST_DEPTH,
    PYRAMID,
];

/// The pyramid levels the pyramid passes write.
const PYRAMID_LEVELS: usize = 6;

/// The Lanczos table's format, which the passes sample with linear filtering.
const LANCZOS_LUT_FORMAT: Format = Format::R16Snorm;

/// The format of the staged output when the guest output's format takes no storage writes.
const STAGING_OUTPUT_FORMAT: Format = Format::R16G16B16A16Float;

/// Whether the device can store to every surface and to the staged output, and filter the
/// Lanczos table.
pub(super) fn device_supports(device: &Device) -> bool {
    let formats = device.formats();
    let stores = |format| formats.optimal(vk::FormatFeatureFlags::STORAGE_IMAGE, &[format]);
    formats.optimal(
        vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        &[LANCZOS_LUT_FORMAT],
    ) && stores(STAGING_OUTPUT_FORMAT)
        && SURFACES.iter().all(|surface| stores(surface.format))
}

/// The views every slot of an upscaler samples.
pub(super) struct SharedViews {
    pub(super) lanczos_lut: Arc<ImageView>,
    pub(super) default_reactivity: Arc<ImageView>,
    pub(super) default_exposure: Arc<ImageView>,
}

impl SharedViews {
    pub(super) fn upload(commands: &mut dyn Fsr3Commands) -> Result<Self> {
        Ok(Self {
            lanczos_lut: create_uploaded_2d(
                commands,
                LANCZOS_LUT_FORMAT.vulkan(),
                [LANCZOS_LUT_WIDTH as u32, 1],
                &lanczos2_lut_bytes(),
            )?,
            default_reactivity: create_uploaded_2d(commands, vk::Format::R8_UNORM, [1, 1], &[0])?,
            default_exposure: create_uploaded_2d(
                commands,
                vk::Format::R32G32_SFLOAT,
                [1, 1],
                &[0; 8],
            )?,
        })
    }
}

/// The surfaces of one slot, sized for its largest render and output sizes. The pairs are
/// read and written in turn on alternate frames.
pub(super) struct SlotSurfaces {
    pub(super) accumulation: [Arc<ImageView>; 2],
    pub(super) luma: [Arc<ImageView>; 2],
    pub(super) luma_history: [Arc<ImageView>; 2],
    pub(super) upscaled: [Arc<ImageView>; 2],
    pub(super) intermediate_fp16x1: Arc<ImageView>,
    pub(super) shading_change: Arc<ImageView>,
    pub(super) new_locks: Arc<ImageView>,
    /// All levels of the shading change pyramid, as the shading change pass samples them.
    pub(super) pyramid: Arc<ImageView>,
    /// The first levels of the pyramid, one view each; past the last level the last repeats.
    pub(super) pyramid_levels: [Arc<ImageView>; PYRAMID_LEVELS],
    pub(super) farthest_depth_mip1: Arc<ImageView>,
    pub(super) pyramid_atomic: Arc<ImageView>,
    pub(super) dilated_reactive_masks: Arc<ImageView>,
    pub(super) frame_info: Arc<ImageView>,
    pub(super) dilated_depth: Arc<ImageView>,
    pub(super) dilated_motion_vectors: Arc<ImageView>,
    pub(super) reconstructed_previous_nearest_depth: Arc<ImageView>,
}

impl SlotSurfaces {
    pub(super) fn allocate(
        commands: &mut dyn Fsr3Commands,
        max_render: [u32; 2],
        max_output: [u32; 2],
    ) -> Result<Self> {
        let half_render = max_render.map(|extent| (extent / 2).max(1));
        let extent = |extent| match extent {
            Extent::Render => max_render,
            Extent::Output => max_output,
            Extent::HalfRender => half_render,
            Extent::Texel => [1, 1],
        };
        let mut make = |surface: Surface| -> Result<Arc<ImageView>> {
            allocate_storage_2d(
                commands,
                surface.format.vulkan(),
                extent(surface.extent),
                1,
                SURFACE_USAGE,
            )?
            .full_view()
        };
        let accumulation = [make(ACCUMULATION)?, make(ACCUMULATION)?];
        let luma = [make(LUMA)?, make(LUMA)?];
        let luma_history = [make(LUMA_HISTORY)?, make(LUMA_HISTORY)?];
        let upscaled = [make(UPSCALED)?, make(UPSCALED)?];
        let intermediate_fp16x1 = make(INTERMEDIATE_FP16X1)?;
        let shading_change = make(SHADING_CHANGE)?;
        let new_locks = make(NEW_LOCKS)?;
        let farthest_depth_mip1 = make(FARTHEST_DEPTH_MIP1)?;
        let pyramid_atomic = make(PYRAMID_ATOMIC)?;
        let dilated_reactive_masks = make(DILATED_REACTIVE_MASKS)?;
        let frame_info = make(FRAME_INFO)?;
        let dilated_depth = make(DILATED_DEPTH)?;
        let dilated_motion_vectors = make(DILATED_MOTION_VECTORS)?;
        let reconstructed_previous_nearest_depth = make(RECONSTRUCTED_PREVIOUS_NEAREST_DEPTH)?;

        let pyramid_extent = extent(PYRAMID.extent);
        let levels = pyramid_extent[0].max(pyramid_extent[1]).ilog2() + 1;
        let pyramid_image = allocate_storage_2d(
            commands,
            PYRAMID.format.vulkan(),
            pyramid_extent,
            levels,
            SURFACE_USAGE,
        )?;
        let level_view = |mips| {
            pyramid_image.view(ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            })
        };
        let pyramid = level_view(0..levels)?;
        let mut pyramid_levels = Vec::with_capacity(PYRAMID_LEVELS);
        for level in 0..PYRAMID_LEVELS as u32 {
            let level = level.min(levels - 1);
            pyramid_levels.push(level_view(level..level + 1)?);
        }
        let Ok(pyramid_levels) = pyramid_levels.try_into() else {
            unreachable!("one view per pyramid level");
        };

        Ok(Self {
            accumulation,
            luma,
            luma_history,
            upscaled,
            intermediate_fp16x1,
            shading_change,
            new_locks,
            pyramid,
            pyramid_levels,
            farthest_depth_mip1,
            pyramid_atomic,
            dilated_reactive_masks,
            frame_info,
            dilated_depth,
            dilated_motion_vectors,
            reconstructed_previous_nearest_depth,
        })
    }
}

/// The usage of every surface: written as storage, sampled, and cleared.
const SURFACE_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::STORAGE.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

/// A copy of a guest input's active subrectangle at the origin, kept for the next frame.
struct StagedInput {
    format: vk::Format,
    extent: [u32; 2],
    view: Arc<ImageView>,
}

/// The images a slot keeps to adapt the guest's images to the passes.
#[derive(Default)]
pub(super) struct Staging {
    color: Option<StagedInput>,
    depth: Option<StagedInput>,
    motion_vectors: Option<StagedInput>,
    reactive: Option<StagedInput>,
    /// The output the passes write when they cannot write the guest's output.
    output: Option<Arc<ImageView>>,
    /// Depth aspect views of combined depth and stencil inputs.
    depth_aspects: DepthAspects,
}

/// The views the passes of one evaluation bind.
pub(super) struct FrameViews {
    pub(super) color: Arc<ImageView>,
    pub(super) depth: Arc<ImageView>,
    pub(super) motion_vectors: Arc<ImageView>,
    pub(super) reactive: Arc<ImageView>,
    pub(super) exposure: Arc<ImageView>,
    /// The view the last pass writes: the guest's output or the staged output.
    pub(super) output: Arc<ImageView>,
    pub(super) accumulation_read: Arc<ImageView>,
    pub(super) accumulation_write: Arc<ImageView>,
    pub(super) upscaled_read: Arc<ImageView>,
    pub(super) upscaled_write: Arc<ImageView>,
    pub(super) luma_history_read: Arc<ImageView>,
    pub(super) luma_history_write: Arc<ImageView>,
    pub(super) current_luma: Arc<ImageView>,
    pub(super) previous_luma: Arc<ImageView>,
}

impl FrameViews {
    /// Whether the passes write a staged output that the evaluation then copies to the guest's.
    pub(super) fn staged_output(&self, images: &Fsr3Images) -> bool {
        !Arc::ptr_eq(&self.output, &images.output)
    }
}

/// The inputs `FrameViews::prepare` reads.
pub(super) struct FrameInputs<'a> {
    pub(super) device: &'a Device,
    pub(super) images: &'a Fsr3Images,
    pub(super) parameters: &'a Fsr3Parameters,
    pub(super) shared: &'a SharedViews,
    pub(super) surfaces: &'a SlotSurfaces,
    pub(super) max_output: [u32; 2],
    /// Whether this frame reads the second of each surface pair.
    pub(super) odd: bool,
}

impl Staging {
    /// The views of one evaluation: the guest's inputs, staged at the origin when their active
    /// subrectangle starts elsewhere, and this frame's halves of the surface pairs.
    pub(super) fn frame_views(
        &mut self,
        commands: &mut dyn Fsr3Commands,
        inputs: &FrameInputs<'_>,
    ) -> Result<FrameViews> {
        let FrameInputs {
            images,
            parameters,
            shared,
            surfaces,
            ..
        } = *inputs;
        let render_size = [parameters.render_rect[2], parameters.render_rect[3]];
        let output_size = [parameters.output_rect[2], parameters.output_rect[3]];
        let color = stage_input(
            commands,
            &mut self.color,
            &images.color,
            [parameters.render_rect[0], parameters.render_rect[1]],
            render_size,
        )?;
        let depth_aspect = self.depth_aspects.view(&images.depth)?;
        let depth = stage_input(
            commands,
            &mut self.depth,
            &depth_aspect,
            parameters.depth_base,
            render_size,
        )?;
        let motion_vectors = stage_input(
            commands,
            &mut self.motion_vectors,
            &images.motion_vectors,
            parameters.motion_vector_base,
            if parameters.config.low_res_motion_vectors {
                render_size
            } else {
                output_size
            },
        )?;
        let reactive = match &images.reactive {
            Some(view)
                if Fsr3Upscaler::can_sample(view)
                    && (parameters.reactive_base == [0, 0]
                        || view.usage().contains(vk::ImageUsageFlags::TRANSFER_SRC)) =>
            {
                stage_input(
                    commands,
                    &mut self.reactive,
                    view,
                    parameters.reactive_base,
                    render_size,
                )?
            }
            _ => shared.default_reactivity.clone(),
        };
        let exposure = if parameters.config.auto_exposure {
            surfaces.frame_info.clone()
        } else {
            match &images.exposure {
                Some(view) if Fsr3Upscaler::can_sample(view) => view.clone(),
                _ => shared.default_exposure.clone(),
            }
        };
        let output = if can_write_output_directly(
            inputs.device,
            images,
            parameters.output_rect,
            [&color, &depth, &motion_vectors, &reactive, &exposure],
        ) {
            images.output.clone()
        } else {
            self.staged_output(commands, inputs.device, &images.output, inputs.max_output)?
        };
        let odd = usize::from(inputs.odd);
        let even = usize::from(!inputs.odd);
        Ok(FrameViews {
            color,
            depth,
            motion_vectors,
            reactive,
            exposure,
            output,
            accumulation_read: surfaces.accumulation[odd].clone(),
            accumulation_write: surfaces.accumulation[even].clone(),
            upscaled_read: surfaces.upscaled[odd].clone(),
            upscaled_write: surfaces.upscaled[even].clone(),
            luma_history_read: surfaces.luma_history[odd].clone(),
            luma_history_write: surfaces.luma_history[even].clone(),
            current_luma: surfaces.luma[odd].clone(),
            previous_luma: surfaces.luma[even].clone(),
        })
    }

    /// The output the passes write instead of the guest's: in the guest output's format when
    /// the device stores to it, otherwise in half floats, at the slot's largest output size.
    fn staged_output(
        &mut self,
        commands: &mut dyn Fsr3Commands,
        device: &Device,
        guest_output: &ImageView,
        max_output: [u32; 2],
    ) -> Result<Arc<ImageView>> {
        let guest_format = guest_output.format();
        let stores_guest_format = !guest_output.integer_color()
            && Format::from_vulkan(guest_format).is_some_and(|format| {
                device
                    .formats()
                    .optimal(vk::FormatFeatureFlags::STORAGE_IMAGE, &[format])
            });
        let format = if stores_guest_format {
            guest_format
        } else {
            STAGING_OUTPUT_FORMAT.vulkan()
        };
        if let Some(view) = &self.output
            && view.format() == format
        {
            return Ok(view.clone());
        }
        let view = allocate_storage_2d(
            commands,
            format,
            max_output,
            1,
            SURFACE_USAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        )?
        .full_view()?;
        self.output = Some(view.clone());
        Ok(view)
    }
}

/// Whether the passes can write the guest's output in place: a whole single-sampled level
/// with identity components, a storage format the device writes, and no overlap with an
/// input.
fn can_write_output_directly(
    device: &Device,
    images: &Fsr3Images,
    output_rect: [u32; 4],
    inputs: [&Arc<ImageView>; 5],
) -> bool {
    let output = &images.output;
    let extent = output.extent();
    if output_rect != [0, 0, extent[0], extent[1]]
        || output.range.level_count != 1
        || output.image().info().samples != vk::SampleCountFlags::TYPE_1
        || !output.usage().contains(vk::ImageUsageFlags::STORAGE)
        || output.integer_color()
        || !output.identity_components()
        || inputs.iter().any(|input| views_overlap(input, output))
    {
        return false;
    }
    Format::from_vulkan(output.format()).is_some_and(|format| {
        device
            .formats()
            .optimal(vk::FormatFeatureFlags::STORAGE_IMAGE, &[format])
    })
}

/// `view` when its active subrectangle starts at the origin, otherwise a copy of the
/// `extent` texels from `base` into the image `staged` keeps, cleared past the input's edge.
fn stage_input(
    commands: &mut dyn Fsr3Commands,
    staged: &mut Option<StagedInput>,
    view: &Arc<ImageView>,
    base: [u32; 2],
    extent: [u32; 2],
) -> Result<Arc<ImageView>> {
    if base == [0, 0] {
        return Ok(view.clone());
    }
    let format = view.format();
    let reusable = staged.as_ref().is_some_and(|staged| {
        staged.format == format && staged.extent[0] >= extent[0] && staged.extent[1] >= extent[1]
    });
    if !reusable {
        let aspect = if view
            .subresources()
            .aspect_mask
            .contains(vk::ImageAspectFlags::DEPTH)
        {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let image = allocate_2d(
            commands,
            ImageInfo {
                format,
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                ..ImageInfo::color(extent)
            },
        )?;
        let view = image.view(ViewInfo {
            kind: vk::ImageViewType::TYPE_2D,
            aspect,
            mips: 0..1,
            layers: 0..1,
            components: vk::ComponentMapping::default(),
        })?;
        *staged = Some(StagedInput {
            format,
            extent,
            view,
        });
    }
    let destination = staged.as_ref().unwrap().view.clone();
    let source_extent = view.extent();
    let copied =
        [0, 1].map(|axis| extent[axis].min(source_extent[axis].saturating_sub(base[axis])));
    if copied != extent && destination.subresources().aspect_mask == vk::ImageAspectFlags::COLOR {
        commands.record(RenderCommand::ClearColor {
            view: destination.clone(),
            color: vk::ClearColorValue { float32: [0.0; 4] },
        })?;
    }
    if copied[0] > 0 && copied[1] > 0 {
        commands.record(RenderCommand::CopyImageRegion {
            source: view.clone(),
            destination: destination.clone(),
            source_offset: [base[0], base[1], 0],
            destination_offset: [0, 0, 0],
            extent: [copied[0], copied[1], 1],
        })?;
    }
    Ok(destination)
}

/// Combined depth and stencil inputs a slot keeps a depth aspect view of.
const DEPTH_ASPECT_VIEWS: usize = 4;

/// The depth aspect views of the last few combined depth and stencil inputs. With more
/// inputs than `DEPTH_ASPECT_VIEWS` in turn, each new view replaces the oldest.
#[derive(Default)]
struct DepthAspects {
    views: [Option<Arc<ImageView>>; DEPTH_ASPECT_VIEWS],
    /// The entry the next new view replaces.
    next: usize,
}

impl DepthAspects {
    /// `view` when it has no stencil aspect, otherwise a view of its depth aspect alone.
    fn view(&mut self, view: &Arc<ImageView>) -> Result<Arc<ImageView>> {
        let subresources = view.subresources();
        if !subresources
            .aspect_mask
            .contains(vk::ImageAspectFlags::STENCIL)
        {
            return Ok(view.clone());
        }
        let format = view.format();
        let same = |depth: &&Arc<ImageView>| {
            let range = depth.subresources();
            Arc::ptr_eq(depth.image(), view.image())
                && range.base_mip_level == subresources.base_mip_level
                && range.base_array_layer == subresources.base_array_layer
                && depth.format() == format
        };
        if let Some(depth) = self.views.iter().flatten().find(same) {
            return Ok(depth.clone());
        }
        let mips = subresources.base_mip_level..subresources.base_mip_level + 1;
        let layers = subresources.base_array_layer..subresources.base_array_layer + 1;
        let depth = view.image().view_with_format(
            ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::DEPTH,
                mips,
                layers,
                components: vk::ComponentMapping::default(),
            },
            format,
        )?;
        self.views[self.next] = Some(depth.clone());
        self.next = (self.next + 1) % DEPTH_ASPECT_VIEWS;
        Ok(depth)
    }
}

/// A new image of `info` from the upscaler's domain, initialized for use.
fn allocate_2d(commands: &mut dyn Fsr3Commands, info: ImageInfo) -> Result<Arc<NativeImage>> {
    let image = commands
        .image_domain()
        .allocate_image_uninitialized(info, &[])?
        .into_image()?;
    commands.initialize_image(image.clone())?;
    Ok(image)
}

fn allocate_storage_2d(
    commands: &mut dyn Fsr3Commands,
    format: vk::Format,
    extent: [u32; 2],
    mip_levels: u32,
    usage: vk::ImageUsageFlags,
) -> Result<Arc<NativeImage>> {
    allocate_2d(
        commands,
        ImageInfo {
            format,
            mip_levels,
            usage,
            ..ImageInfo::color(extent)
        },
    )
}

/// A sampled image of `format` and `extent` holding `bytes`.
fn create_uploaded_2d(
    commands: &mut dyn Fsr3Commands,
    format: vk::Format,
    extent: [u32; 2],
    bytes: &[u8],
) -> Result<Arc<ImageView>> {
    let view = allocate_storage_2d(
        commands,
        format,
        extent,
        1,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )?
    .full_view()?;
    commands.record(RenderCommand::UploadImageRegion {
        view: view.clone(),
        bytes: bytes.to_vec().into(),
        offset: [0, 0, 0],
        extent: [extent[0], extent[1], 1],
        row_length: 0,
    })?;
    Ok(view)
}
