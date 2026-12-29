//! Ordered offscreen UI composition. The host records and retires this work with
//! its ordinary frame; no queue, command buffer, or swapchain is owned here.
use super::*;
use crate::{
    graphics::{ImageInfo, ImageView, NativeImage},
    overlay_stack::{Behind, BehindResources},
    resources::barrier,
};

const MAX_INTERMEDIATE_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum blur sigma executed at full resolution before downsampling.
const FULL_RES_SIGMA_LIMIT: f32 = 4.0;
/// Maximum number of 2x downsample levels allocated for large blur radii.
const MAX_BLUR_LEVELS: usize = 3;
/// Minimum edge length of a downsampled blur target.
const MIN_BLUR_EDGE: u32 = 4;

struct Target {
    extent: [u32; 2],
    view: Arc<ImageView>,
    draw: DrawResources,
}
pub(super) struct Composition {
    state: Arc<gpu::State>,
    targets: HashMap<u32, Target>,
    scratch: [Target; 2],
    blur_levels: Vec<[Target; 2]>,
    stencil: Arc<ImageView>,
    extent: [u32; 2],
    format: vk::Format,
    pub output: DrawResources,
}
fn identity() -> [f32; 16] {
    [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]
}
fn quad_mesh(device: Arc<Device>, extent: [u32; 2]) -> Result<(Arc<UiMesh>, Arc<gpu::Mesh>)> {
    let [w, h] = extent.map(|v| v as f32);
    let cpu = Arc::new(UiMesh {
        vertices: [
            (0., 0., 0., 0.),
            (w, 0., 1., 0.),
            (w, h, 1., 1.),
            (0., h, 0., 1.),
        ]
        .into_iter()
        .map(|(x, y, u, v)| UiVertex {
            position: [x, y],
            color: [255; 4],
            tex_coord: [u, v],
        })
        .collect(),
        indices: vec![0, 1, 2, 0, 2, 3],
    });
    let mesh = Arc::new(gpu::Mesh::new(device, cpu.clone())?);
    Ok((cpu, mesh))
}
/// Extent of the blur target one 2x downsample step below `extent`.
fn half_extent(extent: [u32; 2]) -> [u32; 2] {
    extent.map(|edge| edge / 2)
}
/// Extents of the first `count` downsampled blur targets below `extent`.
fn blur_level_extents(extent: [u32; 2], count: usize) -> impl Iterator<Item = [u32; 2]> {
    std::iter::successors(Some(half_extent(extent)), |&level| Some(half_extent(level))).take(count)
}
/// Number of 2x downsample steps a blur of `sigma` takes below `extent`
/// before it runs at a radius of at most `FULL_RES_SIGMA_LIMIT`.
fn blur_level_count(extent: [u32; 2], sigma: f32) -> usize {
    let mut count = 0;
    let mut scaled = sigma;
    let mut size = extent;
    while scaled > FULL_RES_SIGMA_LIMIT && count < MAX_BLUR_LEVELS {
        size = half_extent(size);
        if size[0] < MIN_BLUR_EDGE || size[1] < MIN_BLUR_EDGE {
            break;
        }
        count += 1;
        scaled *= 0.5;
    }
    count
}
fn max_blur_sigma(commands: &[UiCommand]) -> f32 {
    commands
        .iter()
        .filter_map(|command| match command {
            UiCommand::Composite { filters, .. } => filters
                .iter()
                .map(|UiFilter::Blur { sigma }| *sigma)
                .reduce(f32::max),
            _ => None,
        })
        .reduce(f32::max)
        .unwrap_or(0.0)
}
impl Target {
    fn new(
        state: Arc<gpu::State>,
        extent: [u32; 2],
        format: vk::Format,
        mesh: Arc<gpu::Mesh>,
        cpu: Arc<UiMesh>,
    ) -> Result<Self> {
        let image = NativeImage::self_managed(
            state.device.clone(),
            ImageInfo {
                format,
                ..ImageInfo::color(extent)
            },
        )?;
        let view = image.full_view()?;
        let texture = Arc::new(gpu::Texture::sampled(state, view.clone())?);
        Ok(Self {
            extent,
            view,
            draw: DrawResources {
                mesh,
                texture,
                draw: UiDraw {
                    mesh: cpu,
                    texture: None,
                    translation: [0.; 2],
                    transform: identity(),
                    scissor: None,
                },
                scissor: full_rect(extent),
                sigma: 0.,
                direction: [0.; 2],
                source_linear: true,
            },
        })
    }
}
fn full_rect(extent: [u32; 2]) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: extent[0],
            height: extent[1],
        },
    }
}
impl Composition {
    pub fn new(
        state: Arc<gpu::State>,
        context: &OverlayPrepareContext<'_>,
        commands: &[UiCommand],
    ) -> Result<Self> {
        if context.background.is_none() {
            return Err(invalid("layer composition requires a host background"));
        }
        let ids: Vec<_> = std::iter::once(0)
            .chain(commands.iter().filter_map(|c| {
                if let UiCommand::PushLayer { id, .. } = c {
                    Some(*id)
                } else {
                    None
                }
            }))
            .collect();
        let level_count = blur_level_count(context.extent, max_blur_sigma(commands));
        let mut bytes = u64::from(context.extent[0])
            .checked_mul(u64::from(context.extent[1]))
            .and_then(|pixels| pixels.checked_mul(4 * (ids.len() as u64 + 2) + 8))
            .ok_or_else(|| invalid("layer image size overflow"))?;
        for [bw, bh] in blur_level_extents(context.extent, level_count) {
            let level_bytes = u64::from(bw)
                .checked_mul(u64::from(bh))
                .and_then(|pixels| pixels.checked_mul(8))
                .ok_or_else(|| invalid("layer image size overflow"))?;
            bytes = bytes
                .checked_add(level_bytes)
                .ok_or_else(|| invalid("layer image size overflow"))?;
        }
        if bytes > MAX_INTERMEDIATE_BYTES {
            return Err(invalid(&format!(
                "layer images exceed {} MiB intermediate limit",
                MAX_INTERMEDIATE_BYTES >> 20
            )));
        }
        let (cpu, mesh) = quad_mesh(state.device.clone(), context.extent)?;
        let mut targets = HashMap::new();
        for id in ids {
            targets.insert(
                id,
                Target::new(
                    state.clone(),
                    context.extent,
                    context.format,
                    mesh.clone(),
                    cpu.clone(),
                )?,
            );
        }
        let scratch = [
            Target::new(
                state.clone(),
                context.extent,
                context.format,
                mesh.clone(),
                cpu.clone(),
            )?,
            Target::new(state.clone(), context.extent, context.format, mesh, cpu)?,
        ];
        let blur_levels = blur_level_extents(context.extent, level_count)
            .map(|level_extent| {
                let (level_cpu, level_mesh) = quad_mesh(state.device.clone(), level_extent)?;
                Ok([
                    Target::new(
                        state.clone(),
                        level_extent,
                        context.format,
                        level_mesh.clone(),
                        level_cpu.clone(),
                    )?,
                    Target::new(
                        state.clone(),
                        level_extent,
                        context.format,
                        level_mesh,
                        level_cpu,
                    )?,
                ])
            })
            .collect::<Result<_>>()?;
        let stencil_format = [
            vk::Format::S8_UINT,
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT_S8_UINT,
        ]
        .into_iter()
        .find(|format| {
            unsafe {
                state
                    .device
                    .instance
                    .raw
                    .get_physical_device_format_properties(state.device.physical, *format)
            }
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
        .ok_or_else(|| invalid("device has no UI stencil attachment format"))?;
        let stencil = NativeImage::self_managed(
            state.device.clone(),
            ImageInfo {
                format: stencil_format,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                ..ImageInfo::color(context.extent)
            },
        )?
        .full_view()?;
        let output = targets[&0].draw.clone();
        Ok(Self {
            state,
            targets,
            scratch,
            blur_levels,
            stencil,
            extent: context.extent,
            format: context.format,
            output,
        })
    }
    pub fn matches(&self, context: &OverlayPrepareContext<'_>, commands: &[UiCommand]) -> bool {
        self.extent == context.extent
            && self.format == context.format
            && self.blur_levels.len() >= blur_level_count(context.extent, max_blur_sigma(commands))
            && self.targets.len()
                == 1 + commands
                    .iter()
                    .filter(|c| matches!(c, UiCommand::PushLayer { .. }))
                    .count()
            && commands.iter().all(|c| match c {
                UiCommand::PushLayer { id, .. } => self.targets.contains_key(id),
                _ => true,
            })
    }
    /// Records the layers over the host's background and the overlays
    /// `behind` the interface; returns what those retain.
    pub fn record(
        &self,
        context: &OverlayPrepareContext<'_>,
        commands: &[UiCommand],
        draws: &[DrawResources],
        indices: &[Option<usize>],
        behind: &mut Behind<'_>,
    ) -> Result<BehindResources> {
        let d = &self.state.device.raw;
        let command = context.command_buffer;
        let extent = context.extent;
        let mut layouts = HashMap::new();
        // Every resource is allocated before the first command. A discarded
        // preparation owns no persistent image-layout assumptions.
        for target in self.targets.values().chain(self.scratch.iter()) {
            self.transition(
                command,
                target,
                &mut layouts,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            // The background pass clears and stores target 0 itself. Avoid a
            // second attachment write without a memory dependency between them.
            if target.view.handle == self.targets[&0].view.handle {
                continue;
            }
            unsafe {
                self.begin(command, target, extent, false, false);
                d.cmd_end_rendering(command);
            }
        }
        unsafe {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(self.stencil.image().info().aspect())
                .level_count(1)
                .layer_count(1);
            let image_barrier = [vk::ImageMemoryBarrier::default()
                .image(self.stencil.image().handle)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_access_mask(
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .subresource_range(range)];
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &image_barrier,
            );
        }
        let behind = context.background.as_ref().unwrap().record(
            context,
            self.targets[&0].view.handle,
            behind,
        )?;
        let mut stack = vec![0u32];
        let mut clip_enabled = false;
        let mut clip_depth = 0u32;
        for operation in commands {
            match operation {
                UiCommand::Draw(index) => {
                    if let Some(index) = indices[*index] {
                        let target = &self.targets[stack.last().unwrap()];
                        self.transition(
                            command,
                            target,
                            &mut layouts,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        unsafe {
                            self.begin(command, target, extent, true, true);
                            self.state.bind(command, extent);
                            self.clip_test(command, clip_enabled, clip_depth);
                            self.state
                                .draw(command, extent, context.format, &draws[index]);
                            d.cmd_end_rendering(command);
                        }
                    }
                }
                UiCommand::PushLayer { id, .. } => stack.push(*id),
                UiCommand::PopLayer => {
                    stack.pop();
                }
                UiCommand::EnableClip(enabled) => clip_enabled = *enabled,
                UiCommand::Clip { operation, draw } => {
                    let target = &self.targets[stack.last().unwrap()];
                    self.transition(
                        command,
                        target,
                        &mut layouts,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    unsafe {
                        self.begin(command, target, extent, true, true);
                        self.state.bind(command, extent);
                        let api = &self.state.device.shaders;
                        if *operation != UiClipOperation::Intersect {
                            let clear = if *operation == UiClipOperation::SetInverse {
                                1
                            } else {
                                0
                            };
                            d.cmd_clear_attachments(
                                command,
                                &[vk::ClearAttachment::default()
                                    .aspect_mask(vk::ImageAspectFlags::STENCIL)
                                    .clear_value(vk::ClearValue {
                                        depth_stencil: vk::ClearDepthStencilValue {
                                            depth: 1.,
                                            stencil: clear,
                                        },
                                    })],
                                &[vk::ClearRect::default()
                                    .rect(full_rect(extent))
                                    .layer_count(1)],
                            );
                            clip_depth = 1;
                        }
                        api.cmd_set_stencil_test_enable(command, true);
                        api.cmd_set_color_write_mask(
                            command,
                            0,
                            &[vk::ColorComponentFlags::empty()],
                        );
                        d.cmd_set_stencil_write_mask(
                            command,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            0xff,
                        );
                        d.cmd_set_stencil_compare_mask(
                            command,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            0xff,
                        );
                        let (compare, pass, reference) = match operation {
                            UiClipOperation::Set => {
                                (vk::CompareOp::ALWAYS, vk::StencilOp::REPLACE, 1)
                            }
                            UiClipOperation::SetInverse => {
                                (vk::CompareOp::ALWAYS, vk::StencilOp::ZERO, 0)
                            }
                            UiClipOperation::Intersect => (
                                vk::CompareOp::EQUAL,
                                vk::StencilOp::INCREMENT_AND_CLAMP,
                                clip_depth,
                            ),
                        };
                        api.cmd_set_stencil_op(
                            command,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            vk::StencilOp::KEEP,
                            pass,
                            vk::StencilOp::KEEP,
                            compare,
                        );
                        d.cmd_set_stencil_reference(
                            command,
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            reference,
                        );
                        if let Some(index) = indices[*draw] {
                            self.state
                                .draw(command, extent, context.format, &draws[index]);
                        }
                        if *operation == UiClipOperation::Intersect {
                            clip_depth += 1;
                        }
                        d.cmd_end_rendering(command);
                    }
                }
                UiCommand::Composite {
                    source,
                    destination,
                    blend,
                    filters,
                    scissor: rect,
                } => {
                    let Some(rect) = scissor(*rect, extent) else {
                        continue;
                    };
                    let source = &self.targets[source];
                    // Snapshot first, including self-composition. Sampling a color
                    // attachment while writing it would be a feedback hazard.
                    self.blit(
                        context,
                        source,
                        &self.scratch[0],
                        None,
                        [0.; 2],
                        false,
                        0,
                        &mut layouts,
                        full_rect(extent),
                        UiBlendMode::Replace,
                    );
                    for filter in filters {
                        let UiFilter::Blur { sigma } = *filter;
                        if sigma > 0. {
                            self.apply_blur(context, sigma, &mut layouts);
                        }
                    }
                    self.blit(
                        context,
                        &self.scratch[0],
                        &self.targets[destination],
                        None,
                        [0.; 2],
                        clip_enabled,
                        clip_depth,
                        &mut layouts,
                        rect,
                        *blend,
                    );
                }
            }
        }
        self.transition(
            command,
            &self.targets[&0],
            &mut layouts,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        Ok(behind)
    }
    fn transition(
        &self,
        command: vk::CommandBuffer,
        target: &Target,
        layouts: &mut HashMap<vk::Image, vk::ImageLayout>,
        layout: vk::ImageLayout,
    ) {
        let old = layouts
            .insert(target.view.image().handle, layout)
            .unwrap_or(vk::ImageLayout::UNDEFINED);
        // Include repeated attachment accesses and sampling from previous passes.
        unsafe {
            barrier(
                &self.state.device.raw,
                command,
                target.view.image().handle,
                old,
                layout,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                if old == vk::ImageLayout::UNDEFINED {
                    vk::AccessFlags::empty()
                } else {
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE
                },
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            );
        }
    }
    unsafe fn begin(
        &self,
        command: vk::CommandBuffer,
        target: &Target,
        extent: [u32; 2],
        load: bool,
        stencil: bool,
    ) {
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(target.view.handle)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(if load {
                vk::AttachmentLoadOp::LOAD
            } else {
                vk::AttachmentLoadOp::CLEAR
            })
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.; 4] },
            })];
        let stencil_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.stencil.handle)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let mut rendering = vk::RenderingInfo::default()
            .render_area(full_rect(extent))
            .layer_count(1)
            .color_attachments(&attachment);
        if stencil {
            rendering = rendering.stencil_attachment(&stencil_attachment);
        }
        unsafe {
            if stencil {
                let memory = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    )];
                self.state.device.raw.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::DependencyFlags::empty(),
                    &memory,
                    &[],
                    &[],
                );
            }
            self.state
                .device
                .raw
                .cmd_begin_rendering(command, &rendering);
        }
    }
    unsafe fn clip_test(&self, command: vk::CommandBuffer, enabled: bool, reference: u32) {
        unsafe {
            let api = &self.state.device.shaders;
            api.cmd_set_stencil_test_enable(command, enabled);
            api.cmd_set_stencil_op(
                command,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::CompareOp::EQUAL,
            );
            self.state.device.raw.cmd_set_stencil_reference(
                command,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                reference,
            );
            self.state.device.raw.cmd_set_stencil_compare_mask(
                command,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                0xff,
            );
            self.state.device.raw.cmd_set_stencil_write_mask(
                command,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                0,
            );
        }
    }
    fn blur_pair(
        &self,
        context: &OverlayPrepareContext<'_>,
        pair: &[Target; 2],
        sigma: [f32; 2],
        layouts: &mut HashMap<vk::Image, vk::ImageLayout>,
    ) {
        let rect = full_rect(pair[0].extent);
        self.blit(
            context,
            &pair[0],
            &pair[1],
            Some(sigma[0]),
            [1., 0.],
            false,
            0,
            layouts,
            rect,
            UiBlendMode::Replace,
        );
        self.blit(
            context,
            &pair[1],
            &pair[0],
            Some(sigma[1]),
            [0., 1.],
            false,
            0,
            layouts,
            rect,
            UiBlendMode::Replace,
        );
    }
    fn apply_blur(
        &self,
        context: &OverlayPrepareContext<'_>,
        sigma: f32,
        layouts: &mut HashMap<vk::Image, vk::ImageLayout>,
    ) {
        let extent = context.extent;
        let levels = blur_level_count(extent, sigma);
        if levels == 0 {
            self.blur_pair(context, &self.scratch, [sigma, sigma], layouts);
            return;
        }
        // Downsample in 2x steps so large radii run at a bounded tap count.
        let mut current = &self.scratch[0];
        for level in &self.blur_levels[..levels] {
            self.blit(
                context,
                current,
                &level[0],
                None,
                [0.; 2],
                false,
                0,
                layouts,
                full_rect(level[0].extent),
                UiBlendMode::Replace,
            );
            current = &level[0];
        }
        let pair = &self.blur_levels[levels - 1];
        let level_extent = pair[0].extent;
        let scaled = [
            sigma * (level_extent[0] as f32 / extent[0] as f32),
            sigma * (level_extent[1] as f32 / extent[1] as f32),
        ];
        self.blur_pair(context, pair, scaled, layouts);
        self.blit(
            context,
            &pair[0],
            &self.scratch[0],
            None,
            [0.; 2],
            false,
            0,
            layouts,
            full_rect(extent),
            UiBlendMode::Replace,
        );
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "layer recording combines source and destination targets with blur, clip and blend state"
    )]
    fn blit(
        &self,
        context: &OverlayPrepareContext<'_>,
        source: &Target,
        destination: &Target,
        sigma: Option<f32>,
        direction: [f32; 2],
        clip: bool,
        depth: u32,
        layouts: &mut HashMap<vk::Image, vk::ImageLayout>,
        rect: vk::Rect2D,
        blend: UiBlendMode,
    ) {
        let command = context.command_buffer;
        self.transition(
            command,
            source,
            layouts,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.transition(
            command,
            destination,
            layouts,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let dst_extent = destination.extent;
        let full = full_rect(dst_extent);
        let load = blend == UiBlendMode::Blend || clip || rect != full;
        let mut draw = destination.draw.clone();
        draw.texture = source.draw.texture.clone();
        draw.sigma = sigma.unwrap_or(0.);
        draw.direction = direction;
        draw.scissor = rect;
        // SAFETY: `command` is recording outside a rendering scope, `source` is in
        // SHADER_READ_ONLY_OPTIMAL, `destination` is in COLOR_ATTACHMENT_OPTIMAL,
        // and `clip` is only true when `dst_extent` matches the full-resolution stencil.
        unsafe {
            self.begin(command, destination, dst_extent, load, clip);
            self.state.bind(command, dst_extent);
            self.clip_test(command, clip, depth);
            self.state.device.shaders.cmd_set_color_blend_enable(
                command,
                0,
                &[u32::from(blend == UiBlendMode::Blend)],
            );
            self.state.draw(command, dst_extent, context.format, &draw);
            self.state.device.raw.cmd_end_rendering(command);
        }
    }
}
