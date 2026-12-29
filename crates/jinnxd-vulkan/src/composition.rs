use crate::{
    Device, Error, Result,
    graphics::ImageView,
    overlay_stack::{Behind, BehindResources, record_behind, replace_background},
};
use ash::vk;
use std::{io::Cursor, sync::Arc};

/// Display proportions, independent of the source crop's pixel dimensions.
#[derive(Clone, Copy, Debug, Default)]
pub enum Aspect {
    #[default]
    Source,
    Ratio {
        width: u32,
        height: u32,
    },
    Stretch,
    /// Presentation proportions, including queued host policy.
    Proportions {
        width: f32,
        height: f32,
    },
}

/// A validated crop of a retained native view. The shared queue orders preceding
/// writes before presentation; the current frame also survives paused redraw.
#[derive(Clone)]
pub struct Frame {
    pub(crate) view: Arc<ImageView>,
    pub(crate) extent: [u32; 2],
    pub(crate) crop: [u32; 4],
    pub(crate) flip: [bool; 2],
    pub(crate) aspect: Aspect,
    pub(crate) linear: bool,
}
impl Frame {
    pub fn new(view: Arc<ImageView>, crop: [u32; 4], flip: [bool; 2]) -> Result<Self> {
        let extent = [view.extent()[0], view.extent()[1]];
        if view.kind != vk::ImageViewType::TYPE_2D
            || view.range.aspect_mask != vk::ImageAspectFlags::COLOR
            || view.range.level_count != 1
            || view.range.layer_count != 1
            || !view.identity_components()
            || view.image().info().samples != vk::SampleCountFlags::TYPE_1
            || !view.usage().contains(vk::ImageUsageFlags::SAMPLED)
            || view.integer_color()
        {
            return Err(Error::Message(
                "frame requires identity components and a sampled noninteger color 2D view of one mip and layer".into(),
            ));
        }
        if crop[2] == 0
            || crop[3] == 0
            || crop[0].checked_add(crop[2]).is_none_or(|v| v > extent[0])
            || crop[1].checked_add(crop[3]).is_none_or(|v| v > extent[1])
        {
            return Err(Error::Message("frame crop is outside its image".into()));
        }
        Ok(Self {
            view,
            extent,
            crop,
            flip,
            aspect: Aspect::Source,
            linear: false,
        })
    }
    pub fn full(view: Arc<ImageView>) -> Result<Self> {
        let [w, h, _] = view.extent();
        Self::new(view, [0, 0, w, h], [false, false])
    }
    pub fn with_aspect(mut self, aspect: Aspect) -> Result<Self> {
        if matches!(
            aspect,
            Aspect::Ratio { width: 0, .. } | Aspect::Ratio { height: 0, .. }
        ) {
            return Err(Error::Message(
                "display aspect dimensions must be positive".into(),
            ));
        }
        if let Aspect::Proportions { width, height } = aspect
            && (!width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0)
        {
            return Err(Error::Message("invalid display proportions".into()));
        }
        self.aspect = aspect;
        Ok(self)
    }
    fn uv(&self) -> [f32; 4] {
        let [x, y, w, h] = self.crop;
        let mut p = [
            x as f32 / self.extent[0] as f32,
            y as f32 / self.extent[1] as f32,
            w as f32 / self.extent[0] as f32,
            h as f32 / self.extent[1] as f32,
        ];
        for i in 0..2 {
            if self.flip[i] {
                p[i] += p[i + 2];
                p[i + 2] = -p[i + 2];
            }
        }
        p
    }
    pub(crate) fn destination_bounds(&self, extent: [u32; 2]) -> ([u32; 4], [u32; 2]) {
        let (aspect_x, aspect_y) = match self.aspect {
            Aspect::Source => (self.crop[2] as f32, self.crop[3] as f32),
            Aspect::Ratio { width, height } => (width as f32, height as f32),
            Aspect::Proportions { width, height } => (width, height),
            Aspect::Stretch => (extent[0] as f32, extent[1] as f32),
        };
        let ratio_x = (extent[1] as f32 * aspect_x / (extent[0] as f32 * aspect_y)).min(1.0);
        let ratio_y = (extent[0] as f32 * aspect_y / (extent[1] as f32 * aspect_x)).min(1.0);
        let width = (extent[0] as f32 * ratio_x) as u32;
        let height = (extent[1] as f32 * ratio_y) as u32;
        // Integer padding and endpoint differences leave an
        // extra pixel when the remaining padding is odd.
        let pad = [(extent[0] - width) / 2, (extent[1] - height) / 2];
        (
            [pad[0], pad[1], extent[0] - pad[0], extent[1] - pad[1]],
            [width, height],
        )
    }
}

/// The game image's size as presentation draws it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GamePicture {
    /// The frame's crop in pixels: the game's output resolution, with the
    /// resolution scale applied.
    pub source: [u32; 2],
    /// The pixels of the target the image covers once fitted to the aspect
    /// ratio; a scaling filter draws to the same size.
    pub shown: [u32; 2],
}

/// The rows at the top of a target `height` rows tall that the game image
/// fits in when a band of `share` of the height at the bottom, rounded to
/// the nearest row, is left to an overlay. A target too short for the band
/// gives the game every row.
pub fn game_rows(height: u32, share: f32) -> u32 {
    let reserved = (height as f32 * share).round() as u32;
    height
        .checked_sub(reserved)
        .filter(|&rows| rows > 0)
        .unwrap_or(height)
}

/// Resources returned by a hook are retained until this frame's GPU fence signals.
pub type OverlayResources = Arc<dyn OverlayRetained>;

/// What an overlay's recording retains until the GPU finishes it.
pub trait OverlayRetained: Send + Sync {
    /// The host submitted the command buffer this recording went into. A
    /// host may discard a recording instead, and then never calls this.
    fn submitted(&self) {}
}
pub trait Overlay: Send {
    /// Record transfers and barriers before dynamic rendering in the host command
    /// buffer. Do not submit, end the command buffer or retain borrowed references.
    fn prepare(&mut self, _context: OverlayPrepareContext<'_>) -> Result<()> {
        Ok(())
    }
    fn replaces_background(&self) -> bool {
        false
    }
    fn record(&mut self, context: OverlayContext<'_>) -> Result<Option<OverlayResources>>;
}

/// Preparation runs outside rendering, on the same command buffer as `record`.
/// Resources referenced here must also be retained by the result of `record`.
#[derive(Clone, Copy)]
pub struct OverlayBackground<'a> {
    compositor: &'a Compositor,
    frame: &'a Frame,
}
impl OverlayBackground<'_> {
    /// Compose the retained guest frame with the same crop, flip, aspect and sampler
    /// as final presentation, and the prepared overlays `behind` the caller's own over it.
    /// The caller owns target layout and resource retirement; `context` is its preparation.
    pub(crate) fn record(
        &self,
        context: &OverlayPrepareContext<'_>,
        view: vk::ImageView,
        behind: &mut Behind<'_>,
    ) -> Result<BehindResources> {
        let [width, height] = context.extent;
        self.compositor.begin_background(
            context.command_buffer,
            view,
            vk::Extent2D { width, height },
            context.frame_slot,
            self.frame,
            !replace_background(behind),
        );
        let resources = record_behind(
            behind,
            OverlayContext {
                device: context.device,
                command_buffer: context.command_buffer,
                format: context.format,
                extent: context.extent,
                frame_slot: context.frame_slot,
                generation: context.generation,
                compositor: self.compositor,
            },
        );
        unsafe {
            self.compositor
                .device
                .raw
                .cmd_end_rendering(context.command_buffer);
        }
        resources
    }
    pub(crate) fn frame(&self) -> Frame {
        self.frame.clone()
    }
}
#[derive(Clone, Copy)]
pub struct OverlayPrepareContext<'a> {
    pub device: &'a Device,
    pub command_buffer: vk::CommandBuffer,
    pub format: vk::Format,
    pub extent: [u32; 2],
    pub frame_slot: usize,
    pub generation: u64,
    pub background: Option<OverlayBackground<'a>>,
}

/// The host owns active dynamic rendering, final layout and submission. The hook
/// must use shader objects and dynamic state, must not end rendering, and must
/// not retain borrowed target references after returning.
#[derive(Clone, Copy)]
pub struct OverlayContext<'a> {
    pub device: &'a Device,
    pub command_buffer: vk::CommandBuffer,
    pub format: vk::Format,
    pub extent: [u32; 2],
    pub frame_slot: usize,
    pub generation: u64,
    compositor: &'a Compositor,
}
impl OverlayContext<'_> {
    /// Record a diagnostic rectangle in physical framebuffer coordinates.
    pub fn solid_rect(&self, rect: [u32; 4], rgba: [f32; 4]) -> Result<()> {
        if rect[2] == 0
            || rect[3] == 0
            || rect[0]
                .checked_add(rect[2])
                .is_none_or(|v| v > self.extent[0])
            || rect[1]
                .checked_add(rect[3])
                .is_none_or(|v| v > self.extent[1])
            || !rgba
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        {
            return Err(Error::Message("invalid overlay rectangle/color".into()));
        }
        // SAFETY: Compositor constructs this context during active rendering on
        // its device under the recording lock. Its shader objects/layout remain
        // owned through submission; the fragment range accepts these 16 bytes.
        // Rectangle validation keeps viewport and scissor inside the attachment.
        unsafe {
            let d = &self.device.raw;
            self.compositor
                .bind(self.command_buffer, self.compositor.overlay, true);
            set_viewport(
                self.device,
                self.command_buffer,
                rect.map(|v| v as f32),
                self.extent,
            );
            d.cmd_push_constants(
                self.command_buffer,
                self.compositor.layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                floats(&rgba),
            );
            d.cmd_draw(self.command_buffer, 3, 1, 0, 0);
        }
        Ok(())
    }
}

pub(crate) struct Compositor {
    device: Arc<Device>,
    layout: vk::PipelineLayout,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptors: Vec<vk::DescriptorSet>,
    sampler: vk::Sampler,
    linear_sampler: vk::Sampler,
    vertex: vk::ShaderEXT,
    image: vk::ShaderEXT,
    overlay: vk::ShaderEXT,
    /// The share of the target's height at its bottom that the game image
    /// leaves to the overlay.
    bottom_share: f32,
}
impl Compositor {
    pub fn new(device: Arc<Device>) -> Result<Self> {
        let mut c = Self {
            device,
            layout: vk::PipelineLayout::null(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptors: vec![],
            sampler: vk::Sampler::null(),
            linear_sampler: vk::Sampler::null(),
            vertex: vk::ShaderEXT::null(),
            image: vk::ShaderEXT::null(),
            overlay: vk::ShaderEXT::null(),
            bottom_share: 0.0,
        };
        unsafe {
            let d = &c.device.raw;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            c.descriptor_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [c.descriptor_layout];
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(16)];
            c.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(2)];
            c.descriptor_pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&sizes)
                    .max_sets(2),
                None,
            )?;
            c.descriptors = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(c.descriptor_pool)
                    .set_layouts(&[c.descriptor_layout; 2]),
            )?;
            c.sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            c.linear_sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
        }
        c.vertex = c.shader(
            include_bytes!("../shaders/fullscreen.vert.spv"),
            vk::ShaderStageFlags::VERTEX,
        )?;
        c.image = c.shader(
            include_bytes!("../shaders/image.frag.spv"),
            vk::ShaderStageFlags::FRAGMENT,
        )?;
        c.overlay = c.shader(
            include_bytes!("../shaders/overlay.frag.spv"),
            vk::ShaderStageFlags::FRAGMENT,
        )?;
        Ok(c)
    }
    fn shader(&self, bytes: &[u8], stage: vk::ShaderStageFlags) -> Result<vk::ShaderEXT> {
        let words = ash::util::read_spv(&mut Cursor::new(bytes))
            .map_err(|e| Error::Message(e.to_string()))?;
        let code = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) };
        let layouts = [self.descriptor_layout];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .size(16)];
        let info = vk::ShaderCreateInfoEXT::default()
            .stage(stage)
            .next_stage(if stage == vk::ShaderStageFlags::VERTEX {
                vk::ShaderStageFlags::FRAGMENT
            } else {
                vk::ShaderStageFlags::empty()
            })
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(code)
            .name(c"main")
            .set_layouts(&layouts)
            .push_constant_ranges(&push);
        #[cfg(feature = "fault-injection")]
        crate::fault::compositor_shader_creation();
        match unsafe { self.device.shaders.create_shaders(&[info], None) } {
            Ok(shaders) => Ok(shaders[0]),
            Err((shaders, error)) => {
                for shader in shaders.into_iter().filter(|s| *s != vk::ShaderEXT::null()) {
                    unsafe {
                        self.device.shaders.destroy_shader(shader, None);
                    }
                }
                Err(error.into())
            }
        }
    }
    unsafe fn bind(&self, command: vk::CommandBuffer, fragment: vk::ShaderEXT, blend: bool) {
        let api = &self.device.shaders;
        unsafe {
            self.device.bind_graphics_shaders(
                command,
                &[
                    (vk::ShaderStageFlags::VERTEX, self.vertex),
                    (vk::ShaderStageFlags::FRAGMENT, fragment),
                ],
            );
            self.device.set_internal_draw_state(command);
            api.cmd_set_vertex_input(command, &[], &[]);
            api.cmd_set_color_blend_enable(command, 0, &[u32::from(blend)]);
            api.cmd_set_color_blend_equation(
                command,
                0,
                &[vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                    .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD)],
            );
            api.cmd_set_color_write_mask(command, 0, &[vk::ColorComponentFlags::RGBA]);
        }
    }
    pub(crate) fn set_bottom_share(&mut self, share: f32) {
        self.bottom_share = share;
    }
    /// The part of a target of `extent` the game image fits in: all of it
    /// above the bottom band.
    pub(crate) fn game_area(&self, [width, height]: [u32; 2]) -> [u32; 2] {
        [width, game_rows(height, self.bottom_share)]
    }
    /// How `frame` is drawn on a target of `extent` pixels.
    pub(crate) fn game_picture(&self, frame: &Frame, extent: [u32; 2]) -> GamePicture {
        let (_, shown) = frame.destination_bounds(self.game_area(extent));
        GamePicture {
            source: [frame.crop[2], frame.crop[3]],
            shown,
        }
    }
    fn begin_background(
        &self,
        command: vk::CommandBuffer,
        view: vk::ImageView,
        extent: vk::Extent2D,
        slot: usize,
        frame: &Frame,
        draw_background: bool,
    ) {
        let d = &self.device.raw;
        let image = [vk::DescriptorImageInfo::default()
            .sampler(if frame.linear {
                self.linear_sampler
            } else {
                self.sampler
            })
            .image_view(frame.view.handle)
            .image_layout(vk::ImageLayout::GENERAL)];
        let ([left, top, right, bottom], _) =
            frame.destination_bounds(self.game_area([extent.width, extent.height]));
        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        }];
        unsafe {
            if draw_background {
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(self.descriptors[slot])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&image)],
                    &[],
                );
            }
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear[0])];
            d.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent,
                    })
                    .layer_count(1)
                    .color_attachments(&attachments),
            );
            if draw_background {
                self.bind(command, self.image, false);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.layout,
                    0,
                    &[self.descriptors[slot]],
                    &[],
                );
                set_viewport(
                    &self.device,
                    command,
                    [
                        left as f32,
                        top as f32,
                        (right - left).max(1) as f32,
                        (bottom - top).max(1) as f32,
                    ],
                    [extent.width, extent.height],
                );
                d.cmd_push_constants(
                    command,
                    self.layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    floats(&frame.uv()),
                );
                d.cmd_draw(command, 3, 1, 0, 0);
            }
        }
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "composition records a frame into a native target with its retirement slot and overlay generation"
    )]
    pub fn record(
        &self,
        command: vk::CommandBuffer,
        view: vk::ImageView,
        format: vk::Format,
        extent: vk::Extent2D,
        slot: usize,
        generation: u64,
        frame: &Frame,
        mut overlay: Option<&mut dyn Overlay>,
    ) -> Result<Option<OverlayResources>> {
        if let Some(overlay) = overlay.as_mut() {
            overlay.prepare(OverlayPrepareContext {
                device: &self.device,
                command_buffer: command,
                format,
                extent: [extent.width, extent.height],
                frame_slot: slot,
                generation,
                background: Some(OverlayBackground {
                    compositor: self,
                    frame,
                }),
            })?;
        }
        self.begin_background(
            command,
            view,
            extent,
            slot,
            frame,
            !overlay
                .as_ref()
                .is_some_and(|overlay| overlay.replaces_background()),
        );
        let result = if let Some(overlay) = overlay {
            overlay.record(OverlayContext {
                device: &self.device,
                command_buffer: command,
                format,
                extent: [extent.width, extent.height],
                frame_slot: slot,
                generation,
                compositor: self,
            })
        } else {
            Ok(None)
        };
        unsafe {
            self.device.raw.cmd_end_rendering(command);
        }
        result
    }
}
impl Drop for Compositor {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device.raw;
            for shader in [self.vertex, self.image, self.overlay]
                .into_iter()
                .filter(|s| *s != vk::ShaderEXT::null())
            {
                self.device.shaders.destroy_shader(shader, None);
            }
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_sampler(self.linear_sampler, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}
fn floats(values: &[f32; 4]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), 16) }
}
unsafe fn set_viewport(
    device: &Device,
    command: vk::CommandBuffer,
    rect: [f32; 4],
    extent: [u32; 2],
) {
    unsafe {
        device.shaders.cmd_set_viewport_with_count(
            command,
            &[vk::Viewport {
                x: rect[0],
                y: rect[1],
                width: rect[2],
                height: rect[3],
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        device.shaders.cmd_set_scissor_with_count(
            command,
            &[vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            }],
        );
    }
}
