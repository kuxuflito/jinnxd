use super::*;
use crate::{
    graphics::{ImageInfo, ImageView, NativeImage},
    resources::{Buffer, color_layers},
};
use std::{
    io::Cursor,
    sync::atomic::{AtomicBool, Ordering},
};

pub(super) fn srgb_target(format: vk::Format) -> Result<bool> {
    match format {
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB => Ok(true),
        vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM => Ok(false),
        _ => Err(Error::Unsupported(
            "UI requires RGBA8/BGRA8 sRGB or UNORM attachment",
        )),
    }
}

pub(super) struct Mesh {
    pub source: Arc<UiMesh>,
    vertices: Buffer,
    indices: Buffer,
}
impl Mesh {
    pub fn new(device: Arc<Device>, source: Arc<UiMesh>) -> Result<Self> {
        let vertices = Buffer::new(
            device.clone(),
            (source.vertices.len() * size_of::<UiVertex>()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let indices = Buffer::new(
            device,
            (source.indices.len() * 4) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        // repr(C) UiVertex has no padding; both types contain initialized bytes.
        unsafe {
            vertices.write(std::slice::from_raw_parts(
                source.vertices.as_ptr().cast(),
                source.vertices.len() * size_of::<UiVertex>(),
            ))?;
            indices.write(std::slice::from_raw_parts(
                source.indices.as_ptr().cast(),
                source.indices.len() * 4,
            ))?;
        }
        Ok(Self {
            source,
            vertices,
            indices,
        })
    }
}

pub(super) struct Texture {
    state: Arc<State>,
    _source: Option<Arc<UiTexture>>,
    view: Arc<ImageView>,
    staging: Option<Buffer>,
    /// A submitted command buffer holds the upload of the source's pixels,
    /// or the texture has no source to upload. Atomic only because the host
    /// reports the submission through shared frame resources; the renderer's
    /// thread both reads and sets it.
    uploaded: AtomicBool,
    pool: vk::DescriptorPool,
    pub descriptor: vk::DescriptorSet,
}
fn mip_barrier(
    image: vk::Image,
    base_mip_level: u32,
    level_count: u32,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(base_mip_level)
        .level_count(level_count)
        .layer_count(1);
    vk::ImageMemoryBarrier::default()
        .image(image)
        .subresource_range(range)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
}

impl Texture {
    pub fn new(state: Arc<State>, source: Arc<UiTexture>) -> Result<Self> {
        // A full mip chain down to 1x1. Vulkan requires `R8G8B8A8_UNORM` with
        // optimal tiling to support linearly filtered blits, so `upload` can
        // always generate it.
        let mip_levels = source.width.max(source.height).max(1).ilog2() + 1;
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        if mip_levels > 1 {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let image = NativeImage::self_managed(
            state.device.clone(),
            ImageInfo {
                format: vk::Format::R8G8B8A8_UNORM,
                mip_levels,
                usage,
                ..ImageInfo::color([source.width, source.height])
            },
        )?;
        let view = image.full_view()?;
        let staging = Buffer::new(
            state.device.clone(),
            source.rgba.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.write(&source.rgba)?;
        Self::allocate(state, view, Some(source), Some(staging))
    }
    pub fn sampled(state: Arc<State>, view: Arc<ImageView>) -> Result<Self> {
        Self::allocate(state, view, None, None)
    }
    fn allocate(
        state: Arc<State>,
        view: Arc<ImageView>,
        source: Option<Arc<UiTexture>>,
        staging: Option<Buffer>,
    ) -> Result<Self> {
        let mut texture = Self {
            state,
            uploaded: AtomicBool::new(source.is_none()),
            _source: source,
            view,
            staging,
            pool: vk::DescriptorPool::null(),
            descriptor: vk::DescriptorSet::null(),
        };
        unsafe {
            let d = &texture.state.device.raw;
            texture.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        descriptor_count: 1,
                    }]),
                None,
            )?;
            texture.descriptor = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(texture.pool)
                    .set_layouts(&[texture.state.descriptor_layout]),
            )?[0];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(texture.descriptor)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&[vk::DescriptorImageInfo::default()
                        .sampler(texture.state.sampler)
                        .image_view(texture.view.handle)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)])],
                &[],
            );
        }
        Ok(texture)
    }
    /// Whether a recording still needs to upload the source's pixels.
    pub(super) fn needs_upload(&self) -> bool {
        !self.uploaded.load(Ordering::Relaxed)
    }
    /// Records that a submitted command buffer uploads the pixels; later
    /// submissions on the same queue read them after its barrier.
    pub(super) fn mark_uploaded(&self) {
        self.uploaded.store(true, Ordering::Relaxed);
    }
    /// Uploads staged RGBA8 pixels into mip 0 and generates any remaining mip
    /// levels, leaving every level in `SHADER_READ_ONLY_OPTIMAL`.
    ///
    /// # Safety
    /// `command` is a recording command buffer on `self.state.device` outside
    /// any rendering scope, and the texture stays alive until execution completes.
    pub unsafe fn upload(&self, command: vk::CommandBuffer) {
        let (Some(source), Some(staging)) = (&self._source, &self.staging) else {
            return;
        };
        let d = &self.state.device.raw;
        let image = self.view.image().handle;
        let mip_levels = self.view.image().info().mip_levels;
        // Until a submission confirms the upload, each recording uploads
        // again, so a host may discard any of them. Order against earlier
        // frames using the same texture.
        let to_dst = [mip_barrier(
            image,
            0,
            mip_levels,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
        )];
        // SAFETY: the caller's contract; `staging` matches `source` dimensions.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
            d.cmd_copy_buffer_to_image(
                command,
                staging.handle,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(color_layers())
                    .image_extent(vk::Extent3D {
                        width: source.width,
                        height: source.height,
                        depth: 1,
                    })],
            );
            self.generate_mipmaps(command, source.width, source.height);
        }
    }
    /// Blits mip `level - 1` into mip `level` across `1..mip_levels` and transitions
    /// all levels to `SHADER_READ_ONLY_OPTIMAL`.
    ///
    /// # Safety
    /// `upload`'s contract, with every mip level in `TRANSFER_DST_OPTIMAL` and
    /// mip 0 written by the transfer stage.
    unsafe fn generate_mipmaps(&self, command: vk::CommandBuffer, width: u32, height: u32) {
        let d = &self.state.device.raw;
        let image = self.view.image().handle;
        let mip_levels = self.view.image().info().mip_levels;
        let mut mip_width = width as i32;
        let mut mip_height = height as i32;
        for level in 1..mip_levels {
            let to_src = [mip_barrier(
                image,
                level - 1,
                1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            )];
            let next_width = (mip_width / 2).max(1);
            let next_height = (mip_height / 2).max(1);
            let blit = vk::ImageBlit::default()
                .src_subresource(color_layers().mip_level(level - 1))
                .src_offsets([
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: mip_width,
                        y: mip_height,
                        z: 1,
                    },
                ])
                .dst_subresource(color_layers().mip_level(level))
                .dst_offsets([
                    vk::Offset3D::default(),
                    vk::Offset3D {
                        x: next_width,
                        y: next_height,
                        z: 1,
                    },
                ]);
            // SAFETY: `R8G8B8A8_UNORM` is required to support linearly filtered blits;
            // `level - 1` is `TRANSFER_SRC_OPTIMAL` and `level` is `TRANSFER_DST_OPTIMAL`.
            unsafe {
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_src,
                );
                d.cmd_blit_image(
                    command,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    vk::Filter::LINEAR,
                );
            }
            mip_width = next_width;
            mip_height = next_height;
        }
        let barriers = [
            mip_barrier(
                image,
                0,
                mip_levels - 1,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::SHADER_READ,
            ),
            mip_barrier(
                image,
                mip_levels - 1,
                1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            ),
        ];
        // A single-level image has no blit source levels to transition.
        let to_read = if mip_levels == 1 {
            &barriers[1..]
        } else {
            &barriers[..]
        };
        // SAFETY: levels `0..mip_levels - 1` are `TRANSFER_SRC_OPTIMAL` and the last is `TRANSFER_DST_OPTIMAL`.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                to_read,
            );
        }
    }
}
impl Drop for Texture {
    fn drop(&mut self) {
        unsafe {
            self.state
                .device
                .raw
                .destroy_descriptor_pool(self.pool, None);
        }
    }
}

pub(super) struct State {
    pub device: Arc<Device>,
    layout: vk::PipelineLayout,
    pub descriptor_layout: vk::DescriptorSetLayout,
    sampler: vk::Sampler,
    vertex: vk::ShaderEXT,
    fragment: vk::ShaderEXT,
}
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);
impl State {
    pub fn new(device: Arc<Device>) -> Result<Self> {
        let mut state = Self {
            device,
            layout: vk::PipelineLayout::null(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            sampler: vk::Sampler::null(),
            vertex: vk::ShaderEXT::null(),
            fragment: vk::ShaderEXT::null(),
        };
        unsafe {
            let d = &state.device.raw;
            state.descriptor_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                ]),
                None,
            )?;
            state.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[state.descriptor_layout])
                    .push_constant_ranges(&[push_range()]),
                None,
            )?;
            state.sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .max_lod(vk::LOD_CLAMP_NONE)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
        }
        state.vertex = state.shader(
            include_bytes!("../../shaders/ui/ui.vert.spv"),
            vk::ShaderStageFlags::VERTEX,
        )?;
        state.fragment = state.shader(
            include_bytes!("../../shaders/ui/ui.frag.spv"),
            vk::ShaderStageFlags::FRAGMENT,
        )?;
        Ok(state)
    }
    fn shader(&self, bytes: &[u8], stage: vk::ShaderStageFlags) -> Result<vk::ShaderEXT> {
        let words =
            ash::util::read_spv(&mut Cursor::new(bytes)).map_err(|e| invalid(&e.to_string()))?;
        let code = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) };
        let layouts = [self.descriptor_layout];
        let ranges = [push_range()];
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
            .push_constant_ranges(&ranges);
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
    pub unsafe fn bind(&self, command: vk::CommandBuffer, extent: [u32; 2]) {
        let api = &self.device.shaders;
        unsafe {
            self.device.bind_graphics_shaders(
                command,
                &[
                    (vk::ShaderStageFlags::VERTEX, self.vertex),
                    (vk::ShaderStageFlags::FRAGMENT, self.fragment),
                ],
            );
            self.device.set_internal_draw_state(command);
            api.cmd_set_vertex_input(
                command,
                &[vk::VertexInputBindingDescription2EXT::default()
                    .binding(0)
                    .stride(size_of::<UiVertex>() as u32)
                    .input_rate(vk::VertexInputRate::VERTEX)
                    .divisor(1)],
                &[
                    vk::VertexInputAttributeDescription2EXT::default()
                        .location(0)
                        .binding(0)
                        .format(vk::Format::R32G32_SFLOAT)
                        .offset(0),
                    vk::VertexInputAttributeDescription2EXT::default()
                        .location(1)
                        .binding(0)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .offset(8),
                    vk::VertexInputAttributeDescription2EXT::default()
                        .location(2)
                        .binding(0)
                        .format(vk::Format::R32G32_SFLOAT)
                        .offset(12),
                ],
            );
            api.cmd_set_color_blend_enable(command, 0, &[vk::TRUE]);
            api.cmd_set_color_blend_equation(
                command,
                0,
                &[vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(vk::BlendFactor::ONE)
                    .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                    .alpha_blend_op(vk::BlendOp::ADD)],
            );
            api.cmd_set_color_write_mask(command, 0, &[vk::ColorComponentFlags::RGBA]);
            api.cmd_set_viewport_with_count(
                command,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent[0] as f32,
                    height: extent[1] as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
        }
    }
    pub unsafe fn draw(
        &self,
        command: vk::CommandBuffer,
        extent: [u32; 2],
        format: vk::Format,
        draw: &DrawResources,
    ) {
        let mut push = [0.0f32; 28];
        push[..16].copy_from_slice(&draw.draw.transform);
        push[16..18].copy_from_slice(&draw.draw.translation);
        push[18] = extent[0] as f32;
        push[19] = extent[1] as f32;
        push[20] = if srgb_target(format).unwrap() {
            1.0
        } else {
            0.0
        };
        push[21] = draw.sigma;
        push[22..24].copy_from_slice(&draw.direction);
        push[24] = if draw.source_linear { 1. } else { 0. };
        unsafe {
            self.device
                .shaders
                .cmd_set_scissor_with_count(command, &[draw.scissor]);
            let d = &self.device.raw;
            d.cmd_bind_vertex_buffers(command, 0, &[draw.mesh.vertices.handle], &[0]);
            d.cmd_bind_index_buffer(command, draw.mesh.indices.handle, 0, vk::IndexType::UINT32);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[draw.texture.descriptor],
                &[],
            );
            d.cmd_push_constants(
                command,
                self.layout,
                STAGES,
                0,
                std::slice::from_raw_parts(push.as_ptr().cast(), 112),
            );
            d.cmd_draw_indexed(command, draw.mesh.source.indices.len() as u32, 1, 0, 0, 0);
        }
    }
}
fn push_range() -> vk::PushConstantRange {
    vk::PushConstantRange::default()
        .stage_flags(STAGES)
        .size(112)
}
impl Drop for State {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device.raw;
            for shader in [self.vertex, self.fragment]
                .into_iter()
                .filter(|s| *s != vk::ShaderEXT::null())
            {
                self.device.shaders.destroy_shader(shader, None);
            }
            d.destroy_sampler(self.sampler, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}
