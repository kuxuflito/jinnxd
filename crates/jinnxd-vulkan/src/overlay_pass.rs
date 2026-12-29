//! What the overlays that draw with their own shaders share.
use crate::{
    Device, Error, Result,
    graphics::{ImageInfo, ImageView, NativeImage},
};
use ash::vk;
use std::{io::Cursor, sync::Arc};

/// One unlinked shader object to create.
pub(crate) struct ShaderStage<'a> {
    pub stage: vk::ShaderStageFlags,
    pub next: vk::ShaderStageFlags,
    pub code: &'a [u8],
}

/// Creates unlinked shader objects sharing one set layout and push range;
/// on failure, destroys any that were created.
pub(crate) fn create_shaders(
    device: &Device,
    stages: &[ShaderStage<'_>],
    set_layout: vk::DescriptorSetLayout,
    range: vk::PushConstantRange,
) -> Result<Vec<vk::ShaderEXT>> {
    let words = stages
        .iter()
        .map(|stage| ash::util::read_spv(&mut Cursor::new(stage.code)))
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|error| Error::Message(format!("overlay shader: {error}")))?;
    let layouts = [set_layout];
    let ranges = [range];
    let infos: Vec<_> = stages
        .iter()
        .zip(&words)
        .map(|(stage, words)| {
            // SAFETY: `words` owns initialized u32 storage that outlives the creation call.
            let code =
                unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) };
            vk::ShaderCreateInfoEXT::default()
                .stage(stage.stage)
                .next_stage(stage.next)
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(code)
                .name(c"main")
                .set_layouts(&layouts)
                .push_constant_ranges(&ranges)
        })
        .collect();
    // SAFETY: the code, layouts and ranges referenced by `infos` live through the call.
    match unsafe { device.shaders.create_shaders(&infos, None) } {
        Ok(shaders) => Ok(shaders),
        Err((shaders, error)) => {
            for shader in shaders.into_iter().filter(|s| *s != vk::ShaderEXT::null()) {
                // SAFETY: the failed call created these handles and nothing else holds them.
                unsafe { device.shaders.destroy_shader(shader, None) };
            }
            Err(error.into())
        }
    }
}

/// The bytes of push constants: a `repr(C)` value made only of `f32` fields.
pub(crate) fn bytes<T: Copy>(value: &T) -> &[u8] {
    // SAFETY: callers pass their push constant types, whose fields are all
    // f32 and leave no padding, so every byte is initialized.
    unsafe { std::slice::from_raw_parts((value as *const T).cast(), size_of::<T>()) }
}

/// A shader's flag for a target of `format`: 1 if the target encodes what is
/// written to it, which must then be linear, else 0.
pub(crate) fn linear_target(format: vk::Format) -> f32 {
    f32::from(matches!(
        format,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
    ))
}

/// The view of a new image of one level.
pub(crate) fn image(
    device: &Arc<Device>,
    extent: [u32; 2],
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Result<Arc<ImageView>> {
    NativeImage::self_managed(
        device.clone(),
        ImageInfo {
            format,
            usage,
            ..ImageInfo::color(extent)
        },
    )?
    .full_view()
}

/// Binds the shaders of a fullscreen pass and sets every piece of state
/// shader objects require before its draw: one triangle over the whole
/// target, with premultiplied blending.
///
/// # Safety
/// `command` is recording inside a rendering scope with one colour
/// attachment of `extent`, and the shaders are the device's own.
pub(crate) unsafe fn bind_fullscreen(
    device: &Device,
    command: vk::CommandBuffer,
    vertex: vk::ShaderEXT,
    fragment: vk::ShaderEXT,
    extent: [u32; 2],
) {
    let api = &device.shaders;
    // SAFETY: the caller's contract.
    unsafe {
        device.bind_graphics_shaders(
            command,
            &[
                (vk::ShaderStageFlags::VERTEX, vertex),
                (vk::ShaderStageFlags::FRAGMENT, fragment),
            ],
        );
        device.set_internal_draw_state(command);
        api.cmd_set_vertex_input(command, &[], &[]);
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
        api.cmd_set_scissor_with_count(
            command,
            &[vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            }],
        );
    }
}
