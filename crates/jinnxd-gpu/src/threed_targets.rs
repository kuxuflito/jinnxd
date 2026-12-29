//! Guest render-target selection and scaling policy used by actual 3D callers.
use crate::{RegisterState, TextureInfo, TextureScaleMode, TextureTarget, ThreedError};
use ash::vk;
use jinnxd_vulkan::{
    gal::{ColorTarget, GalProducer, TextureView, TextureViewId, ThreadedRenderer},
    graphics::ViewInfo,
};

/// Derived render-target state and host attachments retained between draws.
#[derive(Default)]
pub(crate) struct TargetSelection {
    /// Generation of the last selection made using the render-target control register.
    pub(crate) generation: Option<u64>,
    /// Host textures used to build `attachments`.
    pub(crate) hosts: [Option<TextureView>; 9],
    pub(crate) attachments: RenderTargets,
    /// Whether the renderer has not received `attachments` yet.
    pub(crate) publish_pending: bool,
}
impl TargetSelection {
    /// Force render-target selection at the next update.
    pub(crate) fn force_update(&mut self) {
        self.generation = None;
    }
    /// Force the next target update to publish attachments again.
    pub(crate) fn rebind(&mut self) {
        self.hosts = std::array::from_fn(|_| None);
    }
    pub(crate) fn needs_update(&self, generation: u64, policy: TargetPolicy) -> bool {
        !policy.use_control || self.generation != Some(generation)
    }
    /// The attachments to send with the next renderer submission, if they
    /// changed since the last one.
    pub(crate) fn publication(&self) -> Option<&RenderTargets> {
        self.publish_pending.then_some(&self.attachments)
    }
}

/// The attachments of the bound render targets as the renderer receives them.
#[derive(Clone)]
pub(crate) struct RenderTargets {
    colors: Vec<ColorTarget>,
    depth_stencil: Option<TextureViewId>,
    /// The views `colors` and `depth_stencil` name, held while the renderer
    /// can receive them.
    _views: Vec<TextureView>,
    pub(crate) extent: [u32; 2],
    pub(crate) layers: u32,
}
impl Default for RenderTargets {
    fn default() -> Self {
        Self {
            colors: Vec::new(),
            depth_stencil: None,
            _views: Vec::new(),
            extent: [1, 1],
            layers: 1,
        }
    }
}
impl RenderTargets {
    pub(crate) fn publish(&self, renderer: &GalProducer) -> jinnxd_vulkan::Result<()> {
        renderer.pipeline().set_render_targets(
            &self.colors,
            self.depth_stencil,
            self.extent,
            self.layers,
        )
    }
}

/// The attachments for the bound targets, slot 8 being the depth-stencil
/// target: a draw view of each, a 2D array view of a 3D color target, and
/// the smallest extent and layer count among them.
pub(crate) fn render_targets(
    renderer: &ThreadedRenderer,
    cache: &mut crate::TextureCache,
    textures: &[Option<crate::image::TextureId>; 9],
) -> Result<RenderTargets, ThreedError> {
    let mut colors = Vec::new();
    let mut views = Vec::new();
    let mut extent = [u32::MAX; 2];
    let mut layers = u32::MAX;
    let mut depth_stencil = None;
    for (slot, texture) in textures.iter().enumerate() {
        let Some(texture) = texture else {
            continue;
        };
        let texture = cache.texture_mut(*texture).map_err(ThreedError::backend)?;
        let mut view = texture.draw_texture().map_err(ThreedError::backend)?;
        let info = texture.info();
        if let Some(depth) =
            (info.target == TextureTarget::Texture3D).then_some(info.depth_or_layers)
        {
            let range = view.subresources();
            view = renderer
                .create_texture_view_with_format(
                    view.texture().clone(),
                    ViewInfo {
                        kind: vk::ImageViewType::TYPE_2D_ARRAY,
                        aspect: range.aspect_mask,
                        mips: range.base_mip_level..range.base_mip_level + 1,
                        layers: 0..depth as u32,
                        components: vk::ComponentMapping::default(),
                    },
                    view.format(),
                )
                .map_err(ThreedError::backend)?;
        }
        let size = view.extent();
        extent = [extent[0].min(size[0]), extent[1].min(size[1])];
        layers = layers.min(view.subresources().layer_count);
        if slot == 8 {
            depth_stencil = Some(view.id());
        } else {
            colors.push(ColorTarget {
                slot: slot as u32,
                view: view.id(),
            });
        }
        views.push(view);
    }
    if extent == [u32::MAX; 2] {
        return Ok(RenderTargets::default());
    }
    Ok(RenderTargets {
        colors,
        depth_stencil,
        _views: views,
        extent,
        layers,
    })
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct TargetPolicy {
    pub use_control: bool,
    pub single_color: Option<Option<u32>>,
    pub depth_stencil: bool,
    pub layered: bool,
    pub discard_clip: bool,
}
impl TargetPolicy {
    pub(crate) fn draw(layered: bool) -> Self {
        Self {
            use_control: true,
            single_color: None,
            depth_stencil: true,
            layered,
            discard_clip: false,
        }
    }
    pub(crate) fn clear(info: crate::ClearInfo) -> Self {
        Self {
            use_control: false,
            single_color: Some(info.color_index),
            depth_stencil: info.depth_stencil,
            layered: info.layered,
            discard_clip: info.discard_clip,
        }
    }
}
/// The sample grid of `SET_ANTI_ALIAS`. Maxwell decodes unknown modes as
/// one sample; Ampere fails on them.
pub(crate) fn samples(
    r: &RegisterState,
    architecture: crate::GpuArchitecture,
) -> Result<[u32; 2], ThreedError> {
    let mode = r.read(0x15d0)?;
    Ok(match architecture {
        crate::GpuArchitecture::Maxwell => match mode {
            2 => [2, 2],
            4 => [4, 2],
            5 => [2, 1],
            6 => [4, 4],
            _ => [1, 1],
        },
        crate::GpuArchitecture::Ampere => {
            let (x, y) = crate::texture_descriptor::ampere_sample_grid(mode & 15).ok_or(
                ThreedError::Invalid("unsupported Ampere anti-alias sample mode"),
            )?;
            [x, y]
        }
    })
}
pub(crate) fn size_hint(r: &RegisterState, samples: [u32; 2]) -> Result<[u32; 2], ThreedError> {
    let [_, _, x1, y1] = crate::threed_rects::surface_clip(r)?;
    Ok([
        (x1 as u32).wrapping_mul(samples[0]),
        (y1 as u32).wrapping_mul(samples[1]),
    ])
}
pub(crate) fn target_info(
    r: &RegisterState,
    offset: u32,
    samples: [u32; 2],
    depth: bool,
    layered: bool,
    hint: [u32; 2],
    gob: jinnxd_texture::GobArrangement,
) -> Result<TextureInfo, ThreedError> {
    let (format, width, height, layers, layout, layer_stride) = if depth {
        (
            crate::depth_format(r.read(offset + 8)?),
            r.read(0x1228)?,
            r.read(0x122c)?,
            r.read(0x1230)? & 0xffff,
            r.read(offset + 12)?,
            u64::from(r.read(offset + 16)?) * 4,
        )
    } else {
        (
            crate::color_format(r.read(offset + 16)?),
            r.read(offset + 8)?,
            r.read(offset + 12)?,
            r.read(offset + 24)?,
            r.read(offset + 20)?,
            u64::from(r.read(offset + 28)?) * 4,
        )
    };
    let layered = layered && (!depth || r.read(0x1230)? & (1 << 16) == 0);
    let linear = !depth && layout & 0x1000 != 0;
    let pixel_bytes = u32::from(format.bytes_per_block);
    let width = if linear { width / pixel_bytes } else { width };
    let width = crate::image::texture_cache::minimum_width_in_gob(
        width as i32,
        hint[0] as i32,
        pixel_bytes as i32,
        linear,
    ) as u32;
    let target = if !depth && layout & 0x10000 != 0 {
        TextureTarget::Texture3D
    } else if samples == [1, 1] {
        if layers > 1 && layered {
            TextureTarget::Texture2DArray
        } else {
            TextureTarget::Texture2D
        }
    } else if layers > 1 && layered {
        TextureTarget::Texture2DMultisampleArray
    } else {
        TextureTarget::Texture2DMultisample
    };
    Ok(TextureInfo {
        gpu_address: r.address(offset)?,
        width: width as i32,
        height: height as i32,
        depth_or_layers: layers.max(1) as i32,
        levels: 1,
        samples_in_x: samples[0],
        samples_in_y: samples[1],
        stride: if linear { r.read(offset + 8)? } else { 0 },
        is_linear: linear,
        gob_blocks_y: 1u32 << ((layout >> 4) & 15),
        gob_blocks_z: 1u32 << ((layout >> 8) & 15),
        gob_blocks_tile_x: 1,
        gob,
        target,
        format,
        depth_stencil_mode: crate::DepthStencilMode::Depth,
        swizzle: [
            crate::SwizzleComponent::Red,
            crate::SwizzleComponent::Green,
            crate::SwizzleComponent::Blue,
            crate::SwizzleComponent::Alpha,
        ],
        layer_stride: if linear { 0 } else { layer_stride },
        invalid_format: None,
    })
}
/// Propagate blacklisting across the framebuffer. Upscale undesired
/// targets only when another target in the framebuffer is already upscaled.
pub(crate) fn scale_policy(
    preference: f32,
    targets: impl Iterator<Item = (f32, TextureScaleMode)>,
) -> (f32, bool, bool) {
    let (mut mismatch, mut blacklisted, mut upscaled, mut undesired) = (false, false, false, false);
    for (factor, mode) in targets {
        match mode {
            TextureScaleMode::Blacklisted => {
                mismatch |= factor != 1.0;
                blacklisted = true;
            }
            TextureScaleMode::Eligible => mismatch = true,
            TextureScaleMode::Undesired => {
                undesired = true;
                mismatch |= factor != 1.0 || upscaled;
            }
            TextureScaleMode::Scaled => {
                upscaled = true;
                mismatch |= undesired || factor != preference;
            }
        }
    }
    mismatch |= blacklisted && upscaled;
    let scale = if blacklisted || undesired && !upscaled {
        1.0
    } else {
        preference
    };
    (scale, mismatch, blacklisted)
}
