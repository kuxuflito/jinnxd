use crate::threed_rects as rects;
use crate::threed_targets::RenderTargets;
use crate::{GuestResources, RegisterState, ThreedError, ThreedSnapshot};
use ash::vk;
use jinnxd_vulkan::{
    gal::{
        DepthStencilClear, DepthStencilValues, GalProducer, Sampler, TextureView, ThreadedRenderer,
    },
    graphics::*,
};

#[derive(Clone, Copy, Debug)]
pub struct ClearInfo {
    pub color_index: Option<u32>,
    pub depth_stencil: bool,
    pub layered: bool,
    pub discard_clip: bool,
}

pub(crate) fn clear_info(
    snapshot: &ThreedSnapshot,
    region: &ClearRegion,
    argument: u32,
    layers: u32,
) -> Result<ClearInfo, ThreedError> {
    let r = &snapshot.registers;
    let mask = (argument >> 2) & 15;
    let ds = argument & 3 != 0;
    let mut full = region.covers_surface_clip();
    if full && ds {
        let format = crate::depth_format(r.read(0xfe8)?).format;
        let native = ImageInfo {
            format: format.vulkan(),
            ..ImageInfo::color([1, 1])
        }
        .aspect();
        if native.contains(vk::ImageAspectFlags::STENCIL)
            && (argument & 2 == 0 || region.uses_stencil_mask() && r.read(0x139c)? != 255)
            || native.contains(vk::ImageAspectFlags::DEPTH) && argument & 1 == 0
        {
            full = false;
        }
    }
    Ok(ClearInfo {
        color_index: (mask != 0).then_some((argument >> 6) & 15),
        depth_stencil: ds,
        layered: (argument >> 10) & 1023 != 0 || layers > 1,
        discard_clip: (ds || mask == 15) && full,
    })
}

/// The render-target state a clear or texture draw runs with; the renderer
/// holds the render state.
pub(crate) struct ThreedImageTargets<'a> {
    /// The attachments, when the renderer has not received them yet.
    pub(crate) publication: Option<&'a RenderTargets>,
    pub(crate) render_scale: f32,
}
impl ThreedImageTargets<'_> {
    fn publish(&self, renderer: &GalProducer) -> jinnxd_vulkan::Result<()> {
        if let Some(targets) = self.publication {
            targets.publish(renderer)?;
        }
        Ok(())
    }
}

/// The fallback texture of a texture draw without a source.
#[derive(Default)]
pub(crate) struct ThreedImages {
    missing: Option<(TextureView, Sampler)>,
}
/// Clear parameters for the bound targets, including a separate scissor
/// when the clear region differs from the draw region.
struct ClearPlan {
    color: Option<(u32, vk::ColorComponentFlags, vk::ClearColorValue)>,
    depth_stencil: Option<DepthStencilClear>,
    layer: u32,
    layers: u32,
    scissor: Option<vk::Rect2D>,
}
impl ClearPlan {
    fn publish(self, renderer: &GalProducer) -> jinnxd_vulkan::Result<()> {
        let pipeline = renderer.pipeline();
        if let Some(scissor) = self.scissor {
            pipeline.set_scissors(&[scissor])?;
        }
        if let Some((index, mask, color)) = self.color {
            pipeline.clear_render_target_color(index, self.layer, self.layers, mask, color)?;
        }
        if let Some(clear) = self.depth_stencil {
            pipeline.clear_render_target_depth_stencil(clear)?;
        }
        Ok(())
    }
}
impl ThreedImages {
    fn missing_texture(
        &mut self,
        renderer: &ThreadedRenderer,
    ) -> Result<(TextureView, Sampler), ThreedError> {
        if self.missing.is_none() {
            let texture = renderer
                .create_texture_with_view_formats(
                    jinnxd_vulkan::gal::TextureInfo {
                        image: ImageInfo::color([1, 1]),
                        format: jinnxd_vulkan::Format::R8G8B8A8Unorm,
                        samples: 1,
                    },
                    &[],
                    false,
                )
                .map_err(ThreedError::backend)?;
            let view = renderer
                .create_texture_view(
                    texture,
                    ViewInfo {
                        kind: vk::ImageViewType::TYPE_2D,
                        aspect: vk::ImageAspectFlags::COLOR,
                        mips: 0..1,
                        layers: 0..1,
                        components: vk::ComponentMapping {
                            r: vk::ComponentSwizzle::ONE,
                            g: vk::ComponentSwizzle::ONE,
                            b: vk::ComponentSwizzle::ONE,
                            a: vk::ComponentSwizzle::ONE,
                        },
                    },
                )
                .map_err(ThreedError::backend)?;
            let sampler = renderer
                .create_sampler(SamplerInfo::default())
                .map_err(ThreedError::backend)?;
            self.missing = Some((view, sampler));
        }
        Ok(self.missing.as_ref().unwrap().clone())
    }
    /// Publish the selected targets and clear them with the requested scissor.
    pub(crate) fn clear(
        &mut self,
        snapshot: &ThreedSnapshot,
        argument: u32,
        layers: u32,
        targets: ThreedImageTargets<'_>,
        scissor: Option<vk::Rect2D>,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        let plan = prepare_clear(snapshot.registers, scissor, argument, layers)?;
        resources.submit(|renderer: &GalProducer| {
            targets.publish(renderer)?;
            plan.publish(renderer)
        })
    }
    /// Publish the selected targets and draw the selected texture.
    pub(crate) fn draw_texture(
        &mut self,
        snapshot: &ThreedSnapshot,
        targets: ThreedImageTargets<'_>,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        let r = &snapshot.registers;
        let config = crate::threed_state::pools(r)?;
        let (texture, sampler) = crate::shader_textures::texture_and_sampler(
            resources.channel,
            resources.textures,
            resources.maps,
            config,
            r.read(0x10a4)? as i32,
            r.read(0x10a0)? as i32,
        )?;
        let texture = texture.and_then(|texture| resources.textures.get(texture));
        let source_scale = texture.map_or(1.0, |texture| texture.scale_factor());
        let source = texture.and_then(|texture| texture.host_texture().cloned());
        let helper = resources
            .textures
            .context()
            .helper(ImageHelperKind::ColorBlit)
            .ok_or_else(|| ThreedError::Invalid("draw texture helper missing"))?;
        let (source, sampler) = match source {
            Some(source) => (source, sampler),
            None => {
                let (source, fallback) = self.missing_texture(&resources.renderer_resources.gal)?;
                (source, sampler.or(Some(fallback)))
            }
        };
        let (source_region, destination_region) =
            draw_regions(r, targets.render_scale, source_scale)?;
        resources.submit(|renderer| {
            targets.publish(renderer)?;
            helper.draw_texture(
                source.id(),
                sampler.as_ref().map(jinnxd_vulkan::gal::Sampler::id),
                source_region,
                destination_region,
            )
        })?;
        Ok(())
    }
}
fn prepare_clear(
    r: &RegisterState,
    scissor: Option<vk::Rect2D>,
    argument: u32,
    layers: u32,
) -> Result<ClearPlan, ThreedError> {
    let layer = (argument >> 10) & 1023;
    let mut plan = ClearPlan {
        color: None,
        depth_stencil: None,
        layer,
        layers,
        scissor,
    };
    let mask = (argument >> 2) & 15;
    if mask != 0 {
        let mut values = [0; 4];
        for (i, value) in values.iter_mut().enumerate() {
            *value = r.read(0xd80 + i as u32 * 4)?;
        }
        let index = (argument >> 6) & 15;
        plan.color = Some((
            index,
            vk::ColorComponentFlags::from_raw(mask),
            vk::ClearColorValue { uint32: values },
        ));
    }
    if argument & 3 != 0 {
        let stencil_mask = if argument & 2 == 0 {
            0
        } else if r.read(CLEAR_SURFACE_CONTROL)? & USE_STENCIL_MASK != 0 {
            r.read(0x139c)?
        } else {
            255
        };
        plan.depth_stencil = Some(DepthStencilClear {
            layer,
            layer_count: layers,
            values: DepthStencilValues {
                depth: r.float(0xd90)?,
                depth_mask: argument & 1 != 0,
                stencil: r.read(0xda0)?,
                stencil_mask,
            },
        });
    }
    Ok(plan)
}
/// A region as its two corners.
type Region = [[f32; 2]; 2];

fn draw_regions(
    r: &RegisterState,
    scale: f32,
    source_scale: f32,
) -> Result<(Region, Region), ThreedError> {
    let fixed = |offset| -> Result<f32, ThreedError> { Ok(r.read(offset)? as i32 as f32 / 4096.0) };
    let window = rects::Window::read(r)?;
    let x = fixed(0x1080)?;
    let y = fixed(0x1084)?;
    let width = fixed(0x1088)?;
    let height = fixed(0x108c)?;
    // The destination starts at window position (x, y) and runs down the
    // target in both origins, its first source row on its top target row:
    // in a lower-left origin it covers window rows `y - height..y`, target
    // rows `offset_y - y..offset_y - y + height`, as on the console; at y 0
    // it lies below window row 0, where viewport clip 0 removes it.
    let [x0, y0] = window.position([x, y]);
    let sx = fixed(0x10a8)?;
    let sy = fixed(0x10ac)?;
    let step = |low, high| -> Result<f32, ThreedError> {
        Ok(
            (u64::from(r.read(low)?) | (u64::from(r.read(high)?) << 32)) as i64 as f32
                / 4294967296.0,
        )
    };
    Ok((
        [
            [sx * source_scale, sy * source_scale],
            [
                (sx + step(0x1090, 0x1094)? * width) * source_scale,
                (sy + step(0x1098, 0x109c)? * height) * source_scale,
            ],
        ],
        [[x0, y0], [x0 + width, y0 + height]].map(|corner| corner.map(|value| value * scale)),
    ))
}

/// `SET_CLEAR_SURFACE_CONTROL`: bit 0 applies the stencil write mask, and the
/// other bits limit a clear to the clear rectangle, scissor 0 and viewport
/// clip 0. The surface clip always limits it.
const CLEAR_SURFACE_CONTROL: u32 = 0x10f8;
const USE_STENCIL_MASK: u32 = 1;
const USE_CLEAR_RECT: u32 = 1 << 4;
const USE_SCISSOR_0: u32 = 1 << 8;
const USE_VIEWPORT_CLIP_0: u32 = 1 << 12;

/// The region a clear writes, as `[x0, y0, x1, y1]` in guest pixels: the
/// surface clip, limited by the window regions `SET_CLEAR_SURFACE_CONTROL`
/// selects.
pub(crate) struct ClearRegion {
    control: u32,
    surface_clip: [i32; 4],
    bounds: [i32; 4],
    /// Whether the pipeline's scissor 0, the region that draws through
    /// viewport 0 write, is the clear's region.
    draw_region: bool,
}
impl ClearRegion {
    pub(crate) fn read(r: &RegisterState) -> Result<Self, ThreedError> {
        let control = r.read(CLEAR_SURFACE_CONTROL)?;
        let mut window: Option<[i32; 4]> = None;
        let mut limit = |rect| window = Some(window.map_or(rect, |w| rects::intersect(w, rect)));
        if control & USE_CLEAR_RECT != 0 {
            limit(rects::start_and_end(r.read(0xd6c)?, r.read(0xd70)?));
        }
        if control & USE_SCISSOR_0 != 0 && r.read(0xe00)? & 1 != 0 {
            limit(rects::start_and_end(r.read(0xe04)?, r.read(0xe08)?));
        }
        if control & USE_VIEWPORT_CLIP_0 != 0 {
            limit(rects::origin_and_size(r.read(0xc00)?, r.read(0xc04)?));
        }
        let surface_clip = rects::surface_clip(r)?;
        let bounds = match window {
            Some(window) => {
                rects::intersect(surface_clip, rects::Window::read(r)?.to_target(window))
            }
            None => surface_clip,
        };
        Ok(Self {
            control,
            surface_clip,
            bounds,
            draw_region: bounds == rects::draw_bounds(r, 0)?,
        })
    }
    /// Whether the clear writes no pixel.
    pub(crate) fn is_empty(&self) -> bool {
        rects::is_empty(self.bounds)
    }
    /// Whether the clear writes the whole surface clip, which starts at the
    /// origin.
    fn covers_surface_clip(&self) -> bool {
        self.surface_clip[..2] == [0, 0] && self.bounds == self.surface_clip
    }
    fn uses_stencil_mask(&self) -> bool {
        self.control & USE_STENCIL_MASK != 0
    }
    /// The clear's scissor, scaled. Returns `None` when the pipeline's
    /// scissor 0, the region that draws through viewport 0 write, is the
    /// clear's region.
    pub(crate) fn scissor(&self, render_scale: f32) -> Option<vk::Rect2D> {
        if self.draw_region {
            return None;
        }
        let [x0, y0, x1, y1] = self.bounds;
        Some(vk::Rect2D {
            offset: vk::Offset2D {
                x: (x0 as f32 * render_scale) as i32,
                y: (y0 as f32 * render_scale) as i32,
            },
            extent: vk::Extent2D {
                width: ((x1 - x0) as f32 * render_scale).ceil().max(0.0) as u32,
                height: ((y1 - y0) as f32 * render_scale).ceil().max(0.0) as u32,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DrawTexture of a 16x8 source to window position (4, y), 16 pixels
    /// wide and `height` high, under the `window` registers; returns the
    /// source and destination regions.
    fn regions(y: u32, height: u32, dvdy: i64, window: &[(u32, u32)]) -> (Region, Region) {
        let engine = crate::ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell);
        let mut r = engine.registers().clone();
        let dvdy = (8 << 32) / i64::from(height) * dvdy;
        for &(offset, value) in [
            (0x1080, 4 << 12),
            (0x1084, y << 12),
            (0x1088, 16 << 12),
            (0x108c, height << 12),
            (0x1090, 0),
            (0x1094, 1),
            (0x1098, dvdy as u32),
            (0x109c, (dvdy >> 32) as u32),
            (0x10a8, 0),
            (0x10ac, if dvdy < 0 { 8 << 12 } else { 0 }),
        ]
        .iter()
        .chain(window)
        {
            r.write(offset, value).unwrap();
        }
        draw_regions(&r, 1.0, 1.0).unwrap()
    }

    /// Where the console puts the destination, measured on the console in
    /// two identical runs: target rows `offset_y - y..offset_y - y + height`
    /// in a lower-left origin, whatever the target height, surface clip and
    /// viewport, with the first source row on the top one in both origins.
    #[test]
    fn texture_draw_destinations_match_the_console() {
        const LOWER_LEFT: (u32, u32) = (0x13ac, 1);
        let offset_y = |value| (0xdfc, value);
        for (y, height, window, rows) in [
            (8, 8, &[][..], [8.0, 16.0]),
            (8, 8, &[LOWER_LEFT, offset_y(16)][..], [8.0, 16.0]),
            (8, 8, &[LOWER_LEFT, offset_y(12)][..], [4.0, 12.0]),
            (2, 8, &[LOWER_LEFT, offset_y(16)][..], [14.0, 22.0]),
            (4, 8, &[LOWER_LEFT, offset_y(16)][..], [12.0, 20.0]),
            (6, 8, &[LOWER_LEFT, offset_y(16)][..], [10.0, 18.0]),
            (12, 8, &[LOWER_LEFT, offset_y(16)][..], [4.0, 12.0]),
            (8, 4, &[LOWER_LEFT, offset_y(16)][..], [8.0, 12.0]),
            // Below the target: nothing drawn.
            (0, 16, &[LOWER_LEFT, offset_y(16)][..], [16.0, 32.0]),
            (8, 8, &[LOWER_LEFT, offset_y(20)][..], [12.0, 20.0]),
            (8, 8, &[LOWER_LEFT, offset_y(8)][..], [0.0, 8.0]),
            (8, 8, &[LOWER_LEFT, offset_y(32)][..], [24.0, 32.0]),
            // A surface clip and a viewport 12 rows high do not move it.
            (
                8,
                8,
                &[LOWER_LEFT, offset_y(16), (0xff8, 12 << 16)][..],
                [8.0, 16.0],
            ),
            (
                8,
                8,
                &[LOWER_LEFT, offset_y(16), (0xa04, 0x40c0_0000)][..],
                [8.0, 16.0],
            ),
        ] {
            let (source, destination) = regions(y, height, 1, window);
            assert_eq!(source, [[0.0, 0.0], [16.0, 8.0]]);
            assert_eq!(
                destination,
                [[4.0, rows[0]], [20.0, rows[1]]],
                "y {y} height {height} window {window:x?}"
            );
        }
        let (_, destination) = regions(8, 8, 1, &[LOWER_LEFT, offset_y(16), (0xdf8, 4)]);
        assert_eq!(destination, [[8.0, 8.0], [24.0, 16.0]]);
        // A negative dv/dy from source row 8 shows source rows 7..0 down
        // target rows 8-15 in both origins.
        for window in [&[][..], &[LOWER_LEFT, offset_y(16)][..]] {
            assert_eq!(
                regions(8, 8, -1, window),
                ([[0.0, 8.0], [16.0, 0.0]], [[4.0, 8.0], [20.0, 16.0]])
            );
        }
    }
}
