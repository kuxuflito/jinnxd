//! The chosen tile while its game starts. An ember runs round the tile's
//! border as the game loads and scorches it. Where it closes the loop the
//! tile catches fire, burns away and shows what is under it.
use super::{UiRenderer, UiTexture, gpu};
use crate::{
    Error, Overlay, OverlayContext, OverlayPrepareContext, OverlayResources, OverlayRetained,
    Result,
    overlay_pass::{ShaderStage, bind_fullscreen, bytes, create_shaders, linear_target},
};
use ash::vk;
use std::sync::Arc;

/// The embers that rise from a burning tile.
const EMBERS: u32 = 460;
const EMBER_VERTICES: u32 = 6;
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

/// How the tile looks in one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurnFrame {
    /// The tile's centre from the window's, in dp.
    pub centre: [f32; 2],
    /// The tile's size, 1 for the selected tile's.
    pub scale: f32,
    /// The sRGB colour of the border ahead of the fuse.
    pub border: [f32; 3],
    /// A number from 0 to 40 that makes each fire its own.
    pub seed: f32,
    /// How far the ember has come round the border, from 0 to 1; none before
    /// it starts.
    pub fuse: Option<f32>,
    /// Seconds the fire burns; 0 before it starts.
    pub time: f32,
    /// Seconds the fire takes to eat the tile.
    pub span: f32,
    /// Seconds since the ember started.
    pub clock: f32,
    /// How strongly the fire lights what is around the tile, from 0 to 1.
    pub blaze: f32,
    /// The ember's brightness.
    pub ember: f32,
    /// The share of the tile from which the fire's light still comes.
    pub reach: f32,
    pub opacity: f32,
    /// Pixels per dp.
    pub dp: f32,
}

/// Push constants of every stage; mirrors `Constants` in burn/common.glsl.
#[repr(C)]
#[derive(Clone, Copy)]
struct Constants {
    window: [f32; 2],
    centre: [f32; 2],
    border: [f32; 3],
    scale: f32,
    seed: f32,
    fuse: f32,
    time: f32,
    span: f32,
    clock: f32,
    blaze: f32,
    ember: f32,
    reach: f32,
    opacity: f32,
    linear_target: f32,
}
impl Constants {
    fn new(frame: &BurnFrame, extent: [u32; 2], format: vk::Format) -> Self {
        let window = extent.map(|size| size as f32 / frame.dp);
        Self {
            window,
            centre: [0, 1].map(|axis| window[axis] / 2. + frame.centre[axis]),
            border: frame.border,
            scale: frame.scale,
            seed: frame.seed,
            fuse: frame.fuse.unwrap_or(-1.),
            time: frame.time,
            span: frame.span,
            clock: frame.clock,
            blaze: frame.blaze,
            ember: frame.ember,
            reach: frame.reach,
            opacity: frame.opacity,
            linear_target: linear_target(format),
        }
    }
}

fn push_range() -> vk::PushConstantRange {
    vk::PushConstantRange::default()
        .stage_flags(STAGES)
        .size(size_of::<Constants>() as u32)
}

/// The shader objects, retained by every frame that uses them.
struct Programs {
    /// Owns the layout of the artwork's descriptor set.
    ui: Arc<gpu::State>,
    layout: vk::PipelineLayout,
    fullscreen: vk::ShaderEXT,
    tile: vk::ShaderEXT,
    embers: [vk::ShaderEXT; 2],
}
impl Programs {
    fn new(ui: Arc<gpu::State>) -> Result<Self> {
        let sets = ui.descriptor_layout;
        // SAFETY: the set layout is the state's, which outlives the call.
        let layout = unsafe {
            ui.device.raw.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[sets])
                    .push_constant_ranges(&[push_range()]),
                None,
            )
        }?;
        let mut programs = Self {
            ui,
            layout,
            fullscreen: vk::ShaderEXT::null(),
            tile: vk::ShaderEXT::null(),
            embers: [vk::ShaderEXT::null(); 2],
        };
        let vertex = |code| ShaderStage {
            stage: vk::ShaderStageFlags::VERTEX,
            next: vk::ShaderStageFlags::FRAGMENT,
            code,
        };
        let fragment = |code| ShaderStage {
            stage: vk::ShaderStageFlags::FRAGMENT,
            next: vk::ShaderStageFlags::empty(),
            code,
        };
        let shaders = create_shaders(
            &programs.ui.device,
            &[
                vertex(include_bytes!("../../shaders/fullscreen.vert.spv")),
                fragment(include_bytes!("../../shaders/burn/tile.frag.spv")),
                vertex(include_bytes!("../../shaders/burn/embers.vert.spv")),
                fragment(include_bytes!("../../shaders/burn/embers.frag.spv")),
            ],
            sets,
            push_range(),
        )?;
        [programs.fullscreen, programs.tile] = [shaders[0], shaders[1]];
        programs.embers = [shaders[2], shaders[3]];
        Ok(programs)
    }
}
impl Drop for Programs {
    fn drop(&mut self) {
        // SAFETY: every frame that used these objects retains this owner
        // until the frame's fence signals.
        unsafe {
            for shader in [self.fullscreen, self.tile, self.embers[0], self.embers[1]] {
                if shader != vk::ShaderEXT::null() {
                    self.ui.device.shaders.destroy_shader(shader, None);
                }
            }
            self.ui
                .device
                .raw
                .destroy_pipeline_layout(self.layout, None);
        }
    }
}

pub struct BurnRenderer(Arc<Programs>);
impl BurnRenderer {
    /// A renderer that shares the textures' layout and sampler with `ui`.
    pub fn new(ui: &UiRenderer) -> Result<Self> {
        Programs::new(ui.state.clone()).map(|programs| Self(Arc::new(programs)))
    }
    /// A tile with `artwork` on it.
    pub fn tile(&self, artwork: Arc<UiTexture>) -> Result<BurnTile> {
        let artwork = gpu::Texture::new(self.0.ui.clone(), artwork)?;
        Ok(BurnTile {
            programs: self.0.clone(),
            artwork: Arc::new(artwork),
        })
    }
}

/// One launch's tile.
pub struct BurnTile {
    programs: Arc<Programs>,
    artwork: Arc<gpu::Texture>,
}
impl BurnTile {
    /// The tile at `frame`, for one present.
    pub fn overlay(&self, frame: BurnFrame) -> BurnOverlay<'_> {
        BurnOverlay { tile: self, frame }
    }
}

pub struct BurnOverlay<'a> {
    tile: &'a BurnTile,
    frame: BurnFrame,
}

/// What a frame retains until its fence signals.
struct Retained {
    _programs: Arc<Programs>,
    artwork: Arc<gpu::Texture>,
}
impl OverlayRetained for Retained {
    fn submitted(&self) {
        self.artwork.mark_uploaded();
    }
}

impl Overlay for BurnOverlay<'_> {
    fn prepare(&mut self, context: OverlayPrepareContext<'_>) -> Result<()> {
        let BurnTile { programs, artwork } = self.tile;
        if !std::ptr::eq(context.device, &*programs.ui.device) {
            return Err(Error::Message("burn: foreign device".into()));
        }
        if artwork.needs_upload() {
            // SAFETY: the host records this command buffer outside rendering
            // on this device, and `record` retains the texture.
            unsafe { artwork.upload(context.command_buffer) };
        }
        Ok(())
    }

    fn record(&mut self, context: OverlayContext<'_>) -> Result<Option<OverlayResources>> {
        let BurnTile { programs, artwork } = self.tile;
        let device = &programs.ui.device;
        let command = context.command_buffer;
        let constants = Constants::new(&self.frame, context.extent, context.format);
        // SAFETY: the host calls record inside its rendering scope with one
        // colour attachment of `extent`, after `prepare` on the same buffer.
        unsafe {
            let d = &device.raw;
            bind_fullscreen(
                device,
                command,
                programs.fullscreen,
                programs.tile,
                context.extent,
            );
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                programs.layout,
                0,
                &[artwork.descriptor],
                &[],
            );
            d.cmd_push_constants(command, programs.layout, STAGES, 0, bytes(&constants));
            d.cmd_draw(command, 3, 1, 0, 0);
            if self.frame.time > 0. {
                let [vertex, fragment] = programs.embers;
                bind_fullscreen(device, command, vertex, fragment, context.extent);
                d.cmd_draw(command, EMBER_VERTICES, EMBERS, 0, 0);
            }
        }
        Ok(Some(Arc::new(Retained {
            _programs: programs.clone(),
            artwork: artwork.clone(),
        })))
    }
}
