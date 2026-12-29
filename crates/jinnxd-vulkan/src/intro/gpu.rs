//! Native resources of the intro: its shader objects, and the simulation and
//! frame at one output extent.
use super::{
    IntroFrame, Opening,
    timeline::{self, Reveal, STEP},
    wordmark::{CaptionLayout, Masks},
};
use crate::{
    Device, Result,
    graphics::{ImageInfo, ImageView, NativeImage, ViewInfo},
    overlay_pass::{ShaderStage, bind_fullscreen, bytes, create_shaders, image, linear_target},
    resources::{Buffer, color_layers},
};
use ash::vk;
use std::{collections::HashMap, sync::Arc};

/// Rows of the velocity and pressure grid; its columns follow the output aspect.
const GRID_ROWS: u32 = 160;
/// Bounds on the dye field's row count as output height scales.
const MIN_DYE_ROWS: u32 = 320;
const MAX_DYE_ROWS: u32 = 720;
/// Output rows per dye row before the dye row bounds apply.
const OUTPUT_ROWS_PER_DYE_ROW: u32 = 3;
/// Levels of the shown dye's mip chain. The shade pass's light marches read the
/// level whose texel spans one of their steps; the last level spans 2^5 dye
/// texels, and longer steps read it.
const DYE_LEVELS: u32 = 6;
const PRESSURE_ITERATIONS: usize = 24;
/// Share of the previous step's pressure that starts the next solve.
const PRESSURE_CARRY: f32 = 0.8;
const VELOCITY_DISSIPATION: f32 = 0.6;
const DENSITY_DISSIPATION: f32 = 0.04;
/// Extra density dissipation at the end of the exit fade.
const EXIT_DENSITY_DISSIPATION: f32 = 1.5;
const HEAT_DISSIPATION: f32 = 0.4;
/// How fast solid cells absorb velocity and dye, per second.
const VELOCITY_SOLID_DECAY: f32 = 1.0;
const DYE_SOLID_DECAY: f32 = 3.0 * STEP as f32;
/// Compute workgroup edge, matching `local_size` in common.glsl.
const GROUP: u32 = 8;
const SIMULATION_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const COLOUR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// The stage line's coverage.
const LINE_FORMAT: vk::Format = vk::Format::R8_UNORM;
/// The bar's fill that tells the shade pass to sweep it.
const SWEEP: f32 = -1.0;
const INPUTS: usize = 4;
/// Page colour under the next screen while it fades in (#050507).
const PAGE: [f32; 3] = [5.0 / 255.0, 5.0 / 255.0, 7.0 / 255.0];

/// The compute passes, in the order of `Programs::passes`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Pass {
    Seed,
    Solid,
    Curl,
    Force,
    Divergence,
    Carry,
    Pressure,
    Gradient,
    Advect,
    Source,
    Show,
    Shade,
}
const PASSES: [Pass; 12] = [
    Pass::Seed,
    Pass::Solid,
    Pass::Curl,
    Pass::Force,
    Pass::Divergence,
    Pass::Carry,
    Pass::Pressure,
    Pass::Gradient,
    Pass::Advect,
    Pass::Source,
    Pass::Show,
    Pass::Shade,
];
impl Pass {
    fn code(self) -> &'static [u8] {
        match self {
            Pass::Seed => include_bytes!("../../shaders/intro/seed.comp.spv"),
            Pass::Solid => include_bytes!("../../shaders/intro/solid.comp.spv"),
            Pass::Curl => include_bytes!("../../shaders/intro/curl.comp.spv"),
            Pass::Force => include_bytes!("../../shaders/intro/force.comp.spv"),
            Pass::Divergence => include_bytes!("../../shaders/intro/divergence.comp.spv"),
            Pass::Carry => include_bytes!("../../shaders/intro/carry.comp.spv"),
            Pass::Pressure => include_bytes!("../../shaders/intro/pressure.comp.spv"),
            Pass::Gradient => include_bytes!("../../shaders/intro/gradient.comp.spv"),
            Pass::Advect => include_bytes!("../../shaders/intro/advect.comp.spv"),
            Pass::Source => include_bytes!("../../shaders/intro/source.comp.spv"),
            Pass::Show => include_bytes!("../../shaders/intro/show.comp.spv"),
            Pass::Shade => include_bytes!("../../shaders/intro/shade.comp.spv"),
        }
    }
}

/// Push constants of every compute pass; mirrors `Constants` in common.glsl.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    dissipation: [f32; 4],
    nx_span: [f32; 2],
    aspect: f32,
    time: f32,
    dt: f32,
    exit_fade: f32,
    solid_strength: f32,
    light: f32,
    exhale: f32,
    gust: f32,
    carry: f32,
    solid_decay: f32,
    condense: f32,
    sweep: f32,
    glitch: f32,
    appear: f32,
    caption: f32,
    progress: f32,
    bar_row: f32,
    bar_width: f32,
    bar_thickness: f32,
    line_row: f32,
    step_fraction: f32,
}
/// Push constants of the blend draw; mirrors `Blend` in blend.frag.
#[repr(C)]
#[derive(Clone, Copy)]
struct Blend {
    page: [f32; 3],
    shown: f32,
    revealed: f32,
    linear_target: f32,
}

/// The intro's shader objects and layouts, independent of the output extent.
pub(super) struct Programs {
    device: Arc<Device>,
    compute_sets: vk::DescriptorSetLayout,
    compute_layout: vk::PipelineLayout,
    blend_sets: vk::DescriptorSetLayout,
    blend_layout: vk::PipelineLayout,
    sampler: vk::Sampler,
    /// Indexed by `Pass`.
    passes: Vec<vk::ShaderEXT>,
    vertex: vk::ShaderEXT,
    blend: vk::ShaderEXT,
}

fn compute_range() -> vk::PushConstantRange {
    vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(size_of::<Constants>() as u32)
}
fn blend_range() -> vk::PushConstantRange {
    vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .size(size_of::<Blend>() as u32)
}

impl Programs {
    pub(super) fn new(device: Arc<Device>) -> Result<Arc<Self>> {
        let mut programs = Self {
            device,
            compute_sets: vk::DescriptorSetLayout::null(),
            compute_layout: vk::PipelineLayout::null(),
            blend_sets: vk::DescriptorSetLayout::null(),
            blend_layout: vk::PipelineLayout::null(),
            sampler: vk::Sampler::null(),
            passes: Vec::new(),
            vertex: vk::ShaderEXT::null(),
            blend: vk::ShaderEXT::null(),
        };
        let sampled = |binding, stage| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(stage)
        };
        let compute = vk::ShaderStageFlags::COMPUTE;
        let compute_bindings = [
            sampled(0, compute),
            sampled(1, compute),
            sampled(2, compute),
            sampled(3, compute),
            vk::DescriptorSetLayoutBinding::default()
                .binding(INPUTS as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(compute),
        ];
        let blend_bindings = [sampled(0, vk::ShaderStageFlags::FRAGMENT)];
        // SAFETY: each handle is stored in `programs` as soon as it exists, and
        // its Drop destroys the non-null ones if a later creation fails.
        unsafe {
            let d = &programs.device.raw;
            programs.compute_sets = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&compute_bindings),
                None,
            )?;
            programs.compute_layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[programs.compute_sets])
                    .push_constant_ranges(&[compute_range()]),
                None,
            )?;
            programs.blend_sets = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&blend_bindings),
                None,
            )?;
            programs.blend_layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[programs.blend_sets])
                    .push_constant_ranges(&[blend_range()]),
                None,
            )?;
            programs.sampler = d.create_sampler(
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
        let compute_stages: Vec<_> = PASSES
            .iter()
            .map(|pass| ShaderStage {
                stage: compute,
                next: vk::ShaderStageFlags::empty(),
                code: pass.code(),
            })
            .collect();
        programs.passes = create_shaders(
            &programs.device,
            &compute_stages,
            programs.compute_sets,
            compute_range(),
        )?;
        let graphics = create_shaders(
            &programs.device,
            &[
                ShaderStage {
                    stage: vk::ShaderStageFlags::VERTEX,
                    next: vk::ShaderStageFlags::FRAGMENT,
                    code: include_bytes!("../../shaders/fullscreen.vert.spv"),
                },
                ShaderStage {
                    stage: vk::ShaderStageFlags::FRAGMENT,
                    next: vk::ShaderStageFlags::empty(),
                    code: include_bytes!("../../shaders/intro/blend.frag.spv"),
                },
            ],
            programs.blend_sets,
            blend_range(),
        )?;
        [programs.vertex, programs.blend] = [graphics[0], graphics[1]];
        Ok(Arc::new(programs))
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }
}
impl Drop for Programs {
    fn drop(&mut self) {
        // SAFETY: every frame that used these objects retains its scene, and
        // with it this owner, until the frame's fence signals.
        unsafe {
            for &shader in self.passes.iter().chain([&self.vertex, &self.blend]) {
                if shader != vk::ShaderEXT::null() {
                    self.device.shaders.destroy_shader(shader, None);
                }
            }
            let d = &self.device.raw;
            d.destroy_sampler(self.sampler, None);
            d.destroy_pipeline_layout(self.blend_layout, None);
            d.destroy_descriptor_set_layout(self.blend_sets, None);
            d.destroy_pipeline_layout(self.compute_layout, None);
            d.destroy_descriptor_set_layout(self.compute_sets, None);
        }
    }
}

/// An image of the scene. Velocity, dye and pressure are double-buffered.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Field {
    Velocity(usize),
    Dye(usize),
    /// The dye one step before the current one.
    LastDye,
    /// The dye the frame shows, between `LastDye` and the current dye, with
    /// its mip chain.
    ShownDye,
    Pressure(usize),
    Divergence,
    Curl,
    Solid,
    Mask,
    /// The loading caption's stage line.
    Line,
    Frame,
}

/// The images one dispatch samples and the image it writes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Bindings {
    inputs: [Field; INPUTS],
    output: Field,
}
impl Bindings {
    /// Unused input slots repeat the first input.
    fn new(inputs: &[Field], output: Field) -> Self {
        let mut all = [inputs[0]; INPUTS];
        all[..inputs.len()].copy_from_slice(inputs);
        Self {
            inputs: all,
            output,
        }
    }
}

/// Which image of each double-buffered field holds its current values.
#[derive(Clone, Copy, Default, Debug)]
struct Parity {
    velocity: usize,
    dye: usize,
    pressure: usize,
}

/// A dispatch of one step; the advection pass runs for velocity and for dye.
#[derive(Clone, Copy)]
enum Stage {
    Solid,
    Curl,
    Force,
    Divergence,
    Carry,
    Pressure,
    Gradient,
    AdvectVelocity,
    Source,
    AdvectDye,
}
impl Stage {
    fn pass(self) -> Pass {
        match self {
            Stage::Solid => Pass::Solid,
            Stage::Curl => Pass::Curl,
            Stage::Force => Pass::Force,
            Stage::Divergence => Pass::Divergence,
            Stage::Carry => Pass::Carry,
            Stage::Pressure => Pass::Pressure,
            Stage::Gradient => Pass::Gradient,
            Stage::AdvectVelocity | Stage::AdvectDye => Pass::Advect,
            Stage::Source => Pass::Source,
        }
    }
}

/// One simulation step in dispatch order. Each double-buffered field is
/// written to its other image, which then holds the current values.
fn step_schedule(parity: &mut Parity, mut dispatch: impl FnMut(Stage, Bindings)) {
    use Field::*;
    dispatch(Stage::Solid, Bindings::new(&[Mask], Solid));
    dispatch(
        Stage::Curl,
        Bindings::new(&[Velocity(parity.velocity)], Curl),
    );
    let velocity = parity.velocity;
    dispatch(
        Stage::Force,
        Bindings::new(
            &[Velocity(velocity), Curl, Dye(parity.dye), Mask],
            Velocity(1 - velocity),
        ),
    );
    parity.velocity ^= 1;
    dispatch(
        Stage::Divergence,
        Bindings::new(&[Velocity(parity.velocity), Solid], Divergence),
    );
    let pressure = parity.pressure;
    dispatch(
        Stage::Carry,
        Bindings::new(&[Pressure(pressure)], Pressure(1 - pressure)),
    );
    parity.pressure ^= 1;
    for _ in 0..PRESSURE_ITERATIONS {
        let pressure = parity.pressure;
        dispatch(
            Stage::Pressure,
            Bindings::new(
                &[Pressure(pressure), Divergence, Solid],
                Pressure(1 - pressure),
            ),
        );
        parity.pressure ^= 1;
    }
    let velocity = parity.velocity;
    dispatch(
        Stage::Gradient,
        Bindings::new(
            &[Pressure(parity.pressure), Velocity(velocity), Solid],
            Velocity(1 - velocity),
        ),
    );
    parity.velocity ^= 1;
    let velocity = parity.velocity;
    dispatch(
        Stage::AdvectVelocity,
        Bindings::new(
            &[Velocity(velocity), Velocity(velocity), Solid],
            Velocity(1 - velocity),
        ),
    );
    parity.velocity ^= 1;
    let dye = parity.dye;
    dispatch(
        Stage::Source,
        Bindings::new(&[Dye(dye), Mask], Dye(1 - dye)),
    );
    parity.dye ^= 1;
    let dye = parity.dye;
    dispatch(
        Stage::AdvectDye,
        Bindings::new(&[Velocity(parity.velocity), Dye(dye), Solid], Dye(1 - dye)),
    );
    parity.dye ^= 1;
}
fn seed_bindings(parity: Parity) -> Bindings {
    Bindings::new(&[Field::Mask], Field::Dye(parity.dye))
}
fn show_bindings(parity: Parity) -> Bindings {
    Bindings::new(&[Field::LastDye, Field::Dye(parity.dye)], Field::ShownDye)
}
fn shade_bindings(parity: Parity) -> Bindings {
    Bindings::new(
        &[
            Field::ShownDye,
            Field::Velocity(parity.velocity),
            Field::Mask,
            Field::Line,
        ],
        Field::Frame,
    )
}
/// Every binding the scene can dispatch with. Each step swaps the velocity
/// and pressure an odd number of times and the dye an even number, so two
/// steps return every field to its starting image.
fn scene_bindings() -> Vec<Bindings> {
    let mut parity = Parity::default();
    let mut all = vec![seed_bindings(parity)];
    for _ in 0..2 {
        all.extend([show_bindings(parity), shade_bindings(parity)]);
        step_schedule(&mut parity, |_, bindings| all.push(bindings));
    }
    let mut unique = Vec::new();
    for bindings in all {
        if !unique.contains(&bindings) {
            unique.push(bindings);
        }
    }
    unique
}

/// The corner opposite the origin of a blit region of the given size.
fn far_corner([width, height]: [u32; 2]) -> vk::Offset3D {
    vk::Offset3D {
        x: width as i32,
        y: height as i32,
        z: 1,
    }
}

struct Fields {
    velocity: [Arc<ImageView>; 2],
    dye: [Arc<ImageView>; 2],
    last_dye: Arc<ImageView>,
    /// Every level of the shown dye, which the shade pass samples.
    shown_dye: Arc<ImageView>,
    /// The first level of the shown dye, which the show pass writes.
    shown_dye_storage: Arc<ImageView>,
    pressure: [Arc<ImageView>; 2],
    divergence: Arc<ImageView>,
    curl: Arc<ImageView>,
    solid: Arc<ImageView>,
    mask: Arc<ImageView>,
    line: Arc<ImageView>,
    frame: Arc<ImageView>,
}
impl Fields {
    fn view(&self, field: Field) -> &Arc<ImageView> {
        match field {
            Field::Velocity(index) => &self.velocity[index],
            Field::Dye(index) => &self.dye[index],
            Field::LastDye => &self.last_dye,
            Field::ShownDye => &self.shown_dye,
            Field::Pressure(index) => &self.pressure[index],
            Field::Divergence => &self.divergence,
            Field::Curl => &self.curl,
            Field::Solid => &self.solid,
            Field::Mask => &self.mask,
            Field::Line => &self.line,
            Field::Frame => &self.frame,
        }
    }
    /// The view a pass writes `field` through.
    fn storage_view(&self, field: Field) -> &Arc<ImageView> {
        match field {
            Field::ShownDye => &self.shown_dye_storage,
            _ => self.view(field),
        }
    }
    fn all(&self) -> impl Iterator<Item = &Arc<ImageView>> {
        self.velocity
            .iter()
            .chain(&self.dye)
            .chain(&self.pressure)
            .chain([
                &self.last_dye,
                &self.shown_dye,
                &self.divergence,
                &self.curl,
                &self.solid,
                &self.mask,
                &self.line,
                &self.frame,
            ])
    }
}

/// The shown dye's image with its mip chain: the view of every level and the
/// view of the first level.
fn shown_dye_image(device: &Arc<Device>, extent: [u32; 2]) -> Result<[Arc<ImageView>; 2]> {
    let image = NativeImage::self_managed(
        device.clone(),
        ImageInfo {
            format: SIMULATION_FORMAT,
            mip_levels: DYE_LEVELS,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            ..ImageInfo::color(extent)
        },
    )?;
    let first_level = image.view(ViewInfo {
        kind: vk::ImageViewType::TYPE_2D,
        aspect: vk::ImageAspectFlags::COLOR,
        mips: 0..1,
        layers: 0..1,
        components: vk::ComponentMapping::default(),
    })?;
    Ok([image.full_view()?, first_level])
}

/// The scene's native resources, retained by every frame that uses them.
pub(super) struct SceneResources {
    programs: Arc<Programs>,
    extent: [u32; 2],
    grid: [u32; 2],
    nx_span: [f32; 2],
    caption: CaptionLayout,
    fields: Fields,
    pool: vk::DescriptorPool,
    sets: HashMap<Bindings, vk::DescriptorSet>,
    blend_set: vk::DescriptorSet,
}
impl Drop for SceneResources {
    fn drop(&mut self) {
        // SAFETY: frames retain these resources until their fences signal, so
        // no pending command uses the pool's sets.
        unsafe {
            self.programs
                .device
                .raw
                .destroy_descriptor_pool(self.pool, None);
        }
    }
}

/// Simulation progress that recorded commands reach once they run.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct SceneState {
    steps: u32,
    parity: Parity,
    seeded: bool,
    /// The recorded commands upload the pending stage line.
    line_uploaded: bool,
}

/// The smoke of a scene at another output extent, which the first frame of
/// the scene replacing it resamples.
struct Replaced {
    resources: Arc<SceneResources>,
    parity: Parity,
}

/// What a recorded frame's commands read once, which the frame retains
/// until it completes.
pub(super) struct Consumed {
    _uploads: Vec<Buffer>,
    /// The scene whose smoke the frame resampled.
    _replaced: Option<Arc<SceneResources>>,
}

/// The simulation and frame at one output extent.
pub(super) struct Scene {
    resources: Arc<SceneResources>,
    opening: Opening,
    state: SceneState,
    /// The masks to upload, until the frame that uploads them is recorded.
    upload: Option<Buffer>,
    /// The smoke to resample instead of seeding, until the frame that
    /// resamples it is recorded.
    replaced: Option<Replaced>,
    /// The stage line in the line image, and one waiting for its upload.
    line: String,
    pending_line: Option<(String, Buffer)>,
}

impl Scene {
    pub(super) fn new(programs: &Arc<Programs>, masks: &Masks, opening: Opening) -> Result<Self> {
        let device = &programs.device;
        let extent = masks.extent;
        let columns = (f64::from(GRID_ROWS) * f64::from(extent[0]) / f64::from(extent[1]))
            .round()
            .max(1.0) as u32;
        let grid = [columns, GRID_ROWS];
        let dye_rows = (extent[1] / OUTPUT_ROWS_PER_DYE_ROW).clamp(MIN_DYE_ROWS, MAX_DYE_ROWS);
        let dye_columns = (f64::from(dye_rows) * f64::from(extent[0]) / f64::from(extent[1]))
            .round()
            .max(1.0) as u32;
        let dye = [dye_columns, dye_rows];
        let simulation = |size| {
            image(
                device,
                size,
                SIMULATION_FORMAT,
                vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
        };
        let [shown_dye, shown_dye_storage] = shown_dye_image(device, dye)?;
        let fields = Fields {
            velocity: [simulation(grid)?, simulation(grid)?],
            dye: [simulation(dye)?, simulation(dye)?],
            last_dye: simulation(dye)?,
            shown_dye,
            shown_dye_storage,
            pressure: [simulation(grid)?, simulation(grid)?],
            divergence: simulation(grid)?,
            curl: simulation(grid)?,
            solid: simulation(grid)?,
            mask: image(
                device,
                extent,
                COLOUR_FORMAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )?,
            line: image(
                device,
                [extent[0], masks.caption.line_rows],
                LINE_FORMAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )?,
            frame: image(
                device,
                extent,
                SIMULATION_FORMAT,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            )?,
        };
        let upload = Buffer::new(
            device.clone(),
            masks.pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        upload.write(&masks.pixels)?;
        let keys = scene_bindings();
        let sets = keys.len() as u32;
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(sets * INPUTS as u32 + 1),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(sets),
        ];
        // SAFETY: the pool is owned by `resources` right after creation, whose
        // Drop destroys it on every later failure.
        let pool = unsafe {
            device.raw.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(sets + 1)
                    .pool_sizes(&sizes),
                None,
            )
        }?;
        let mut resources = SceneResources {
            programs: programs.clone(),
            extent,
            grid,
            nx_span: masks.nx_span,
            caption: masks.caption,
            fields,
            pool,
            sets: HashMap::new(),
            blend_set: vk::DescriptorSet::null(),
        };
        resources.write_sets(&keys)?;
        Ok(Self {
            resources: Arc::new(resources),
            opening,
            state: SceneState::default(),
            upload: Some(upload),
            replaced: None,
            line: String::new(),
            pending_line: None,
        })
    }

    /// This scene's simulation at the extent of `masks`: its first frame
    /// resamples the current smoke into the new images and continues from
    /// the same step.
    pub(super) fn resized(self, masks: &Masks) -> Result<Self> {
        let mut scene = Self::new(&self.resources.programs, masks, self.opening)?;
        scene.state.steps = self.state.steps;
        scene.replaced = if self.state.seeded {
            Some(Replaced {
                resources: self.resources,
                parity: self.state.parity,
            })
        } else {
            // No frame of this scene has run: it still waits to resample the
            // scene before it, or to seed.
            self.replaced
        };
        Ok(scene)
    }

    /// Makes `text` the stage line the next recorded frame uploads, unless
    /// the line image holds it already. `rasterize` draws a line of the given
    /// width in the scene's caption layout.
    pub(super) fn stage_line(
        &mut self,
        text: &str,
        rasterize: impl FnOnce(u32, CaptionLayout) -> Vec<u8>,
    ) -> Result<()> {
        let current = self
            .pending_line
            .as_ref()
            .map_or(self.line.as_str(), |(pending, _)| pending.as_str());
        if current == text {
            return Ok(());
        }
        let pixels = rasterize(self.resources.extent[0], self.resources.caption);
        let upload = Buffer::new(
            self.resources.programs.device.clone(),
            pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        upload.write(&pixels)?;
        self.pending_line = Some((text.to_owned(), upload));
        Ok(())
    }

    pub(super) fn extent(&self) -> [u32; 2] {
        self.resources.extent
    }

    pub(super) fn resources(&self) -> Arc<SceneResources> {
        self.resources.clone()
    }

    /// Records the steps up to `frame.steps` and the frame's shading, after
    /// the masks' upload and, on the scene's first frame, the seed or the
    /// resample of the scene it replaces. Returns the
    /// state these commands reach; `commit` applies it once the frame is
    /// recorded completely.
    ///
    /// # Safety
    /// `command` is a command buffer of the scene's device in the recording
    /// state, outside any rendering scope, and is submitted on the queue that
    /// ran the scene's earlier frames.
    pub(super) unsafe fn record(
        &self,
        command: vk::CommandBuffer,
        frame: &IntroFrame,
        progress: Option<f32>,
    ) -> SceneState {
        let mut recorder = Recorder {
            resources: &self.resources,
            command,
            bound: None,
        };
        let mut state = self.state;
        // SAFETY: the caller's contract; every dispatch uses this scene's
        // images in the general layout established by `initialize`.
        unsafe {
            if state.seeded {
                recorder.barrier(
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
            } else {
                let upload = self
                    .upload
                    .as_ref()
                    .expect("an unseeded scene keeps its upload");
                recorder.initialize(upload, state.parity, self.opening, self.replaced.as_ref());
                state.seeded = true;
            }
            if let Some((_, line)) = &self.pending_line {
                recorder.upload_line(line);
                state.line_uploaded = true;
            }
            while state.steps < frame.steps {
                if state.steps + 1 == frame.steps {
                    recorder.keep_last_dye(state.parity);
                }
                recorder.step(&mut state.parity, f64::from(state.steps) * STEP, frame.exit);
                state.steps += 1;
            }
            recorder.shade(state, frame, progress.unwrap_or(SWEEP));
            recorder.barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
        }
        state
    }

    /// Applies the state of a completely recorded frame. Returns what that
    /// frame consumed, which it retains.
    pub(super) fn commit(&mut self, state: SceneState) -> Consumed {
        let mut uploads = Vec::new();
        let mut replaced = None;
        if state.seeded && !self.state.seeded {
            uploads.extend(self.upload.take());
            replaced = self.replaced.take().map(|replaced| replaced.resources);
        }
        if state.line_uploaded
            && let Some((text, line)) = self.pending_line.take()
        {
            self.line = text;
            uploads.push(line);
        }
        self.state = SceneState {
            line_uploaded: false,
            ..state
        };
        Consumed {
            _uploads: uploads,
            _replaced: replaced,
        }
    }

    /// Draws the frame over the attachment with the exit transition's opacities.
    ///
    /// # Safety
    /// `command` is recording inside a rendering scope with one colour
    /// attachment of `format` and `extent`, after `record` on the same buffer.
    pub(super) unsafe fn draw(
        &self,
        command: vk::CommandBuffer,
        extent: [u32; 2],
        format: vk::Format,
        reveal: Reveal,
    ) {
        let programs = &self.resources.programs;
        let d = &programs.device.raw;
        let blend = Blend {
            page: PAGE,
            shown: reveal.shown,
            revealed: reveal.revealed,
            linear_target: linear_target(format),
        };
        // SAFETY: the caller's contract.
        unsafe {
            bind_fullscreen(
                &programs.device,
                command,
                programs.vertex,
                programs.blend,
                extent,
            );
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                programs.blend_layout,
                0,
                &[self.resources.blend_set],
                &[],
            );
            d.cmd_push_constants(
                command,
                programs.blend_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytes(&blend),
            );
            d.cmd_draw(command, 3, 1, 0, 0);
        }
    }
}

impl SceneResources {
    fn size(&self, field: Field) -> [u32; 2] {
        let [width, height, _] = self.fields.view(field).extent();
        [width, height]
    }

    /// Allocates and writes a descriptor set for each of `keys` and the blend set.
    fn write_sets(&mut self, keys: &[Bindings]) -> Result<()> {
        let programs = &self.programs;
        let d = &programs.device.raw;
        let mut layouts = vec![programs.compute_sets; keys.len()];
        layouts.push(programs.blend_sets);
        // SAFETY: the pool was sized for these sets; the views outlive the sets.
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )
        }?;
        let sampled = |field| {
            [vk::DescriptorImageInfo::default()
                .sampler(programs.sampler)
                .image_view(self.fields.view(field).handle)
                .image_layout(vk::ImageLayout::GENERAL)]
        };
        for (key, &set) in keys.iter().zip(&sets) {
            let inputs = key.inputs.map(sampled);
            let output = [vk::DescriptorImageInfo::default()
                .image_view(self.fields.storage_view(key.output).handle)
                .image_layout(vk::ImageLayout::GENERAL)];
            let mut writes: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(info)
                })
                .collect();
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(INPUTS as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&output),
            );
            // SAFETY: the set is unused, and every view lives as long as the pool.
            unsafe { d.update_descriptor_sets(&writes, &[]) };
        }
        let blend_set = sets[keys.len()];
        let frame = sampled(Field::Frame);
        // SAFETY: as above.
        unsafe {
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(blend_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&frame)],
                &[],
            );
        }
        self.sets = keys.iter().copied().zip(sets).collect();
        self.blend_set = blend_set;
        Ok(())
    }
}

/// Records one frame's compute work into a host command buffer.
struct Recorder<'a> {
    resources: &'a SceneResources,
    command: vk::CommandBuffer,
    bound: Option<Pass>,
}
impl Recorder<'_> {
    fn grid_aspect(&self) -> f32 {
        self.resources.grid[0] as f32 / self.resources.grid[1] as f32
    }

    /// # Safety
    /// `Scene::record`'s contract.
    unsafe fn barrier(
        &self,
        source: vk::PipelineStageFlags,
        source_access: vk::AccessFlags,
        destination: vk::PipelineStageFlags,
        destination_access: vk::AccessFlags,
    ) {
        // SAFETY: the caller's contract.
        unsafe {
            self.resources.programs.device.raw.cmd_pipeline_barrier(
                self.command,
                source,
                destination,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(source_access)
                    .dst_access_mask(destination_access)],
                &[],
                &[],
            );
        }
    }

    /// Moves every image to the general layout, uploads the masks, clears the
    /// simulation and the stage line, and then resamples the `replaced`
    /// scene's smoke or, for a scene that opens with smoke, seeds the smoke
    /// present at the start.
    ///
    /// # Safety
    /// `Scene::record`'s contract, on the scene's first recorded frame; the
    /// replaced scene's images are in the general layout.
    unsafe fn initialize(
        &mut self,
        upload: &Buffer,
        parity: Parity,
        opening: Opening,
        replaced: Option<&Replaced>,
    ) {
        let resources = self.resources;
        let d = &resources.programs.device.raw;
        let layouts: Vec<_> = resources
            .fields
            .all()
            .map(|view| {
                vk::ImageMemoryBarrier::default()
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(view.image().handle)
                    .subresource_range(view.subresources())
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    )
            })
            .collect();
        let mask = resources.fields.view(Field::Mask).image().handle;
        let [width, height] = resources.extent;
        let cleared: Vec<_> = (0..2)
            .flat_map(|index| {
                [
                    Field::Velocity(index),
                    Field::Dye(index),
                    Field::Pressure(index),
                ]
            })
            .chain([Field::Line])
            .map(|field| resources.fields.view(field))
            .collect();
        // SAFETY: the caller's contract; the images are new and unused.
        unsafe {
            d.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &layouts,
            );
            d.cmd_copy_buffer_to_image(
                self.command,
                upload.handle,
                mask,
                vk::ImageLayout::GENERAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(color_layers())
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })],
            );
            for view in cleared {
                d.cmd_clear_color_image(
                    self.command,
                    view.image().handle,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearColorValue::default(),
                    &[view.subresources()],
                );
            }
            if let Some(replaced) = replaced {
                self.resample(replaced, parity);
            }
            self.barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
            if replaced.is_none() {
                if opening == Opening::Smoke {
                    let constants = Constants {
                        aspect: self.grid_aspect(),
                        ..Default::default()
                    };
                    self.dispatch(Pass::Seed, seed_bindings(parity), &constants);
                }
                self.keep_last_dye(parity);
            }
        }
    }

    /// Scales the fields a step carries over, velocity, pressure, the dye
    /// and the last dye, from the replaced scene into this one's images at
    /// `parity`, after the clears that precede it.
    ///
    /// # Safety
    /// `initialize`'s contract.
    unsafe fn resample(&self, replaced: &Replaced, parity: Parity) {
        let from = &replaced.resources;
        let to = self.resources;
        let carried = [
            (
                Field::Velocity(replaced.parity.velocity),
                Field::Velocity(parity.velocity),
            ),
            (
                Field::Pressure(replaced.parity.pressure),
                Field::Pressure(parity.pressure),
            ),
            (Field::Dye(replaced.parity.dye), Field::Dye(parity.dye)),
            (Field::LastDye, Field::LastDye),
        ];
        // SAFETY: the caller's contract; the barrier orders the replaced
        // scene's last writes and these images' clears before the blits.
        unsafe {
            self.barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            );
            for (source, target) in carried {
                to.programs.device.raw.cmd_blit_image(
                    self.command,
                    from.fields.view(source).image().handle,
                    vk::ImageLayout::GENERAL,
                    to.fields.view(target).image().handle,
                    vk::ImageLayout::GENERAL,
                    &[vk::ImageBlit::default()
                        .src_subresource(color_layers())
                        .src_offsets([vk::Offset3D::default(), far_corner(from.size(source))])
                        .dst_subresource(color_layers())
                        .dst_offsets([vk::Offset3D::default(), far_corner(to.size(target))])],
                    vk::Filter::LINEAR,
                );
            }
        }
    }

    /// Copies the current dye into the last dye, which then holds the state
    /// before the next step.
    ///
    /// # Safety
    /// `Scene::record`'s contract.
    unsafe fn keep_last_dye(&self, parity: Parity) {
        let fields = &self.resources.fields;
        let [width, height] = self.resources.size(Field::LastDye);
        // SAFETY: the caller's contract; both images are in the general layout.
        unsafe {
            self.barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            );
            self.resources.programs.device.raw.cmd_copy_image(
                self.command,
                fields.view(Field::Dye(parity.dye)).image().handle,
                vk::ImageLayout::GENERAL,
                fields.view(Field::LastDye).image().handle,
                vk::ImageLayout::GENERAL,
                &[vk::ImageCopy::default()
                    .src_subresource(color_layers())
                    .dst_subresource(color_layers())
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })],
            );
            self.barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
        }
    }

    /// Copies a rasterized stage line into the line image, after the frames
    /// that sampled it.
    ///
    /// # Safety
    /// `Scene::record`'s contract, after the scene's first frame initialized it.
    unsafe fn upload_line(&mut self, line: &Buffer) {
        let resources = self.resources;
        let image = resources.fields.view(Field::Line).image().handle;
        let [width, height] = resources.size(Field::Line);
        // SAFETY: the caller's contract; the image is in the general layout.
        unsafe {
            self.barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            resources.programs.device.raw.cmd_copy_buffer_to_image(
                self.command,
                line.handle,
                image,
                vk::ImageLayout::GENERAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(color_layers())
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })],
            );
            self.barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
        }
    }

    /// # Safety
    /// `Scene::record`'s contract.
    unsafe fn step(&mut self, parity: &mut Parity, time: f64, exit: Option<f64>) {
        let moment = timeline::moment(time, exit);
        let base = Constants {
            aspect: self.grid_aspect(),
            time: time as f32,
            dt: STEP as f32,
            exit_fade: moment.exit_fade,
            solid_strength: moment.solid_strength,
            light: moment.light,
            exhale: moment.exhale,
            gust: moment.gust,
            carry: PRESSURE_CARRY,
            ..Default::default()
        };
        step_schedule(parity, |stage, bindings| {
            let constants = match stage {
                Stage::AdvectVelocity => Constants {
                    dissipation: [VELOCITY_DISSIPATION, VELOCITY_DISSIPATION, 0.0, 0.0],
                    solid_decay: VELOCITY_SOLID_DECAY,
                    ..base
                },
                Stage::AdvectDye => Constants {
                    dissipation: [
                        DENSITY_DISSIPATION + moment.exit_fade * EXIT_DENSITY_DISSIPATION,
                        HEAT_DISSIPATION,
                        0.0,
                        0.0,
                    ],
                    solid_decay: DYE_SOLID_DECAY,
                    ..base
                },
                _ => base,
            };
            // SAFETY: the caller's contract.
            unsafe { self.dispatch(stage.pass(), bindings, &constants) };
        });
    }

    /// # Safety
    /// `Scene::record`'s contract.
    unsafe fn shade(&mut self, state: SceneState, frame: &IntroFrame, progress: f32) {
        let moment = timeline::moment(frame.time, frame.exit);
        let parity = state.parity;
        let [width, height] = self.resources.extent;
        let caption = self.resources.caption;
        let constants = Constants {
            nx_span: self.resources.nx_span,
            aspect: width as f32 / height as f32,
            time: frame.time as f32,
            exit_fade: moment.exit_fade,
            light: moment.light,
            condense: moment.condense,
            sweep: moment.sweep,
            glitch: moment.glitch,
            appear: moment.appear,
            caption: frame.caption,
            progress,
            bar_row: caption.bar_row,
            bar_width: caption.bar_width,
            bar_thickness: caption.bar_thickness,
            line_row: caption.line_row as f32,
            ..Default::default()
        };
        // The frame shows the smoke between the last two steps, as far
        // between them as its smoke time is past the last one, so that the
        // smoke moves on every frame whatever the frame rate.
        let between = Constants {
            step_fraction: ((frame.smoke_time - f64::from(state.steps) * STEP) / STEP)
                .clamp(0.0, 1.0) as f32,
            ..Default::default()
        };
        // SAFETY: the caller's contract.
        unsafe {
            self.dispatch(Pass::Show, show_bindings(parity), &between);
            self.fill_shown_dye_levels();
            self.dispatch(Pass::Shade, shade_bindings(parity), &constants);
        }
    }

    /// Fills the shown dye's mip chain for the shade pass's light marches,
    /// halving each level from the one above it with a linear blit.
    ///
    /// # Safety
    /// `Scene::record`'s contract.
    unsafe fn fill_shown_dye_levels(&self) {
        let resources = self.resources;
        let image = resources.fields.view(Field::ShownDye).image().handle;
        let level = |level| vk::ImageSubresourceLayers {
            mip_level: level,
            ..color_layers()
        };
        let mut size = resources.size(Field::ShownDye);
        // SAFETY: the caller's contract; the dye is in the general layout,
        // and the barriers order each level's write before the next read.
        unsafe {
            self.barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            );
            for target in 1..DYE_LEVELS {
                if target > 1 {
                    self.barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
                let smaller = size.map(|n| (n / 2).max(1));
                resources.programs.device.raw.cmd_blit_image(
                    self.command,
                    image,
                    vk::ImageLayout::GENERAL,
                    image,
                    vk::ImageLayout::GENERAL,
                    &[vk::ImageBlit::default()
                        .src_subresource(level(target - 1))
                        .src_offsets([vk::Offset3D::default(), far_corner(size)])
                        .dst_subresource(level(target))
                        .dst_offsets([vk::Offset3D::default(), far_corner(smaller)])],
                    vk::Filter::LINEAR,
                );
                size = smaller;
            }
            self.barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ,
            );
        }
    }

    /// # Safety
    /// `Scene::record`'s contract; `bindings` is one of `scene_bindings`.
    unsafe fn dispatch(&mut self, pass: Pass, bindings: Bindings, constants: &Constants) {
        let resources = self.resources;
        let programs = &resources.programs;
        let d = &programs.device.raw;
        let [width, height] = resources.size(bindings.output);
        // SAFETY: the caller's contract; the set exists for every scheduled binding.
        unsafe {
            if self.bound != Some(pass) {
                programs.device.shaders.cmd_bind_shaders(
                    self.command,
                    &[vk::ShaderStageFlags::COMPUTE],
                    &[programs.passes[pass as usize]],
                );
                self.bound = Some(pass);
            }
            d.cmd_bind_descriptor_sets(
                self.command,
                vk::PipelineBindPoint::COMPUTE,
                programs.compute_layout,
                0,
                &[resources.sets[&bindings]],
                &[],
            );
            d.cmd_push_constants(
                self.command,
                programs.compute_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes(constants),
            );
            d.cmd_dispatch(
                self.command,
                width.div_ceil(GROUP),
                height.div_ceil(GROUP),
                1,
            );
            self.barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
        }
    }
}
