//! The slow mist behind the library, in the colour of the selected game.
//!
//! A compute pass draws the density of three banks of mist into a small
//! image, about 30 times a second. Each frame then lights that image over the
//! whole output, so a colour change is as smooth as the display.
use crate::{
    Device, Error, Overlay, OverlayContext, OverlayPrepareContext, OverlayResources,
    OverlayRetained, Result,
    graphics::ImageView,
    overlay_pass::{ShaderStage, bind_fullscreen, bytes, create_shaders, image, linear_target},
};
use ash::vk;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// The size of the banks' image. Mist has no detail a larger one would show.
const BANKS: [u32; 2] = [480, 270];
/// Seconds between two drawings of the banks.
const BANKS_INTERVAL: f32 = 1. / 30.;
/// The pixels a compute group covers on each side.
const GROUP: u32 = 8;
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::COMPUTE.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

/// How the mist looks in one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MistFrame {
    /// The light's linear colour.
    pub colour: [f32; 3],
    /// How strongly the light shines, from 0 to 1.
    pub brightness: f32,
    /// How much of what is under the mist it covers, from 0 to 1.
    pub opacity: f32,
    /// The mist's own time, in seconds.
    pub time: f32,
}

/// Push constants of the compute pass; mirrors `Constants` in banks.comp.
#[repr(C)]
#[derive(Clone, Copy)]
struct Constants {
    time: f32,
    aspect: f32,
}
/// Push constants of the draw; mirrors `Light` in light.frag.
#[repr(C)]
#[derive(Clone, Copy)]
struct Light {
    colour: [f32; 3],
    brightness: f32,
    opacity: f32,
    aspect: f32,
    linear_target: f32,
}

fn push_range() -> vk::PushConstantRange {
    vk::PushConstantRange::default()
        .stage_flags(STAGES)
        .size(size_of::<Light>() as u32)
}

/// The banks as an image shows them: their time and the output's aspect.
#[derive(Clone, Copy, PartialEq)]
struct Drawn {
    time: f32,
    aspect: f32,
}
impl Drawn {
    /// No output has this aspect.
    const NOTHING: Self = Self {
        time: 0.,
        aspect: 0.,
    };
    const fn to_bits(self) -> u64 {
        (self.time.to_bits() as u64) << 32 | self.aspect.to_bits() as u64
    }
    fn from_bits(bits: u64) -> Self {
        Self {
            time: f32::from_bits((bits >> 32) as u32),
            aspect: f32::from_bits(bits as u32),
        }
    }
}

/// The mist's native resources, retained by every frame that uses them.
struct Resources {
    device: Arc<Device>,
    sets: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    sampler: vk::Sampler,
    banks_shader: vk::ShaderEXT,
    vertex: vk::ShaderEXT,
    light_shader: vk::ShaderEXT,
    banks: Arc<ImageView>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// The `Drawn` of the last submitted drawing of the banks. Presentation
    /// reports a submission through the resources the frame retains, which
    /// are shared; both run on the presenting thread.
    drawn: AtomicU64,
}
impl Resources {
    fn new(device: Arc<Device>) -> Result<Self> {
        let banks = image(
            &device,
            BANKS,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        )?;
        let mut resources = Self {
            device,
            sets: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            sampler: vk::Sampler::null(),
            banks_shader: vk::ShaderEXT::null(),
            vertex: vk::ShaderEXT::null(),
            light_shader: vk::ShaderEXT::null(),
            banks,
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            drawn: AtomicU64::new(Drawn::NOTHING.to_bits()),
        };
        let written = vk::DescriptorType::STORAGE_IMAGE;
        let sampled = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(written)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(sampled)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let sizes = [written, sampled].map(|kind| {
            vk::DescriptorPoolSize::default()
                .ty(kind)
                .descriptor_count(1)
        });
        // SAFETY: each handle is stored in `resources` as soon as it exists,
        // and its Drop destroys the non-null ones if a later creation fails.
        // The set is new, and its view lives as long as the pool.
        unsafe {
            let d = &resources.device.raw;
            resources.sets = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            resources.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[resources.sets])
                    .push_constant_ranges(&[push_range()]),
                None,
            )?;
            resources.sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            resources.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&sizes)
                    .max_sets(1),
                None,
            )?;
            resources.set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(resources.pool)
                    .set_layouts(&[resources.sets]),
            )?[0];
            let banks = [vk::DescriptorImageInfo::default()
                .sampler(resources.sampler)
                .image_view(resources.banks.handle)
                .image_layout(vk::ImageLayout::GENERAL)];
            let writes = [(0, written), (1, sampled)].map(|(binding, kind)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(resources.set)
                    .dst_binding(binding)
                    .descriptor_type(kind)
                    .image_info(&banks)
            });
            d.update_descriptor_sets(&writes, &[]);
        }
        let shaders = create_shaders(
            &resources.device,
            &[
                ShaderStage {
                    stage: vk::ShaderStageFlags::COMPUTE,
                    next: vk::ShaderStageFlags::empty(),
                    code: include_bytes!("../shaders/mist/banks.comp.spv"),
                },
                ShaderStage {
                    stage: vk::ShaderStageFlags::VERTEX,
                    next: vk::ShaderStageFlags::FRAGMENT,
                    code: include_bytes!("../shaders/fullscreen.vert.spv"),
                },
                ShaderStage {
                    stage: vk::ShaderStageFlags::FRAGMENT,
                    next: vk::ShaderStageFlags::empty(),
                    code: include_bytes!("../shaders/mist/light.frag.spv"),
                },
            ],
            resources.sets,
            push_range(),
        )?;
        [
            resources.banks_shader,
            resources.vertex,
            resources.light_shader,
        ] = [shaders[0], shaders[1], shaders[2]];
        Ok(resources)
    }

    /// Records a drawing of the banks as `drawn` describes them.
    ///
    /// # Safety
    /// `command` is a command buffer of the resources' device in the
    /// recording state, outside any rendering scope, and is submitted on the
    /// queue that ran the earlier frames.
    unsafe fn draw_banks(&self, command: vk::CommandBuffer, drawn: Drawn) {
        let d = &self.device.raw;
        let constants = Constants {
            time: drawn.time,
            aspect: drawn.aspect,
        };
        let banks = vk::ImageMemoryBarrier::default()
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.banks.image().handle)
            .subresource_range(self.banks.subresources())
            .new_layout(vk::ImageLayout::GENERAL);
        // SAFETY: the caller's contract. The dispatch writes every pixel, so
        // the image's earlier content may be discarded; the barriers order it
        // after the earlier frames' reads and before this frame's.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[banks
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE)],
            );
            self.device.shaders.cmd_bind_shaders(
                command,
                &[vk::ShaderStageFlags::COMPUTE],
                &[self.banks_shader],
            );
            self.bind(command, vk::PipelineBindPoint::COMPUTE, &constants);
            let [columns, rows] = BANKS.map(|size| size.div_ceil(GROUP));
            d.cmd_dispatch(command, columns, rows, 1);
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[banks
                    .old_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
            );
        }
    }

    /// Binds the one descriptor set and pushes a pass's constants.
    ///
    /// # Safety
    /// `command` is a command buffer of the resources' device in the
    /// recording state; `constants` is `Constants` or `Light`.
    unsafe fn bind<T: Copy>(
        &self,
        command: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        constants: &T,
    ) {
        let d = &self.device.raw;
        // SAFETY: the caller's contract.
        unsafe {
            d.cmd_bind_descriptor_sets(command, point, self.layout, 0, &[self.set], &[]);
            d.cmd_push_constants(command, self.layout, STAGES, 0, bytes(constants));
        }
    }
}
impl Drop for Resources {
    fn drop(&mut self) {
        // SAFETY: every frame that used these objects retains this owner
        // until the frame's fence signals.
        unsafe {
            for shader in [self.banks_shader, self.vertex, self.light_shader] {
                if shader != vk::ShaderEXT::null() {
                    self.device.shaders.destroy_shader(shader, None);
                }
            }
            let d = &self.device.raw;
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.sets, None);
        }
    }
}

pub struct MistRenderer(Arc<Resources>);
impl MistRenderer {
    pub fn new(device: Arc<Device>) -> Result<Self> {
        Resources::new(device).map(|resources| Self(Arc::new(resources)))
    }
    /// The mist at `frame`, for one present.
    pub fn overlay(&self, frame: MistFrame) -> MistOverlay<'_> {
        MistOverlay {
            resources: &self.0,
            frame,
            drawn: None,
        }
    }
}

pub struct MistOverlay<'a> {
    resources: &'a Arc<Resources>,
    frame: MistFrame,
    /// The banks `prepare` recorded a drawing of.
    drawn: Option<Drawn>,
}

/// What a frame retains until its fence signals.
struct Retained {
    resources: Arc<Resources>,
    drawn: Option<Drawn>,
}
impl OverlayRetained for Retained {
    fn submitted(&self) {
        if let Some(drawn) = self.drawn {
            self.resources
                .drawn
                .store(drawn.to_bits(), Ordering::Relaxed);
        }
    }
}

fn aspect([width, height]: [u32; 2]) -> f32 {
    width as f32 / height as f32
}

impl Overlay for MistOverlay<'_> {
    fn prepare(&mut self, context: OverlayPrepareContext<'_>) -> Result<()> {
        if !std::ptr::eq(context.device, &*self.resources.device) {
            return Err(Error::Message("mist: foreign device".into()));
        }
        let wanted = Drawn {
            time: self.frame.time,
            aspect: aspect(context.extent),
        };
        let last = Drawn::from_bits(self.resources.drawn.load(Ordering::Relaxed));
        let due = wanted.aspect != last.aspect || (wanted.time - last.time).abs() >= BANKS_INTERVAL;
        self.drawn = due.then_some(wanted);
        if let Some(drawn) = self.drawn {
            // SAFETY: the host records this command buffer outside rendering
            // and submits it on its one queue, as the preparation context
            // guarantees.
            unsafe { self.resources.draw_banks(context.command_buffer, drawn) };
        }
        Ok(())
    }

    fn replaces_background(&self) -> bool {
        self.frame.opacity >= 1.
    }

    fn record(&mut self, context: OverlayContext<'_>) -> Result<Option<OverlayResources>> {
        let resources = self.resources;
        let MistFrame {
            colour,
            brightness,
            opacity,
            time: _,
        } = self.frame;
        let light = Light {
            colour,
            brightness,
            opacity,
            aspect: aspect(context.extent),
            linear_target: linear_target(context.format),
        };
        // SAFETY: the host calls record inside its rendering scope with one
        // colour attachment of `extent`, after `prepare` on the same buffer.
        unsafe {
            bind_fullscreen(
                &resources.device,
                context.command_buffer,
                resources.vertex,
                resources.light_shader,
                context.extent,
            );
            resources.bind(
                context.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                &light,
            );
            resources
                .device
                .raw
                .cmd_draw(context.command_buffer, 3, 1, 0, 0);
        }
        Ok(Some(Arc::new(Retained {
            resources: resources.clone(),
            drawn: self.drawn.take(),
        })))
    }
}
