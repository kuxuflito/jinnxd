use super::*;
use crate::{
    Error, Result,
    compute::{
        ComputeCompiler, Priority, ProgramCompileRejected, ProgramCompileTicket, ProgramSource,
        ProgramStatus,
    },
};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmaaQuality {
    Low,
    Medium,
    High,
    Ultra,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PostprocessKind {
    Fxaa,
    Smaa {
        quality: SmaaQuality,
        extent: [u32; 2],
    },
    Area,
    Fsr,
}
/// Rectangle endpoints in pixels; reversing an axis flips it in the shader.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PostprocessRect {
    pub(crate) x1: i32,
    pub(crate) x2: i32,
    pub(crate) y1: i32,
    pub(crate) y2: i32,
}
impl PostprocessRect {
    fn values(self) -> [f32; 4] {
        [
            self.x1 as f32,
            self.x2 as f32,
            self.y1 as f32,
            self.y2 as f32,
        ]
    }
    fn validate(self, extent: [u32; 3]) -> Result<()> {
        if self.x1 == self.x2
            || self.y1 == self.y2
            || [self.x1, self.x2]
                .iter()
                .any(|x| *x < 0 || *x as u32 > extent[0])
            || [self.y1, self.y2]
                .iter()
                .any(|y| *y < 0 || *y as u32 > extent[1])
        {
            return Err(Error::Unsupported("postprocessing rectangle extent"));
        }
        Ok(())
    }
}
#[derive(Debug)]
pub(crate) enum PostprocessPrepareError {
    Unsupported(&'static str),
    Compile(ProgramCompileRejected),
}
#[expect(
    clippy::large_enum_variant,
    reason = "the ready poll result transfers ownership of the prepared postprocess resources"
)]
pub(crate) enum PostprocessStatus {
    Pending,
    Ready(Postprocess),
    Failed(Arc<Error>),
    Cancelled,
}
pub(crate) struct PostprocessTicket {
    kind: PostprocessKind,
    tickets: Vec<ProgramCompileTicket>,
    images: Arc<MemoryAllocationDomain>,
    staging: Arc<MemoryAllocationDomain>,
}
impl PostprocessTicket {
    pub(crate) fn poll(&self) -> PostprocessStatus {
        let mut programs = [None, None, None];
        let mut pending = false;
        for (slot, ticket) in programs.iter_mut().zip(&self.tickets) {
            match ticket.poll() {
                ProgramStatus::Ready(program) => *slot = Some(program),
                ProgramStatus::Pending => pending = true,
                ProgramStatus::Failed(error) => return PostprocessStatus::Failed(error),
                ProgramStatus::CaptureRequired(_) => {
                    return PostprocessStatus::Failed(std::sync::Arc::new(
                        crate::Error::InvalidComputeInput(
                            "host postprocessing requested guest capture",
                        ),
                    ));
                }
                ProgramStatus::Cancelled => return PostprocessStatus::Cancelled,
            }
        }
        if pending {
            PostprocessStatus::Pending
        } else {
            PostprocessStatus::Ready(Postprocess {
                kind: self.kind,
                programs,
                sampler: None,
                scratch: vec![],
                tables: None,
                images: self.images.clone(),
                staging: self.staging.clone(),
                pipeline: HelperPipeline::default(),
            })
        }
    }
}
/// Effects prepared by compilation workers; captures retain resources through completion.
pub(crate) struct Postprocess {
    kind: PostprocessKind,
    programs: [Option<Arc<ShaderProgram>>; 3],
    sampler: Option<Arc<NativeSampler>>,
    scratch: Vec<ScratchImage>,
    tables: Option<SmaaTables>,
    images: Arc<MemoryAllocationDomain>,
    staging: Arc<MemoryAllocationDomain>,
    /// Retains descriptor bindings across this effect's dispatches.
    pipeline: HelperPipeline,
}
struct SmaaTables {
    area: Arc<ImageView>,
    search: Arc<ImageView>,
}
#[derive(Clone)]
struct ScratchImage {
    sampled: Arc<ImageView>,
    storage: Arc<ImageView>,
}
struct EffectModule {
    bytes: &'static [u8],
    local_size: [u32; 3],
    texture_bindings: &'static [u32],
    uniform_binding: u32,
    uniform_size: u64,
}
impl Postprocess {
    /// Forgets the source: the views bound last and the scratch images that hold
    /// its last frame. The next frame binds and makes its own.
    pub(crate) fn release_source(&mut self) {
        self.pipeline = HelperPipeline::default();
        self.scratch.clear();
    }
    pub(crate) fn prepare(
        compiler: &ComputeCompiler,
        kind: PostprocessKind,
        images: Arc<MemoryAllocationDomain>,
        staging: Arc<MemoryAllocationDomain>,
    ) -> std::result::Result<PostprocessTicket, PostprocessPrepareError> {
        if compiler.native_device().is_none() {
            return Err(PostprocessPrepareError::Unsupported(
                "native postprocessing requires a device",
            ));
        }
        let device = compiler.native_device().unwrap();
        if images.class() != MemoryPoolClass::OptimalImage
            || staging.class() != MemoryPoolClass::Buffer
            || !Arc::ptr_eq(images.device(), device)
            || !Arc::ptr_eq(staging.device(), device)
        {
            return Err(PostprocessPrepareError::Unsupported(
                "postprocessing allocation owners",
            ));
        }
        if matches!(
            kind,
            PostprocessKind::Smaa {
                extent: [0, _] | [_, 0],
                ..
            }
        ) {
            return Err(PostprocessPrepareError::Unsupported(
                "SMAA specialization extent",
            ));
        }
        let modules: &[EffectModule] = match kind {
            PostprocessKind::Fxaa => &[EffectModule {
                bytes: include_bytes!("../../shaders/postprocessing/Fxaa.spv"),
                local_size: [16, 16, 1],
                texture_bindings: &[1],
                uniform_binding: 2,
                uniform_size: 8,
            }],
            PostprocessKind::Smaa { .. } => &[
                EffectModule {
                    bytes: include_bytes!("../../shaders/postprocessing/SmaaEdge.spv"),
                    local_size: [16, 16, 1],
                    texture_bindings: &[1],
                    uniform_binding: 2,
                    uniform_size: 8,
                },
                EffectModule {
                    bytes: include_bytes!("../../shaders/postprocessing/SmaaBlend.spv"),
                    local_size: [16, 16, 1],
                    texture_bindings: &[1, 3, 4],
                    uniform_binding: 2,
                    uniform_size: 8,
                },
                EffectModule {
                    bytes: include_bytes!("../../shaders/postprocessing/SmaaNeighbour.spv"),
                    local_size: [16, 16, 1],
                    texture_bindings: &[1, 3],
                    uniform_binding: 2,
                    uniform_size: 8,
                },
            ],
            PostprocessKind::Area => &[EffectModule {
                bytes: include_bytes!("../../shaders/postprocessing/AreaScaling.spv"),
                local_size: [16, 16, 1],
                texture_bindings: &[1],
                uniform_binding: 2,
                uniform_size: 32,
            }],
            PostprocessKind::Fsr => &[
                EffectModule {
                    bytes: include_bytes!("../../shaders/postprocessing/FsrScaling.spv"),
                    local_size: [64, 1, 1],
                    texture_bindings: &[1],
                    uniform_binding: 2,
                    uniform_size: 40,
                },
                EffectModule {
                    bytes: include_bytes!("../../shaders/postprocessing/FsrSharpening.spv"),
                    local_size: [64, 1, 1],
                    texture_bindings: &[1],
                    uniform_binding: 4,
                    uniform_size: 4,
                },
            ],
        };
        let mut tickets = Vec::with_capacity(modules.len());
        for module in modules {
            let mut descriptors = vec![
                declaration(
                    0,
                    module.uniform_binding,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    module.uniform_size,
                ),
                declaration(3, 0, vk::DescriptorType::STORAGE_IMAGE, 0),
            ];
            descriptors.extend(module.texture_bindings.iter().map(|binding| {
                declaration(2, *binding, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 0)
            }));
            // Embedded modules use scalar 32-bit SMAA quality and size constants.
            // Specialization does not alter their resource layout or local size.
            let source = unsafe {
                let mut stage = StageSource::new(
                    vk::ShaderStageFlags::COMPUTE,
                    module
                        .bytes
                        .chunks_exact(4)
                        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                        .collect(),
                )
                .expect("maintained postprocessing module");
                if let PostprocessKind::Smaa { quality, extent } = kind {
                    let selected = match quality {
                        SmaaQuality::Low => 0,
                        SmaaQuality::Medium => 1,
                        SmaaQuality::High => 2,
                        SmaaQuality::Ultra => 3,
                    };
                    let mut values: Vec<_> =
                        (0..4).map(|id| (id, u32::from(id == selected))).collect();
                    values.extend([
                        (4, (extent[0] as f32).to_bits()),
                        (5, (extent[1] as f32).to_bits()),
                    ]);
                    stage = stage
                        .with_specialization(values)
                        .expect("SMAA specialization constants");
                }
                ProgramSource::new(
                    vec![stage],
                    ShaderLayout {
                        descriptors,
                        push_constants: vec![],
                    },
                    Some(module.local_size),
                )
                .expect("maintained postprocessing layout")
            };
            tickets.push(
                compiler
                    .try_prepare_program(source, Priority::Demand)
                    .map_err(PostprocessPrepareError::Compile)?,
            );
        }
        Ok(PostprocessTicket {
            kind,
            tickets,
            images,
            staging,
        })
    }
    fn program(&self, index: usize) -> Arc<ShaderProgram> {
        self.programs[index]
            .as_ref()
            .expect("prepared effect stage")
            .clone()
    }
    fn view(&self, view: &ImageView, output: bool) -> Result<()> {
        let program = self.programs[0].as_ref().expect("prepared effect stage");
        let usage = if output {
            vk::ImageUsageFlags::STORAGE
        } else {
            vk::ImageUsageFlags::SAMPLED
        };
        if !Arc::ptr_eq(view.image.device(), program.device())
            || view.kind != vk::ImageViewType::TYPE_2D
            || (output && view.range.level_count != 1)
            || view.range.layer_count != 1
            || view.range.aspect_mask != vk::ImageAspectFlags::COLOR
            || view.image.info().samples != vk::SampleCountFlags::TYPE_1
            || !view.usage().contains(usage)
            || view.integer_color()
            || (output
                && (view.format() != vk::Format::R8G8B8A8_UNORM || !view.identity_components()))
        {
            return Err(Error::Unsupported(
                "postprocessing view device/shape/format/usage",
            ));
        }
        let properties = unsafe {
            program
                .device()
                .instance
                .raw
                .get_physical_device_format_properties(program.device().physical, view.format())
        };
        let features = if output {
            vk::FormatFeatureFlags::STORAGE_IMAGE
        } else {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
        };
        if !properties.optimal_tiling_features.contains(features) {
            return Err(Error::Unsupported("postprocessing view format features"));
        }
        Ok(())
    }
    fn pair(&self, source: &ImageView, destination: &ImageView) -> Result<()> {
        self.view(source, false)?;
        self.view(destination, true)?;
        if Arc::ptr_eq(source.image(), destination.image())
            && overlap(
                source.range.base_mip_level,
                source.range.level_count,
                destination.range.base_mip_level,
                destination.range.level_count,
            )
            && overlap(
                source.range.base_array_layer,
                source.range.layer_count,
                destination.range.base_array_layer,
                destination.range.layer_count,
            )
        {
            return Err(Error::Unsupported("postprocessing source/output overlap"));
        }
        Ok(())
    }
    /// Replaces ready programs while retaining reusable resources on this device.
    /// Existing captures keep their previous programs and scratch images.
    pub(crate) fn reconfigure(&mut self, replacement: Postprocess) -> Result<()> {
        let same_family = matches!(
            (self.kind, replacement.kind),
            (PostprocessKind::Fxaa, PostprocessKind::Fxaa)
                | (PostprocessKind::Smaa { .. }, PostprocessKind::Smaa { .. })
                | (PostprocessKind::Area, PostprocessKind::Area)
                | (PostprocessKind::Fsr, PostprocessKind::Fsr)
        );
        if !same_family
            || !Arc::ptr_eq(
                self.programs[0].as_ref().unwrap().device(),
                replacement.programs[0].as_ref().unwrap().device(),
            )
        {
            return Err(Error::Unsupported(
                "postprocessing reconfiguration device/kind",
            ));
        }
        self.kind = replacement.kind;
        self.programs = replacement.programs;
        self.images = replacement.images;
        self.staging = replacement.staging;
        // Setting SMAA quality discards scratch even for the same value.
        // Captured commands retain their views independently.
        if matches!(self.kind, PostprocessKind::Smaa { .. }) {
            self.scratch.clear();
        }
        Ok(())
    }
    pub(crate) fn initialize(&mut self, commands: &mut dyn EffectCommands) -> Result<()> {
        if matches!(self.kind, PostprocessKind::Smaa { .. }) && self.tables.is_none() {
            let mut creation = commands.image_creation()?;
            let area = self.table(
                &mut creation,
                [160, 560],
                vk::Format::R8G8_UNORM,
                include_bytes!("../../shaders/postprocessing/SmaaAreaTexture.bin"),
            )?;
            let search = self.table(
                &mut creation,
                [64, 16],
                vk::Format::R8_UNORM,
                include_bytes!("../../shaders/postprocessing/SmaaSearchTexture.bin"),
            )?;
            self.tables = Some(SmaaTables { area, search });
        }
        Ok(())
    }
    fn sampler(&mut self) -> Result<Arc<NativeSampler>> {
        if self.sampler.is_none() {
            self.sampler = Some(NativeSampler::new(
                self.programs[0].as_ref().unwrap().device().clone(),
                &SamplerInfo {
                    min: vk::Filter::LINEAR,
                    mag: vk::Filter::LINEAR,
                    lod: [0.0, 0.0],
                    ..Default::default()
                },
            )?);
        }
        Ok(self.sampler.as_ref().unwrap().clone())
    }
    fn scratch(
        &mut self,
        commands: &mut dyn EffectCommands,
        extent: [u32; 3],
        source: &ImageView,
        count: usize,
    ) -> Result<Vec<ScratchImage>> {
        let format = source.format();
        let components = source.component_mapping();
        if self.scratch.len() != count
            || self.scratch.iter().any(|view| {
                let cached = view.sampled.component_mapping();
                // SMAA keeps the initial format and swizzle until its extent
                // or quality changes. FSR also recreates scratch when either changes.
                view.sampled.extent() != extent
                    || (self.kind == PostprocessKind::Fsr
                        && (view.sampled.format() != format
                            || cached.r != components.r
                            || cached.g != components.g
                            || cached.b != components.b
                            || cached.a != components.a))
            })
        {
            let mut info = ImageInfo::color([extent[0], extent[1]]);
            info.format = format;
            info.usage |= vk::ImageUsageFlags::STORAGE;
            let mut creation = commands.image_creation()?;
            self.scratch = (0..count)
                .map(|_| {
                    let image =
                        creation.allocate(&self.images, info, &[vk::Format::R8G8B8A8_UNORM])?;
                    let sampled = image.view(ViewInfo {
                        kind: vk::ImageViewType::TYPE_2D,
                        aspect: vk::ImageAspectFlags::COLOR,
                        mips: 0..1,
                        layers: 0..1,
                        components,
                    })?;
                    let storage = image.view_with_format(
                        ViewInfo {
                            kind: vk::ImageViewType::TYPE_2D,
                            aspect: vk::ImageAspectFlags::COLOR,
                            mips: 0..1,
                            layers: 0..1,
                            components: vk::ComponentMapping::default(),
                        },
                        vk::Format::R8G8B8A8_UNORM,
                    )?;
                    Ok(ScratchImage { sampled, storage })
                })
                .collect::<Result<_>>()?;
        }
        Ok(self.scratch.clone())
    }
    /// The effect's parameters, reserved on the recording command buffer.
    fn uniform(commands: &mut dyn EffectCommands, values: &[f32]) -> Result<DescriptorElement> {
        // FSR's ten parameters are the most an effect passes.
        let mut words = [0; 10];
        for (word, value) in words.iter_mut().zip(values) {
            *word = value.to_bits();
        }
        Ok(DescriptorElement::Buffer(
            commands.parameters(&words[..values.len()])?,
        ))
    }
    /// Applies the effect to the complete source. Scaling and crop follow in the caller.
    pub(crate) fn anti_alias(
        &mut self,
        commands: &mut dyn EffectCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    ) -> Result<()> {
        self.pair(&source, &destination)?;
        if !matches!(
            source.format(),
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
        ) || destination.image().info().format != source.format()
        {
            return Err(Error::Unsupported(
                "postprocessing effect scratch interpretation",
            ));
        }
        let extent = source.extent();
        if extent != destination.extent() {
            return Err(Error::Unsupported("postprocessing effect extent"));
        }
        match self.kind {
            PostprocessKind::Fxaa => {}
            PostprocessKind::Smaa {
                extent: specialized,
                ..
            } if specialized == [extent[0], extent[1]] => {}
            _ => {
                return Err(Error::Unsupported(
                    "postprocessing effect kind/specialized extent",
                ));
            }
        }
        let sampler = self.sampler()?;
        let uniform = Self::uniform(commands, &[extent[0] as f32, extent[1] as f32])?;
        let groups = [extent[0].div_ceil(64), extent[1].div_ceil(64), 1];
        if self.kind == PostprocessKind::Fxaa {
            commands.record_on(
                dispatch(
                    self.program(0),
                    uniform,
                    2,
                    &[(1, source)],
                    destination,
                    sampler,
                    groups,
                ),
                &mut self.pipeline,
            )?;
            commands.finish_helper();
            return Ok(());
        }
        let tables = self
            .tables
            .as_ref()
            .ok_or(Error::Unsupported("SMAA lookup tables not initialized"))?;
        let area = tables.area.clone();
        let search = tables.search.clone();
        let scratch = self.scratch(commands, extent, &source, 2)?;
        let edge = scratch[0].clone();
        let blend = scratch[1].clone();
        // Clear to black with an alpha channel of one through the parent view.
        // These values are unchanged by SRGB; compute writes use UNORM aliases.
        for view in [&edge.sampled, &blend.sampled] {
            commands.record(RenderCommand::ClearColor {
                view: view.clone(),
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })?;
        }
        commands.record_on(
            dispatch(
                self.program(0),
                uniform.clone(),
                2,
                &[(1, source.clone())],
                edge.storage,
                sampler.clone(),
                groups,
            ),
            &mut self.pipeline,
        )?;
        commands.record_on(
            dispatch(
                self.program(1),
                uniform.clone(),
                2,
                &[(1, edge.sampled), (3, area), (4, search)],
                blend.storage,
                sampler.clone(),
                groups,
            ),
            &mut self.pipeline,
        )?;
        commands.record_on(
            dispatch(
                self.program(2),
                uniform,
                2,
                &[(1, source), (3, blend.sampled)],
                destination,
                sampler,
                groups,
            ),
            &mut self.pipeline,
        )?;
        commands.finish_helper();
        Ok(())
    }
    fn table(
        &self,
        creation: &mut ImageCreation<'_>,
        extent: [u32; 2],
        format: vk::Format,
        bytes: &[u8],
    ) -> Result<Arc<ImageView>> {
        let mut info = ImageInfo::color(extent);
        info.format = format;
        info.usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let allocation = self.images.allocate_image_uninitialized(info, &[])?;
        let source = BufferRange::new(self.staging.upload(bytes)?, 0, bytes.len() as u64)?;
        creation.initialize_uploaded(allocation, &source)
    }
    pub(crate) fn area(
        &mut self,
        commands: &mut dyn EffectCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        source_rect: PostprocessRect,
        destination_rect: PostprocessRect,
    ) -> Result<()> {
        if self.kind != PostprocessKind::Area {
            return Err(Error::Unsupported("postprocessing Area kind"));
        }
        self.pair(&source, &destination)?;
        source_rect.validate(source.extent())?;
        destination_rect.validate(destination.extent())?;
        let values = [source_rect.values(), destination_rect.values()].concat();
        let groups = [
            destination.extent()[0].div_ceil(16),
            destination.extent()[1].div_ceil(16),
            1,
        ];
        let uniform = Self::uniform(commands, &values)?;
        let sampler = self.sampler()?;
        commands.record_on(
            dispatch(
                self.program(0),
                uniform,
                2,
                &[(1, source)],
                destination,
                sampler,
                groups,
            ),
            &mut self.pipeline,
        )?;
        commands.finish_helper();
        Ok(())
    }
    /// Clamps the sharpening level to at least 0.01 and converts it to RCAS stops.
    pub(crate) fn fsr(
        &mut self,
        commands: &mut dyn EffectCommands,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        source_rect: PostprocessRect,
        destination_rect: PostprocessRect,
        level: f32,
    ) -> Result<()> {
        if self.kind != PostprocessKind::Fsr || !level.is_finite() {
            return Err(Error::Unsupported("postprocessing FSR kind/level"));
        }
        self.pair(&source, &destination)?;
        if !matches!(
            source.format(),
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
        ) {
            return Err(Error::Unsupported(
                "postprocessing FSR scratch interpretation",
            ));
        }
        source_rect.validate(source.extent())?;
        destination_rect.validate(destination.extent())?;
        let mut values = [source_rect.values(), destination_rect.values()].concat();
        values.extend([
            (source_rect.x2 - source_rect.x1).unsigned_abs() as f32 / source.extent()[0] as f32,
            (source_rect.y2 - source_rect.y1).unsigned_abs() as f32 / source.extent()[1] as f32,
        ]);
        let scratch = self
            .scratch(commands, destination.extent(), &source, 1)?
            .remove(0);
        let sampler = self.sampler()?;
        let groups = [
            destination.extent()[0].div_ceil(16),
            destination.extent()[1].div_ceil(16),
            1,
        ];
        let scaling = Self::uniform(commands, &values)?;
        let sharpening = Self::uniform(commands, &[1.5 - level.max(0.01) * 0.01 * 1.5])?;
        commands.record_on(
            dispatch(
                self.program(0),
                scaling,
                2,
                &[(1, source)],
                scratch.storage,
                sampler.clone(),
                groups,
            ),
            &mut self.pipeline,
        )?;
        commands.record_on(
            dispatch(
                self.program(1),
                sharpening,
                4,
                &[(1, scratch.sampled)],
                destination,
                sampler,
                groups,
            ),
            &mut self.pipeline,
        )?;
        commands.finish_helper();
        Ok(())
    }
}
fn overlap(a: u32, n: u32, b: u32, m: u32) -> bool {
    a < b + m && b < a + n
}
fn declaration(
    set: u32,
    binding: u32,
    kind: vk::DescriptorType,
    min_size: u64,
) -> DescriptorDeclaration {
    DescriptorDeclaration {
        set,
        binding,
        kind,
        count: 1,
        stages: vk::ShaderStageFlags::COMPUTE,
        min_size,
    }
}
fn dispatch(
    program: Arc<ShaderProgram>,
    uniform: DescriptorElement,
    uniform_binding: u32,
    inputs: &[(u32, Arc<ImageView>)],
    output: Arc<ImageView>,
    sampler: Arc<NativeSampler>,
    groups: [u32; 3],
) -> RenderCommand {
    let mut descriptors = vec![
        DescriptorBinding {
            set: 0,
            binding: uniform_binding,
            elements: vec![uniform],
        },
        DescriptorBinding {
            set: 3,
            binding: 0,
            elements: vec![DescriptorElement::Image {
                view: output,
                sampler: None,
            }],
        },
    ];
    descriptors.extend(inputs.iter().map(|(binding, view)| DescriptorBinding {
        set: 2,
        binding: *binding,
        elements: vec![DescriptorElement::Image {
            view: view.clone(),
            sampler: Some(sampler.clone()),
        }],
    }));
    RenderCommand::Dispatch(Dispatch {
        program,
        descriptors: descriptors.into(),
        push_constants: vec![],
        command: DispatchCommand::Direct { groups },
    })
}
