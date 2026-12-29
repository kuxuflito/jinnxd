use super::cache::{Translation, TranslationStore};
use super::resource_layout::SUPPORT_BUFFER_STAGES;
use super::{
    CompileLimits, ComputeLayout, Priority, ProgramSource, compiler::JobPriority,
    program_source::ProgramCapture,
};
use crate::graphics::{DescriptorDeclaration, ShaderLayout, ShaderProgram, StageSource};
use crate::{
    Device, Error, Result,
    descriptor_pool::{DescriptorLayoutKey, UniformSet},
};
use ash::vk;
use jinnxd_shader::{
    Stage,
    blocks::BufferForm,
    spirv::{SUPPORT_BUFFER_BINDING, ShaderMetadata},
};
use std::sync::{Arc, Condvar, Mutex};

/// Refuses a statically prepared stage whose translation depends on what a game binds: a storage
/// image whose format the translation took, or a texture array whose length it took. A pool heap
/// of the block form (`buffers`) has the device's length, so it is no such array.
fn check_static_prewarm_resources(
    host: &jinnxd_shader::HostCapabilities,
    buffers: BufferForm,
    metadata: &ShaderMetadata,
) -> Result<()> {
    let device_heaps = matches!(buffers, BufferForm::Blocks(_));
    let unsupported_image = !metadata.images.is_empty()
        && (!host.image_load_formatted
            || metadata.images.iter().any(|image| image.usage.image_atomic));
    if unsupported_image
        || metadata.textures.iter().any(|texture| {
            texture.array_length != 1
                && !(device_heaps && texture.key == jinnxd_shader::TextureKey::POOL_INDEXED)
        })
    {
        return Err(Error::Unsupported(
            "static prewarm requires live image/array specialization",
        ));
    }
    Ok(())
}

/// Immutable shader object and layouts. Native consumers must retain this owner until
/// every submitted use completes, even after compiler shutdown or cache eviction.
pub struct ComputeShader {
    pub(crate) descriptors: Arc<crate::descriptor_pool::DescriptorAllocator>,
    pub(crate) templates: Arc<crate::graphics::descriptor::DescriptorTemplates>,
    owner: ShaderOwner,
    layout: ComputeLayout,
    local: [u32; 3],
}
impl std::fmt::Debug for ComputeShader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputeShader")
            .field("local", &self.local)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}
impl ComputeShader {
    pub(crate) fn handles(
        &self,
    ) -> (
        vk::ShaderEXT,
        vk::PipelineLayout,
        &[vk::DescriptorSetLayout],
    ) {
        (
            self.owner.shaders[0],
            self.owner.pipeline_layout,
            &self.owner.descriptor_layouts,
        )
    }
    pub(crate) fn local_size(&self) -> [u32; 3] {
        self.local
    }
    pub(crate) fn layout(&self) -> &ComputeLayout {
        &self.layout
    }
    pub(crate) fn device(&self) -> &Arc<Device> {
        &self.owner.device
    }
}
struct ShaderOwner {
    device: Arc<Device>,
    descriptor_layouts: Vec<vk::DescriptorSetLayout>,
    pipeline_layout: vk::PipelineLayout,
    shaders: Vec<vk::ShaderEXT>,
}
impl ShaderOwner {
    fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            descriptor_layouts: Vec::new(),
            pipeline_layout: vk::PipelineLayout::null(),
            shaders: Vec::new(),
        }
    }
}

impl Drop for ShaderOwner {
    fn drop(&mut self) {
        unsafe {
            for shader in self
                .shaders
                .drain(..)
                .filter(|p| *p != vk::ShaderEXT::null())
            {
                self.device.shaders.destroy_shader(shader, None);
                #[cfg(feature = "fault-injection")]
                checks::destroyed(2, shader);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .raw
                    .destroy_pipeline_layout(self.pipeline_layout, None);
                #[cfg(feature = "fault-injection")]
                checks::destroyed(1, self.pipeline_layout);
            }
            for layout in self.descriptor_layouts.drain(..) {
                self.device.raw.destroy_descriptor_set_layout(layout, None);
                #[cfg(feature = "fault-injection")]
                checks::destroyed(0, layout);
            }
        }
    }
}

/// An inline program's translation record, built for the writer queue, and
/// the disk cache it belongs to.
pub(super) struct ProgramSave {
    cache: Arc<super::cache::ShaderDiskCache>,
    record: super::cache::PreparedTranslation,
}
impl ProgramSave {
    /// Transfers the record to the cache's writer thread.
    pub(super) fn write(self) {
        self.cache.save_translated(self.record);
    }
}
impl std::fmt::Debug for ProgramSave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProgramSave").finish_non_exhaustive()
    }
}
pub(super) struct PreparedHostCompute {
    owner: ShaderOwner,
    descriptors: Arc<crate::descriptor_pool::DescriptorAllocator>,
    templates: Arc<crate::graphics::descriptor::DescriptorTemplates>,
    layout: ComputeLayout,
    local: [u32; 3],
}
pub(super) struct NativeProgram {
    program: NativePart,
    companions: Companions<NativePart>,
    guest: bool,
    record: Option<super::cache::PreparedTranslation>,
    prewarm: Option<super::cache::PrewarmRecord>,
}
/// The programs of the stages that run apart from the main program, by guest stage.
type Companions<Program> = Vec<(Stage, Program)>;
/// A prepared program or companion, with its translated stages when mods' modules replace some
/// of them.
struct NativePart {
    prepared: crate::graphics::PreparedShaderProgram,
    translation: Option<super::program_plan::TranslatedPart>,
}
/// The address accesses from which a program's driver compile is large. The
/// driver inlines the translation at each access; on RADV a compute program
/// of 64 accesses peaks at about 0.2 GB and one of 256 at about 1.5 GB.
const LARGE_COMPILE_ACCESSES: usize = 64;
/// The error of a job withdrawn before its driver compiles ended.
const WITHDRAWN: &str = "a program withdrawn before its creation";

/// Admits one large driver compile that a frame waits for and one that none
/// does, each kind in turn. The workers compiling in parallel hold at most two
/// large compiles' memory between them, about 3 GB for two programs of 256
/// accesses on RADV, and a demand never waits behind a compile that runs on a
/// slow core or at a low priority. The workers are separate threads, so the
/// admission is shared between them.
#[derive(Default)]
pub(super) struct LargeCompiles {
    running: Mutex<RunningLargeCompiles>,
    changed: Condvar,
}
/// Whether a large compile admitted for each kind of job runs. One that a
/// demand joins while it runs keeps its place.
#[derive(Default)]
struct RunningLargeCompiles {
    demanded: bool,
    undemanded: bool,
}
impl RunningLargeCompiles {
    fn of(&mut self, demanded: bool) -> &mut bool {
        if demanded {
            &mut self.demanded
        } else {
            &mut self.undemanded
        }
    }
}
impl LargeCompiles {
    /// Waits for the turn of a job with `priority`. None once the job is
    /// withdrawn.
    fn admit(&self, priority: &JobPriority) -> Option<LargeCompile<'_>> {
        let mut running = self.running.lock().unwrap();
        loop {
            if priority.withdrawn() {
                return None;
            }
            // A demand can join the job while it waits here.
            let demanded = priority.demanded();
            if !std::mem::replace(running.of(demanded), true) {
                return Some(LargeCompile {
                    compiles: self,
                    demanded,
                });
            }
            running = self.changed.wait(running).unwrap();
        }
    }
    /// Makes the waiting compiles read their priorities again.
    pub(super) fn priority_changed(&self) {
        // Under the lock no waiter is between reading its priority and waiting.
        let _running = self.running.lock().unwrap();
        self.changed.notify_all();
    }
}
/// A large compile's admission, released when it drops.
struct LargeCompile<'a> {
    compiles: &'a LargeCompiles,
    demanded: bool,
}
impl Drop for LargeCompile<'_> {
    fn drop(&mut self) {
        *self.compiles.running.lock().unwrap().of(self.demanded) = false;
        // Every waiter checks its priority, so all are woken.
        self.compiles.changed.notify_all();
    }
}

pub(super) struct NativeWorker {
    device: Arc<Device>,
    cache: Option<Arc<super::cache::ShaderDiskCache>>,
    large_compiles: Arc<LargeCompiles>,
    /// The priority of the job this worker runs, for the large-compile
    /// admission.
    priority: Arc<JobPriority>,
}
impl NativeWorker {
    pub(super) fn new(device: Arc<Device>, large_compiles: Arc<LargeCompiles>) -> Self {
        Self {
            device,
            cache: None,
            large_compiles,
            priority: JobPriority::new(Priority::Demand),
        }
    }
    pub(super) fn set_cache(&mut self, cache: Option<Arc<super::cache::ShaderDiskCache>>) {
        self.cache = cache;
    }
    pub(super) fn set_priority(&mut self, priority: Arc<JobPriority>) {
        self.priority = priority;
    }
    pub(super) fn device(&self) -> &Arc<Device> {
        &self.device
    }
    #[cold]
    fn guest_shader_error(&self, error: jinnxd_shader::spirv::ShaderError) -> Error {
        self.device
            .capabilities()
            .device_addresses
            .translation_error(error)
    }
    fn translate_compute(
        &self,
        input: &jinnxd_shader::CompilationInput,
        store: TranslationStore,
    ) -> Result<Translation<jinnxd_shader::spirv::ComputeShader>> {
        let compile = || {
            input.reset_resource_query_journals();
            let shader = jinnxd_shader::spirv::compile_compute(input)
                .map_err(|error| self.guest_shader_error(error))?;
            if input.stages()[0].resources().is_static_prewarm() {
                check_static_prewarm_resources(
                    input.host(),
                    input.options().buffers,
                    shader.metadata(),
                )?;
            }
            log_translator_warnings(&shader.metadata().warnings);
            Ok(shader)
        };
        match &self.cache {
            Some(cache) => cache.translate(input, "compute", store, compile),
            None => compile().map(Translation::new),
        }
    }
    fn translate_graphics(
        &self,
        input: &jinnxd_shader::CompilationInput,
        store: TranslationStore,
    ) -> Result<Translation<jinnxd_shader::spirv::GraphicsProgram>> {
        let compile = || {
            input.reset_resource_query_journals();
            let mut translated = jinnxd_shader::spirv::compile_graphics(input)
                .map_err(|error| self.guest_shader_error(error))?;
            if input
                .stages()
                .iter()
                .any(|stage| stage.resources().is_static_prewarm())
            {
                let buffers = input.options().buffers;
                for stage in translated
                    .stages()
                    .iter()
                    .chain(translated.vertex_as_compute())
                    .chain(translated.geometry_as_compute())
                    .chain(translated.task_as_compute())
                {
                    check_static_prewarm_resources(input.host(), buffers, stage.metadata())?;
                }
                if let Some(usage) = translated
                    .stages()
                    .iter()
                    .find(|s| s.stage() == Stage::Vertex)
                    .and_then(|s| s.metadata().vertex_inputs)
                    && usage.integer_only_mask() != 0
                {
                    translated = jinnxd_shader::spirv::compile_graphics(
                        &input.clone().with_integer_vertex_inputs(usage),
                    )
                    .map_err(Error::GuestShader)?;
                }
            }
            for shader in translated
                .stages()
                .iter()
                .chain(translated.vertex_as_compute())
                .chain(translated.geometry_as_compute())
                .chain(translated.task_as_compute())
            {
                log_translator_warnings(&shader.metadata().warnings);
            }
            Ok(translated)
        };
        match &self.cache {
            Some(cache) => cache.translate(input, "graphics", store, compile),
            None => compile().map(Translation::new),
        }
    }
    /// Translate a queued program, or the trusted program's captured stages,
    /// and plan it.
    pub(super) fn plan_program(
        &mut self,
        source: &ProgramSource,
        store: TranslationStore,
        limits: CompileLimits,
        trace: &super::diagnostics::Trace,
    ) -> Result<super::program_plan::ProgramPlan> {
        trace.event("source", "enter");
        let result =
            self.translate_program(source, store)
                .and_then(|(translated, record, prewarm)| {
                    let mut plan = super::program_plan::ProgramPlan::new(
                        &self.device,
                        source,
                        translated.as_ref(),
                        limits,
                    )?;
                    plan.translation_record = record;
                    plan.prewarm_record = prewarm;
                    Ok(plan)
                });
        trace.event("source", "exit");
        result
    }
    /// The program's translation, with its record when it is new.
    pub(super) fn translate_program(
        &self,
        source: &ProgramSource,
        store: TranslationStore,
    ) -> Result<(
        Option<super::TranslatedProgram>,
        Option<super::cache::PreparedTranslation>,
        Option<super::cache::PrewarmRecord>,
    )> {
        Ok(match &source.capture {
            ProgramCapture::Trusted { .. } => (None, None, None),
            ProgramCapture::Guest { input, .. } if input.stages()[0].stage() == Stage::Compute => {
                let Translation {
                    value,
                    record,
                    prewarm,
                } = self.translate_compute(input, store)?;
                (
                    Some(super::TranslatedProgram::Compute(Arc::new(value))),
                    record,
                    prewarm,
                )
            }
            ProgramCapture::Guest { input, .. } => {
                let Translation {
                    value,
                    record,
                    prewarm,
                } = self.translate_graphics(input, store)?;
                (
                    Some(super::TranslatedProgram::Graphics(Arc::new(value))),
                    record,
                    prewarm,
                )
            }
        })
    }
    /// The translation record of an inline program this worker created,
    /// ready for the GPU thread to save; `None` without a persistent cache.
    pub(super) fn prepare_save(
        &self,
        source: &ProgramSource,
        translated: &super::TranslatedProgram,
    ) -> Option<ProgramSave> {
        let cache = self.cache.clone()?;
        let input = source.captured_input().expect("guest source");
        let record = cache.prepare_translated(input, translated, source.replacements())?;
        Some(ProgramSave { cache, record })
    }
    /// Puts mods' modules in place of the stages of `plan` they replace, once the plan has its
    /// sources (`ProgramPlan::replace_stages`).
    pub(super) fn replace_stages(
        &self,
        plan: &mut super::program_plan::ProgramPlan,
        limits: CompileLimits,
    ) {
        plan.replace_stages(&self.device, self.cache.as_deref(), limits);
    }
    pub(super) fn prepare_part(
        &self,
        source: super::program_plan::ProgramPartSources,
    ) -> Result<NativeProgram> {
        let program = ShaderProgram::prepare(
            self.device.clone(),
            source.stages,
            source.metadata,
            source.kind,
        )?;
        Ok(NativeProgram {
            program: NativePart {
                prepared: program,
                translation: source.translation,
            },
            companions: Vec::new(),
            guest: source.guest,
            record: source.record,
            prewarm: source.prewarm,
        })
    }
    pub(super) fn prepare_program(
        &self,
        mut plan: super::program_plan::ProgramPlan,
    ) -> Result<NativeProgram> {
        let mut companions = Vec::new();
        while let Some((role, sources)) = plan.take_next_companion() {
            companions.push((role, self.prepare_part(sources)?.program));
        }
        let main = plan.take_role(super::linked_program::ProgramRole::Main);
        Ok(NativeProgram {
            companions,
            ..self.prepare_part(main)?
        })
    }
    /// Creates `part`, or its translated stages when the device refuses the mods' modules it
    /// runs.
    fn compile_part(&self, part: NativePart) -> Result<Arc<ShaderProgram>> {
        match (
            part.prepared.compile(self.cache.as_deref()),
            part.translation,
        ) {
            (Err(error), Some(translation)) => {
                for replaced in &translation.replaced {
                    replaced.refuse(&error);
                }
                ShaderProgram::prepare(
                    self.device.clone(),
                    translation.stages,
                    translation.metadata,
                    translation.kind,
                )?
                .compile(self.cache.as_deref())
            }
            (result, _) => result,
        }
    }
    /// Creates a part of a program unless the job was withdrawn, which ends it
    /// between two driver compiles.
    fn compile_unless_withdrawn(&self, part: NativePart) -> Result<Arc<ShaderProgram>> {
        if self.priority.withdrawn() {
            return Err(Error::Unsupported(WITHDRAWN));
        }
        self.compile_part(part)
    }
    /// Creates a program and its companions on a thread each.
    fn compile_at_once(
        &self,
        program: NativePart,
        companions: Companions<NativePart>,
    ) -> Result<(Arc<ShaderProgram>, Companions<Arc<ShaderProgram>>)> {
        std::thread::scope(|scope| {
            let children: Vec<_> = companions
                .into_iter()
                .map(|(role, child)| (role, scope.spawn(|| self.compile_part(child))))
                .collect();
            let program = self.compile_part(program);
            let children = children
                .into_iter()
                .map(|(role, child)| {
                    let child = child.join().unwrap_or(Err(Error::CompilePanicked))?;
                    Ok((role, child))
                })
                .collect::<Result<_>>()?;
            Ok((program?, children))
        })
    }
    pub(super) fn create_prepared(
        &self,
        prepared: NativeProgram,
    ) -> Result<(Arc<ShaderProgram>, Option<super::cache::PrewarmRecord>)> {
        let _arrival = crate::fault_hooks::program_build();
        let accesses = prepared.program.prepared.address_accesses()
            + prepared
                .companions
                .iter()
                .map(|(_, child)| child.prepared.address_accesses())
                .sum::<usize>();
        let large = if accesses >= LARGE_COMPILE_ACCESSES {
            let admission = self.large_compiles.admit(&self.priority);
            Some(admission.ok_or(Error::Unsupported(WITHDRAWN))?)
        } else {
            None
        };
        // A draw waits for all of a demanded program's parts, so they compile at once. Parts of
        // a large program share its admission, which allows one driver compile.
        let at_once = large.is_none() && self.priority.demanded();
        let (program, children) = if at_once && !prepared.companions.is_empty() {
            self.compile_at_once(prepared.program, prepared.companions)?
        } else {
            let children = prepared
                .companions
                .into_iter()
                .map(|(role, child)| Ok((role, self.compile_unless_withdrawn(child)?)))
                .collect::<Result<_>>()?;
            (self.compile_unless_withdrawn(prepared.program)?, children)
        };
        let mut companions = [None, None, None];
        for (role, child) in children {
            let child = ShaderProgram::with_guest_barriers(child);
            let slot = match role {
                Stage::Vertex => 0,
                Stage::Geometry => 1,
                Stage::Task => 2,
                role => unreachable!("no {role:?} companion"),
            };
            companions[slot] = Some(child);
        }
        let program = if prepared.guest {
            ShaderProgram::with_guest_barriers(program)
        } else {
            program
        };
        let program = ShaderProgram::attach_compute_companions(program, companions);
        if let Some((cache, record)) = self.cache.as_ref().zip(prepared.record) {
            cache.save_translated(record);
        }
        Ok((program, prepared.prewarm))
    }
    pub(super) fn prepare_host(
        &self,
        source: &super::HostComputeSource,
        limits: CompileLimits,
    ) -> Result<PreparedHostCompute> {
        if source
            .words
            .len()
            .checked_mul(4)
            .is_none_or(|bytes| bytes > limits.max_spirv_bytes)
        {
            return Err(Error::InvalidComputeInput("emitted SPIR-V exceeds limit"));
        }
        let declaration = compute_declaration(&source.layout);
        let owner = prepare_compute_layout(self.device.clone(), &source.layout)?;
        let descriptors = self
            .device
            .descriptor_allocator(compute_layout_key(&declaration))?;
        let templates = Arc::new(crate::graphics::descriptor::DescriptorTemplates::new(
            &self.device,
            &descriptors,
            &declaration,
            None,
        )?);
        Ok(PreparedHostCompute {
            owner,
            descriptors,
            templates,
            layout: source.layout.clone(),
            local: source.local,
        })
    }
    pub(super) fn compile_host(
        &self,
        source: &super::HostComputeSource,
        prepared: PreparedHostCompute,
        trace: &super::diagnostics::Trace,
    ) -> Result<ComputeShader> {
        trace.event("source", "enter");
        let _ = crate::fault_hooks::compute_translation(&prepared.layout);
        trace.event("source", "exit");
        let key = compute_layout_key(&compute_declaration(&prepared.layout));
        let owner = compile_compute_owner(
            prepared.owner,
            &source.words,
            &prepared.layout,
            &key,
            trace,
            self.cache.as_deref(),
        )?;
        Ok(ComputeShader {
            owner,
            descriptors: prepared.descriptors,
            templates: prepared.templates,
            layout: prepared.layout,
            local: prepared.local,
        })
    }
}
/// The program layout of a compute adapter's buffer bindings.
pub(crate) fn compute_declaration(layout: &ComputeLayout) -> ShaderLayout {
    ShaderLayout {
        descriptors: layout
            .bindings()
            .iter()
            .map(|d| DescriptorDeclaration {
                set: d.set,
                binding: d.binding,
                kind: d.kind.descriptor_type(),
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: d.min_size,
            })
            .collect(),
        push_constants: vec![],
    }
}
/// A compute adapter's layout-cache key: its buffer bindings, all allocated.
fn compute_layout_key(declaration: &ShaderLayout) -> DescriptorLayoutKey {
    DescriptorLayoutKey::new(
        declaration
            .descriptors
            .iter()
            .map(DescriptorDeclaration::layout_binding),
        UniformSet::Allocated,
    )
}
pub(super) fn validate_graphics_execution(
    metadata: &[(Stage, ShaderMetadata)],
    features: &vk::PhysicalDeviceFeatures,
    limits: &vk::PhysicalDeviceLimits,
) -> Result<()> {
    use jinnxd_shader::spirv::GraphicsExecution;
    let mut tessellated = None;
    let mut geometry = None;
    for (stage, metadata) in metadata {
        let Some(execution) = metadata.graphics_execution else {
            continue;
        };
        let io = match execution {
            GraphicsExecution::Geometry {
                input,
                invocations,
                max_output_vertices,
                io,
                ..
            } => {
                if *stage != Stage::Geometry
                    || features.geometry_shader == 0
                    || invocations == 0
                    || invocations > limits.max_geometry_shader_invocations
                    || max_output_vertices == 0
                    || max_output_vertices > limits.max_geometry_output_vertices
                    || io.input > limits.max_geometry_input_components
                    || io.output > limits.max_geometry_output_components
                    || io.input_locations > limits.max_geometry_input_components / 4
                    || io.output_locations > limits.max_geometry_output_components / 4
                    || io
                        .output
                        .checked_mul(max_output_vertices)
                        .is_none_or(|total| total > limits.max_geometry_total_output_components)
                {
                    return Err(Error::Unsupported("guest geometry execution limits"));
                }
                geometry = Some(input);
                io
            }
            GraphicsExecution::TessellationControl {
                output_vertices,
                io,
            } => {
                if *stage != Stage::TessellationControl
                    || features.tessellation_shader == 0
                    || output_vertices == 0
                    || output_vertices > limits.max_tessellation_patch_size
                    || io.input > limits.max_tessellation_control_per_vertex_input_components
                    || io.output > limits.max_tessellation_control_per_vertex_output_components
                    || io.input_locations
                        > limits.max_tessellation_control_per_vertex_input_components / 4
                    || io.output_locations
                        > limits.max_tessellation_control_per_vertex_output_components / 4
                    || io.patch_output > limits.max_tessellation_control_per_patch_output_components
                    || io
                        .output
                        .checked_mul(output_vertices)
                        .and_then(|total| total.checked_add(io.patch_output))
                        .is_none_or(|total| {
                            total > limits.max_tessellation_control_total_output_components
                        })
                {
                    return Err(Error::Unsupported(
                        "guest tessellation control execution limits",
                    ));
                }
                io
            }
            GraphicsExecution::TessellationEvaluation { tessellation, io } => {
                if *stage != Stage::TessellationEvaluation
                    || features.tessellation_shader == 0
                    || io.input > limits.max_tessellation_evaluation_input_components
                    || io.output > limits.max_tessellation_evaluation_output_components
                    || io.input_locations > limits.max_tessellation_evaluation_input_components / 4
                    || io.output_locations
                        > limits.max_tessellation_evaluation_output_components / 4
                    || io.patch_input > limits.max_tessellation_control_per_patch_output_components
                {
                    return Err(Error::Unsupported(
                        "guest tessellation evaluation execution limits",
                    ));
                }
                tessellated = Some(tessellation.output_topology());
                io
            }
        };
        if io.point_size && features.shader_tessellation_and_geometry_point_size == 0 {
            return Err(Error::Unsupported("guest tessellation/geometry point size"));
        }
        if io.clip_distance && features.shader_clip_distance == 0 {
            return Err(Error::Unsupported("guest graphics clip distance"));
        }
    }
    if geometry
        .zip(tessellated)
        .is_some_and(|(geometry, tessellated)| geometry != tessellated)
    {
        return Err(Error::Unsupported(
            "guest tessellation/geometry input topology",
        ));
    }
    Ok(())
}
pub(crate) fn shader_stage(stage: Stage) -> Result<vk::ShaderStageFlags> {
    match stage {
        Stage::Vertex => Ok(vk::ShaderStageFlags::VERTEX),
        Stage::TessellationControl => Ok(vk::ShaderStageFlags::TESSELLATION_CONTROL),
        Stage::TessellationEvaluation => Ok(vk::ShaderStageFlags::TESSELLATION_EVALUATION),
        Stage::Geometry => Ok(vk::ShaderStageFlags::GEOMETRY),
        Stage::Fragment => Ok(vk::ShaderStageFlags::FRAGMENT),
        Stage::Compute => Ok(vk::ShaderStageFlags::COMPUTE),
        Stage::Task => Ok(vk::ShaderStageFlags::TASK_EXT),
        Stage::Mesh => Ok(vk::ShaderStageFlags::MESH_EXT),
    }
}
pub(super) fn validate_program_workgroup(
    local_size: Option<[u32; 3]>,
    limits: &vk::PhysicalDeviceLimits,
) -> Result<()> {
    let Some(local) = local_size else {
        return Ok(());
    };
    if local
        .iter()
        .zip(limits.max_compute_work_group_size)
        .all(|(&size, limit)| size != 0 && size <= limit)
        && local
            .into_iter()
            .try_fold(1u32, |product, size| product.checked_mul(size))
            .is_some_and(|size| size <= limits.max_compute_work_group_invocations)
    {
        Ok(())
    } else {
        Err(Error::Unsupported(
            "shader program compute workgroup limits",
        ))
    }
}

pub(super) fn program_layout(
    metadata: &[(Stage, ShaderMetadata)],
    limits: &vk::PhysicalDeviceLimits,
    buffers: BufferForm,
) -> Result<ShaderLayout> {
    use jinnxd_shader::GeneratedResourceRole;
    let layout = guest_layout(metadata, limits, buffers)?;
    let mut descriptors = layout
        .descriptors
        .into_iter()
        .map(|descriptor| ((descriptor.set, descriptor.binding), descriptor))
        .collect();
    for (stage, metadata) in metadata {
        let stages = shader_stage(*stage)?;
        for resource in &metadata.generated_resources {
            let (kind, min_size) = match resource.role {
                GeneratedResourceRole::VertexInfo => (
                    vk::DescriptorType::UNIFORM_BUFFER,
                    u64::from(jinnxd_shader::spirv::VERTEX_INFO_BUFFER_BYTES),
                ),
                GeneratedResourceRole::VertexOutput
                | GeneratedResourceRole::GeometryVertexOutput
                | GeneratedResourceRole::GeometryIndexOutput
                | GeneratedResourceRole::TransformFeedback(_) => {
                    (vk::DescriptorType::STORAGE_BUFFER, 4)
                }
                GeneratedResourceRole::Index
                | GeneratedResourceRole::Topology
                | GeneratedResourceRole::Attribute(_) => {
                    (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, 0)
                }
            };
            if kind == vk::DescriptorType::UNIFORM_BUFFER
                && min_size > u64::from(limits.max_uniform_buffer_range)
            {
                return Err(Error::Unsupported("vertex information uniform range"));
            }
            merge_declaration(
                &mut descriptors,
                DescriptorDeclaration {
                    set: resource.binding.set,
                    binding: resource.binding.binding,
                    kind,
                    count: 1,
                    stages,
                    min_size,
                },
            )?;
        }
    }
    let layout = ShaderLayout {
        descriptors: descriptors.into_values().collect(),
        push_constants: layout.push_constants,
    };
    layout.validate(limits)?;
    Ok(layout)
}

/// The descriptors `metadata` declares. A program in the block form reaches its buffers and
/// support bytes through addresses, so it declares no buffer descriptor.
pub(super) fn guest_layout(
    metadata: &[(Stage, ShaderMetadata)],
    limits: &vk::PhysicalDeviceLimits,
    buffers: BufferForm,
) -> Result<ShaderLayout> {
    let mut descriptors = std::collections::BTreeMap::<(u32, u32), DescriptorDeclaration>::new();
    let mut resources = std::collections::BTreeMap::new();
    for (stage, metadata) in metadata {
        let stages = shader_stage(*stage)?;
        if matches!(buffers, BufferForm::Blocks(_)) {
            guest_image_declarations(metadata, stages, &mut descriptors, &mut resources)?;
            continue;
        }
        for (buffers, kind, min_size, maximum) in [
            (
                &metadata.constant_buffers,
                vk::DescriptorType::UNIFORM_BUFFER,
                1,
                limits.max_uniform_buffer_range,
            ),
            (
                &metadata.storage_buffers,
                vk::DescriptorType::STORAGE_BUFFER,
                4,
                limits.max_storage_buffer_range,
            ),
        ] {
            if min_size > u64::from(maximum) && !buffers.is_empty() {
                return Err(Error::Unsupported("guest buffer range"));
            }
            for buffer in buffers {
                let declaration = DescriptorDeclaration {
                    set: buffer.binding.set,
                    binding: buffer.binding.binding,
                    kind,
                    count: 1,
                    stages,
                    min_size,
                };
                merge_declaration(&mut descriptors, declaration)?;
            }
        }
        // Every program declares the support buffer for its program kind.
        // Stages that read it also contribute their access flags.
        if metadata
            .support_buffer
            .is_some_and(|binding| binding != SUPPORT_BUFFER_BINDING)
        {
            return Err(Error::InvalidComputeInput(
                "invalid guest support buffer binding",
            ));
        }
        let kind = if *stage == Stage::Compute {
            vk::ShaderStageFlags::COMPUTE
        } else {
            vk::ShaderStageFlags::ALL_GRAPHICS
        };
        let reading = if metadata.support_buffer.is_some() {
            stages
        } else {
            vk::ShaderStageFlags::empty()
        };
        let min_size = u64::from(
            if metadata.global_addresses == jinnxd_shader::device_address::GlobalAddressUse::None {
                jinnxd_shader::spirv::SUPPORT_BUFFER_BYTES
            } else {
                jinnxd_shader::device_address::ADDRESS_SUPPORT_BUFFER_BYTES
            },
        );
        if min_size > u64::from(limits.max_uniform_buffer_range) {
            return Err(Error::Unsupported("guest support buffer range"));
        }
        merge_declaration(
            &mut descriptors,
            DescriptorDeclaration {
                set: SUPPORT_BUFFER_BINDING.set,
                binding: SUPPORT_BUFFER_BINDING.binding,
                kind: vk::DescriptorType::UNIFORM_BUFFER,
                count: 1,
                stages: (SUPPORT_BUFFER_STAGES & kind) | reading,
                min_size,
            },
        )?;
        guest_image_declarations(metadata, stages, &mut descriptors, &mut resources)?;
    }
    for (stage, metadata) in metadata {
        let stages = shader_stage(*stage)?;
        for pair in &metadata.sampled_image_samplers {
            for (binding, kind) in [
                (pair.texture, vk::DescriptorType::SAMPLED_IMAGE),
                (pair.sampler, vk::DescriptorType::SAMPLER),
            ] {
                if descriptors
                    .get(&(binding.set, binding.binding))
                    .is_none_or(|declaration| {
                        declaration.kind != kind || !declaration.stages.contains(stages)
                    })
                {
                    return Err(Error::InvalidComputeInput(
                        "guest sampled image sampler association",
                    ));
                }
            }
        }
    }

    let layout = ShaderLayout {
        descriptors: descriptors.into_values().collect(),
        push_constants: vec![],
    };
    layout.validate(limits)?;
    Ok(layout)
}
fn guest_image_declarations(
    metadata: &ShaderMetadata,
    stages: vk::ShaderStageFlags,
    descriptors: &mut std::collections::BTreeMap<(u32, u32), DescriptorDeclaration>,
    resources: &mut std::collections::BTreeMap<
        (u32, u32),
        (bool, jinnxd_shader::TextureDescriptor),
    >,
) -> Result<()> {
    for (images, storage) in [(&metadata.textures, false), (&metadata.images, true)] {
        for descriptor in images {
            if descriptor.array_length == 0 || (storage && descriptor.separate) {
                return Err(Error::Unsupported(
                    "guest runtime arrays or separate storage resources",
                ));
            }
            let buffer = descriptor
                .shape
                .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::DimBuffer);
            let kind = if let Some(shape) = descriptor.shape {
                if buffer {
                    if shape.array || shape.multisample || shape.shadow || descriptor.separate {
                        return Err(Error::Unsupported("guest texel buffer shape"));
                    }
                    if storage {
                        vk::DescriptorType::STORAGE_TEXEL_BUFFER
                    } else {
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    }
                } else {
                    guest_image_view_kind(shape, storage)?;
                    if storage {
                        vk::DescriptorType::STORAGE_IMAGE
                    } else if descriptor.separate {
                        vk::DescriptorType::SAMPLED_IMAGE
                    } else {
                        vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    }
                }
            } else if !storage && !descriptor.separate {
                vk::DescriptorType::SAMPLER
            } else {
                return Err(Error::Unsupported("guest sampler descriptor role"));
            };
            let direct_pool = descriptor.key == jinnxd_shader::TextureKey::POOL_INDEXED;
            if descriptor.array_length > 1
                && ((!direct_pool
                    && (descriptor.key.constant_buffer_slot < 0
                        || (descriptor.key.handle != 0
                            && !((descriptor.key.handle as u32) >> 28 == 1
                                && descriptor.key.handle & 0x3fff == 0))))
                    || descriptor.usage.image_atomic)
            {
                return Err(Error::Unsupported("guest indexed descriptor source"));
            }
            if storage {
                guest_image_format(descriptor.format)?;
                if descriptor.usage.image_atomic
                    && !matches!(
                        descriptor.format,
                        rspirv::spirv::ImageFormat::R32ui | rspirv::spirv::ImageFormat::R32i
                    )
                {
                    return Err(Error::Unsupported("guest image atomic format"));
                }
            }
            let key = (descriptor.binding.set, descriptor.binding.binding);
            if let Some((previous_storage, previous)) =
                resources.insert(key, (storage, *descriptor))
                && (previous_storage != storage
                    || previous.shape != descriptor.shape
                    || previous.format != descriptor.format
                    || previous.array_length != descriptor.array_length
                    || previous.separate != descriptor.separate)
            {
                return Err(Error::InvalidComputeInput(
                    "incompatible guest image bindings",
                ));
            }
            merge_declaration(
                descriptors,
                DescriptorDeclaration {
                    set: key.0,
                    binding: key.1,
                    kind,
                    count: descriptor.array_length,
                    stages,
                    min_size: 0,
                },
            )?;
        }
    }
    Ok(())
}

/// Adds a stage's declaration of a binding. Stages may need different
/// minimum sizes of one buffer, such as the support buffer, to which a stage
/// with address accesses appends the device table addresses. For every
/// binding the bound buffer must satisfy each stage, so the merged
/// declaration takes the largest minimum size; kinds and counts must agree.
fn merge_declaration(
    descriptors: &mut std::collections::BTreeMap<(u32, u32), DescriptorDeclaration>,
    declaration: DescriptorDeclaration,
) -> Result<()> {
    let key = (declaration.set, declaration.binding);
    if let Some(existing) = descriptors.get_mut(&key) {
        if existing.kind != declaration.kind || existing.count != declaration.count {
            return Err(Error::InvalidComputeInput(
                "incompatible guest descriptor bindings",
            ));
        }
        existing.min_size = existing.min_size.max(declaration.min_size);
        existing.stages |= declaration.stages;
    } else {
        descriptors.insert(key, declaration);
    }
    Ok(())
}
pub(super) fn validate_guest_capabilities(
    metadata: &[(Stage, ShaderMetadata)],
    features: &vk::PhysicalDeviceFeatures,
) -> Result<()> {
    for (stage, metadata) in metadata {
        if metadata.dual_source_blend && features.dual_src_blend == 0 {
            return Err(Error::Unsupported("guest dual source blend output"));
        }
        if metadata.uses_float64 && features.shader_float64 == 0 {
            return Err(Error::Unsupported("guest Float64 capability"));
        }
        let writes = metadata.storage_buffers.iter().any(|buffer| buffer.write)
            || metadata
                .images
                .iter()
                .any(|image| image.usage.image_store || image.usage.image_atomic);
        let stores_supported = match stage {
            // vertexPipelineStoresAndAtomics does not cover task and mesh
            // stages, which store like compute stages.
            Stage::Compute | Stage::Task | Stage::Mesh => true,
            Stage::Vertex
            | Stage::TessellationControl
            | Stage::TessellationEvaluation
            | Stage::Geometry => features.vertex_pipeline_stores_and_atomics != 0,
            Stage::Fragment => features.fragment_stores_and_atomics != 0,
        };
        if writes && !stores_supported {
            return Err(Error::Unsupported("guest graphics storage writes"));
        }
        for resource in &metadata.textures {
            if let Some(shape) = resource.shape
                && shape.dimension == rspirv::spirv::Dim::DimCube
                && shape.array
                && features.image_cube_array == 0
            {
                return Err(Error::Unsupported("guest cube array images"));
            }
        }
    }
    Ok(())
}
pub(super) fn validate_guest_subgroup(
    stage: Stage,
    requirement: Option<&jinnxd_shader::spirv::SubgroupRequirements>,
    support: &crate::capabilities::SubgroupSupport,
) -> Result<()> {
    let Some(requirement) = requirement else {
        return Ok(());
    };
    let mut required = vk::SubgroupFeatureFlags::BASIC;
    if requirement.vote {
        required |= vk::SubgroupFeatureFlags::VOTE;
    }
    if requirement.ballot {
        required |= vk::SubgroupFeatureFlags::BALLOT;
    }
    if requirement.shuffle {
        required |= vk::SubgroupFeatureFlags::SHUFFLE;
    }
    if requirement.clustered {
        required |= vk::SubgroupFeatureFlags::CLUSTERED;
    }
    // A stage that requires the warp's width is created with it, whatever
    // size the device reports.
    let width = if requirement.warp_width {
        stage == Stage::Compute
            && support.compute_warp_subgroups
            && requirement.size == jinnxd_shader::WARP_SIZE
    } else {
        requirement.size == support.size
    };
    if requirement.size == 0
        || !width
        || !support.stages.contains(shader_stage(stage)?)
        || !support.operations.contains(required)
    {
        return Err(Error::Unsupported(
            "guest subgroup width, stage or operations",
        ));
    }
    Ok(())
}
pub(super) fn validate_guest_enabled_features(
    metadata: &[(Stage, ShaderMetadata)],
    enabled: &crate::capabilities::Features,
) -> Result<()> {
    // A translation for another device can reach a device without device
    // addresses through the persistent cache.
    if metadata.iter().any(|(_, metadata)| {
        metadata.global_addresses != jinnxd_shader::device_address::GlobalAddressUse::None
    }) && !enabled.buffer_device_address
    {
        return Err(Error::MissingDeviceFeature(
            crate::DeviceAddressFeature::BufferDeviceAddress,
        ));
    }
    for (stage, metadata) in metadata {
        if metadata.fragment_interlock
            && (*stage != Stage::Fragment || !enabled.fragment_shader_pixel_interlock)
        {
            return Err(Error::Unsupported("guest fragment pixel interlock"));
        }
        // Without VK_EXT_mesh_shader the program fails once, and its draws
        // are skipped like those of any failed program.
        if matches!(stage, Stage::Task | Stage::Mesh)
            && !(enabled.task_shader && enabled.mesh_shader)
        {
            return Err(Error::Unsupported("guest task and mesh shaders"));
        }
    }
    for (_, metadata) in metadata {
        for (storage, descriptors) in [(false, &metadata.textures), (true, &metadata.images)] {
            if descriptors.iter().any(|resource| {
                resource.array_length > 1
                    && resource
                        .shape
                        .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::DimBuffer)
            }) && !(if storage {
                enabled.shader_storage_texel_buffer_array_non_uniform_indexing
            } else {
                enabled.shader_uniform_texel_buffer_array_non_uniform_indexing
            }) {
                return Err(Error::Unsupported(
                    "guest texel nonuniform descriptor indexing",
                ));
            }
        }
    }
    // Resource arrays require both sampled-image and storage-image
    // nonuniform indexing to be enabled on the device.
    if metadata.iter().any(|(_, metadata)| {
        metadata
            .textures
            .iter()
            .chain(&metadata.images)
            .any(|resource| resource.array_length > 1)
    }) && (!enabled.shader_sampled_image_array_non_uniform_indexing
        || !enabled.shader_storage_image_array_non_uniform_indexing)
    {
        return Err(Error::Unsupported("guest nonuniform descriptor indexing"));
    }
    Ok(())
}
/// View kind for shapes emitted by the supported source instruction paths.
pub(crate) fn guest_image_view_kind(
    shape: jinnxd_shader::TextureShape,
    storage: bool,
) -> Result<vk::ImageViewType> {
    use rspirv::spirv::Dim;
    // Reject raw 1D metadata; this path creates only 2D, 3D and cube views.
    if shape.dimension == Dim::Dim1D {
        return Err(Error::Unsupported("guest standalone 1D query route"));
    }
    // Multisample views accept only non-array, non-shadow 2D shapes.
    // Storage views accept only non-multisample, non-shadow 2D or 3D shapes.
    if (shape.multisample && (shape.dimension != Dim::Dim2D || shape.shadow || shape.array))
        || (shape.shadow && !matches!(shape.dimension, Dim::Dim2D | Dim::DimCube))
        || (storage
            && (shape.multisample
                || shape.shadow
                || !matches!(shape.dimension, Dim::Dim2D | Dim::Dim3D)))
    {
        return Err(Error::Unsupported("guest texture/image shape"));
    }
    Ok(match (shape.dimension, shape.array) {
        (Dim::Dim2D, false) => vk::ImageViewType::TYPE_2D,
        (Dim::Dim2D, true) => vk::ImageViewType::TYPE_2D_ARRAY,
        (Dim::Dim3D, false) => vk::ImageViewType::TYPE_3D,
        (Dim::DimCube, false) => vk::ImageViewType::CUBE,
        (Dim::DimCube, true) => vk::ImageViewType::CUBE_ARRAY,
        _ => return Err(Error::Unsupported("guest texture/image shape")),
    })
}
/// Native format required by a typed storage image; Unknown uses Float32 components.
pub fn guest_image_format(format: rspirv::spirv::ImageFormat) -> Result<Option<vk::Format>> {
    use rspirv::spirv::ImageFormat as I;
    use vk::Format as V;
    Ok(Some(match format {
        I::Unknown => return Ok(None),
        I::Rgba32f => V::R32G32B32A32_SFLOAT,
        I::Rgba16f => V::R16G16B16A16_SFLOAT,
        I::R32f => V::R32_SFLOAT,
        I::Rgba8 => V::R8G8B8A8_UNORM,
        I::Rgba8Snorm => V::R8G8B8A8_SNORM,
        I::Rg32f => V::R32G32_SFLOAT,
        I::Rg16f => V::R16G16_SFLOAT,
        I::R11fG11fB10f => V::B10G11R11_UFLOAT_PACK32,
        I::R16f => V::R16_SFLOAT,
        I::Rgba16 => V::R16G16B16A16_UNORM,
        I::Rgb10A2 => V::A2B10G10R10_UNORM_PACK32,
        I::Rg16 => V::R16G16_UNORM,
        I::Rg8 => V::R8G8_UNORM,
        I::R16 => V::R16_UNORM,
        I::R8 => V::R8_UNORM,
        I::Rgba16Snorm => V::R16G16B16A16_SNORM,
        I::Rg16Snorm => V::R16G16_SNORM,
        I::Rg8Snorm => V::R8G8_SNORM,
        I::R16Snorm => V::R16_SNORM,
        I::R8Snorm => V::R8_SNORM,
        I::Rgba32i => V::R32G32B32A32_SINT,
        I::Rgba16i => V::R16G16B16A16_SINT,
        I::Rgba8i => V::R8G8B8A8_SINT,
        I::R32i => V::R32_SINT,
        I::Rg32i => V::R32G32_SINT,
        I::Rg16i => V::R16G16_SINT,
        I::Rg8i => V::R8G8_SINT,
        I::R16i => V::R16_SINT,
        I::R8i => V::R8_SINT,
        I::Rgba32ui => V::R32G32B32A32_UINT,
        I::Rgba16ui => V::R16G16B16A16_UINT,
        I::Rgba8ui => V::R8G8B8A8_UINT,
        I::R32ui => V::R32_UINT,
        I::Rgb10a2ui => V::A2B10G10R10_UINT_PACK32,
        I::Rg32ui => V::R32G32_UINT,
        I::Rg16ui => V::R16G16_UINT,
        I::Rg8ui => V::R8G8_UINT,
        I::R16ui => V::R16_UINT,
        I::R8ui => V::R8_UINT,
        _ => return Err(Error::Unsupported("guest storage image format")),
    }))
}

fn prepare_compute_layout(device: Arc<Device>, layout: &ComputeLayout) -> Result<ShaderOwner> {
    let mut owner = ShaderOwner::new(device);
    for set in 0..layout.set_count() {
        let bindings: Vec<_> = layout
            .bindings()
            .iter()
            .filter(|b| b.set as usize == set)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(b.kind.descriptor_type())
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: validated bindings remain alive for this call and the owner retains the device.
        let native = unsafe {
            owner.device.raw.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }?;
        owner.descriptor_layouts.push(native);
        #[cfg(feature = "fault-injection")]
        checks::stage(0, native)?;
    }
    // SAFETY: the owner retains every set layout through pipeline layout creation and use.
    owner.pipeline_layout = unsafe {
        owner.device.raw.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&owner.descriptor_layouts),
            None,
        )
    }?;
    #[cfg(feature = "fault-injection")]
    checks::stage(1, owner.pipeline_layout)?;
    Ok(owner)
}
fn compile_compute_owner(
    mut owner: ShaderOwner,
    words: &[u32],
    _layout: &ComputeLayout,
    key: &DescriptorLayoutKey,
    trace: &super::diagnostics::Trace,
    cache: Option<&super::cache::ShaderDiskCache>,
) -> Result<ShaderOwner> {
    let cache_key = cache.map(|_| {
        // SAFETY: HostComputeSource or production emission validates the complete module.
        let sources = vec![unsafe {
            StageSource::new(vk::ShaderStageFlags::COMPUTE, words.into())
                .expect("worker validated compute words")
        }];
        super::cache::ShaderDiskCache::binary_key(
            &sources,
            key,
            &[],
            vk::ShaderCreateFlagsEXT::empty(),
        )
    });
    let binaries = cache
        .zip(cache_key.as_deref())
        .and_then(|(cache, key)| cache.binaries(key, 1));
    let sets = &owner.descriptor_layouts;
    // SPIR-V is passed directly; no intermediate shader module is required.
    // SAFETY: words owns initialized u32 storage; its byte projection lives through native creation.
    let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) };
    let mut info = vk::ShaderCreateInfoEXT::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .code_type(if binaries.is_some() {
            vk::ShaderCodeTypeEXT::BINARY
        } else {
            vk::ShaderCodeTypeEXT::SPIRV
        })
        .code(binaries.as_ref().map_or(bytes, |values| &values[0]))
        .name(c"main")
        .set_layouts(sets);
    trace.event("wrapper", "enter");
    #[cfg(feature = "fault-injection")]
    let arrival = crate::fault::compute_build_arrive(_layout);
    #[cfg(feature = "fault-injection")]
    crate::fault::check(crate::fault::FaultPoint::ComputeShaderCreate)?;
    #[cfg(feature = "fault-injection")]
    crate::fault::compute_created();
    let entered = trace.now();
    let started = std::time::Instant::now();
    let mut from_binary = binaries.is_some();
    // SAFETY: the validated code and retained descriptor layouts outlive this native call.
    let mut result = unsafe { owner.device.shaders.create_shaders(&[info], None) };
    if binaries.is_some()
        && let Err((handles, vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT)) = &result
    {
        if let Some(cache) = cache {
            cache.reject_binaries();
        }
        for &shader in handles.iter().filter(|s| **s != vk::ShaderEXT::null()) {
            // SAFETY: these partial handles belong exclusively to this failed creation.
            unsafe {
                owner.device.shaders.destroy_shader(shader, None);
            }
        }
        info = info.code_type(vk::ShaderCodeTypeEXT::SPIRV).code(bytes);
        from_binary = false;
        // SAFETY: the same retained layouts and validated source back the SPIR-V retry.
        result = unsafe { owner.device.shaders.create_shaders(&[info], None) };
    }
    let exited = trace.now();
    // Both success and error results can contain native handles. Own all of them
    // before instrumentation; propagate the preserved Vulkan error after tracing.
    let native_result = adopt_shaders(&mut owner, result);
    #[cfg(feature = "fault-injection")]
    for &shader in &owner.shaders {
        if shader != vk::ShaderEXT::null() {
            checks::created(2, shader);
        }
    }
    trace.event_at("driver", "enter", entered);
    trace.event_at("driver", "exit", exited);
    #[cfg(feature = "fault-injection")]
    drop(arrival);
    trace.event("wrapper", "exit");
    native_result?;
    crate::shader_statistics::record(from_binary, started.elapsed());
    // Binaries the driver accepted are already saved.
    if !from_binary
        && let Some((cache, key)) = cache.zip(cache_key.as_deref())
        // SAFETY: successful creation installed this live shader in its native owner.
        && let Ok(binary) = unsafe {
            owner
                .device
                .shaders
                .get_shader_binary_data(owner.shaders[0])
        }
    {
        cache.store_binaries(key, &[binary]);
    }
    #[cfg(feature = "fault-injection")]
    checks::after_shaders()?;
    Ok(owner)
}
fn adopt_shaders(
    owner: &mut ShaderOwner,
    result: std::result::Result<Vec<vk::ShaderEXT>, (Vec<vk::ShaderEXT>, vk::Result)>,
) -> Result<()> {
    let error = match result {
        Ok(shaders) => {
            owner.shaders = shaders;
            None
        }
        Err((shaders, error)) => {
            owner.shaders = shaders;
            Some(error)
        }
    };
    error.map_or(Ok(()), |error| Err(Error::Vulkan(error)))
}
#[cfg(feature = "fault-injection")]
pub(crate) mod checks;

/// Logs warnings emitted by a translation, rather than a cache hit.
fn log_translator_warnings(warnings: &[String]) {
    for warning in warnings {
        log::warn!(target: "Gpu", "Shader translator: {warning}");
    }
}

pub(super) fn input_record_queries(source: &ProgramSource, translated: &super::TranslatedProgram) {
    if let Some(input) = source.captured_input() {
        input.record_cached_resource_queries(translated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_shader::{Binding, BufferDescriptor};
    /// A large compile that a frame waits for starts beside one that none does, which may run on
    /// a slow core, and a job withdrawn at the end of a session does not wait for its turn.
    #[test]
    fn a_demanded_large_compile_passes_one_made_ahead() {
        let compiles = LargeCompiles::default();
        let ahead = JobPriority::new(Priority::Background);
        let running = compiles.admit(&ahead).unwrap();
        let demand = compiles.admit(&JobPriority::new(Priority::Demand)).unwrap();
        let waiting = JobPriority::new(Priority::Background);
        std::thread::scope(|scope| {
            let admitted = scope.spawn(|| compiles.admit(&waiting).is_some());
            waiting.withdraw(&compiles);
            assert!(!admitted.join().unwrap());
        });
        drop((running, demand));
        assert!(compiles.admit(&ahead).is_some());
    }
    #[test]
    fn interlock_requires_fragment_stage_and_enabled_pixel_feature() {
        let mut emitted = metadata(vec![], vec![]);
        emitted.fragment_interlock = true;
        let enabled = crate::capabilities::Features {
            fragment_shader_pixel_interlock: true,
            ..Default::default()
        };
        assert!(
            validate_guest_enabled_features(&[(Stage::Fragment, emitted.clone())], &enabled)
                .is_ok()
        );
        for stage in [
            Stage::Compute,
            Stage::Vertex,
            Stage::TessellationControl,
            Stage::TessellationEvaluation,
            Stage::Geometry,
        ] {
            assert!(matches!(
                validate_guest_enabled_features(&[(stage, emitted.clone())], &enabled),
                Err(Error::Unsupported("guest fragment pixel interlock"))
            ));
        }
        assert!(matches!(
            validate_guest_enabled_features(
                &[(Stage::Fragment, emitted.clone())],
                &Default::default()
            ),
            Err(Error::Unsupported("guest fragment pixel interlock"))
        ));
        emitted.fragment_interlock = false;
        assert!(
            validate_guest_enabled_features(&[(Stage::Fragment, emitted)], &Default::default())
                .is_ok()
        );
    }

    #[test]
    fn workgroups_obey_dimension_and_invocation_limits() {
        let limits = vk::PhysicalDeviceLimits {
            max_compute_work_group_size: [32, 32, 1],
            max_compute_work_group_invocations: 1024,
            ..Default::default()
        };
        assert!(validate_program_workgroup(Some([32, 32, 1]), &limits).is_ok());
        assert!(
            validate_program_workgroup(None, &vk::PhysicalDeviceLimits::default()).is_ok(),
            "ordinary graphics creates no workgroup"
        );
        let mut limited = limits;
        limited.max_compute_work_group_invocations = 1023;
        assert!(matches!(
            validate_program_workgroup(Some([32, 32, 1]), &limited),
            Err(Error::Unsupported(
                "shader program compute workgroup limits"
            ))
        ));
        limited.max_compute_work_group_invocations = 1024;
        for component in 0..3 {
            limited.max_compute_work_group_size = [32, 32, 1];
            limited.max_compute_work_group_size[component] -= 1;
            assert!(
                validate_program_workgroup(Some([32, 32, 1]), &limited).is_err(),
                "dimension {component}"
            );
        }
    }

    #[test]
    fn emitted_stage_execution_obeys_device_limits() {
        use jinnxd_shader::{
            InputTopology, Tessellation, TessellationPatch,
            spirv::{GeometryOutputTopology, GraphicsExecution, GraphicsIo},
        };
        let features = vk::PhysicalDeviceFeatures {
            geometry_shader: 1,
            tessellation_shader: 1,
            shader_tessellation_and_geometry_point_size: 1,
            ..Default::default()
        };
        let limits = vk::PhysicalDeviceLimits {
            max_geometry_shader_invocations: 2,
            max_geometry_input_components: 8,
            max_geometry_output_components: 8,
            max_geometry_output_vertices: 3,
            max_geometry_total_output_components: 24,
            max_tessellation_patch_size: 3,
            max_tessellation_control_per_vertex_input_components: 8,
            max_tessellation_control_per_vertex_output_components: 8,
            max_tessellation_control_per_patch_output_components: 8,
            max_tessellation_control_total_output_components: 32,
            max_tessellation_evaluation_input_components: 8,
            max_tessellation_evaluation_output_components: 8,
            ..Default::default()
        };
        let io = GraphicsIo {
            input: 8,
            output: 8,
            input_locations: 2,
            output_locations: 2,
            ..Default::default()
        };
        let geometry = |invocations, vertices, io| GraphicsExecution::Geometry {
            input: InputTopology::Triangles,
            output: GeometryOutputTopology::TriangleStrip,
            invocations,
            max_output_vertices: vertices,
            io,
        };
        let entry = |stage, execution| {
            let mut metadata = metadata(vec![], vec![]);
            metadata.graphics_execution = Some(execution);
            (stage, metadata)
        };
        assert!(
            validate_graphics_execution(
                &[entry(Stage::Geometry, geometry(2, 3, io))],
                &features,
                &limits
            )
            .is_ok()
        );
        for execution in [
            geometry(3, 3, io),
            geometry(1, 4, io),
            geometry(1, 3, GraphicsIo { input: 9, ..io }),
            geometry(1, 3, GraphicsIo { output: 9, ..io }),
            geometry(
                1,
                3,
                GraphicsIo {
                    input: 4,
                    input_locations: 3,
                    ..io
                },
            ),
            geometry(
                1,
                3,
                GraphicsIo {
                    output: 4,
                    output_locations: 3,
                    ..io
                },
            ),
        ] {
            assert!(
                validate_graphics_execution(
                    &[entry(Stage::Geometry, execution)],
                    &features,
                    &limits
                )
                .is_err()
            );
        }
        let control = GraphicsExecution::TessellationControl {
            output_vertices: 3,
            io: GraphicsIo {
                patch_output: 8,
                ..io
            },
        };
        assert!(
            validate_graphics_execution(
                &[entry(Stage::TessellationControl, control)],
                &features,
                &limits
            )
            .is_ok()
        );
        for stage in [Stage::TessellationControl, Stage::TessellationEvaluation] {
            for sparse_io in [
                GraphicsIo {
                    input: 4,
                    input_locations: 3,
                    ..io
                },
                GraphicsIo {
                    output: 4,
                    output_locations: 3,
                    ..io
                },
            ] {
                let execution = if stage == Stage::TessellationControl {
                    GraphicsExecution::TessellationControl {
                        output_vertices: 3,
                        io: sparse_io,
                    }
                } else {
                    GraphicsExecution::TessellationEvaluation {
                        tessellation: Tessellation::default(),
                        io: sparse_io,
                    }
                };
                assert!(
                    validate_graphics_execution(&[entry(stage, execution)], &features, &limits)
                        .is_err()
                );
            }
        }
        assert!(
            validate_graphics_execution(
                &[entry(Stage::TessellationControl, control)],
                &features,
                &vk::PhysicalDeviceLimits {
                    max_tessellation_control_total_output_components: 31,
                    ..limits
                }
            )
            .is_err()
        );
        assert!(
            validate_graphics_execution(
                &[entry(Stage::Geometry, geometry(1, 3, io))],
                &vk::PhysicalDeviceFeatures {
                    geometry_shader: 0,
                    ..features
                },
                &limits
            )
            .is_err()
        );
        assert!(
            validate_graphics_execution(
                &[entry(Stage::TessellationControl, control)],
                &vk::PhysicalDeviceFeatures {
                    tessellation_shader: 0,
                    ..features
                },
                &limits
            )
            .is_err()
        );
        let point_size = geometry(
            1,
            3,
            GraphicsIo {
                point_size: true,
                ..io
            },
        );
        assert!(
            validate_graphics_execution(
                &[entry(Stage::Geometry, point_size)],
                &vk::PhysicalDeviceFeatures {
                    shader_tessellation_and_geometry_point_size: 0,
                    ..features
                },
                &limits
            )
            .is_err()
        );
        assert!(
            validate_graphics_execution(
                &[entry(
                    Stage::Geometry,
                    geometry(
                        1,
                        3,
                        GraphicsIo {
                            clip_distance: true,
                            ..io
                        }
                    )
                )],
                &features,
                &limits,
            )
            .is_err()
        );
        let evaluation = GraphicsExecution::TessellationEvaluation {
            tessellation: Tessellation {
                patch: TessellationPatch::Isolines,
                ..Tessellation::default()
            },
            io,
        };
        assert!(
            validate_graphics_execution(
                &[
                    entry(Stage::Geometry, geometry(1, 3, io)),
                    entry(Stage::TessellationEvaluation, evaluation)
                ],
                &features,
                &limits
            )
            .is_err()
        );
    }

    fn metadata(
        constant_buffers: Vec<BufferDescriptor>,
        storage_buffers: Vec<BufferDescriptor>,
    ) -> ShaderMetadata {
        ShaderMetadata {
            source_code_bytes: 0,
            source_cb1_bytes: 0,
            source_cb1_words: vec![],
            vertex_a_code_bytes: 0,
            fragment_interlock: false,
            early_fragment_tests: false,
            uses_draw_parameters: false,
            reads_draw_parameter_words: false,
            reads_group_counts: false,
            uses_topology_constant: false,
            uses_instance_id: false,
            clip_distances_written: 0,
            writes_shading_rate_index: false,
            constant_shading_rate_index: None,
            writes_viewport_index: false,
            uses_rt_layer: false,
            uses_frag_coord: false,
            fragment_output_map: 0,
            geometry_vertices_per_primitive: 1,
            geometry_max_output_vertices: 0,
            threads_per_input_primitive: 0,
            generated_resources: Vec::new(),
            graphics_transform: None,
            task_payload_words: 0,
            vertex_inputs: None,
            read_vertex_attributes: u32::MAX,
            subgroup: None,
            uses_primitive_id: false,
            uses_depth_clip_emulation: false,
            sampled_image_samplers: Vec::new(),
            uses_float64: false,
            dual_source_blend: false,
            graphics_execution: None,
            transform_feedback: None,
            constant_buffers,
            storage_buffers,
            storage_addresses: Vec::new(),
            unbound_addresses: false,
            block: Vec::new(),
            textures: vec![],
            images: vec![],
            pool_texture_reads: Vec::new(),
            non_buffer_fetches: Vec::new(),
            support_buffer: None,
            global_addresses: jinnxd_shader::device_address::GlobalAddressUse::None,
            queries_constant_buffer_use: false,
            warnings: vec![],
            binding_warnings: vec![],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        }
    }
    fn descriptor(write: bool) -> BufferDescriptor {
        BufferDescriptor {
            binding: Binding { set: 0, binding: 1 },
            slot: 0,
            constant_buffer_slot: 0,
            constant_buffer_offset: 0,
            write,
            reads: Default::default(),
        }
    }
    #[test]
    fn secondary_fragment_output_requires_enabled_dual_source_blend() {
        let mut stage = metadata(vec![], vec![]);
        stage.dual_source_blend = true;
        let mut features = vk::PhysicalDeviceFeatures::default();
        assert!(matches!(
            validate_guest_capabilities(&[(Stage::Fragment, stage.clone())], &features),
            Err(Error::Unsupported("guest dual source blend output"))
        ));
        features.dual_src_blend = vk::TRUE;
        assert!(validate_guest_capabilities(&[(Stage::Fragment, stage)], &features).is_ok());
    }

    #[test]
    fn emitted_float64_requires_the_enabled_native_feature() {
        let mut stage = metadata(vec![], vec![]);
        let mut features = vk::PhysicalDeviceFeatures::default();
        assert!(validate_guest_capabilities(&[(Stage::Compute, stage.clone())], &features).is_ok());
        stage.uses_float64 = true;
        for kind in [
            Stage::Compute,
            Stage::Vertex,
            Stage::TessellationControl,
            Stage::TessellationEvaluation,
            Stage::Geometry,
            Stage::Fragment,
        ] {
            assert!(matches!(
                validate_guest_capabilities(&[(kind, stage.clone())], &features),
                Err(Error::Unsupported("guest Float64 capability"))
            ));
        }
        features.shader_float64 = vk::TRUE;
        assert!(validate_guest_capabilities(&[(Stage::Compute, stage)], &features).is_ok());
    }
    /// The declarations of `layout` after the support buffer, which every
    /// program declares first.
    fn resources(layout: ShaderLayout) -> Vec<DescriptorDeclaration> {
        let mut descriptors = layout.descriptors;
        let support = descriptors.remove(0);
        assert_eq!(
            (support.set, support.binding, support.kind),
            (0, 0, vk::DescriptorType::UNIFORM_BUFFER)
        );
        descriptors
    }
    fn limits() -> vk::PhysicalDeviceLimits {
        vk::PhysicalDeviceLimits {
            max_bound_descriptor_sets: 4,
            max_uniform_buffer_range: 65_536,
            max_storage_buffer_range: 65_536,
            max_descriptor_set_uniform_buffers: 8,
            max_per_stage_descriptor_uniform_buffers: 8,
            max_descriptor_set_storage_buffers: 8,
            max_per_stage_descriptor_storage_buffers: 8,
            max_descriptor_set_samplers: 8,
            max_per_stage_descriptor_samplers: 8,
            max_descriptor_set_sampled_images: 8,
            max_per_stage_descriptor_sampled_images: 8,
            max_descriptor_set_storage_images: 8,
            max_per_stage_descriptor_storage_images: 8,
            max_per_stage_resources: 16,
            ..Default::default()
        }
    }
    /// Ocarina of Time failed graphics programs whose fragment stage alone
    /// had address accesses: the stages' support buffer sizes differed.
    #[test]
    fn stages_with_and_without_addresses_share_support() {
        let vertex = metadata(vec![], vec![]);
        let mut fragment = metadata(vec![], vec![]);
        fragment.global_addresses = jinnxd_shader::device_address::GlobalAddressUse::Write;
        let layout = guest_layout(
            &[(Stage::Vertex, vertex), (Stage::Fragment, fragment)],
            &limits(),
            BufferForm::Descriptors,
        )
        .unwrap();
        assert_eq!(
            layout.descriptors[0].min_size,
            u64::from(jinnxd_shader::device_address::ADDRESS_SUPPORT_BUFFER_BYTES)
        );
    }
    #[test]
    fn graphics_descriptors_union_stages_and_reject_kind_collisions() {
        let vertex = metadata(vec![], vec![descriptor(false)]);
        let fragment = metadata(vec![], vec![descriptor(true)]);
        let layout = resources(
            guest_layout(
                &[(Stage::Vertex, vertex.clone()), (Stage::Fragment, fragment)],
                &limits(),
                BufferForm::Descriptors,
            )
            .unwrap(),
        );
        assert_eq!(layout.len(), 1);
        assert_eq!(
            layout[0].stages,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
        );
        assert_eq!(layout[0].kind, vk::DescriptorType::STORAGE_BUFFER);
        let incompatible = metadata(vec![descriptor(false)], vec![]);
        assert!(matches!(
            guest_layout(
                &[(Stage::Vertex, vertex), (Stage::Fragment, incompatible)],
                &limits(),
                BufferForm::Descriptors,
            ),
            Err(Error::InvalidComputeInput(
                "incompatible guest descriptor bindings"
            ))
        ));
    }
    #[test]
    fn graphics_layout_checks_buffer_ranges_and_stage_limits() {
        let stage = metadata(vec![descriptor(false)], vec![]);
        let mut bounds = limits();
        bounds.max_uniform_buffer_range = 0;
        assert!(matches!(
            guest_layout(
                &[(Stage::Fragment, stage.clone())],
                &bounds,
                BufferForm::Descriptors
            ),
            Err(Error::Unsupported("guest buffer range"))
        ));
        let mut bounds = limits();
        bounds.max_per_stage_descriptor_uniform_buffers = 0;
        assert!(matches!(
            guest_layout(
                &[(Stage::Fragment, stage)],
                &bounds,
                BufferForm::Descriptors
            ),
            Err(Error::Unsupported("shader descriptor limits"))
        ));
    }
    fn texture(binding: u32) -> jinnxd_shader::TextureDescriptor {
        use jinnxd_shader::{TextureKey, TextureShape, TextureUsage};
        jinnxd_shader::TextureDescriptor {
            binding: Binding { set: 2, binding },
            shape: Some(TextureShape {
                dimension: rspirv::spirv::Dim::Dim2D,
                array: false,
                multisample: false,
                shadow: false,
            }),
            format: rspirv::spirv::ImageFormat::Unknown,
            key: TextureKey {
                constant_buffer_slot: 0,
                handle: 0,
            },
            array_length: 1,
            separate: false,
            usage: TextureUsage::default(),
        }
    }
    #[test]
    fn combined_arrays_count_all_descriptors_against_limits() {
        let mut stage = metadata(vec![], vec![]);
        let mut sampled = texture(0);
        sampled.array_length = 3;
        let mut storage = texture(1);
        storage.array_length = 2;
        storage.format = rspirv::spirv::ImageFormat::R32ui;
        storage.usage.image_store = true;
        stage.textures.push(sampled);
        stage.images.push(storage);
        let stages = [(Stage::Compute, stage)];
        let layout = resources(guest_layout(&stages, &limits(), BufferForm::Descriptors).unwrap());
        assert_eq!(layout.len(), 2);
        assert_eq!(layout[0].count, 3);
        assert_eq!(layout[0].kind, vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
        assert_eq!(layout[1].count, 2);
        assert_eq!(layout[1].kind, vk::DescriptorType::STORAGE_IMAGE);
        for field in 0..7 {
            let mut bounds = limits();
            match field {
                0 => bounds.max_descriptor_set_samplers = 2,
                1 => bounds.max_per_stage_descriptor_samplers = 2,
                2 => bounds.max_descriptor_set_sampled_images = 2,
                3 => bounds.max_per_stage_descriptor_sampled_images = 2,
                4 => bounds.max_descriptor_set_storage_images = 1,
                5 => bounds.max_per_stage_descriptor_storage_images = 1,
                6 => bounds.max_per_stage_resources = 4,
                _ => unreachable!(),
            }
            assert!(matches!(
                guest_layout(&stages, &bounds, BufferForm::Descriptors),
                Err(Error::Unsupported("shader descriptor limits"))
            ));
        }
    }

    #[test]
    fn texel_arrays_keep_keys_counts_and_enabled_indexing() {
        for storage in [false, true] {
            for (slot, handle) in [(0, 0x4000_0000), (0, 0), (0x20002, 0x1003_0000)] {
                let mut resource = texture(0);
                resource.shape.as_mut().unwrap().dimension = rspirv::spirv::Dim::DimBuffer;
                resource.array_length = 3;
                resource.key.constant_buffer_slot = slot;
                resource.key.handle = handle;
                let mut metadata = metadata(vec![], vec![]);
                if storage {
                    resource.format = rspirv::spirv::ImageFormat::R32ui;
                    resource.usage.image_store = true;
                    metadata.images.push(resource);
                } else {
                    metadata.textures.push(resource);
                }
                let layout = resources(
                    guest_layout(
                        &[(Stage::Compute, metadata.clone())],
                        &limits(),
                        BufferForm::Descriptors,
                    )
                    .unwrap(),
                );
                assert_eq!(layout[0].count, 3);
                assert_eq!(
                    layout[0].kind,
                    if storage {
                        vk::DescriptorType::STORAGE_TEXEL_BUFFER
                    } else {
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    }
                );
                for (uniform, writable) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let enabled = crate::capabilities::Features {
                        shader_sampled_image_array_non_uniform_indexing: true,
                        shader_storage_image_array_non_uniform_indexing: true,
                        shader_uniform_texel_buffer_array_non_uniform_indexing: uniform,
                        shader_storage_texel_buffer_array_non_uniform_indexing: writable,
                        ..Default::default()
                    };
                    assert_eq!(
                        validate_guest_enabled_features(
                            &[(Stage::Compute, metadata.clone())],
                            &enabled
                        )
                        .is_ok(),
                        if storage { writable } else { uniform }
                    );
                }
                if storage {
                    metadata.images[0].usage.image_atomic = true;
                    assert!(matches!(
                        guest_layout(
                            &[(Stage::Compute, metadata)],
                            &limits(),
                            BufferForm::Descriptors
                        ),
                        Err(Error::Unsupported("guest indexed descriptor source"))
                    ));
                }
            }
        }
    }

    #[test]
    fn separate_pool_arrays_keep_counts_and_pair_roles() {
        let mut sampled = texture(0);
        sampled.binding.set = 4;
        sampled.key.handle = 0x4000_0000;
        sampled.array_length = 3;
        sampled.separate = true;
        let mut sampler = sampled;
        sampler.binding.set = 5;
        sampler.shape = None;
        sampler.array_length = 4;
        sampler.separate = false;
        let mut stage = metadata(vec![], vec![]);
        stage.textures.extend([sampled, sampler]);
        stage
            .sampled_image_samplers
            .push(jinnxd_shader::spirv::SampledImageSampler {
                texture: sampled.binding,
                sampler: sampler.binding,
            });
        let mut bounds = limits();
        bounds.max_bound_descriptor_sets = 6;
        let layout = resources(
            guest_layout(
                &[(Stage::Compute, stage.clone())],
                &bounds,
                BufferForm::Descriptors,
            )
            .unwrap(),
        );
        assert_eq!(layout.len(), 2);
        assert_eq!(
            (layout[0].kind, layout[0].count),
            (vk::DescriptorType::SAMPLED_IMAGE, 3)
        );
        assert_eq!(
            (layout[1].kind, layout[1].count),
            (vk::DescriptorType::SAMPLER, 4)
        );
        for (image_limit, sampler_limit) in [(2, 4), (3, 3)] {
            let mut restricted = bounds;
            restricted.max_descriptor_set_sampled_images = image_limit;
            restricted.max_descriptor_set_samplers = sampler_limit;
            assert!(
                guest_layout(
                    &[(Stage::Compute, stage.clone())],
                    &restricted,
                    BufferForm::Descriptors
                )
                .is_err()
            );
        }
        stage.sampled_image_samplers[0].sampler = sampled.binding;
        assert!(
            guest_layout(&[(Stage::Compute, stage)], &bounds, BufferForm::Descriptors).is_err()
        );
    }

    #[test]
    fn finite_arrays_reject_bad_keys_storage_pairs_and_atomics() {
        let mut valid = texture(0);
        valid.array_length = 2;
        for invalid in 0..4 {
            let mut resource = valid;
            match invalid {
                0 => resource.key.constant_buffer_slot = -1,
                1 => resource.key.handle = 4,
                2 => resource.separate = true,
                3 => {
                    resource.format = rspirv::spirv::ImageFormat::R32ui;
                    resource.usage.image_atomic = true;
                }
                _ => unreachable!(),
            }
            let mut stage = metadata(vec![], vec![]);
            stage.images.push(resource);
            assert!(
                guest_layout(
                    &[(Stage::Compute, stage)],
                    &limits(),
                    BufferForm::Descriptors
                )
                .is_err()
            );
        }
    }

    #[test]
    fn array_admission_requires_both_nonuniform_features() {
        for storage in [false, true] {
            let mut stage = metadata(vec![], vec![]);
            let mut resource = texture(0);
            resource.array_length = 2;
            if storage {
                stage.images.push(resource);
            } else {
                stage.textures.push(resource);
            }
            for (sampled, storage, accepted) in [
                (false, false, false),
                (true, false, false),
                (false, true, false),
                (true, true, true),
            ] {
                let enabled = crate::capabilities::Features {
                    shader_sampled_image_array_non_uniform_indexing: sampled,
                    shader_storage_image_array_non_uniform_indexing: storage,
                    ..Default::default()
                };
                assert_eq!(
                    validate_guest_enabled_features(&[(Stage::Compute, stage.clone())], &enabled)
                        .is_ok(),
                    accepted
                );
            }
        }
        let mut stage = metadata(vec![], vec![]);
        stage.textures.push(texture(0));
        assert!(
            validate_guest_enabled_features(&[(Stage::Compute, stage)], &Default::default())
                .is_ok()
        );
    }

    #[test]
    fn texel_layout_unions_stages_and_checks_image_limits() {
        let mut sampled = texture(0);
        sampled.shape.as_mut().unwrap().dimension = rspirv::spirv::Dim::DimBuffer;
        let mut vertex = metadata(vec![], vec![]);
        vertex.textures.push(sampled);
        let mut fragment = vertex.clone();
        let mut storage = sampled;
        storage.binding.binding = 1;
        storage.format = rspirv::spirv::ImageFormat::R32ui;
        storage.usage.image_store = true;
        fragment.images.push(storage);
        let stages = [(Stage::Vertex, vertex), (Stage::Fragment, fragment)];
        let layout = resources(guest_layout(&stages, &limits(), BufferForm::Descriptors).unwrap());
        assert_eq!(layout[0].kind, vk::DescriptorType::UNIFORM_TEXEL_BUFFER);
        assert_eq!(layout[1].kind, vk::DescriptorType::STORAGE_TEXEL_BUFFER);
        assert_eq!(
            layout[0].stages,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
        );
        let mut restricted = limits();
        restricted.max_per_stage_descriptor_sampled_images = 0;
        assert!(guest_layout(&stages, &restricted, BufferForm::Descriptors).is_err());
        restricted = limits();
        restricted.max_descriptor_set_storage_images = 0;
        assert!(guest_layout(&stages, &restricted, BufferForm::Descriptors).is_err());
        restricted = limits();
        restricted.max_per_stage_resources = 1;
        assert!(guest_layout(&stages, &restricted, BufferForm::Descriptors).is_err());
    }
    #[test]
    fn extended_storage_formats_do_not_require_guarantee_feature() {
        for dimension in [rspirv::spirv::Dim::Dim2D, rspirv::spirv::Dim::DimBuffer] {
            let mut stage = metadata(vec![], vec![]);
            let mut resource = texture(0);
            resource.shape.as_mut().unwrap().dimension = dimension;
            resource.format = rspirv::spirv::ImageFormat::R8ui;
            stage.images.push(resource);
            assert!(
                validate_guest_capabilities(
                    &[(Stage::Compute, stage.clone())],
                    &vk::PhysicalDeviceFeatures::default()
                )
                .is_ok()
            );
            assert!(
                guest_layout(
                    &[(Stage::Compute, stage)],
                    &limits(),
                    BufferForm::Descriptors
                )
                .is_ok()
            );
        }
    }
    #[test]
    fn image_layout_unions_stages_and_rejects_format_conflicts() {
        let mut vertex = metadata(vec![], vec![]);
        vertex.textures.push(texture(0));
        let mut fragment = vertex.clone();
        let mut image = texture(1);
        image.format = rspirv::spirv::ImageFormat::R32ui;
        image.usage.image_store = true;
        image.usage.image_atomic = true;
        fragment.images.push(image);
        let layout = resources(
            guest_layout(
                &[(Stage::Vertex, vertex), (Stage::Fragment, fragment.clone())],
                &limits(),
                BufferForm::Descriptors,
            )
            .unwrap(),
        );
        assert_eq!(layout.len(), 2);
        assert_eq!(layout[0].kind, vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
        assert_eq!(
            layout[0].stages,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
        );
        assert_eq!(layout[1].kind, vk::DescriptorType::STORAGE_IMAGE);
        let mut incompatible = metadata(vec![], vec![]);
        image.format = rspirv::spirv::ImageFormat::R32i;
        incompatible.images.push(image);
        assert!(matches!(
            guest_layout(
                &[(Stage::Fragment, fragment), (Stage::Vertex, incompatible)],
                &limits(),
                BufferForm::Descriptors,
            ),
            Err(Error::InvalidComputeInput(_))
        ));
    }
    #[test]
    fn programs_declare_bounded_support_buffer_in_required_stages() {
        let support = |stages| DescriptorDeclaration {
            set: 0,
            binding: 0,
            kind: vk::DescriptorType::UNIFORM_BUFFER,
            count: 1,
            stages,
            min_size: 1728,
        };
        let unused = metadata(vec![], vec![]);
        let layout = guest_layout(
            &[(Stage::Compute, unused.clone())],
            &limits(),
            BufferForm::Descriptors,
        )
        .unwrap();
        assert_eq!(layout.descriptors, [support(vk::ShaderStageFlags::COMPUTE)]);
        let mut reading = unused.clone();
        reading.support_buffer = Some(Binding { set: 0, binding: 0 });
        let stages = [
            (Stage::Vertex, unused.clone()),
            (Stage::TessellationControl, unused.clone()),
            (Stage::TessellationEvaluation, reading),
            (Stage::Fragment, unused),
        ];
        let layout = guest_layout(&stages, &limits(), BufferForm::Descriptors).unwrap();
        assert_eq!(
            layout.descriptors,
            [support(
                vk::ShaderStageFlags::VERTEX
                    | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                    | vk::ShaderStageFlags::FRAGMENT
            )]
        );
        let layout = guest_layout(&stages[..1], &limits(), BufferForm::Descriptors).unwrap();
        assert_eq!(
            layout.descriptors,
            [support(
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
            )]
        );
        let mut bounds = limits();
        bounds.max_uniform_buffer_range = 1727;
        assert!(matches!(
            guest_layout(&stages, &bounds, BufferForm::Descriptors),
            Err(Error::Unsupported("guest support buffer range"))
        ));
    }
    #[test]
    fn unformatted_access_checks_flags_and_graphics_write_features() {
        let mut stage = metadata(vec![], vec![]);
        let mut image = texture(0);
        image.usage.image_load = true;
        image.usage.image_store = true;
        stage.images.push(image);
        let mut features = vk::PhysicalDeviceFeatures::default();
        // Vulkan 1.3 permits these SPIR-V capabilities without the legacy feature bits.
        assert!(validate_guest_capabilities(&[(Stage::Compute, stage.clone())], &features).is_ok());
        assert!(matches!(
            validate_guest_capabilities(&[(Stage::Vertex, stage.clone())], &features),
            Err(Error::Unsupported("guest graphics storage writes"))
        ));
        features.vertex_pipeline_stores_and_atomics = vk::TRUE;
        for graphics in [
            Stage::Vertex,
            Stage::TessellationControl,
            Stage::TessellationEvaluation,
            Stage::Geometry,
        ] {
            assert!(matches!(
                validate_guest_capabilities(
                    &[(graphics, stage.clone())],
                    &vk::PhysicalDeviceFeatures::default()
                ),
                Err(Error::Unsupported("guest graphics storage writes"))
            ));
            assert!(
                validate_guest_capabilities(&[(graphics, stage.clone())], &features).is_ok(),
                "{graphics:?}"
            );
        }
        let mut typed = metadata(vec![], vec![]);
        image.format = rspirv::spirv::ImageFormat::R32ui;
        image.usage.image_atomic = true;
        typed.images.push(image);
        for graphics in [
            Stage::Vertex,
            Stage::TessellationControl,
            Stage::TessellationEvaluation,
            Stage::Geometry,
        ] {
            assert!(matches!(
                validate_guest_capabilities(
                    &[(graphics, typed.clone())],
                    &vk::PhysicalDeviceFeatures::default()
                ),
                Err(Error::Unsupported("guest graphics storage writes"))
            ));
            assert!(
                validate_guest_capabilities(&[(graphics, typed.clone())], &features).is_ok(),
                "{graphics:?}"
            );
        }
        assert!(
            validate_guest_capabilities(
                &[(Stage::Compute, typed.clone())],
                &vk::PhysicalDeviceFeatures::default()
            )
            .is_ok()
        );
        assert!(
            validate_guest_capabilities(
                &[(Stage::Fragment, typed)],
                &vk::PhysicalDeviceFeatures::default()
            )
            .is_err()
        );
    }
    #[test]
    fn emitted_single_descriptor_shapes_share_the_existing_layout() {
        use rspirv::spirv::Dim;
        for (dimension, array, multisample, shadow) in [
            (Dim::Dim2D, true, false, false),
            (Dim::Dim3D, false, false, false),
            (Dim::DimCube, false, false, false),
            (Dim::DimCube, true, false, false),
            (Dim::Dim2D, false, true, false),
            (Dim::Dim2D, false, false, true),
            (Dim::Dim2D, true, false, true),
            (Dim::DimCube, false, false, true),
            (Dim::DimCube, true, false, true),
        ] {
            let mut resource = texture(0);
            resource.shape = Some(jinnxd_shader::TextureShape {
                dimension,
                array,
                multisample,
                shadow,
            });
            let mut stage = metadata(vec![], vec![]);
            stage.textures.push(resource);
            let layout = resources(
                guest_layout(
                    &[(Stage::Compute, stage)],
                    &limits(),
                    BufferForm::Descriptors,
                )
                .unwrap(),
            );
            assert_eq!(layout[0].kind, vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
            assert_eq!(layout[0].count, 1);
        }
        for (dimension, array) in [(Dim::Dim2D, true), (Dim::Dim3D, false)] {
            let mut resource = texture(0);
            resource.shape = Some(jinnxd_shader::TextureShape {
                dimension,
                array,
                multisample: false,
                shadow: false,
            });
            let mut stage = metadata(vec![], vec![]);
            stage.images.push(resource);
            let layout = resources(
                guest_layout(
                    &[(Stage::Compute, stage)],
                    &limits(),
                    BufferForm::Descriptors,
                )
                .unwrap(),
            );
            assert_eq!(layout[0].kind, vk::DescriptorType::STORAGE_IMAGE);
        }
    }
    #[test]
    fn cube_arrays_require_feature_and_sampled_ms_does_not() {
        use rspirv::spirv::Dim;
        let mut resource = texture(0);
        resource.shape.as_mut().unwrap().dimension = Dim::DimCube;
        resource.shape.as_mut().unwrap().array = true;
        let mut stage = metadata(vec![], vec![]);
        stage.textures.push(resource);
        assert!(
            validate_guest_capabilities(
                &[(Stage::Compute, stage.clone())],
                &vk::PhysicalDeviceFeatures::default()
            )
            .is_err()
        );
        let features = vk::PhysicalDeviceFeatures::default().image_cube_array(true);
        assert!(validate_guest_capabilities(&[(Stage::Compute, stage.clone())], &features).is_ok());
        stage.textures[0].shape.as_mut().unwrap().dimension = Dim::Dim2D;
        stage.textures[0].shape.as_mut().unwrap().array = false;
        stage.textures[0].shape.as_mut().unwrap().multisample = true;
        assert!(
            validate_guest_capabilities(
                &[(Stage::Compute, stage)],
                &vk::PhysicalDeviceFeatures::default()
            )
            .is_ok()
        );
    }

    #[test]
    fn unsupported_shapes_runtime_arrays_and_atomics_fail() {
        for image in [
            jinnxd_shader::TextureDescriptor {
                array_length: 0,
                ..texture(0)
            },
            jinnxd_shader::TextureDescriptor {
                separate: true,
                ..texture(0)
            },
            jinnxd_shader::TextureDescriptor {
                format: rspirv::spirv::ImageFormat::R64ui,
                ..texture(0)
            },
            jinnxd_shader::TextureDescriptor {
                usage: jinnxd_shader::TextureUsage {
                    image_atomic: true,
                    ..Default::default()
                },
                ..texture(0)
            },
        ] {
            let mut stage = metadata(vec![], vec![]);
            stage.images.push(image);
            assert!(
                guest_layout(
                    &[(Stage::Compute, stage)],
                    &limits(),
                    BufferForm::Descriptors
                )
                .is_err()
            );
        }
        use rspirv::spirv::Dim;
        for (dimension, array, multisample, shadow) in [
            (Dim::Dim1D, false, false, false),
            (Dim::Dim1D, true, false, false),
            (Dim::DimBuffer, true, false, false),
            (Dim::DimBuffer, false, true, false),
            (Dim::DimBuffer, false, false, true),
            (Dim::Dim3D, true, false, false),
            (Dim::Dim1D, false, true, false),
            (Dim::Dim2D, true, true, false),
            (Dim::Dim1D, false, false, true),
            (Dim::Dim3D, false, false, true),
            (Dim::Dim2D, false, true, true),
        ] {
            let mut image = texture(0);
            image.shape = Some(jinnxd_shader::TextureShape {
                dimension,
                array,
                multisample,
                shadow,
            });
            let mut stage = metadata(vec![], vec![]);
            stage.textures.push(image);
            assert!(
                guest_layout(
                    &[(Stage::Compute, stage)],
                    &limits(),
                    BufferForm::Descriptors
                )
                .is_err()
            );
        }
        for (dimension, multisample, shadow) in [
            (Dim::DimCube, false, false),
            (Dim::Dim1D, false, false),
            (Dim::Dim2D, true, false),
            (Dim::Dim2D, false, true),
        ] {
            let mut image = texture(0);
            image.shape = Some(jinnxd_shader::TextureShape {
                dimension,
                array: false,
                multisample,
                shadow,
            });
            let mut stage = metadata(vec![], vec![]);
            stage.images.push(image);
            assert!(
                guest_layout(
                    &[(Stage::Compute, stage)],
                    &limits(),
                    BufferForm::Descriptors
                )
                .is_err()
            );
        }
    }
    #[test]
    fn subgroup_admission_checks_width_stage_and_operations() {
        use jinnxd_shader::spirv::SubgroupRequirements;
        let requirement = SubgroupRequirements {
            size: 32,
            warp_width: false,
            vote: false,
            ballot: false,
            shuffle: false,
            clustered: false,
        };
        let basic = vk::SubgroupFeatureFlags::BASIC;
        let stages = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT;
        let support = |size, stages, operations| crate::capabilities::SubgroupSupport {
            size,
            stages,
            operations,
            compute_warp_subgroups: false,
            required_size_stages: vk::ShaderStageFlags::empty(),
        };
        assert!(
            validate_guest_subgroup(
                Stage::Compute,
                None,
                &support(
                    0,
                    vk::ShaderStageFlags::empty(),
                    vk::SubgroupFeatureFlags::empty()
                )
            )
            .is_ok()
        );
        assert!(
            validate_guest_subgroup(
                Stage::Compute,
                Some(&requirement),
                &support(32, stages, basic)
            )
            .is_ok()
        );
        assert!(
            validate_guest_subgroup(
                Stage::Compute,
                Some(&requirement),
                &support(64, stages, basic)
            )
            .is_err()
        );
        assert!(
            validate_guest_subgroup(
                Stage::Vertex,
                Some(&requirement),
                &support(32, stages, basic)
            )
            .is_err()
        );
        assert!(
            validate_guest_subgroup(
                Stage::Compute,
                Some(&requirement),
                &support(32, stages, vk::SubgroupFeatureFlags::empty())
            )
            .is_err()
        );
        for (requirement, bit) in [
            (
                SubgroupRequirements {
                    vote: true,
                    ..requirement
                },
                vk::SubgroupFeatureFlags::VOTE,
            ),
            (
                SubgroupRequirements {
                    ballot: true,
                    ..requirement
                },
                vk::SubgroupFeatureFlags::BALLOT,
            ),
            (
                SubgroupRequirements {
                    shuffle: true,
                    ..requirement
                },
                vk::SubgroupFeatureFlags::SHUFFLE,
            ),
            (
                SubgroupRequirements {
                    clustered: true,
                    ..requirement
                },
                vk::SubgroupFeatureFlags::CLUSTERED,
            ),
        ] {
            assert!(
                validate_guest_subgroup(
                    Stage::Fragment,
                    Some(&requirement),
                    &support(32, stages, basic)
                )
                .is_err()
            );
            assert!(
                validate_guest_subgroup(
                    Stage::Fragment,
                    Some(&requirement),
                    &support(32, stages, basic | bit)
                )
                .is_ok()
            );
        }
    }
}
