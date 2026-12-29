//! Compute launch capture and program selection.
use super::*;
use crate::code_watch::WatchedProgram;
use crate::program_reuse::StageCode;
use crate::shader_capture::ProgramLayout;
use crate::shader_hash_table::{
    PartitionedHashTable, ShaderCodeAccessor, ShaderSpecializationList,
};
use jinnxd_kernel::DeviceMemoryView;
use jinnxd_shader::StageParameters;
use std::collections::HashMap;

/// A compute program with the captured code and state used to check reuse.
pub(crate) struct CachedComputeProgram {
    program: ProgramCompileTicket,
    source: ProgramSource,
    code: StageCode,
    unaligned: Option<bool>,
}
impl CachedComputeProgram {
    /// The program `program` translated from `source`, checked against the
    /// canonical translation capture. `None` for a rejected translation,
    /// which has no program metadata to check a later launch against; the
    /// compiler's failure records answer it.
    fn new(program: ProgramCompileTicket, source: &ProgramSource) -> Option<Self> {
        let linked = program.planned_program()?;
        let source = source.canonical_translation(linked.as_ref());
        let captured = source.captured_input()?;
        let [stage] = captured.stages() else {
            return None;
        };
        let code = StageCode::new(stage);
        let unaligned = captured.unaligned_storage_buffers();
        Some(Self {
            program,
            source,
            code,
            unaligned,
        })
    }
}
/// The last program selected for each compute shader address, shared by a
/// process's channels.
#[derive(Default)]
pub(crate) struct ComputePrograms(HashMap<u64, WatchedProgram<CachedComputeProgram>>);

/// Compute programs indexed by guest code and retained until process retirement.
#[derive(Default)]
pub(crate) struct ComputeShaderCacheHashTable(
    PartitionedHashTable<ShaderSpecializationList<CachedComputeProgram>>,
);
impl ComputeShaderCacheHashTable {
    /// Retains the program with its canonical translation capture; returns
    /// `None` when that capture has no single stage.
    pub(crate) fn add(
        &mut self,
        program: ProgramCompileTicket,
        source: &ProgramSource,
    ) -> Result<Option<Arc<CachedComputeProgram>>, ThreedError> {
        let Some(cached) = CachedComputeProgram::new(program, source) else {
            return Ok(None);
        };
        let cached = Arc::new(cached);
        self.0
            .get_or_add(cached.code.bytes(), Default::default)
            .ok_or_else(|| {
                ThreedError::Invalid("compute shader cache insertion matched a partial entry")
            })?
            .add(cached.clone());
        Ok(Some(cached))
    }
    /// Finds programs translated from the guest code at `address`; the caller
    /// checks their specialization state.
    fn try_find(
        &self,
        address: u64,
        maps: &crate::GpuAddressSpace,
        memory: &DeviceMemoryView,
    ) -> Option<&ShaderSpecializationList<CachedComputeProgram>> {
        self.0.try_find(&mut ShaderCodeAccessor::new(
            maps,
            memory,
            address,
            ProgramLayout::Compute,
        ))
    }
}

/// Where a launch's program is checked against the texture specialization
/// it was translated for.
#[derive(Clone, Copy)]
pub(super) enum TextureCheck {
    /// When the program is selected, against every scalar binding.
    Selection,
    /// In the texture commit, against the bindings that changed: the
    /// previous launch ran the program and checked the bindings it left.
    Commit,
}

impl ComputeExecutor {
    /// Captures the shader inputs of `qmd`'s launch. Constant buffer 1 and
    /// texture handles are read without memory tracking. `previous` is the
    /// program of the launch before, whose texture bindings were checked.
    pub(super) fn capture(
        &mut self,
        engine: &ComputeClass,
        qmd: &ComputeQmd,
        resources: &mut GuestResources,
        compiler: &ComputeCompiler,
        previous: Option<&Arc<CachedComputeProgram>>,
    ) -> Result<PendingDispatch, ThreedError> {
        let device = compiler
            .native_device()
            .ok_or_else(|| ThreedError::Invalid("guest compute requires a native compiler"))?;
        let maps = resources.maps;
        let owner = resources.channel.memory.clone();
        let launch = engine
            .capture_launch(qmd, device.limits().max_compute_shared_memory_size)
            .map_err(ThreedError::backend)?;
        let mut uniforms = self.uniforms.clone();
        for (index, binding) in qmd.constant_buffers() {
            uniforms[index] = Some(
                crate::shader_buffers::capture_uniform_deferred(maps, binding)
                    .map_err(ThreedError::backend)?,
            );
        }
        self.uniforms = uniforms.clone();
        let unaligned = resources.channel.has_unaligned_storage_buffers();
        if let Some((cached, texture_check)) =
            cached_program(resources, &launch, &uniforms, previous)?
        {
            return Ok(PendingDispatch {
                launch,
                source: cached.source.clone(),
                uniforms,
                preparation: Some(cached.program.clone()),
                program: None,
                unaligned,
                failed: false,
                cached: Some(cached),
                texture_check,
            });
        }
        let code = ShaderCodeSelection::capture_code(
            maps,
            &owner.device_view(),
            launch.shader_address,
            ProgramLayout::Compute,
        )
        .map_err(ThreedError::backend)?;
        let specialization = resources.capture_captured_resources_at(
            maps,
            Stage::Compute,
            &uniforms,
            launch.pools(),
            TransformFeedback::Disabled,
        )?;
        let specialization = specialization.with_unaligned_storage_buffers(unaligned);
        let memory = owner.device_view();
        let source = resources
            .programs
            .snapshots
            .capture_compute_selected(
                maps,
                &memory,
                &code,
                ComputeCaptureRequest {
                    isa: launch.isa,
                    shader_address: launch.shader_address,
                    cb1: None,
                    cb1_cpu: uniforms[jinnxd_shader::COMPILER_CONSTANT_BANK as usize]
                        .as_ref()
                        .and_then(|uniform| {
                            uniform.cpu_address.map(|cpu| ShaderBuffer {
                                address: cpu,
                                size: uniform.binding.size as usize,
                            })
                        }),
                    state: ComputeState {
                        local_size: launch.local_size,
                        local_memory_bytes: launch.local_memory_bytes,
                        shared_memory_bytes: launch.shared_memory_bytes,
                    },
                },
                specialization,
                device.capabilities().shader_host(),
                device.binding_policy(),
            )
            .map_err(ThreedError::backend)?;
        let source = resources.channel.shader_cache_source(source);
        Ok(PendingDispatch {
            launch,
            source,
            uniforms,
            preparation: None,
            program: None,
            unaligned,
            failed: false,
            cached: None,
            texture_check: TextureCheck::Selection,
        })
    }
}
impl PendingDispatch {
    /// Selects the launch's program and binds it to the renderer. Native
    /// creation may finish later; the render thread waits when using it.
    pub(super) fn prepare(
        &mut self,
        resources: &mut GuestResources,
        compiler: &ComputeCompiler,
    ) -> Result<(), ThreedError> {
        if self.preparation.is_none() {
            self.select_program(resources, compiler)?;
            self.retain_program(resources)?;
        }
        // Maxwell keeps its skipped-shader behavior. Ampere failure stops the
        // channel before later methods can publish successful completion.
        use jinnxd_vulkan::compute::ProgramSelection;
        match resources
            .renderer_resources
            .gal
            .select_program(self.preparation.as_ref().unwrap())
            .map_err(ThreedError::backend)?
        {
            ProgramSelection::Linked(program) => self.program = Some(program),
            ProgramSelection::Failed(error)
                if self.launch.isa == jinnxd_shader::ShaderIsa::Ampere =>
            {
                return Err(ThreedError::backend(error));
            }
            ProgramSelection::Failed(_) => self.failed = true,
            ProgramSelection::Cancelled => {
                return Err(ThreedError::Invalid("shader preparation cancelled"));
            }
        }
        Ok(())
    }
    /// Translates and admits a cache miss through the inline selection path.
    fn select_program(
        &mut self,
        resources: &mut GuestResources,
        compiler: &ComputeCompiler,
    ) -> Result<(), ThreedError> {
        let requests = vec![(
            Stage::Compute,
            self.launch.shader_address,
            resources.channel.shader_resource_request(
                &self.uniforms,
                self.launch.pools(),
                TransformFeedback::Disabled,
            )?,
        )];
        self.preparation = Some(crate::shader_inline::select(
            compiler,
            &mut self.source,
            resources.maps,
            resources,
            &requests,
        )?);
        Ok(())
    }
    /// Retains a translated program by code and by its launch address.
    fn retain_program(&mut self, resources: &mut GuestResources) -> Result<(), ThreedError> {
        let program = self.preparation.as_ref().unwrap();
        if let Some(cached) = resources
            .programs
            .compute_shader_cache
            .add(program.clone(), &self.source)?
        {
            resources.programs.compute.0.insert(
                self.launch.shader_address,
                WatchedProgram::new(cached.clone()),
            );
            self.cached = Some(cached);
        }
        Ok(())
    }
    /// The texture specialization the program was translated for.
    pub(super) fn texture_specialization(&self) -> Option<&jinnxd_shader::ResourceCapture> {
        match self.source.captured_input()?.stages() {
            [stage] => Some(stage.resources()),
            _ => None,
        }
    }
    /// Selects a cached specialization for changed storage alignment, or
    /// prepares the launch capture for translation with that alignment.
    pub(super) fn select_for_alignment(
        &mut self,
        unaligned: bool,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        self.unaligned = unaligned;
        self.program = None;
        self.texture_check = TextureCheck::Selection;
        match cached_program(resources, &self.launch, &self.uniforms, None)? {
            Some((cached, _)) => {
                self.source = cached.source.clone();
                self.preparation = Some(cached.program.clone());
                self.cached = Some(cached);
            }
            None => {
                self.cached = None;
                self.source = self
                    .source
                    .clone()
                    .with_unaligned_storage_buffers(unaligned)
                    .map_err(ThreedError::backend)?;
                self.preparation = None;
            }
        }
        Ok(())
    }
}
/// Tries the last program for this address, checking code and specialization.
/// Otherwise finds a specialization by code and caches it at the address.
/// The last program checks its texture specialization in the commit when it
/// is `previous`, the program of the launch before.
fn cached_program(
    resources: &mut GuestResources,
    launch: &ComputeLaunch,
    uniforms: &[Option<crate::shader_buffers::CapturedUniform>],
    previous: Option<&Arc<CachedComputeProgram>>,
) -> Result<Option<(Arc<CachedComputeProgram>, TextureCheck)>, ThreedError> {
    let maps = resources.maps;
    let address = launch.shader_address;
    let launch_state = LaunchState {
        isa: launch.isa,
        state: ComputeState {
            local_size: launch.local_size,
            local_memory_bytes: launch.local_memory_bytes,
            shared_memory_bytes: launch.shared_memory_bytes,
        },
        uniforms,
        config: launch.pools(),
        maps,
    };
    let programs = &mut *resources.programs;
    if let Some(cached) = programs.compute.0.get_mut(&address)
        && programs
            .code_watches
            .matches(
                &mut cached.check,
                std::iter::once((address, &cached.program.code)),
                maps,
                &resources.channel.memory.device_view(),
            )
            .map_err(ThreedError::backend)?
    {
        let check = match previous {
            Some(previous) if Arc::ptr_eq(previous, &cached.program) => TextureCheck::Commit,
            _ => TextureCheck::Selection,
        };
        if launch_state.matches(
            &cached.program,
            check,
            resources.channel,
            resources.textures,
        )? {
            return Ok(Some((cached.program.clone(), check)));
        }
    }
    let Some(candidates) = programs.compute_shader_cache.try_find(
        address,
        maps,
        &resources.channel.memory.device_view(),
    ) else {
        return Ok(None);
    };
    let Some(found) = candidates.find(|cached| {
        launch_state.matches(
            cached,
            TextureCheck::Selection,
            resources.channel,
            resources.textures,
        )
    })?
    else {
        return Ok(None);
    };
    programs
        .compute
        .0
        .insert(address, WatchedProgram::new(found.clone()));
    Ok(Some((found, TextureCheck::Selection)))
}
/// The launch state a compute program's specialization is checked against.
struct LaunchState<'a> {
    isa: jinnxd_shader::ShaderIsa,
    state: ComputeState,
    uniforms: &'a [Option<crate::shader_buffers::CapturedUniform>],
    config: PoolConfig,
    maps: &'a crate::GpuAddressSpace,
}
impl LaunchState<'_> {
    /// Checks storage alignment, buffer use, the workgroup and memory sizes
    /// declared by the program and, when `check` says so, textures.
    fn matches(
        &self,
        cached: &CachedComputeProgram,
        check: TextureCheck,
        channel: &mut crate::ChannelResources,
        textures: &mut crate::TextureCache,
    ) -> Result<bool, ThreedError> {
        // A single captured stage also gives a commit-time check the
        // specialization it compares with.
        let Some([stage]) = cached.source.captured_input().map(|input| input.stages()) else {
            return Ok(false);
        };
        Ok(stage.isa() == self.isa
            && cached
                .unaligned
                .is_none_or(|unaligned| unaligned == channel.has_unaligned_storage_buffers())
            && matches!(stage.parameters(), StageParameters::Compute(recorded) if *recorded == self.state)
            && crate::program_reuse::bindings_match(&cached.source, &cached.program, |_| {
                Ok(self.uniforms)
            })?
            && (matches!(check, TextureCheck::Commit)
                || crate::program_reuse::textures_match(
                    &cached.source,
                    &cached.program,
                    |_| Ok(self.uniforms),
                    self.config,
                    self.maps,
                    (channel, textures),
                )?))
    }
}
