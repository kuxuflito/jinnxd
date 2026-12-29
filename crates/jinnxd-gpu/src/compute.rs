use crate::{
    SamplerIndex,
    buffers::BufferStage,
    compute_qmd::ComputeQmd,
    compute_schedule::QmdAction,
    macro_values::{Home, REGISTER_SLOTS, register_slot},
    registers::{RegisterError, RegisterState, ShadowWrite},
};

mod ampere;
pub(crate) use ampere::{InlineQmd, LOAD_INLINE_DATA, LOAD_INLINE_QMD_DATA};
use ampere::{LAUNCH_DMA, SEND_SIGNALING_PCAS_B};

const SEND_PCAS_A: u32 = 0x2b4;

/// State captured after pending 3D draws and uniform uploads have been flushed.
struct ComputeLaunch {
    isa: jinnxd_shader::ShaderIsa,
    shader_address: u64,
    groups: [u32; 3],
    local_size: [u32; 3],
    local_memory_bytes: u32,
    shared_memory_bytes: u32,
    texture_pool_address: u64,
    texture_pool_maximum_id: u32,
    sampler_pool_address: u64,
    sampler_pool_maximum_id: u32,
    texture_constant_buffer_slot: u16,
    sampler_index: SamplerIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ComputeMethod {
    State,
    /// A Maxwell launch of the QMD at the PCAS address.
    Dispatch,
    /// An Ampere scheduling action on the QMD at the PCAS address.
    Qmd(QmdAction),
    InlineDma(u32),
    InlineData(u32),
    /// An Ampere `SET_REPORT_SEMAPHORE_D` write.
    ReportSemaphore(u32),
    /// An Ampere `REPORT_SEMAPHORE_EXECUTE` write.
    ReportSemaphoreExecute(u32),
    /// The last word of an Ampere inline QMD.
    InlineQmd,
}

pub(crate) struct ComputeClass {
    registers: RegisterState,
    architecture: crate::GpuArchitecture,
    symbolic: SymbolicRegisters,
}

/// The registers that hold symbolic values, by `register_slot`, with the
/// homes in the macro value buffer that hold them, and the same for their
/// shadow RAM entries; the register file holds zero for each.
struct SymbolicRegisters {
    values: [Option<Home>; REGISTER_SLOTS],
    shadows: [Option<Home>; REGISTER_SLOTS],
    /// Whether any entry is set, so that ordinary writes skip the arrays.
    any: bool,
}

/// What a symbolic register write copies into the macro value buffer, in
/// order.
pub(crate) struct SymbolicStore {
    /// The shadow RAM entry's value, which the register's home holds and
    /// the write replaces, moves from the first home to the second.
    pub(crate) keep_shadow: Option<(Home, Home)>,
    /// The home that receives the written value; none in replay mode, which
    /// stores the shadow RAM entry instead.
    pub(crate) value: Option<Home>,
}
/// The class's register bytes, below the macro methods.
const REGISTER_BYTES: usize = 0x3800;
/// C7C0's `SET_MME_SHADOW_RAM_CONTROL`, which selects how writes use the
/// shadow RAM, as the 3D class's does.
const SHADOW_RAM_CONTROL: u32 = 0x124;
impl ComputeClass {
    /// The Switch 2 class has a shadow RAM under its own control method;
    /// on Switch 1 the decoder sends methods below 0x180 to the FIFO class,
    /// so the compute class has none.
    pub(crate) fn new(architecture: crate::GpuArchitecture) -> Self {
        let registers = match architecture {
            crate::GpuArchitecture::Ampere => {
                RegisterState::new(REGISTER_BYTES, SHADOW_RAM_CONTROL)
            }
            crate::GpuArchitecture::Maxwell => RegisterState::new_unshadowed(REGISTER_BYTES),
        };
        Self {
            registers,
            architecture,
            symbolic: SymbolicRegisters {
                values: [None; REGISTER_SLOTS],
                shadows: [None; REGISTER_SLOTS],
                any: false,
            },
        }
    }
    pub(crate) fn registers(&self) -> &RegisterState {
        &self.registers
    }
    /// The home of the register at `offset` when it holds a symbolic value.
    pub(crate) fn symbolic_home(&self, offset: u32) -> Option<Home> {
        let slot = register_slot(offset)?;
        self.symbolic.values[usize::from(slot)]
    }
    /// Stores a symbolic write at `offset`, a register `register_slot`
    /// names whose method only stores state: the register file takes zero
    /// through the shadow RAM control, and the result says which homes the
    /// caller fills.
    pub(crate) fn write_symbolic(&mut self, offset: u32) -> Result<SymbolicStore, ComputeError> {
        let slot =
            register_slot(offset).expect("the front sends symbolic writes of slot registers");
        let mode = self.registers.shadow_write(offset);
        self.registers
            .write(offset, 0)
            .map_err(ComputeError::Register)?;
        let index = usize::from(slot);
        let symbolic = &mut self.symbolic;
        symbolic.any = true;
        let value = Home::Register(slot);
        Ok(match mode {
            ShadowWrite::Unshadowed => {
                symbolic.values[index] = Some(value);
                SymbolicStore {
                    keep_shadow: None,
                    value: Some(value),
                }
            }
            ShadowWrite::Track => {
                symbolic.values[index] = Some(value);
                symbolic.shadows[index] = Some(value);
                SymbolicStore {
                    keep_shadow: None,
                    value: Some(value),
                }
            }
            ShadowWrite::Passthrough => {
                let keep_shadow = (symbolic.shadows[index] == Some(value)).then(|| {
                    symbolic.shadows[index] = Some(Home::Shadow(slot));
                    (value, Home::Shadow(slot))
                });
                symbolic.values[index] = Some(value);
                SymbolicStore {
                    keep_shadow,
                    value: Some(value),
                }
            }
            ShadowWrite::Replay => {
                symbolic.values[index] = symbolic.shadows[index];
                SymbolicStore {
                    keep_shadow: None,
                    value: None,
                }
            }
        })
    }
    /// Follows a concrete write at `offset` in the symbolic registers: the
    /// register, and in the track modes its shadow RAM entry, hold the
    /// value; in replay mode the register takes the shadow entry's.
    fn write_concrete(&mut self, offset: u32) {
        let Some(slot) = register_slot(offset) else {
            return;
        };
        let index = usize::from(slot);
        let symbolic = &mut self.symbolic;
        match self.registers.shadow_write(offset) {
            ShadowWrite::Unshadowed | ShadowWrite::Passthrough => symbolic.values[index] = None,
            ShadowWrite::Track => {
                symbolic.values[index] = None;
                symbolic.shadows[index] = None;
            }
            ShadowWrite::Replay => symbolic.values[index] = symbolic.shadows[index],
        }
    }
    /// Stores a method write and classifies the value it stored, which the
    /// shadow RAM's replay mode takes from its entry. Method callbacks fire
    /// even when the register value is unchanged. A write that fails
    /// admission ends the channel, so its stored value is never used.
    pub(crate) fn write(&mut self, offset: u32, value: u32) -> Result<ComputeMethod, ComputeError> {
        if self.symbolic.any {
            self.write_concrete(offset);
        }
        let value = self
            .registers
            .write(offset, value)
            .map_err(ComputeError::Register)?
            .value;
        Ok(match self.architecture {
            crate::GpuArchitecture::Ampere => ampere::method(offset, value)?,
            crate::GpuArchitecture::Maxwell => match offset {
                SEND_SIGNALING_PCAS_B => ComputeMethod::Dispatch,
                LAUNCH_DMA => ComputeMethod::InlineDma(value),
                LOAD_INLINE_DATA => ComputeMethod::InlineData(value),
                _ => ComputeMethod::State,
            },
        })
    }
    /// The inline QMD the class holds once its last word is written, with
    /// the homes of its symbolic words.
    pub(crate) fn inline_qmd(&self) -> InlineQmd {
        let mut qmd = ampere::inline_qmd(&self.registers);
        if self.symbolic.any {
            let homes = qmd.homes.len();
            qmd.homes.copy_from_slice(&self.symbolic.values[..homes]);
        }
        qmd
    }
    /// Reads and admits the QMD at `address`.
    pub(crate) fn read_qmd(
        &self,
        address: u64,
        resources: &GuestResources,
        tracking: QmdTracking,
    ) -> Result<ComputeQmd, ThreedError> {
        let bytes = Self::qmd_bytes(address, resources, tracking)?;
        ComputeQmd::from_bytes(&bytes, self.architecture).map_err(ThreedError::backend)
    }
    /// Reads the QMD at `address` for a schedule: none when its version
    /// is zero, an unwritten slot, which a schedule leaves alone.
    pub(crate) fn read_scheduled_qmd(
        &self,
        address: u64,
        resources: &GuestResources,
        tracking: QmdTracking,
    ) -> Result<Option<ComputeQmd>, ThreedError> {
        let bytes = Self::qmd_bytes(address, resources, tracking)?;
        if ComputeQmd::is_unwritten(&bytes) {
            return Ok(None);
        }
        ComputeQmd::from_bytes(&bytes, self.architecture)
            .map(Some)
            .map_err(ThreedError::backend)
    }
    fn qmd_bytes(
        address: u64,
        resources: &GuestResources,
        tracking: QmdTracking,
    ) -> Result<[u8; 256], ThreedError> {
        let mut bytes = [0; 256];
        let view = resources.channel.memory.device_view();
        match tracking {
            QmdTracking::Untracked => resources.maps.read_untracked(&view, address, &mut bytes),
            QmdTracking::Tracked => resources.maps.read_tracked(&view, address, &mut bytes),
        }
        .map_err(ThreedError::gpu_access("compute QMD read"))?;
        Ok(bytes)
    }
    /// The register at a method offset of the class, which is inside its
    /// register file.
    fn register(&self, offset: u32) -> u32 {
        self.registers
            .read(offset)
            .expect("the class's method offsets are inside its register file")
    }
    pub(crate) fn qmd_address(&self) -> u64 {
        u64::from(self.register(SEND_PCAS_A)) << 8
    }
    fn capture_launch(
        &self,
        qmd: &ComputeQmd,
        maximum_shared_memory: u32,
    ) -> Result<ComputeLaunch, ComputeError> {
        if self.architecture == crate::GpuArchitecture::Ampere
            && qmd.shared_memory_bytes() > maximum_shared_memory
        {
            return Err(ComputeError::SharedMemory {
                requested: qmd.shared_memory_bytes(),
                maximum: maximum_shared_memory,
            });
        }
        let address = |offset| {
            (u64::from(self.register(offset) & 0xff) << 32) | u64::from(self.register(offset + 4))
        };
        Ok(ComputeLaunch {
            isa: self.architecture.shader_isa(),
            shader_address: qmd.program_address(address(0x1608)),
            groups: qmd.groups(),
            local_size: qmd.local_size(),
            local_memory_bytes: qmd.local_memory_bytes(),
            shared_memory_bytes: qmd.shared_memory_bytes().min(maximum_shared_memory),
            texture_pool_address: address(0x1574),
            texture_pool_maximum_id: self.register(0x157c) & 0x3fffff,
            sampler_pool_address: address(0x155c),
            sampler_pool_maximum_id: self.register(0x1564) & 0xfffff,
            texture_constant_buffer_slot: (self.register(0x2608) & 7) as u16,
            sampler_index: qmd.sampler_index(),
        })
    }
}

#[derive(Debug)]
pub(crate) enum ComputeError {
    Register(RegisterError),
    UnsupportedMethod { offset: u32, value: u32 },
    SharedMemory { requested: u32, maximum: u32 },
}
impl std::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Register(error) => error.fmt(f),
            Self::UnsupportedMethod { offset, value } => write!(
                f,
                "unsupported Ampere compute method {offset:#x} with value {value:#x}"
            ),
            Self::SharedMemory { requested, maximum } => write!(
                f,
                "compute shared memory {requested} exceeds host limit {maximum}"
            ),
        }
    }
}
impl std::error::Error for ComputeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Register(error) => Some(error),
            _ => None,
        }
    }
}

use crate::{
    guest_resources::{GuestResources, PoolConfig},
    shader_capture::{ComputeCaptureRequest, ShaderBuffer, ShaderCodeSelection},
    threed::ThreedError,
};
use jinnxd_shader::{ComputeState, Stage, TransformFeedback, device_address::GlobalAddressUse};
use jinnxd_vulkan::compute::{ComputeCompiler, LinkedProgram, ProgramCompileTicket, ProgramSource};
use std::sync::Arc;
#[path = "compute_preparation.rs"]
mod preparation;
use preparation::{CachedComputeProgram, TextureCheck};
pub(crate) use preparation::{ComputePrograms, ComputeShaderCacheHashTable};
#[path = "compute_table.rs"]
mod table;
use jinnxd_vulkan::gal::BindPoint;

/// One launch's QMD and shader inputs, then the program selected for them.
struct PendingDispatch {
    launch: ComputeLaunch,
    source: ProgramSource,
    uniforms: [Option<crate::shader_buffers::CapturedUniform>; 17],
    preparation: Option<ProgramCompileTicket>,
    program: Option<Arc<LinkedProgram>>,
    unaligned: bool,
    /// Translation or compilation failed, so the dispatch is skipped.
    failed: bool,
    /// The retained program selected or translated for the launch.
    cached: Option<Arc<CachedComputeProgram>>,
    /// Where the program's texture specialization is checked.
    texture_check: TextureCheck,
}
/// The largest group counts the fields hold, which the host must accept to
/// dispatch counts it cannot see.
const LARGEST_COUNTS: [u32; crate::compute_qmd::GROUP_COUNT_WORDS] = [u32::MAX, 0xffff, 0xffff];

/// Whether the host dispatches every group count a QMD's fields hold, so
/// that a dispatch can take counts only the GPU holds. Vulkan leaves counts
/// above the device's limits undefined.
pub(crate) fn dispatches_any_group_counts(device: &jinnxd_vulkan::Device) -> bool {
    device
        .limits()
        .max_compute_work_group_count
        .iter()
        .zip(LARGEST_COUNTS)
        .all(|(host, field)| *host >= field)
}

/// How a QMD read meets GPU writes to the QMD.
#[derive(Clone, Copy)]
pub(crate) enum QmdTracking {
    /// Guest memory holds the QMD.
    Untracked,
    /// The GPU wrote the QMD: the read waits for the writes.
    Tracked,
}
/// Where a dispatch takes its group counts from.
#[derive(Clone, Copy)]
pub(crate) enum GroupCounts {
    /// The QMD's counts, as read.
    Qmd,
    /// The three words in this range, which the GPU reads.
    Gpu(jinnxd_vulkan::gal::BufferRange),
}
/// Compute bindings and descriptor scratch retained across channel launches.
#[derive(Default)]
pub(crate) struct ComputeExecutor {
    uniforms: [Option<crate::shader_buffers::CapturedUniform>; 17],
    pending_texels: crate::shader_textures::PendingTexels,
    /// The range scratch of a buffer group, retained between dispatches.
    descriptors: Vec<jinnxd_vulkan::gal::DescriptorBinding>,
    storage: crate::shader_buffers::StorageBindings,
    table: table::ComputeTable,
}
/// How a launch ended: finished, whether dispatched or skipped after a
/// failed translation, or stopped before its dispatch because a changed
/// texture binding did not match the specialization of the previous
/// launch's program, which is then selected again.
enum Launch {
    Finished,
    Reselect,
}
impl ComputeExecutor {
    pub(crate) fn new() -> Self {
        Self::default()
    }
    /// Forgets what this channel's launches left in the renderer's compute
    /// binding table, which another channel's launches write.
    pub(crate) fn forget_bindings(&mut self) {
        self.table = table::ComputeTable::default();
    }
    /// Captures a launch after the 3D flush, selects its program and publishes
    /// its GAL calls. Host sync commands establish completion separately.
    pub(crate) fn dispatch(
        &mut self,
        engine: &ComputeClass,
        qmd: &ComputeQmd,
        counts: GroupCounts,
        resources: &mut GuestResources,
        compiler: &ComputeCompiler,
    ) -> Result<(), ThreedError> {
        let device = compiler
            .native_device()
            .ok_or_else(|| ThreedError::Invalid("guest compute requires a native compiler"))?;
        if !Arc::ptr_eq(device, resources.renderer_resources.gal.device()) {
            return Err(ThreedError::Invalid(
                "guest compute compiler device mismatch",
            ));
        }
        let previous = self.table.program();
        let mut pending = self.capture(engine, qmd, resources, compiler, previous.as_ref())?;
        let mut launched = self.dispatch_inner(&mut pending, counts, resources, compiler);
        if matches!(launched, Ok(Launch::Reselect)) {
            pending = self.capture(engine, qmd, resources, compiler, None)?;
            launched = self.dispatch_inner(&mut pending, counts, resources, compiler);
        }
        self.pending_texels.clear();
        launched.map(|_| ())
    }
    /// Skips a failed dispatch. Texture bindings age when translation produced
    /// metadata; descriptor publication requires a linked native program.
    fn skip_failed(pending: &PendingDispatch, resources: &mut GuestResources) {
        if pending
            .preparation
            .as_ref()
            .and_then(|ticket| ticket.prepared_metadata())
            .is_some()
        {
            resources.channel.tick_texture_bindings();
        }
    }
    /// Prepares the dispatch's program; `None` when it failed, which
    /// completes the dispatch with nothing to issue.
    fn prepare_program(
        pending: &mut PendingDispatch,
        resources: &mut GuestResources,
        compiler: &ComputeCompiler,
    ) -> Result<Option<Arc<LinkedProgram>>, ThreedError> {
        pending.prepare(resources, compiler)?;
        if pending.failed {
            Self::skip_failed(pending, resources);
            return Ok(None);
        }
        Ok(pending.program.clone())
    }
    fn dispatch_inner(
        &mut self,
        pending: &mut PendingDispatch,
        counts: GroupCounts,
        resources: &mut GuestResources,
        compiler: &ComputeCompiler,
    ) -> Result<Launch, ThreedError> {
        let Some(program) = Self::prepare_program(pending, resources, compiler)? else {
            return Ok(Launch::Finished);
        };
        let maps = resources.maps;
        for uniform in pending.uniforms.iter().flatten() {
            resources
                .buffers
                .create_buffer_for_range(
                    &mut resources.renderer_resources.gal,
                    &uniform.bounds.range,
                    BufferStage::default(),
                )
                .map_err(ThreedError::backend)?;
        }
        crate::shader_buffers::create_shader_storage(
            resources,
            maps,
            program
                .guest_metadata(Stage::Compute)
                .ok_or_else(|| ThreedError::Invalid("missing compute metadata"))?,
            Stage::Compute,
            &pending.uniforms,
            &mut self.storage,
        )
        .map_err(ThreedError::backend)?;
        // Storage creation can change the alignment aggregate used to specialize
        // the program, so select again before publishing bindings.
        let unaligned = resources.channel.has_unaligned_storage_buffers();
        let program = if unaligned == pending.unaligned {
            program
        } else {
            pending.select_for_alignment(unaligned, resources)?;
            match Self::prepare_program(pending, resources, compiler)? {
                Some(program) => program,
                None => return Ok(Launch::Finished),
            }
        };
        // Bindings, the program and the dispatch go to the compute table; the
        // 3D table is selected again whatever publication returns.
        let pipeline = resources.renderer_resources.gal.pipeline();
        pipeline.set_bind_point(BindPoint::Compute)?;
        let published = self.publish(pending, &program, counts, resources);
        let restored = resources
            .renderer_resources
            .gal
            .pipeline()
            .set_bind_point(BindPoint::Graphics);
        let launch = published?;
        restored?;
        Ok(launch)
    }
    /// Publishes the launch's bindings that changed, its support data, its
    /// program and the dispatch.
    fn publish(
        &mut self,
        pending: &PendingDispatch,
        program: &Arc<LinkedProgram>,
        counts: GroupCounts,
        resources: &mut GuestResources,
    ) -> Result<Launch, ThreedError> {
        let maps = resources.maps;
        let metadata = program.metadata();
        resources.channel.tick_texture_bindings();
        self.pending_texels.clear();
        if !self.table.ran(pending.cached.as_ref()) {
            self.table.set_view_targets(metadata, resources)?;
        }
        let specialization = match pending.texture_check {
            TextureCheck::Selection => None,
            TextureCheck::Commit => pending.texture_specialization(),
        };
        let matched = crate::shader_textures::commit_compute(
            resources,
            maps,
            &mut crate::shader_textures::RendererBindings(&mut self.pending_texels),
            self.table.retained_textures(),
            crate::shader_textures::BindingRequest {
                specialization,
                program: metadata,
                stage: Stage::Compute,
                captured: &pending.uniforms,
                config: pending.launch.pools(),
                render_target_size: None,
                scale_stage: Stage::Compute,
                scale_base: 0,
            },
        )?;
        if !matched {
            self.table.set_program(None);
            return Ok(Launch::Reselect);
        }
        self.table
            .check_buffers(resources.buffers.buffers_modified());
        // Publish storage bindings before uniform bindings.
        let descriptors = &mut self.descriptors;
        let buffers = &*resources.buffers;
        let gal = &mut resources.renderer_resources.gal;
        crate::shader_buffers::commit_storage_buffers(
            buffers,
            gal,
            metadata,
            Stage::Compute,
            &self.storage,
            Some(&mut *descriptors),
        )
        .map_err(ThreedError::backend)?;
        self.table.send_changed(descriptors, gal)?;
        crate::shader_buffers::commit_uniform_buffers(
            buffers,
            gal,
            metadata,
            Stage::Compute,
            &pending.uniforms,
            None,
            Some(&mut *descriptors),
        )
        .map_err(ThreedError::backend)?;
        self.table.send_changed(descriptors, gal)?;
        self.pending_texels.resolve_renderer(resources)?;
        let accesses = metadata.global_addresses();
        if accesses != GlobalAddressUse::None {
            resources.prepare_address_accesses(BindPoint::Compute)?;
        }
        // Commit support data after resource bindings and before dispatch.
        let (support, gal) = resources.renderer_resources.support(BindPoint::Compute);
        support.commit(gal)?;
        resources.submit(|renderer| {
            let pipeline = renderer.pipeline();
            pipeline.set_program(program.program())?;
            match counts {
                GroupCounts::Qmd => pipeline.dispatch_compute(pending.launch.groups),
                GroupCounts::Gpu(range) => pipeline.dispatch_compute_indirect(range),
            }
        })?;
        if accesses != GlobalAddressUse::None {
            resources.record_address_accesses(accesses)?;
        }
        self.table.set_program(pending.cached.clone());
        Ok(Launch::Finished)
    }
}
impl ComputeLaunch {
    fn pools(&self) -> PoolConfig {
        PoolConfig {
            texture_address: self.texture_pool_address,
            texture_maximum: self.texture_pool_maximum_id as i32,
            sampler_address: self.sampler_pool_address,
            sampler_maximum: self.sampler_pool_maximum_id as i32,
            texture_buffer_slot: self.texture_constant_buffer_slot,
            sampler_index: self.sampler_index,
        }
    }
}
