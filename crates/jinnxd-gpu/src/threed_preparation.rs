//! Owned graphics shader preparation; no native draw effects.
use super::*;
use crate::threed_state::{SHADER_STATE, SHADER_STATE_SIZE, bank_code_address};
use jinnxd_shader::{GRAPHICS_HEADER_WORDS, MeshStage};

/// Whether the draw's program linked. A linked program is retained in
/// `last_program`; draws with a failed program are skipped.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreparedProgram {
    Ready,
    Failed,
}
#[derive(Default)]
pub(super) struct GraphicsPreparation {
    pub ready: Option<PreparedProgram>,
    pub reused_selection: bool,
}
impl ThreedExecutor {
    /// Select the draw's program. Compilation may be pending; the render
    /// thread waits for it at the draw.
    pub(super) fn prepare_shader_only(
        &mut self,
        resources: &mut GuestResources,
        compiler: &ComputeCompiler,
        state: &ThreedSnapshot,
    ) -> Result<PreparedProgram, ThreedError> {
        ShaderPreparation {
            executor: self,
            resources: resources.reborrow(),
            compiler,
        }
        .prepare_shader_only(state)
    }
}
struct ShaderPreparation<'a> {
    executor: &'a mut ThreedExecutor,
    resources: GuestResources<'a>,
    compiler: &'a ComputeCompiler,
}
impl ShaderPreparation<'_> {
    fn prepare_shader_only(
        &mut self,
        state: &ThreedSnapshot,
    ) -> Result<PreparedProgram, ThreedError> {
        let maps = self.resources.maps;
        // Select feedback buffers when their group is dirty; retain a clean selection.
        if self
            .executor
            .feedback
            .as_ref()
            .is_none_or(|selection| selection.generation != state.feedback_generation)
        {
            self.select_feedback(state)?;
        }

        if let Some(ready) = self.executor.preparation.ready {
            return Ok(ready);
        }
        let reuse = self
            .executor
            .reuse_selection(state, maps, &mut self.resources)?;
        // Only a current selection skips publishing the program binding. Cache
        // hits for changed stage addresses and translations both publish it.
        self.executor.preparation.reused_selection =
            matches!(reuse, selection::SelectionReuse::Current(_));
        let ready = match reuse {
            selection::SelectionReuse::Current(ready)
            | selection::SelectionReuse::Cached(ready) => ready,
            selection::SelectionReuse::Miss => self.translate_program(state)?,
        };
        self.executor.preparation.ready = Some(ready);
        Ok(ready)
    }
    /// Select the enabled buffers for a dirty transform feedback group.
    #[inline(never)]
    fn select_feedback(&mut self, state: &ThreedSnapshot) -> Result<(), ThreedError> {
        let maps = self.resources.maps;
        let native = self
            .resources
            .renderer_resources
            .gal
            .device()
            .capabilities()
            .transform_feedback;
        let mut selection = FeedbackSelection {
            generation: state.feedback_generation,
            buffers: std::array::from_fn(|_| None),
            offsets: [0; 4],
            created: false,
        };
        for index in 0..4 {
            let offset = 0x380 + index as u32 * 32;
            if state.registers.read(offset)? & 1 == 0 {
                continue;
            }
            let address = state.registers.address(offset + 4)?;
            let size = u64::from(state.registers.read(offset + 12)?);
            let (selected, word_offset) =
                feedback_bounds(self.resources.buffers, maps, address, size, native)
                    .map_err(ThreedError::backend)?;
            selection.buffers[index] = Some(selected);
            selection.offsets[index] = word_offset;
        }
        self.executor.feedback = Some(selection);
        Ok(())
    }
    /// After a cache miss, translate and bind the program, then retain it
    /// for its stage addresses.
    #[cold]
    #[inline(never)]
    fn translate_program(
        &mut self,
        state: &ThreedSnapshot,
    ) -> Result<PreparedProgram, ThreedError> {
        self.select_program(state)?;
        let ticket = self.executor.program.as_ref().unwrap();
        // Recordable failures also answer later matching requests.
        let ready =
            match crate::shader_inline::bind(&self.resources.renderer_resources.gal, ticket)? {
                Some(program) => {
                    self.executor.last_program = Some(program);
                    PreparedProgram::Ready
                }
                None => PreparedProgram::Failed,
            };
        self.executor
            .retain_selection(state, ready, &mut self.resources)?;
        Ok(ready)
    }
    /// Capture the program and request inline translation, subject to the
    /// compiler's admission policy.
    fn select_program(&mut self, state: &ThreedSnapshot) -> Result<(), ThreedError> {
        self.capture_source(state)?;
        let maps = self.resources.maps;
        let requests = self.inline_requests(state, self.executor.source.as_ref().unwrap())?;
        let ticket = crate::shader_inline::select(
            self.compiler,
            self.executor.source.as_mut().unwrap(),
            maps,
            &mut self.resources,
            &requests,
        )?;
        self.executor.program = Some(ticket);
        Ok(())
    }
    /// Capture each enabled stage's code, constant buffer 1 and resource
    /// specialization for the program key. Read constant buffers without
    /// triggering memory tracking.
    fn capture_source(&mut self, state: &ThreedSnapshot) -> Result<(), ThreedError> {
        let maps = self.resources.maps;
        let host = self
            .resources
            .renderer_resources
            .gal
            .device()
            .capabilities()
            .shader_host();
        let graphics = graphics_state(state, &host)?;
        let enabled: Vec<usize> = enabled_banks(state.registers)?.collect();
        let layout = BankLayout::of(state, &enabled)?;
        let mut primitive_header = None;
        let mut banks = Vec::new();
        for &index in &enabled {
            let address = bank_code_address(state, index)?;
            let view = self.resources.channel.memory.device_view();
            let code = crate::shader_capture::ShaderCodeSelection::capture_code(
                maps,
                &view,
                address,
                crate::shader_capture::ProgramLayout::Graphics(state.architecture.shader_isa()),
            )
            .map_err(ThreedError::backend)?;
            match (layout, index) {
                (BankLayout::Vertex, _) => banks.push((index, code)),
                (_, GEOMETRY_BANK) => primitive_header = Some(read_header(&code)?),
                (_, VERTEX_A_BANK | TESSELLATION_CONTROL_BANK) => {
                    return Err(ThreedError::Invalid(
                        "vertex A or tessellation control program with mesh control",
                    ));
                }
                _ => banks.push((index, code)),
            }
        }
        let mut stages = Vec::new();
        let mut vertex_a = None;
        for (index, code) in banks {
            let mesh = match layout.program_stage(index) {
                Stage::Task => Some(MeshStage::Task),
                Stage::Mesh => Some(MeshStage::Mesh { primitive_header }),
                _ => None,
            };
            let captured = self.capture_stage(state, maps, index, &code, &graphics, mesh)?;
            if index == VERTEX_A_BANK {
                vertex_a = Some(captured);
            } else {
                stages.push(captured);
            }
        }
        let input = CompilationInput::graphics(
            stages,
            vertex_a,
            host,
            self.resources
                .renderer_resources
                .gal
                .device()
                .binding_policy(),
            CompileOptions {
                analyze_vertex_inputs: true,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .map_err(ThreedError::backend)?;
        self.executor.unaligned = self.resources.channel.has_unaligned_storage_buffers();
        let source = ProgramSource::guest(input).map_err(ThreedError::backend)?;
        self.executor.source = Some(self.resources.channel.shader_cache_source(source));
        Ok(())
    }
    /// One stage of the program key; `index` is the program register index
    /// and `mesh` the task or mesh program a mesh layout binds there.
    fn capture_stage(
        &mut self,
        state: &ThreedSnapshot,
        maps: &GpuAddressSpace,
        index: usize,
        code: &crate::shader_capture::ShaderCodeSelection,
        graphics: &jinnxd_shader::GraphicsState,
        mesh: Option<MeshStage>,
    ) -> Result<jinnxd_shader::StageCapture, ThreedError> {
        let slot = index.saturating_sub(1);
        let stage = match mesh {
            Some(MeshStage::Task) => Stage::Task,
            Some(MeshStage::Mesh { .. }) => Stage::Mesh,
            None => BankLayout::Vertex.program_stage(index),
        };
        let resources = self.resources.capture_captured_resources_at(
            maps,
            stage,
            &state.captured_uniforms[slot],
            pools(state.registers)?,
            feedback(state.registers)?,
        )?;
        let view = self.resources.channel.memory.device_view();
        let isa = state.architecture.shader_isa();
        let words = self
            .resources
            .programs
            .snapshots
            .code_selected_graphics(maps, &view, code, isa)
            .map_err(ThreedError::backend)?;
        let mut compiler_bank = Vec::new();
        if let Some(buffer) =
            state.captured_uniforms[slot][jinnxd_shader::COMPILER_CONSTANT_BANK as usize].as_ref()
            && let Some(cpu) = buffer.cpu_address
        {
            // Capture only the readable prefix, without reading past the guest mapping.
            let size = crate::shader_capture::mapped_cpu_prefix(
                &view,
                cpu,
                buffer
                    .binding
                    .size
                    .min(crate::shader_capture::MAX_CONSTANT_BUFFER_BYTES as u64),
            );
            compiler_bank.resize(size as usize, 0);
            view.read_untracked(cpu, &mut compiler_bank)
                .map_err(ThreedError::backend)?;
        }
        match mesh {
            Some(mesh_stage) => jinnxd_shader::StageCapture::mesh(
                isa,
                &words,
                &compiler_bank,
                graphics.clone(),
                mesh_stage,
                resources,
            ),
            None => jinnxd_shader::StageCapture::graphics(
                isa,
                &words,
                &compiler_bank,
                graphics.clone(),
                resources,
            ),
        }
        .map_err(ThreedError::backend)
    }
    /// The live query origin of each captured stage, for inline translation.
    fn inline_requests(
        &self,
        state: &ThreedSnapshot,
        source: &ProgramSource,
    ) -> Result<Vec<(Stage, u64, crate::shader_capture::ResourceCaptureRequest)>, ThreedError> {
        let config = pools(state.registers)?;
        let feedback = feedback(state.registers)?;
        let input = source.captured_input().unwrap();
        let layout = BankLayout::of_input(input);
        input
            .stages()
            .iter()
            .chain(input.vertex_a())
            .enumerate()
            .map(|(position, stage)| {
                let index = if position == input.stages().len() {
                    VERTEX_A_BANK
                } else {
                    layout.program_bank(stage.stage())?
                };
                // Retained selections have no draw-local code capture; the
                // requests read the issuing origin.
                let address = bank_code_address(state, index)?;
                let bank = layout.uniform_slot(stage.stage())?;
                Ok((
                    stage.stage(),
                    address,
                    self.resources.channel.shader_resource_request(
                        &state.captured_uniforms[bank],
                        config,
                        feedback.clone(),
                    )?,
                ))
            })
            .collect()
    }
}

/// The first 80 bytes of the program header at the start of `code`.
fn read_header(
    code: &crate::shader_capture::ShaderCodeSelection,
) -> Result<[u64; GRAPHICS_HEADER_WORDS], ThreedError> {
    let mut bytes = [0; GRAPHICS_HEADER_WORDS * 8];
    code.read(0, &mut bytes).map_err(ThreedError::backend)?;
    Ok(std::array::from_fn(|word| {
        u64::from_le_bytes(bytes[word * 8..word * 8 + 8].try_into().unwrap())
    }))
}
/// Translate transform feedback bounds without creating buffers. Without
/// native transform feedback, align the first range to the storage buffer
/// offset alignment and return its data offset in words.
fn feedback_bounds(
    cache: &crate::BufferCache,
    maps: &crate::GpuAddressSpace,
    address: u64,
    size: u64,
    native: bool,
) -> Result<(crate::BufferBounds, u32), crate::BufferCacheError> {
    // Transform feedback writes the buffer.
    maps.back_for_write(address, size);
    let range = crate::BufferCache::translate_multi_buffers(maps, address, size)?;
    align_feedback_bounds(cache, range, native)
}

pub(super) fn align_feedback_bounds(
    cache: &crate::BufferCache,
    range: jinnxd_memory::MultiRange,
    native: bool,
) -> Result<(crate::BufferBounds, u32), crate::BufferCacheError> {
    if native {
        return Ok((crate::BufferBounds::new(range), 0));
    }
    let mut ranges: Vec<_> = range.sub_ranges().collect();
    let mut word_offset = 0;
    if let Some(first) = ranges.first_mut().filter(|first| !first.is_unmapped()) {
        let offset = first.address & (cache.storage_offset_alignment() - 1);
        first.address -= offset;
        first.size = first
            .size
            .checked_add(offset)
            .ok_or(crate::buffers::BufferCacheErrorKind::InvalidRange)?;
        word_offset = (offset / 4) as u32;
    }
    Ok((
        crate::BufferBounds::new(jinnxd_memory::MultiRange::from_ranges(ranges)),
        word_offset,
    ))
}

const SHADER_STATE_BANKS: usize = 6;
/// The bank of the first vertex stage (vertex A), translated together with
/// vertex B.
pub(super) const VERTEX_A_BANK: usize = 0;
const VERTEX_B_BANK: usize = 1;
/// The register banks of enabled stages. Vertex B is always enabled.
fn enabled_banks(registers: &RegisterState) -> Result<impl Iterator<Item = usize>, ThreedError> {
    let mut enabled = [false; SHADER_STATE_BANKS];
    for (index, enabled) in enabled.iter_mut().enumerate() {
        let control = registers.read(SHADER_STATE + index as u32 * SHADER_STATE_SIZE)?;
        *enabled = index == VERTEX_B_BANK || control & 1 != 0;
    }
    Ok((0..SHADER_STATE_BANKS).filter(move |&index| enabled[index]))
}
/// The code address of each register bank, zero when disabled.
pub(super) fn shader_addresses(state: &ThreedSnapshot) -> Result<ShaderAddresses, ThreedError> {
    let mut addresses = [0; SHADER_STATE_BANKS];
    for index in enabled_banks(state.registers)? {
        addresses[index] = bank_code_address(state, index)?;
    }
    Ok(addresses)
}
const TESSELLATION_CONTROL_BANK: usize = 2;
/// The bank of the tessellation evaluation stage, which holds the mesh
/// program behind a task program.
const TESSELLATION_BANK: usize = 3;
/// The bank of the geometry stage, which holds the per-primitive header of a
/// mesh program.
pub(super) const GEOMETRY_BANK: usize = 4;

/// The programs the register banks hold. With `SET_MESH_CONTROL` enabled
/// the vertex B bank holds the task program, or the mesh program when the
/// tessellation bank holds none, and the tessellation bank holds the mesh
/// program.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BankLayout {
    Vertex,
    Mesh,
    TaskMesh,
}
impl BankLayout {
    /// The layout of `state`, whose `enabled` banks hold programs.
    fn of(state: &ThreedSnapshot, enabled: &[usize]) -> Result<Self, ThreedError> {
        if crate::threed_state::mesh_state(state)?.is_none() {
            return Ok(Self::Vertex);
        }
        Ok(if enabled.contains(&TESSELLATION_BANK) {
            Self::TaskMesh
        } else {
            Self::Mesh
        })
    }
    /// The layout of a translated program, from its stages.
    pub(super) fn of_input(input: &jinnxd_shader::CompilationInput) -> Self {
        let has = |wanted| input.stages().iter().any(|stage| stage.stage() == wanted);
        Self::with(has(Stage::Task), has(Stage::Mesh))
    }
    /// The layout a linked program was captured with, from its stages.
    pub(super) fn of_program(program: &jinnxd_vulkan::graphics::ProgramMetadata) -> Self {
        let has = |stage| program.guest_metadata(stage).is_some();
        Self::with(has(Stage::Task), has(Stage::Mesh))
    }
    fn with(task: bool, mesh: bool) -> Self {
        match (task, mesh) {
            (true, _) => Self::TaskMesh,
            (false, true) => Self::Mesh,
            (false, false) => Self::Vertex,
        }
    }
    /// The stage of each bank from vertex B through fragment, the order of
    /// the captured uniform slots.
    pub(super) fn slot_stages(self) -> [Stage; SHADER_STATE_BANKS - 1] {
        let (first, tessellation) = match self {
            Self::Vertex => (Stage::Vertex, Stage::TessellationEvaluation),
            Self::Mesh => (Stage::Mesh, Stage::TessellationEvaluation),
            Self::TaskMesh => (Stage::Task, Stage::Mesh),
        };
        [
            first,
            Stage::TessellationControl,
            tessellation,
            Stage::Geometry,
            Stage::Fragment,
        ]
    }
    /// The stage of the program in bank `index`; vertex A (0) and vertex B
    /// (1) are both vertex programs in a vertex layout.
    fn program_stage(self, index: usize) -> Stage {
        match index {
            VERTEX_A_BANK => Stage::Vertex,
            _ => self.slot_stages()[index - 1],
        }
    }
    /// The register bank of a stage other than vertex A.
    pub(super) fn program_bank(self, stage: Stage) -> Result<usize, ThreedError> {
        self.slot_stages()
            .iter()
            .position(|&candidate| candidate == stage)
            .map(|slot| slot + 1)
            .ok_or(ThreedError::Invalid("stage outside the draw's bank layout"))
    }
    /// The captured uniform slot of a stage: its bank less vertex A's.
    pub(super) fn uniform_slot(self, stage: Stage) -> Result<usize, ThreedError> {
        Ok(self.program_bank(stage)? - 1)
    }
}
