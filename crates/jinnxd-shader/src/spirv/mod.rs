//! Production SPIR-V emission from the structured program AST.
mod aggregate_type;
use aggregate_type::AggregateType;
mod address;
mod ast_optimizer;
mod ast_types;
mod blocks;
mod double;
mod exit_count;
mod exited_invocations;
mod goto_elimination;
mod graphics;
mod interfaces;
pub use interfaces::{captures_output_word, captures_with_stride};
mod interlock;
mod lane_order;
mod memory;
mod mesh;
mod mixed_dot_product;
mod spirv_generator;
mod structured_program;
mod value_storage;
mod vtg;
mod workgroup_uniformity;
pub use graphics::{
    GraphicsProgram, GraphicsShader, PreparedGraphicsProgram, PreparedGraphicsShader,
    compile_graphics, prepare_graphics, prepare_graphics_view,
};
mod program;
mod scalar;
mod texture_comparison;
mod textures;
mod validate;
use super::{
    cfg::Terminator,
    ir::{Attribute, MemorySpace, Opcode, Value, WarpUse},
    ssa::SsaGraph,
    stage_program::{Float32Denorm, FloatModel},
    *,
};
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv as spv,
};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Copy)]
struct GraphicsDefinitions<'a> {
    header: &'a GraphicsHeader,
    state: &'a GraphicsState,
    host: &'a HostCapabilities,
    feedback: &'a TransformFeedback,
    input_indexed: bool,
    output_indexed: bool,
    /// The user input locations read at the centroid, which their variables
    /// declare `Centroid`.
    centroid_inputs: u32,
    /// The user input locations a mesh stage writes per primitive, which
    /// their variables declare `PerPrimitiveEXT`.
    per_primitive_inputs: u32,
    /// Helper and discarded pixels take part in subgroup operations, as on the
    /// console (RequireFullQuadsKHR).
    require_full_quads: bool,
    /// The fragment stage declares `EarlyFragmentTests` without the guest forcing them
    /// (`graphics::fragment_tests`).
    early_fragment_tests: bool,
    /// The float model of the stage's program.
    float_model: FloatModel,
    address_translation: crate::AddressTranslation,
}
impl<'a> GraphicsDefinitions<'a> {
    fn capture(
        stage: &'a StageCapture,
        host: &'a HostCapabilities,
        address_translation: crate::AddressTranslation,
    ) -> Self {
        let StageParameters::Graphics { header, state } = stage.parameters() else {
            unreachable!();
        };
        Self {
            header,
            state,
            host,
            feedback: stage.resources().transform_feedback(),
            input_indexed: false,
            centroid_inputs: 0,
            per_primitive_inputs: 0,
            output_indexed: false,
            require_full_quads: false,
            early_fragment_tests: false,
            float_model: FloatModel::Host,
            address_translation,
        }
    }
    fn stage(self) -> Stage {
        self.header.stage
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderError {
    Capture(CaptureError),
    Discovery(DiscoveryError),
    Assembly(AssemblyError),
    Graph(cfg::GraphError),
    Global(GlobalMemoryError),
    Resource(ResourceError),
    UnsupportedInstruction {
        isa: ShaderIsa,
        address: u64,
        words: [u64; 2],
    },
    /// A recognised instruction of a guest feature the translator does not
    /// implement.
    UnsupportedFeature {
        isa: ShaderIsa,
        address: u64,
        words: [u64; 2],
        feature: GuestFeature,
    },
    InvalidSsa {
        function: usize,
        block: usize,
        reason: &'static str,
    },
    Unsupported {
        function: usize,
        block: usize,
        opcode: Opcode,
    },
    UnsupportedControl(&'static str),
    InvalidLocalSize([u32; 3]),
    UnsupportedStage(Stage),
    UnsupportedState(&'static str),
    Limit(&'static str),
}
/// Guest features recognised by instruction but not translated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestFeature {
    /// Warp-level matrix multiply and its matrix loads and moves.
    MatrixMultiply,
}

impl std::fmt::Display for ShaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "guest shader translation: {self:?}")
    }
}
impl std::error::Error for ShaderError {}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransformFeedbackDeclaration {
    pub buffer: u32,
    pub stride: u32,
    pub data_size: u32,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryOutputTopology {
    Points,
    LineStrip,
    TriangleStrip,
}

/// Actual interface components, counted per vertex or per patch rather than by
/// the backing input array's maximum patch length.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphicsIo {
    pub input: u32,
    pub output: u32,
    pub patch_input: u32,
    pub patch_output: u32,
    /// One past the highest emitted Location, including per-patch variables.
    pub input_locations: u32,
    pub output_locations: u32,
    pub point_size: bool,
    pub clip_distance: bool,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphicsExecution {
    Geometry {
        input: InputTopology,
        output: GeometryOutputTopology,
        invocations: u32,
        max_output_vertices: u32,
        io: GraphicsIo,
    },
    TessellationControl {
        output_vertices: u32,
        io: GraphicsIo,
    },
    TessellationEvaluation {
        tessellation: Tessellation,
        io: GraphicsIo,
    },
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubgroupRequirements {
    pub size: u32,
    /// The stage must be created with full subgroups of `size`, the guest
    /// warp's 32 invocations, rather than the width the host chooses.
    pub warp_width: bool,
    pub vote: bool,
    pub ballot: bool,
    pub shuffle: bool,
    #[serde(default)]
    pub clustered: bool,
}

pub(super) fn subgroup_requirements<'a>(
    graphs: impl Iterator<Item = &'a SsaGraph> + Clone,
    size: u32,
    subgroup_uniform_address: bool,
) -> Option<SubgroupRequirements> {
    let mut used = false;
    let mut requirements = SubgroupRequirements {
        size,
        ..Default::default()
    };
    for operation in graphs
        .clone()
        .flat_map(|g| &g.graph.blocks)
        .flat_map(|b| &b.operations)
    {
        match operation.opcode.warp_use() {
            Some(WarpUse::Shuffle) => requirements.shuffle = true,
            Some(WarpUse::Reduction) => requirements.clustered = true,
            Some(WarpUse::Ballot) => requirements.ballot = true,
            Some(WarpUse::Vote) => requirements.vote = true,
            Some(WarpUse::Lane) => used = true,
            None => {}
        }
        if subgroup_uniform_address
            && matches!(
                operation.opcode,
                Opcode::LoadAddress { .. }
                    | Opcode::StoreAddress { .. }
                    | Opcode::AtomicAddress { .. }
                    | Opcode::CompareExchangeAddress
            )
        {
            requirements.vote = true;
            requirements.ballot = true;
        }
    }
    (used
        || requirements.vote
        || requirements.ballot
        || requirements.shuffle
        || requirements.clustered)
        .then_some(requirements)
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexInputUsage {
    pub integer: u32,
    pub float: u32,
    #[serde(default)]
    pub signed: u32,
    #[serde(default)]
    pub unsigned: u32,
}

impl VertexInputUsage {
    /// Returns the bitmask of vertex attribute locations used only as integers.
    pub fn integer_only_mask(self) -> u32 {
        self.integer & !self.float
    }

    /// Writes signed (`1`) or unsigned (`2`) integer types for integer-only locations.
    pub(crate) fn apply_to_attribute_types(self, attribute_types: &mut [u8; 32]) {
        let mask = self.integer_only_mask();
        for (location, attribute) in attribute_types.iter_mut().enumerate() {
            if mask & (1 << location) != 0 {
                let bit = 1 << location;
                *attribute = if (self.signed & !self.unsigned) & bit != 0 {
                    1
                } else {
                    2
                };
            }
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampledImageSampler {
    pub texture: Binding,
    pub sampler: Binding,
}

fn sampled_image_samplers<'a>(
    graphs: impl Iterator<Item = &'a SsaGraph> + Clone,
) -> Vec<SampledImageSampler> {
    let mut pairs = Vec::new();
    for op in graphs
        .clone()
        .flat_map(|g| &g.graph.blocks)
        .flat_map(|b| &b.operations)
    {
        if let Opcode::Texture(ir::TextureInstruction {
            binding: ir::TextureBinding::SeparateIndexed { texture, sampler },
            ..
        }) = op.opcode
        {
            let pair = SampledImageSampler { texture, sampler };
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    pairs
}

fn legacy_usage() -> bool {
    true
}

fn legacy_u32() -> u32 {
    u32::MAX
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ShaderMetadata {
    pub source_code_bytes: u64,
    pub source_cb1_bytes: u32,
    pub source_cb1_words: Vec<u32>,
    pub vertex_a_code_bytes: u64,
    pub generated_resources: Vec<GeneratedResource>,
    pub graphics_transform: Option<GraphicsTransform>,
    /// For a task program run as compute ([`crate::TaskStage::Compute`]), the words of the
    /// payload each workgroup stores; zero otherwise.
    #[serde(default)]
    pub task_payload_words: u32,
    pub vertex_inputs: Option<VertexInputUsage>,
    #[serde(default = "legacy_u32")]
    pub read_vertex_attributes: u32,
    pub subgroup: Option<SubgroupRequirements>,
    pub fragment_interlock: bool,
    /// The fragment stage declares `EarlyFragmentTests` on its own: no result depends on
    /// whether the depth and stencil tests run before or after it.
    pub early_fragment_tests: bool,
    pub sampled_image_samplers: Vec<SampledImageSampler>,
    /// The final module declares Float64, including emitted private callees.
    pub uses_float64: bool,
    /// Guest CB0 draw-parameter usage, whether or not replaced with builtins.
    pub uses_draw_parameters: bool,
    /// Reads CB0 words 400/401, including dynamic CB0 loads, after builtin replacement.
    #[serde(default = "legacy_usage")]
    pub reads_draw_parameter_words: bool,
    /// A compute program reads its dispatch's group counts in CB0, including dynamic CB0 loads.
    #[serde(default = "legacy_usage")]
    pub reads_group_counts: bool,
    /// Original SR29 access lowered to an input-topology vertex-count constant.
    /// Metadata serialized without this field takes the conservative value, true.
    #[serde(default = "legacy_usage")]
    pub uses_topology_constant: bool,
    /// Guest instance ID usage, kept independently of emitted interfaces.
    pub uses_instance_id: bool,
    #[serde(default = "legacy_usage")]
    pub uses_primitive_id: bool,
    #[serde(default = "legacy_usage")]
    pub uses_depth_clip_emulation: bool,
    pub clip_distances_written: u8,
    #[serde(default = "legacy_usage")]
    pub writes_shading_rate_index: bool,
    #[serde(default = "legacy_usage")]
    pub writes_viewport_index: bool,
    pub uses_rt_layer: bool,
    pub uses_frag_coord: bool,
    /// Original fragment output component mask, without target compression.
    pub fragment_output_map: u32,
    pub geometry_vertices_per_primitive: u32,
    pub geometry_max_output_vertices: u32,
    pub threads_per_input_primitive: u32,
    /// A fragment output uses the secondary blend-source index.
    pub dual_source_blend: bool,
    pub graphics_execution: Option<GraphicsExecution>,
    /// Emitted Xfb mode and its active buffers; an empty list still records the mode.
    pub transform_feedback: Option<Vec<TransformFeedbackDeclaration>>,
    pub support_buffer: Option<Binding>,
    /// How the program reaches guest global memory through device
    /// addresses. A program that does declares the support buffer
    /// [`device_address::ADDRESS_SUPPORT_BUFFER_BYTES`] long.
    pub global_addresses: device_address::GlobalAddressUse,
    /// An indexed constant buffer load read the stage's constant buffer use
    /// mask, so the program is specialized for that mask.
    pub queries_constant_buffer_use: bool,
    pub constant_buffers: Vec<BufferDescriptor>,
    pub storage_buffers: Vec<BufferDescriptor>,
    /// The storage buffers the program only loads from, through the addresses it computes, in
    /// the segment form; they have no descriptor or block word.
    #[serde(default)]
    pub storage_addresses: Vec<crate::StorageAddress>,
    /// An address access reaches memory through an address no storage buffer bounds, which
    /// can be any memory.
    #[serde(default)]
    pub unbound_addresses: bool,
    /// What each word of the stage's block holds, in the block form; empty in the descriptor
    /// form.
    #[serde(default)]
    pub block: Vec<crate::blocks::BlockWord>,
    #[serde(default)]
    pub pool_texture_reads: Vec<PoolTextureReads>,
    /// The bound textures that one-coordinate fetches select from the pools, none of them a
    /// buffer when translated. Such a fetch reads a buffer where one is bound, which takes
    /// another translation.
    #[serde(default)]
    pub non_buffer_fetches: Vec<TextureKey>,
    pub textures: Vec<TextureDescriptor>,
    pub images: Vec<TextureDescriptor>,
    pub warnings: Vec<String>,
    pub binding_warnings: Vec<BindingLimitWarning>,
    pub local_memory_bytes: u32,
    pub shared_memory_bytes: u32,
    /// A palette selected by every invocation of this stage.
    #[serde(default)]
    pub constant_shading_rate_index: Option<u8>,
}
impl ShaderMetadata {
    /// The color targets the fragment shader has an output for, one bit per
    /// target. A dual-source second output blends into target 0 and has no
    /// output for target 1.
    pub fn written_color_targets(&self) -> u32 {
        let targets = (0..super::capture::COLOR_TARGETS)
            .filter(|&target| {
                super::capture::color_target_components(self.fragment_output_map, target) != 0
            })
            .fold(0, |targets, target| targets | 1 << target);
        if self.dual_source_blend {
            targets & !(1 << 1)
        } else {
            targets
        }
    }
}
pub trait CompiledShaderMetadata {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata>;
}
impl CompiledShaderMetadata for ComputeShader {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        (stage == Stage::Compute).then_some(&self.metadata)
    }
}
impl CompiledShaderMetadata for GraphicsProgram {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        match stage {
            Stage::Vertex if self.vertex_as_compute().is_some() => {
                self.vertex_as_compute().map(|shader| shader.metadata())
            }
            Stage::Geometry if self.geometry_as_compute().is_some() => {
                self.geometry_as_compute().map(|shader| shader.metadata())
            }
            Stage::Task if self.task_as_compute().is_some() => {
                self.task_as_compute().map(|shader| shader.metadata())
            }
            _ => self
                .stages()
                .iter()
                .find(|shader| shader.stage() == stage)
                .map(|shader| shader.metadata()),
        }
    }
}
/// Synthetic constant-buffer slot for GPU draw parameters, beyond the guest slots.
pub const INDIRECT_DRAW_PARAMETERS_SLOT: u8 = crate::bindings::GUEST_CONSTANT_BANKS as u8;
/// Flag in the parameter offset: an arrays draw exposes zero as its CB0 base vertex.
/// The word offset is relative to the aligned binding start and below its alignment / 4.
pub const INDIRECT_DRAW_PARAMETER_ZERO_VERTEX: u32 = 1 << 31;
/// Byte offset of the indirect record's parameter word offset and flags in the support buffer.
pub const INDIRECT_DRAW_PARAMETER_OFFSET: u32 = 172;
/// The bytes of the shader support buffer.
pub const SUPPORT_BUFFER_BYTES: u32 = 1728;
/// The support buffer takes the first binding of the uniform set.
pub const SUPPORT_BUFFER_BINDING: Binding = Binding { set: 0, binding: 0 };
/// Size of the vertex information buffer: two count vectors and 32 stride/offset vectors in
/// std140 layout.
pub const VERTEX_INFO_BUFFER_BYTES: u32 = 1056;
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsTransform {
    pub original_stage: Stage,
    pub input_words_per_invocation: u32,
    pub output_words_per_invocation: u32,
}
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct ComputeShader {
    words: Box<[u32]>,
    local: [u32; 3],
    metadata: ShaderMetadata,
}
impl ComputeShader {
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub fn local_size(&self) -> [u32; 3] {
        self.local
    }
    pub fn metadata(&self) -> &ShaderMetadata {
        &self.metadata
    }
}

/// Query-free compute preparation, transferred to a generation worker.
pub struct PreparedComputeShader {
    local: [u32; 3],
    metadata: ShaderMetadata,
    generation: ComputeGeneration,
}
impl PreparedComputeShader {
    pub fn local_size(&self) -> [u32; 3] {
        self.local
    }
    pub fn metadata(&self) -> &ShaderMetadata {
        &self.metadata
    }
    pub fn generate(self) -> Result<ComputeShader, ShaderError> {
        let words = self.generation.generate()?;
        Ok(ComputeShader {
            local: self.local,
            metadata: self.metadata,
            words,
        })
    }
}
impl CompiledShaderMetadata for PreparedComputeShader {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        (stage == Stage::Compute).then_some(&self.metadata)
    }
}

fn uses_float64(program: &ShaderIrProgram, host: &HostCapabilities) -> bool {
    host.shader_float64
        && program
            .graphs()
            .flat_map(|graph| &graph.graph.blocks)
            .flat_map(|block| &block.operations)
            .any(|operation| {
                double::signature(operation.opcode).is_some_and(|(_, source, destination)| {
                    source == AggregateType::F64 || destination == AggregateType::F64
                })
            })
}

/// The words of the fragment exchange a compute program of `local_size`
/// declares: its warps' parts when a matrix multiply-add uses it, else none.
fn declared_fragment_exchange_words(
    program: &ShaderIrProgram,
    local_size: [u32; 3],
    subgroup_size: u32,
) -> u32 {
    let used = program
        .graphs()
        .flat_map(|graph| &graph.graph.blocks)
        .flat_map(|block| &block.operations)
        .any(|operation| {
            matches!(
                operation.opcode,
                Opcode::LoadMemory {
                    space: MemorySpace::FragmentExchange
                }
            )
        });
    if used {
        // `FragmentMovement::of` chose the exchange only where this count is
        // within the host's workgroup memory.
        crate::ampere::fragment_exchange_words(local_size, subgroup_size)
            .expect("the fragment exchange fits the host's workgroup memory")
    } else {
        0
    }
}

/// Discovery, assembly, SSA and resource legalization consume only this owned
/// capture. Failed jobs discard their registry and allocator together.
pub fn compile_compute(input: &CompilationInput) -> Result<ComputeShader, ShaderError> {
    prepare_compute(input)?.generate()
}
pub fn prepare_compute(input: &CompilationInput) -> Result<PreparedComputeShader, ShaderError> {
    prepare_compute_queries(&queries::QueryInput::snapshot(input))
}
pub fn prepare_compute_view<E>(
    input: &CompilationView<'_, E>,
) -> Result<PreparedComputeShader, TranslationError<E>> {
    input.translate(prepare_compute_queries)
}
fn prepare_compute_queries(
    input: &queries::QueryInput<'_>,
) -> Result<PreparedComputeShader, ShaderError> {
    let stage = compute_stage(input.input)?;
    let StageParameters::Compute(state) = stage.parameters() else {
        return Err(ShaderError::Capture(CaptureError::InvalidStageGroup));
    };
    let queries = input.stages[0];
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false)
        .with_buffers(crate::blocks::StageBuffers::of(input.input.options()));
    registry.packed_buffer_words = stage.resources().packed_buffer_words.clone();
    let mut allocator = BindingAllocator::new(input.bindings());
    let (
        assembled,
        code_size,
        cb1_data_size,
        cb1_offsets,
        queried_constant_buffer_use,
        width,
        float_model,
    ) = match stage.isa() {
        ShaderIsa::Maxwell => {
            let discovered = crate::maxwell::discover_with_queries(stage.discovery(), queries)
                .map_err(ShaderError::Discovery)?;
            queries
                .complete_code(discovered.code_size)
                .map_err(ShaderError::Discovery)?;
            let context = InstructionContext::with_resources(stage, input.host(), queries);
            crate::maxwell::vertex::reserve_resources(
                &discovered,
                &context,
                queries,
                input.host(),
                input.options().pool_handles,
                &mut registry,
                &mut allocator,
            )?;
            let assembled = assemble_program_with_context(&discovered, &context)
                .map_err(ShaderError::Assembly)?;
            (
                assembled,
                discovered.code_size,
                discovered.cb1_data_size,
                discovered.cb1_offsets,
                context.queried_constant_buffer_use(),
                crate::ampere::SubgroupWidth::Reported,
                FloatModel::Host,
            )
        }
        ShaderIsa::Ampere => {
            let constant_buffer_use_read = std::cell::Cell::new(false);
            let (assembled, program, width) =
                crate::ampere::assemble(queries, input.host(), state, &constant_buffer_use_read)?;
            (
                assembled,
                program.code_size(),
                program.compiler_constant_bytes(),
                program.compiler_constant_offsets().to_vec(),
                constant_buffer_use_read.get(),
                width,
                program.usage().float_model(ShaderIsa::Ampere),
            )
        }
    };
    let host = width.host(input.host());
    let function_count = assembled.functions.len();
    let mut graphs = Vec::with_capacity(function_count);
    let movement = crate::ampere::FragmentMovement::of(state, &host);
    let mut helpers = HelperFunctionManager::new(function_count, Stage::Compute, movement);
    let mut warnings = Vec::new();
    let declared =
        texture::declared_shapes(assembled.functions.iter().map(|function| &function.graph));
    for function in assembled.functions {
        warnings.extend(function.warnings);
        let mut graph =
            ssa::rename(function.graph, &BTreeMap::new()).map_err(ShaderError::Graph)?;
        super::optimizer::prepare(&mut graph);
        warnings.extend(
            legalize_global_memory(
                &mut graph,
                &mut registry,
                &mut allocator,
                queries,
                &host,
                input.options().address_translation,
                &mut helpers,
                stage.isa(),
            )
            .map_err(ShaderError::Global)?,
        );
        warnings.extend(texture::resolve(
            &mut graph,
            &mut registry,
            &mut allocator,
            queries,
            &host,
            input.options().pool_handles,
            &declared,
        )?);
        super::optimizer::normalize(&mut graph);
        graphs.push(graph);
    }
    registry
        .register_graph_constant_buffers(&mut allocator, &graphs)
        .map_err(ShaderError::Resource)?;
    texture::assign_scales(&mut graphs, &registry, Stage::Compute)?;
    let program = helpers.finish(graphs, assembled.registers, &host)?;
    if let crate::blocks::BufferForm::Blocks(heaps) = input.input.options().buffers {
        heaps.size_heaps(&mut [&mut registry])?;
    }
    let mut shader = prepare_compute_program(program, registry, input.input, width, float_model)?;
    shader.metadata.source_code_bytes = code_size;
    shader.metadata.source_cb1_bytes = cb1_data_size;
    shader.metadata.source_cb1_words = cb1_offsets;
    shader.metadata.queries_constant_buffer_use = queried_constant_buffer_use;
    warnings.append(&mut shader.metadata.warnings);
    shader.metadata.warnings = warnings;
    shader.metadata.binding_warnings = allocator.warnings().to_vec();
    Ok(shader)
}

fn compute_stage(input: &CompilationInput) -> Result<&StageCapture, ShaderError> {
    if input.stages().len() != 1
        || input.stages()[0].stage() != Stage::Compute
        || input.vertex_a().is_some()
    {
        return Err(ShaderError::Capture(CaptureError::InvalidStageGroup));
    }
    Ok(&input.stages()[0])
}

/// Emit a complete ordinary function list after the guest texture and shared-store
/// transforms, including compiler-generated helpers.
pub(crate) fn prepare_compute_program(
    program: ShaderIrProgram,
    registry: ResourceRegistry,
    input: &CompilationInput,
    width: crate::ampere::SubgroupWidth,
    float_model: FloatModel,
) -> Result<PreparedComputeShader, ShaderError> {
    let stage = compute_stage(input)?;
    let StageParameters::Compute(state) = *stage.parameters() else {
        unreachable!()
    };
    if state.local_size.contains(&0)
        || state
            .local_size
            .into_iter()
            .try_fold(1u32, |a, b| a.checked_mul(b))
            .is_none()
    {
        return Err(ShaderError::InvalidLocalSize(state.local_size));
    }
    if program
        .functions
        .first()
        .is_none_or(|function| function.returns_value)
    {
        return Err(ShaderError::UnsupportedControl("scalar entry function"));
    }
    let host = width.host(input.host());
    registry.check_buffer_form()?;
    validate::validate(
        &program.functions,
        &registry,
        state.local_memory_bytes,
        state.shared_memory_bytes,
        &host,
        None,
    )?;
    let interfaces = interfaces::InterfacePlan::new(program.graphs(), None, None)?;
    let support = texture::uses_support(program.graphs());
    let lane_order = lane_order::LaneOrder::of(program.graphs(), &host, state.local_size);
    let metadata = ShaderMetadata {
        source_code_bytes: 0,
        source_cb1_bytes: 0,
        source_cb1_words: vec![],
        vertex_a_code_bytes: 0,
        generated_resources: registry.generated_resources().to_vec(),
        graphics_transform: None,
        task_payload_words: 0,
        vertex_inputs: None,
        read_vertex_attributes: 0,
        fragment_interlock: false,
        early_fragment_tests: false,
        subgroup: subgroup_requirements(
            program.graphs(),
            host.subgroup_size,
            host.subgroup_uniform_address,
        )
        .map(|subgroup| SubgroupRequirements {
            warp_width: width == crate::ampere::SubgroupWidth::Warp,
            ..subgroup
        }),
        sampled_image_samplers: sampled_image_samplers(program.graphs()),
        uses_float64: uses_float64(&program, &host),
        uses_draw_parameters: false,
        reads_draw_parameter_words: false,
        reads_group_counts: program
            .graphs()
            .any(crate::bank_reads::reads_compute_group_counts),
        uses_topology_constant: false,
        uses_instance_id: false,
        uses_primitive_id: false,
        uses_depth_clip_emulation: false,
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
        dual_source_blend: false,
        graphics_execution: None,
        transform_feedback: None,
        support_buffer: support.then_some(SUPPORT_BUFFER_BINDING),
        global_addresses: device_address::GlobalAddressUse::of(program.graphs()),
        queries_constant_buffer_use: false,
        constant_buffers: registry.constant_buffer_descriptors(),
        storage_buffers: registry.storage_buffer_descriptors().to_vec(),
        storage_addresses: registry.storage_addresses().to_vec(),
        unbound_addresses: registry.has_unbound_addresses(),
        block: registry.block_words(),
        pool_texture_reads: registry.pool_texture_reads.clone(),
        non_buffer_fetches: registry.non_buffer_fetches.clone(),
        textures: registry.texture_descriptors(true),
        images: registry.image_descriptors(true),
        warnings: lane_order.warning(state.local_size).into_iter().collect(),
        binding_warnings: Vec::new(),
        local_memory_bytes: state.local_memory_bytes,
        shared_memory_bytes: state.shared_memory_bytes,
    };
    Ok(PreparedComputeShader {
        local: state.local_size,
        metadata,
        generation: ComputeGeneration {
            state,
            host,
            program,
            registry,
            interfaces,
            support,
            lane_order,
            float_model,
            address_translation: input.options().address_translation,
        },
    })
}
struct ComputeGeneration {
    state: ComputeState,
    host: HostCapabilities,
    program: ShaderIrProgram,
    registry: ResourceRegistry,
    interfaces: interfaces::InterfacePlan,
    support: bool,
    lane_order: lane_order::LaneOrder,
    float_model: FloatModel,
    address_translation: crate::AddressTranslation,
}
impl ComputeGeneration {
    fn generate(self) -> Result<Box<[u32]>, ShaderError> {
        let Self {
            state,
            host,
            program,
            registry,
            interfaces,
            support,
            lane_order,
            float_model,
            address_translation,
        } = self;
        let functions = program.structure(
            &host,
            exited_invocations::Workgroup {
                stage: crate::Stage::Compute,
                invocations: Some(state.local_size.iter().product()),
            },
        )?;
        let mut e = Emitter::new(
            &program.functions,
            &host,
            float_model,
            registry.buffers(),
            address_translation,
        );
        e.declare_resources(
            &registry,
            memory::MemorySizes {
                local_bytes: state.local_memory_bytes,
                shared_bytes: state.shared_memory_bytes,
                fragment_exchange_words: declared_fragment_exchange_words(
                    &program,
                    state.local_size,
                    host.subgroup_size,
                ),
            },
        );
        e.declare_images(&registry, support);
        e.declare_interfaces(program.graphs(), None, None, &interfaces);
        for (index, function) in functions.into_iter().enumerate() {
            e.function(index, function);
        }
        e.b.entry_point(
            spv::ExecutionModel::GLCompute,
            e.function_ids[0],
            "main",
            &e.interfaces,
        );
        e.b.execution_mode(
            e.function_ids[0],
            spv::ExecutionMode::LocalSize,
            state.local_size,
        );
        lane_order.declare(&mut e.b, e.function_ids[0]);
        e.emit_float_modes();

        Ok(e.assemble())
    }
}

/// Instructions `type_of` searches back in the current block. A miss only
/// leaves a bitcast that could have been folded.
const TYPE_LOOKBACK: usize = 8;

/// A module-level constant by type and value. The module declares each constant
/// once; rspirv's builder would append a new one on every call.
#[derive(PartialEq, Eq, Hash)]
enum ConstantKey {
    Scalar { ty: u32, bits: u64 },
    Bool(bool),
    Composite { ty: u32, parts: Vec<u32> },
}

/// Remove bitcasts without uses. Word reads of float locals are bitcast
/// eagerly, and consumers that use the float value leave them unused. Uses are
/// counted once over the whole module, annotations included, so a decorated
/// bitcast stays.
fn drop_unused_bitcasts(module: &mut rspirv::dr::Module) {
    let mut uses: Vec<u32> = Vec::new();
    for operand in module.all_inst_iter().flat_map(|i| &i.operands) {
        if let Operand::IdRef(id) = *operand {
            let id = id as usize;
            if id >= uses.len() {
                uses.resize(id + 1, 0);
            }
            uses[id] += 1;
        }
    }
    let used = |uses: &[u32], id: u32| uses.get(id as usize).is_some_and(|&n| n > 0);
    // In module order, so the result does not depend on hashing.
    let order: Vec<(u32, u32)> = module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|i| i.class.opcode == spv::Op::Bitcast)
        .map(|i| (i.result_id.unwrap(), i.operands[0].unwrap_id_ref()))
        .collect();
    let bitcasts: HashMap<u32, u32> = order.iter().copied().collect();
    // A removed bitcast releases its operand, which may be a bitcast too.
    let mut dead = HashSet::new();
    for &(result, _) in &order {
        let mut id = result;
        while !used(&uses, id) && dead.insert(id) {
            let operand = bitcasts[&id];
            uses[operand as usize] -= 1;
            if !bitcasts.contains_key(&operand) {
                break;
            }
            id = operand;
        }
    }
    if !dead.is_empty() {
        for block in module.functions.iter_mut().flat_map(|f| &mut f.blocks) {
            block.instructions.retain(|i| {
                i.class.opcode != spv::Op::Bitcast || !dead.contains(&i.result_id.unwrap())
            });
        }
    }
}

#[derive(Clone, Copy)]
struct Resource {
    variable: u32,
    pointer: u32,
    storage: spv::StorageClass,
}
/// Where the emitter holds a local or output argument of the function it is
/// emitting.
#[derive(Clone, Copy)]
enum Storage {
    /// Held as the id of its definition, which has not been emitted yet.
    Unwritten,
    Value(u32),
    /// A function variable.
    Variable(u32),
}
struct Emitter {
    b: Builder,
    uint: u32,
    sint: u32,
    float: u32,
    double: Option<u32>,
    native_double: bool,
    /// The 16-bit float type, declared with the execution modes that make
    /// its conversions round to nearest even and keep subnormals.
    half: Option<u32>,
    /// The placeholder instruction set of `OpFDot2MixAcc32VALVE`, once used.
    mixed_dot_product_set: Option<u32>,
    fragment_interlock: bool,
    reduced_precision: bool,
    boolean: u32,
    ext: u32,
    /// Storage of each local, by local index.
    locals: Vec<Storage>,
    local_types: BTreeMap<u32, AggregateType>,
    /// The input parameters, which every function takes by value.
    arguments: Vec<u32>,
    /// Storage of each output argument, which a function returns.
    outputs: Vec<Storage>,
    function_ids: Vec<u32>,
    /// The result type of each function: void, the scalar, the one output
    /// argument or a structure of the output arguments.
    result_types: Vec<u32>,
    constant_buffers: BTreeMap<u8, Resource>,
    /// The pointer to each bank's bytes as lines, by the bank's variable.
    bank_lines: BTreeMap<u32, u32>,
    /// By bank slot, where its loads at computed offsets find its bytes, in the block form.
    computed_banks: BTreeMap<u8, blocks::ComputedBank>,
    program_info: Option<Resource>,
    storage_buffers: BTreeMap<u32, Resource>,
    memories: BTreeMap<ir::MemorySpace, Resource>,
    images: BTreeMap<(bool, u32, u32), textures::ImageResource>,
    samplers: BTreeMap<(u32, u32), textures::SamplerResource>,
    support: Option<Resource>,
    /// The types and functions of address accesses, in a program that has
    /// them.
    addresses: Option<address::DeviceAddresses>,
    /// The pushed block and pointer types of a program in the block form.
    blocks: Option<blocks::BlockTypes>,
    /// What each word of the stage's block holds, in the block form.
    block_words: Vec<crate::blocks::BlockWord>,
    /// The binding number of each storage buffer, by its index in the stage's storage
    /// buffers.
    storage_bindings: Vec<u32>,
    /// The constant bank the stage's handles are in, and the handle word ids the current
    /// function loaded from the stage block, by word.
    handle_bank: Option<u8>,
    handles: BTreeMap<u32, u32>,
    /// [`crate::blocks::PoolHeaps::forced_anisotropy`].
    forced_anisotropy: bool,
    stage: Stage,
    quad_divergent_implicit_lod: bool,
    /// [`HostCapabilities::ballots_include_inactive_lanes`].
    ballots_include_inactive_lanes: bool,
    /// [`HostCapabilities::words_from_stage_blocks`].
    words_from_stage_blocks: bool,
    nan_coordinates: crate::NanCoordinates,
    io: BTreeMap<(bool, Attribute, u8), interfaces::InterfaceResource>,
    /// The stream output copies of each output component.
    feedback_copies: BTreeMap<(Attribute, u8), Vec<interfaces::CopyComponent>>,
    interfaces: Vec<u32>,
    current_label: u32,
    constants: HashMap<ConstantKey, u32>,
    /// Type and value of each declared 32-bit scalar constant, by result id.
    scalar_constants: HashMap<u32, (u32, u32)>,
    /// Result types the emitter knows without searching the module: typed
    /// local loads and bitcasts.
    known_types: HashMap<u32, u32>,
    /// The operand of each emitted bitcast, by result id.
    bitcast_sources: HashMap<u32, u32>,
    /// A task or mesh program's stage buffer and outputs.
    mesh: Option<mesh::MeshModule>,
    /// The index of the function being emitted.
    function: usize,
    /// Selects the minimum, maximum and clamp operations and the entry point's 32-bit float
    /// modes.
    float_model: FloatModel,
    /// [`HostCapabilities::float32_denorm_flush`].
    float32_denorm_flush: bool,
    /// [`HostCapabilities::float32_denorm_preserve`].
    float32_denorm_preserve: bool,
    /// [`HostCapabilities::float32_signed_zero_inf_nan_preserve`].
    float32_signed_zero_inf_nan_preserve: bool,
    /// [`HostCapabilities::shared_rounding_mode`].
    shared_rounding_mode: bool,
    /// The module declares `SPV_KHR_float_controls`.
    float_controls_extension: bool,
    /// The module declares the `DenormPreserve` capability.
    denorm_preserve_capability: bool,
    /// The workgroup's count of exited invocations, once declared.
    exit_count: Option<u32>,
}
impl Emitter {
    fn new(
        functions: &[IrFunction],
        host: &HostCapabilities,
        float_model: FloatModel,
        buffers: crate::blocks::StageBuffers,
        address_translation: crate::AddressTranslation,
    ) -> Self {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(spv::Capability::Shader);
        let uses_addresses =
            device_address::GlobalAddressUse::of(functions.iter().map(|function| &function.graph))
                != device_address::GlobalAddressUse::None;
        let (handle_bank, forced_anisotropy) = match buffers {
            crate::blocks::StageBuffers::Descriptors => (None, false),
            crate::blocks::StageBuffers::Blocks {
                handle_bank,
                forced_anisotropy,
            } => (handle_bank, forced_anisotropy),
        };
        let addressing = if uses_addresses || buffers != crate::blocks::StageBuffers::Descriptors {
            spv::AddressingModel::PhysicalStorageBuffer64
        } else {
            spv::AddressingModel::Logical
        };
        b.memory_model(addressing, spv::MemoryModel::GLSL450);
        let uint = b.type_int(32, 0);
        let sint = b.type_int(32, 1);
        let float = b.type_float(32, None);
        let boolean = b.type_bool();
        let void = b.type_void();
        let addresses = uses_addresses
            .then(|| address::DeviceAddresses::declare(&mut b, uint, host, address_translation));
        let ext = b.ext_inst_import("GLSL.std.450");
        let function_ids = (0..functions.len()).map(|_| b.id()).collect();
        let result_types = result_types(&mut b, functions, void, sint);
        Self {
            b,
            uint,
            sint,
            float,
            double: None,
            native_double: host.shader_float64,
            half: None,
            mixed_dot_product_set: None,
            fragment_interlock: host.fragment_shader_interlock,
            reduced_precision: host.reduced_precision,
            boolean,
            ext,
            locals: Vec::new(),
            local_types: BTreeMap::new(),
            arguments: Vec::new(),
            outputs: Vec::new(),
            function_ids,
            result_types,
            constant_buffers: BTreeMap::new(),
            bank_lines: BTreeMap::new(),
            computed_banks: BTreeMap::new(),
            program_info: None,
            storage_buffers: BTreeMap::new(),
            memories: BTreeMap::new(),
            images: BTreeMap::new(),
            samplers: BTreeMap::new(),
            support: None,
            addresses,
            blocks: None,
            block_words: Vec::new(),
            storage_bindings: Vec::new(),
            handle_bank,
            handles: BTreeMap::new(),
            forced_anisotropy,
            stage: Stage::Compute,
            quad_divergent_implicit_lod: host.quad_divergent_implicit_lod,
            ballots_include_inactive_lanes: host.ballots_include_inactive_lanes,
            words_from_stage_blocks: host.words_from_stage_blocks,
            nan_coordinates: host.nan_coordinates,
            io: BTreeMap::new(),
            feedback_copies: BTreeMap::new(),
            interfaces: Vec::new(),
            current_label: 0,
            constants: HashMap::new(),
            scalar_constants: HashMap::new(),
            known_types: HashMap::new(),
            bitcast_sources: HashMap::new(),
            mesh: None,
            exit_count: None,
            function: 0,
            float_model,
            float32_denorm_flush: host.float32_denorm_flush,
            float32_denorm_preserve: host.float32_denorm_preserve,
            float32_signed_zero_inf_nan_preserve: host.float32_signed_zero_inf_nan_preserve,
            shared_rounding_mode: host.shared_rounding_mode,
            float_controls_extension: false,
            denorm_preserve_capability: false,
        }
    }
    pub(super) fn enable_float_controls(&mut self) {
        if !self.float_controls_extension {
            self.b.extension("SPV_KHR_float_controls");
            self.float_controls_extension = true;
        }
    }
    pub(super) fn enable_denorm_preserve(&mut self) {
        if !self.denorm_preserve_capability {
            self.b.capability(spv::Capability::DenormPreserve);
            self.denorm_preserve_capability = true;
        }
    }
    /// The GLSL.std.450 minimum, maximum and clamp of the stage's float model.
    pub(super) fn minimum_maximum_clamp(&self) -> [spv::GlslStd450Op; 3] {
        match self.float_model {
            FloatModel::Host => [
                spv::GlslStd450Op::FMin,
                spv::GlslStd450Op::FMax,
                spv::GlslStd450Op::FClamp,
            ],
            FloatModel::Ampere(_) => [
                spv::GlslStd450Op::NMin,
                spv::GlslStd450Op::NMax,
                spv::GlslStd450Op::NClamp,
            ],
        }
    }
    /// Whether a fused multiply-add is exact, which keeps the driver from rewriting it.
    pub(super) fn exact_fused_multiply_add(&self) -> bool {
        matches!(self.float_model, FloatModel::Ampere(_))
    }
    /// Declares the entry point's 32-bit float modes for an Ampere program, each where the
    /// host supports it: the denormal mode its instructions agree on, and signed zero,
    /// infinity and NaN preservation.
    pub(super) fn emit_float_modes(&mut self) {
        let FloatModel::Ampere(denorm) = self.float_model else {
            return;
        };
        let entry = self.function_ids[0];
        match denorm {
            Float32Denorm::FlushToZero if self.float32_denorm_flush => {
                self.enable_float_controls();
                self.b.capability(spv::Capability::DenormFlushToZero);
                self.b
                    .execution_mode(entry, spv::ExecutionMode::DenormFlushToZero, [32]);
            }
            Float32Denorm::Preserve if self.float32_denorm_preserve => {
                self.enable_float_controls();
                self.enable_denorm_preserve();
                self.b
                    .execution_mode(entry, spv::ExecutionMode::DenormPreserve, [32]);
            }
            _ => {}
        }
        if self.float32_signed_zero_inf_nan_preserve {
            self.enable_float_controls();
            self.b.capability(spv::Capability::SignedZeroInfNanPreserve);
            self.b
                .execution_mode(entry, spv::ExecutionMode::SignedZeroInfNanPreserve, [32]);
        }
    }
    fn constant(&mut self, word: u32) -> u32 {
        self.constant_bits(self.uint, word)
    }
    /// A 32-bit constant of `ty`, declared once per module.
    fn constant_bits(&mut self, ty: u32, bits: u32) -> u32 {
        let key = ConstantKey::Scalar {
            ty,
            bits: bits.into(),
        };
        let b = &mut self.b;
        let id = *self
            .constants
            .entry(key)
            .or_insert_with(|| b.constant_bit32(ty, bits));
        self.scalar_constants.insert(id, (ty, bits));
        id
    }
    /// The value of `id` if it is a 32-bit unsigned constant.
    fn known_word(&self, id: u32) -> Option<u32> {
        match self.scalar_constants.get(&id) {
            Some(&(ty, bits)) if ty == self.uint => Some(bits),
            _ => None,
        }
    }
    /// The result type of `id`, if it is a known value or defined in the
    /// last few instructions of the current block.
    fn type_of(&self, id: u32) -> Option<u32> {
        if let Some(&ty) = self.known_types.get(&id) {
            return Some(ty);
        }
        if let Some(&(ty, _)) = self.scalar_constants.get(&id) {
            return Some(ty);
        }
        let function = self.b.selected_function()?;
        let block = self.b.selected_block()?;
        self.b.module_ref().functions[function].blocks[block]
            .instructions
            .iter()
            .rev()
            .take(TYPE_LOOKBACK)
            .find(|instruction| instruction.result_id == Some(id))
            .and_then(|instruction| instruction.result_type)
    }
    /// Reinterpret the bits of a 32-bit scalar as `ty`. A value that already
    /// has `ty`, or was bitcast from a value of `ty`, is used as is; a
    /// constant is declared at `ty` directly.
    pub(super) fn cast(&mut self, ty: u32, value: u32) -> u32 {
        if let Some(source) = self.type_of(value) {
            self.known_types.insert(value, source);
        }
        if self.type_of(value) == Some(ty) {
            return value;
        }
        if let Some(&source) = self.bitcast_sources.get(&value)
            && self.type_of(source) == Some(ty)
        {
            return source;
        }
        if let Some(&(_, bits)) = self.scalar_constants.get(&value)
            && [self.uint, self.sint, self.float].contains(&ty)
        {
            return self.constant_bits(ty, bits);
        }
        let result = self.b.bitcast(ty, None, value).unwrap();
        self.known_types.insert(result, ty);
        self.bitcast_sources.insert(result, value);
        result
    }
    fn constant_bits64(&mut self, ty: u32, bits: u64) -> u32 {
        let b = &mut self.b;
        *self
            .constants
            .entry(ConstantKey::Scalar { ty, bits })
            .or_insert_with(|| b.constant_bit64(ty, bits))
    }
    fn constant_bool(&mut self, value: bool) -> u32 {
        let (b, boolean) = (&mut self.b, self.boolean);
        let id = *self
            .constants
            .entry(ConstantKey::Bool(value))
            .or_insert_with(|| {
                if value {
                    b.constant_true(boolean)
                } else {
                    b.constant_false(boolean)
                }
            });
        self.known_types.insert(id, boolean);
        id
    }
    fn constant_composite(&mut self, ty: u32, parts: Vec<u32>) -> u32 {
        let b = &mut self.b;
        *self
            .constants
            .entry(ConstantKey::Composite {
                ty,
                parts: parts.clone(),
            })
            .or_insert_with(|| b.constant_composite(ty, parts))
    }
    /// Emit the functions address accesses call and encode the module.
    /// Capabilities and extensions are requested at each use; the module
    /// declares each one once.
    fn assemble(&mut self) -> Box<[u32]> {
        self.address_functions();
        fn dedup(instructions: &mut Vec<rspirv::dr::Instruction>) {
            let mut kept: Vec<rspirv::dr::Instruction> = Vec::new();
            for instruction in instructions.drain(..) {
                if !kept.iter().any(|k| k.operands == instruction.operands) {
                    kept.push(instruction);
                }
            }
            *instructions = kept;
        }
        let module = self.b.module_mut();
        dedup(&mut module.capabilities);
        dedup(&mut module.extensions);
        drop_unused_bitcasts(module);
        let words = std::mem::replace(&mut self.b, Builder::new())
            .module()
            .assemble();
        match self.mixed_dot_product_set {
            Some(set) => mixed_dot_product::finish(&words, set),
            None => words,
        }
        .into_boxed_slice()
    }
    fn load(&mut self, pointer: u32) -> u32 {
        self.b.load(self.uint, None, pointer, None, []).unwrap()
    }
    fn store(&mut self, pointer: u32, value: u32) {
        self.b.store(pointer, value, None, []).unwrap();
    }
    fn begin(&mut self, label: u32) {
        self.b.begin_block(Some(label)).unwrap();
        self.current_label = label;
    }
    fn nonzero(&mut self, word: u32) -> u32 {
        if self.type_of(word) == Some(self.boolean) {
            return word;
        }
        let word = self.cast(self.uint, word);
        let zero = self.constant(0);
        self.b.i_not_equal(self.boolean, None, word, zero).unwrap()
    }
    fn word_bool(&mut self, condition: u32) -> u32 {
        let yes = self.constant(u32::MAX);
        let no = self.constant(0);
        self.b.select(self.uint, None, condition, yes, no).unwrap()
    }
    fn value_type(&self, value: Value) -> AggregateType {
        match value {
            Value::Local(local) => self.local_types[&local],
            Value::Argument(_) => structured_program::FUNC_PARAMETER_TYPE,
            _ => AggregateType::U32,
        }
    }
    /// The value a storage holds, of physical type `ty`.
    fn read(&mut self, storage: Storage, ty: u32) -> u32 {
        match storage {
            Storage::Value(value) => value,
            Storage::Variable(pointer) => {
                let value = self.b.load(ty, None, pointer, None, []).unwrap();
                self.known_types.insert(value, ty);
                value
            }
            Storage::Unwritten => unreachable!("value storage reads only defined values"),
        }
    }
    fn convert_value(&mut self, value: u32, ty: AggregateType) -> u32 {
        let physical = self.physical_type(ty);
        let source = self.type_of(value).unwrap_or(self.uint);
        if source == physical {
            return value;
        }
        if physical == self.boolean {
            return self.nonzero(value);
        }
        let value = if source == self.boolean {
            self.word_bool(value)
        } else {
            value
        };
        self.cast(physical, value)
    }
    fn typed_value(&mut self, value: Value, ty: AggregateType) -> u32 {
        let physical = self.physical_type(ty);
        match value {
            Value::Undefined if ty == AggregateType::F64 && self.native_double => {
                self.constant_bits64(physical, 0)
            }
            Value::Undefined => self.typed_value(Value::Constant(0), ty),
            Value::Constant(bits) if ty == AggregateType::BOOL => self.constant_bool(bits != 0),
            Value::Constant(bits) => self.constant_bits(physical, bits),
            Value::Local(local) => {
                let source = self.physical_type(self.local_types[&local]);
                let value = self.read(self.locals[local as usize], source);
                self.convert_value(value, ty)
            }
            Value::Argument(argument) => {
                let value = self.arguments[usize::from(argument)];
                self.convert_value(value, ty)
            }
            Value::ConstantBuffer { slot, word } => {
                let value = self.load_constant_operand(slot, word);
                self.convert_value(value, ty)
            }
            Value::Register(_) => unreachable!("validated SSA"),
        }
    }
    fn store_destination(&mut self, destination: Value, value: u32) {
        let ty = self.value_type(destination);
        let value = self.convert_value(value, ty);
        let inputs = self.arguments.len();
        let storage = match destination {
            Value::Local(local) => &mut self.locals[local as usize],
            Value::Argument(argument) => &mut self.outputs[usize::from(argument) - inputs],
            _ => unreachable!("validated destination"),
        };
        match *storage {
            Storage::Variable(pointer) => self.store(pointer, value),
            Storage::Value(_) => unreachable!("planned single definition"),
            Storage::Unwritten => {
                *storage = Storage::Value(value);
                let physical = self.physical_type(ty);
                self.known_types.insert(value, physical);
            }
        }
    }
    /// Returns from a function, with its output arguments when it has any.
    fn return_outputs(&mut self) {
        let ty = self.physical_type(structured_program::FUNC_PARAMETER_TYPE);
        let values: Vec<u32> = (0..self.outputs.len())
            .map(|output| self.read(self.outputs[output], ty))
            .collect();
        match values[..] {
            [] => self.function_return(),
            [value] => {
                self.b.ret_value(value).unwrap();
            }
            _ => {
                let value = self
                    .b
                    .composite_construct(self.result_types[self.function], None, values)
                    .unwrap();
                self.b.ret_value(value).unwrap();
            }
        }
    }
    fn function(&mut self, function: usize, tree: structured_program::StructuredFunction) {
        let function_id = self.function_ids[function];
        let physical_parameter = self.physical_type(structured_program::FUNC_PARAMETER_TYPE);
        let result_type = self.result_types[function];
        let ty = self.b.type_function(
            result_type,
            std::iter::repeat_n(physical_parameter, tree.inputs),
        );
        self.b
            .begin_function(
                result_type,
                Some(function_id),
                spv::FunctionControl::NONE,
                ty,
            )
            .unwrap();
        self.arguments = (0..tree.inputs)
            .map(|_| {
                let parameter = self.b.function_parameter(physical_parameter).unwrap();
                self.known_types.insert(parameter, physical_parameter);
                parameter
            })
            .collect();
        let entry = self.b.id();
        self.begin(entry);
        let variables = value_storage::plan(&tree);
        self.local_types = tree.locals.clone();
        self.locals = vec![Storage::Unwritten; tree.local_count()];
        for &local in &tree.local_order {
            if variables.local(local) {
                let physical = self.physical_type(tree.locals[&local]);
                self.locals[local as usize] = Storage::Variable(self.function_variable(physical));
            }
        }
        self.outputs = (0..tree.outputs)
            .map(|output| {
                if variables.output(output) {
                    Storage::Variable(self.function_variable(physical_parameter))
                } else {
                    Storage::Unwritten
                }
            })
            .collect();
        self.function = function;
        self.load_stage_block();
        if self.emitting_entry() {
            self.stage_prologue();
        }
        self.tree_function(&tree);
        self.b.end_function().unwrap();
    }
    /// Whether the function being emitted is the entry function, whose
    /// returns end a task or mesh stage.
    fn emitting_entry(&self) -> bool {
        self.function == 0
    }
    fn function_variable(&mut self, ty: u32) -> u32 {
        let pointer = self.b.type_pointer(None, spv::StorageClass::Function, ty);
        self.b
            .variable(pointer, None, spv::StorageClass::Function, None)
    }
}

/// The result type of each function. A function with several output
/// arguments returns them in a structure of its own.
fn result_types(b: &mut Builder, functions: &[IrFunction], void: u32, sint: u32) -> Vec<u32> {
    functions
        .iter()
        .map(|function| match function.registers.outputs.len() {
            0 if function.returns_value => sint,
            0 => void,
            1 => sint,
            outputs => {
                let id = b.id();
                b.type_struct_id(Some(id), std::iter::repeat_n(sint, outputs))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitcast_sweep_preserves_used_and_decorated_values() {
        let mut b = Builder::new();
        let (void, uint, sint, float) = (
            b.type_void(),
            b.type_int(32, 0),
            b.type_int(32, 1),
            b.type_float(32, None),
        );
        let function = b.type_function(void, vec![]);
        let pointer = b.type_pointer(None, spv::StorageClass::Function, float);
        b.begin_function(void, None, spv::FunctionControl::NONE, function)
            .unwrap();
        b.begin_block(None).unwrap();
        let variable = b.variable(pointer, None, spv::StorageClass::Function, None);
        let x = b.load(float, None, variable, None, []).unwrap();
        // A dead chain whose operand has two dead users.
        let shared = b.bitcast(uint, None, x).unwrap();
        b.bitcast(sint, None, shared).unwrap();
        b.bitcast(float, None, shared).unwrap();
        // A shared operand with one dead and one live user.
        let live = b.bitcast(uint, None, x).unwrap();
        b.bitcast(sint, None, live).unwrap();
        let stored = b.bitcast(float, None, live).unwrap();
        b.store(variable, stored, None, []).unwrap();
        // A decorated bitcast without other uses.
        let decorated = b.bitcast(uint, None, x).unwrap();
        b.decorate(decorated, spv::Decoration::NoContraction, []);
        b.ret().unwrap();
        b.end_function().unwrap();
        let mut module = b.module();
        drop_unused_bitcasts(&mut module);
        let mut kept: Vec<_> = module
            .all_inst_iter()
            .filter(|i| i.class.opcode == spv::Op::Bitcast)
            .filter_map(|i| i.result_id)
            .collect();
        kept.sort();
        assert_eq!(kept, [live, stored, decorated]);
    }
}
