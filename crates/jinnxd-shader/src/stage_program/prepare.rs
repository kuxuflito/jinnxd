use super::{ConcurrentWrites, Usage};
use crate::maxwell::DiscoveredProgram;
use crate::spirv::ShaderError;
use crate::{DiscoveryError, ShaderIsa, Stage, StageCapture, StageParameters, TransformFeedback};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageLinkage {
    pub(crate) last_in_vertex_pipeline: bool,
    pub(crate) passthrough_attributes: u32,
    pub(crate) next_uses_fixed_attributes: bool,
    pub(crate) next_input_components: u128,
    /// A geometry stage follows. Vulkan captures transform feedback only
    /// from the last stage before rasterization, so copies on this stage
    /// would go unread, and it takes none.
    pub(crate) geometry_follows: bool,
    /// Every location the following stage can read, all four components:
    /// its user inputs and, when it uses them, the fixed-function
    /// attributes' locations.
    pub(crate) next_input_locations: u32,
    pub(crate) next_input_per_patch: BTreeSet<u8>,
    pub(crate) per_patch_locations: BTreeMap<u8, u8>,
}
impl StageLinkage {
    /// The remapped per-patch location, or the original one when remapping ran out of locations.
    pub(crate) fn per_patch_location(&self, attribute: u8) -> u8 {
        self.per_patch_locations
            .get(&attribute)
            .copied()
            .unwrap_or(attribute)
    }
}

/// A stage's discovered code in its instruction set's form.
#[derive(Debug)]
pub(crate) enum StageProgram {
    Maxwell(DiscoveredProgram),
    Ampere(crate::ampere::Program),
}

impl StageProgram {
    fn discover(
        capture: &StageCapture,
        queries: &dyn crate::queries::InputQueries,
        host: &crate::HostCapabilities,
    ) -> Result<Self, ShaderError> {
        match capture.isa() {
            ShaderIsa::Maxwell => {
                crate::maxwell::discover_with_queries(capture.discovery(), queries)
                    .map(Self::Maxwell)
                    .map_err(ShaderError::Discovery)
            }
            ShaderIsa::Ampere => {
                let context = crate::ampere::Context {
                    host,
                    resources: queries,
                    stage: crate::ampere::StageContext::Discovery,
                };
                let declared_inputs = match capture.parameters() {
                    StageParameters::Graphics { header, .. } => header.declared_input_components(),
                    StageParameters::Compute(_) => 0,
                };
                crate::ampere::Program::discover(queries, context, capture.stage(), declared_inputs)
                    .map(Self::Ampere)
            }
        }
    }

    pub(crate) fn usage(&self) -> &Usage {
        match self {
            Self::Maxwell(program) => &program.usage,
            Self::Ampere(program) => program.usage(),
        }
    }

    pub(crate) fn usage_mut(&mut self) -> &mut Usage {
        match self {
            Self::Maxwell(program) => &mut program.usage,
            Self::Ampere(program) => program.usage_mut(),
        }
    }

    pub(crate) fn code_size(&self) -> u64 {
        match self {
            Self::Maxwell(program) => program.code_size,
            Self::Ampere(program) => program.code_size(),
        }
    }

    /// The bytes of the compiler constant bank that discovery read for
    /// indirect branches.
    pub(crate) fn cb1_data_size(&self) -> u32 {
        match self {
            Self::Maxwell(program) => program.cb1_data_size,
            Self::Ampere(program) => program.compiler_constant_bytes(),
        }
    }

    /// The byte offsets of the compiler constant bank words discovery read.
    pub(crate) fn cb1_offsets(&self) -> &[u32] {
        match self {
            Self::Maxwell(program) => &program.cb1_offsets,
            Self::Ampere(program) => program.compiler_constant_offsets(),
        }
    }

    /// Lowers the program into functions for the stage `context` describes,
    /// in a draw whose stages make `writes`.
    pub(crate) fn assemble(
        &self,
        context: &super::InstructionContext<'_>,
        host: &crate::HostCapabilities,
        resources: &dyn crate::queries::ResourceQueries,
        writes: ConcurrentWrites,
    ) -> Result<Vec<crate::context::AssembledFunction>, ShaderError> {
        match self {
            Self::Maxwell(program) => crate::maxwell::assemble_raw_program(program, Some(context))
                .map_err(ShaderError::Assembly),
            Self::Ampere(program) => program
                .assemble(crate::ampere::Context {
                    host,
                    resources,
                    stage: crate::ampere::StageContext::Graphics { context, writes },
                })
                .map(|assembled| assembled.functions),
        }
    }
}

#[derive(Debug)]
pub(crate) struct PreparedStage {
    pub(crate) stage: Stage,
    pub(crate) program: StageProgram,
    pub(crate) linkage: StageLinkage,
    pub(crate) fixed_function: crate::FixedFunctionAttributes,
    pub(crate) geometry_max_output_vertices: u32,
    pub(crate) has_store: bool,
}

#[derive(Debug)]
pub(crate) struct PreparedProgram {
    pub(crate) stages: Vec<PreparedStage>,
    pub(crate) vertex_a: Option<StageProgram>,
    pub(crate) vertex_as_compute: bool,
    pub(crate) geometry_as_compute: bool,
    /// Whether any stage, vertex A included, writes memory.
    pub(crate) writes: ConcurrentWrites,
}

pub(crate) fn prepare_queries(
    input: &crate::queries::QueryInput<'_>,
) -> Result<PreparedProgram, ShaderError> {
    let mut stages = input
        .stages()
        .iter()
        .enumerate()
        .map(|(index, capture)| discover_stage(input, index, capture))
        .collect::<Result<Vec<_>, _>>()?;
    for index in (0..stages.len().saturating_sub(1)).rev() {
        let (current, next) = stages.split_at_mut(index + 1);
        let passthrough = |index: usize| matches!(input.stages()[index].parameters(), StageParameters::Graphics { header, .. } if header.geometry_passthrough);
        link(
            &mut current[index],
            &mut next[0],
            [passthrough(index), passthrough(index + 1)],
            input.host(),
        );
    }
    let vertex_a = input
        .vertex_a()
        .map(|a| StageProgram::discover(a, input.vertex_a.unwrap(), input.host()))
        .transpose()?;
    require_code(input, &stages, vertex_a.as_ref())?;
    for (stage, capture) in stages.iter_mut().zip(input.stages()) {
        stage.has_store = stage.program.usage().features & Usage::STORE != 0
            || (!input.host().transform_feedback
                && matches!(
                    capture.resources().transform_feedback(),
                    TransformFeedback::Enabled(_)
                )
                && stage.linkage.last_in_vertex_pipeline);
    }
    let writes = ConcurrentWrites::of(
        stages.iter().any(|stage| stage.has_store)
            || vertex_a
                .as_ref()
                .is_some_and(|a| a.usage().features & Usage::STORE != 0),
    );
    let geometry_index = stages.iter().position(|s| s.stage == Stage::Geometry);
    let geometry_as_compute = geometry_index.is_some_and(|index| {
        !input.host().geometry_shaders
            || (!input.host().vertex_store_and_atomics && stages[index].has_store)
    });
    let vertex_as_compute = stages
        .iter()
        .position(|s| s.stage == Stage::Vertex)
        .is_some_and(|index| {
            // The choice uses vertex B's stores, before vertex A is combined with it.
            (!input.host().vertex_store_and_atomics && stages[index].has_store)
                || geometry_as_compute
        });
    Ok(PreparedProgram {
        stages,
        vertex_a,
        vertex_as_compute,
        geometry_as_compute,
        writes,
    })
}

/// Discovers one stage of the group, before linking with its neighbours.
fn discover_stage(
    input: &crate::queries::QueryInput<'_>,
    index: usize,
    capture: &StageCapture,
) -> Result<PreparedStage, ShaderError> {
    let stage = capture.stage();
    let geometry_max_output_vertices = match capture.parameters() {
        StageParameters::Compute(_) => 0,
        StageParameters::Graphics { header, state } => {
            if header.geometry_passthrough {
                state.topology.vertex_count_without_adjacency()
            } else {
                header.max_output_vertices
            }
        }
    };
    let program = StageProgram::discover(capture, input.stages[index], input.host())?;
    let fixed_function = crate::FixedFunctionAttributes::new(
        program.usage().static_input_attributes,
        0,
        false,
        input.host(),
    );
    Ok(PreparedStage {
        stage,
        program,
        fixed_function,
        linkage: StageLinkage {
            last_in_vertex_pipeline: !matches!(stage, Stage::Compute | Stage::Fragment),
            ..StageLinkage::default()
        },
        geometry_max_output_vertices,
        has_store: false,
    })
}

/// Links `current` with the stage after it: the attribute map, the outputs
/// the next stage reads and the shared per-patch locations. `passthrough`
/// says whether each is a passthrough geometry stage.
fn link(
    current: &mut PreparedStage,
    next: &mut PreparedStage,
    [passthrough, next_passthrough]: [bool; 2],
    host: &crate::HostCapabilities,
) {
    if next.stage != Stage::Fragment && !(next.stage == Stage::Geometry && next_passthrough) {
        current.linkage.last_in_vertex_pipeline = false;
    }
    current.linkage.geometry_follows = next.stage == Stage::Geometry;
    let next_usage = next.program.usage();
    current.linkage.next_uses_fixed_attributes = next_usage.features & Usage::FIXED_FUNC_ATTR != 0;
    current.fixed_function = crate::FixedFunctionAttributes::new(
        current.program.usage().static_input_attributes,
        next_usage.input_attributes,
        current.linkage.next_uses_fixed_attributes,
        host,
    );
    current.linkage.next_input_components = next_usage.input_components;
    let input_locations = next_usage.input_attributes
        | super::usage::component_locations(next_usage.input_components);
    current.linkage.next_input_locations = if current.linkage.next_uses_fixed_attributes {
        input_locations | current.fixed_function.output_locations()
    } else {
        input_locations
    };
    current.linkage.next_input_per_patch = next_usage.input_per_patch.clone();
    if passthrough {
        current.linkage.passthrough_attributes =
            next_usage.input_attributes & !current.program.usage().output_attributes;
    } else {
        current.program.usage_mut().output_attributes |= next_usage.input_attributes;
        for &attribute in &next_usage.input_per_patch_order {
            let usage = current.program.usage_mut();
            if usage.output_per_patch.insert(attribute) {
                usage.output_per_patch_order.push(attribute);
            }
        }
    }
    if current.program.usage().output_per_patch.is_empty() {
        return;
    }
    let mut free = !current.program.usage().output_attributes;
    let mut locations = BTreeMap::new();
    for &attribute in &current.program.usage().output_per_patch_order {
        if free == 0 {
            break;
        }
        let location = free.trailing_zeros() as u8;
        free &= !(1 << location);
        locations.insert(attribute, location);
    }
    current.linkage.per_patch_locations = locations.clone();
    next.linkage.per_patch_locations = locations;
}

/// Requires every stage's code through its end, reporting all missing
/// ranges together.
fn require_code(
    input: &crate::queries::QueryInput<'_>,
    stages: &[PreparedStage],
    vertex_a: Option<&StageProgram>,
) -> Result<(), ShaderError> {
    let mut missing = Vec::new();
    for (queries, program) in input
        .stages
        .iter()
        .copied()
        .zip(stages.iter().map(|s| &s.program))
        .chain(input.vertex_a.zip(vertex_a))
    {
        match queries.complete_code(program.code_size()) {
            Ok(_) => {}
            Err(DiscoveryError::RequiredCodeRanges(ranges)) => missing.extend(ranges),
            Err(error) => return Err(ShaderError::Discovery(error)),
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    Err(ShaderError::Discovery(DiscoveryError::RequiredCodeRanges(
        missing,
    )))
}
