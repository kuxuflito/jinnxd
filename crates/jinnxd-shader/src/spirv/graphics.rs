use super::*;
use crate::blocks::PushedValue;
use crate::ir::Builder as IrBuilder;
use crate::stage_program::StageProgram;

mod fragment_tests;
mod returns;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct GraphicsShader {
    stage: Stage,
    words: Box<[u32]>,
    metadata: ShaderMetadata,
}
impl GraphicsShader {
    pub fn stage(&self) -> Stage {
        self.stage
    }
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub fn metadata(&self) -> &ShaderMetadata {
        &self.metadata
    }
}
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct GraphicsProgram {
    stages: Vec<GraphicsShader>,
    vertex_as_compute: Option<GraphicsShader>,
    geometry_as_compute: Option<GraphicsShader>,
    /// The task stage as a compute program ([`crate::TaskStage::Compute`]); the mesh stage in
    /// `stages` then loads its payload from memory.
    #[serde(default)]
    task_as_compute: Option<GraphicsShader>,
}
impl GraphicsProgram {
    pub fn stages(&self) -> &[GraphicsShader] {
        &self.stages
    }
    pub fn vertex_as_compute(&self) -> Option<&GraphicsShader> {
        self.vertex_as_compute.as_ref()
    }
    pub fn geometry_as_compute(&self) -> Option<&GraphicsShader> {
        self.geometry_as_compute.as_ref()
    }
    pub fn task_as_compute(&self) -> Option<&GraphicsShader> {
        self.task_as_compute.as_ref()
    }
}

/// A query-free graphics stage. Its generator owns all IR and emission inputs.
pub struct PreparedGraphicsShader {
    stage: Stage,
    metadata: ShaderMetadata,
    generation: GraphicsGeneration,
}
impl PreparedGraphicsShader {
    pub fn stage(&self) -> Stage {
        self.stage
    }
    pub fn metadata(&self) -> &ShaderMetadata {
        &self.metadata
    }
    fn generate(self) -> Result<GraphicsShader, ShaderError> {
        let words = self.generation.generate()?;
        Ok(GraphicsShader {
            stage: self.stage,
            metadata: self.metadata,
            words,
        })
    }
}
/// Prepared stage metadata remains available while generation moves to a worker.
pub struct PreparedGraphicsProgram {
    stages: Vec<PreparedGraphicsShader>,
    vertex_as_compute: Option<PreparedGraphicsShader>,
    geometry_as_compute: Option<PreparedGraphicsShader>,
    task_as_compute: Option<PreparedGraphicsShader>,
}
impl PreparedGraphicsProgram {
    pub fn stages(&self) -> &[PreparedGraphicsShader] {
        &self.stages
    }
    pub fn vertex_as_compute(&self) -> Option<&PreparedGraphicsShader> {
        self.vertex_as_compute.as_ref()
    }
    pub fn geometry_as_compute(&self) -> Option<&PreparedGraphicsShader> {
        self.geometry_as_compute.as_ref()
    }
    pub fn task_as_compute(&self) -> Option<&PreparedGraphicsShader> {
        self.task_as_compute.as_ref()
    }
    pub fn generate(self) -> Result<GraphicsProgram, ShaderError> {
        Ok(GraphicsProgram {
            stages: self
                .stages
                .into_iter()
                .map(PreparedGraphicsShader::generate)
                .collect::<Result<_, _>>()?,
            vertex_as_compute: self
                .vertex_as_compute
                .map(PreparedGraphicsShader::generate)
                .transpose()?,
            geometry_as_compute: self
                .geometry_as_compute
                .map(PreparedGraphicsShader::generate)
                .transpose()?,
            task_as_compute: self
                .task_as_compute
                .map(PreparedGraphicsShader::generate)
                .transpose()?,
        })
    }
}
impl CompiledShaderMetadata for PreparedGraphicsProgram {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        match stage {
            Stage::Vertex if self.vertex_as_compute.is_some() => self
                .vertex_as_compute()
                .map(PreparedGraphicsShader::metadata),
            Stage::Geometry if self.geometry_as_compute.is_some() => self
                .geometry_as_compute()
                .map(PreparedGraphicsShader::metadata),
            Stage::Task if self.task_as_compute.is_some() => {
                self.task_as_compute().map(PreparedGraphicsShader::metadata)
            }
            _ => self
                .stages
                .iter()
                .find(|s| s.stage == stage)
                .map(PreparedGraphicsShader::metadata),
        }
    }
}

/// Compile an immutable linked capture on the calling worker.
pub fn compile_graphics(input: &CompilationInput) -> Result<GraphicsProgram, ShaderError> {
    prepare_graphics(input)?.generate()
}
pub fn prepare_graphics(input: &CompilationInput) -> Result<PreparedGraphicsProgram, ShaderError> {
    compile_graphics_queries(&queries::QueryInput::snapshot(input))
}
pub fn prepare_graphics_view<E>(
    input: &CompilationView<'_, E>,
) -> Result<PreparedGraphicsProgram, TranslationError<E>> {
    input.translate(compile_graphics_queries)
}
fn compile_graphics_queries(
    input: &queries::QueryInput<'_>,
) -> Result<PreparedGraphicsProgram, ShaderError> {
    if !input.is_graphics_group() {
        return Err(ShaderError::Capture(CaptureError::InvalidStageGroup));
    }
    for stage in input.stages() {
        validate_state(stage, input.host())?;
    }
    let prepared = crate::stage_program::prepare_queries(input)?;
    let mut allocator = BindingAllocator::new(input.bindings());
    let mut stages = Vec::new();
    let mut vertex_as_compute = None;
    let mut geometry_as_compute = None;
    let mut task_as_compute = None;
    for (index, (stage, prepared_stage)) in input.stages().iter().zip(&prepared.stages).enumerate()
    {
        let vertex_a = if stage.stage() == Stage::Vertex {
            input.vertex_a()
        } else {
            None
        };
        if prepared_stage.program.usage().output_indexed
            && prepared_stage.linkage.next_input_components != 0
            && vertex_a.is_none()
        {
            return Err(ShaderError::UnsupportedState(
                "indexed output initialization (invalid SPIR-V)",
            ));
        }
        let mut source_usage = prepared_stage.program.usage().clone();
        if let Some(a) = prepared.vertex_a.as_ref().filter(|_| vertex_a.is_some()) {
            source_usage.features |= a.usage().features;
            source_usage.clip_distances_written |= a.usage().clip_distances_written;
        }
        let linked = if let Some(a) = vertex_a {
            Some(queries::LinkedResources {
                base: crate::maxwell::vertex::resources(a, stage).map_err(ShaderError::Capture)?,
                a: input.vertex_a.expect("vertex-A queries"),
                b: input.stages[index],
            })
        } else {
            None
        };
        let resources: &dyn queries::ResourceQueries =
            linked
                .as_ref()
                .map_or(input.stages[index] as &dyn queries::ResourceQueries, |r| {
                    if input.snapshot { &r.base } else { r }
                });
        let context = InstructionContext::with_resources(stage, input.host(), resources)
            .with_fixed_function(&prepared_stage.fixed_function)
            .with_buffers(input.options().buffers);
        let feedback_emulated = !input.host().transform_feedback
            && matches!(
                resources.transform_feedback(),
                TransformFeedback::Enabled(_)
            );
        let mut registry =
            ResourceRegistry::new(stage.stage(), feedback_emulated, prepared.vertex_as_compute)
                .with_buffers(crate::blocks::StageBuffers::of(input.options()));
        if feedback_emulated {
            super::super::transform_feedback::reserve(&mut registry);
        }
        // Ampere programs register their resources when the graph passes
        // resolve them, as Ampere compute programs do.
        if let StageProgram::Maxwell(program) = &prepared_stage.program {
            crate::maxwell::vertex::reserve_resources(
                program,
                &context,
                resources,
                input.host(),
                input.options().pool_handles,
                &mut registry,
                &mut allocator,
            )?;
        }
        let mut functions =
            prepared_stage
                .program
                .assemble(&context, input.host(), resources, prepared.writes)?;
        let mut queries_constant_buffer_use = context.queried_constant_buffer_use();
        if prepared.vertex_as_compute && vertex_a.is_none() {
            let memory = registry.register_local_memory(stage, prepared_stage.program.usage());
            crate::maxwell::vertex::set_local_memory(&mut functions, memory);
        }
        let mut transforms_position = false;
        for (index, function) in functions.iter_mut().enumerate() {
            let io = stage_io(
                &mut function.graph,
                stage,
                prepared_stage,
                input.host(),
                &mut registry,
                index == 0,
                vertex_a.is_none(),
            )?;
            function.warnings.extend(io.warnings);
            transforms_position |= io.transforms_position;
        }
        // The position transform converts depth when the draw's depth mode
        // asks for it and the host cannot clip in the guest's depth range.
        let depth_clip_emulation = !input.host().depth_clip_control
            && (stage.stage() == Stage::Mesh || transforms_position);
        let layer_location = (!input.host().layer_vertex_tessellation
            && stage.stage() != Stage::Geometry
            && prepared_stage.program.usage().features & super::super::Usage::RT_LAYER != 0)
            .then(|| {
                prepared_stage
                    .fixed_function
                    .layer_location(true)
                    .ok_or(ShaderError::UnsupportedState("layer varying allocation"))
            })
            .transpose()?;
        let layer_output = layer_location.filter(|&location| {
            let mut used = false;
            for function in &mut functions {
                used |= remap_layer(&mut function.graph, location);
            }
            used
        });
        if layer_output.is_some() && stage.stage() == Stage::Vertex && prepared.vertex_as_compute {
            // The remapped Layer output would stay in the compute call graph, which makes the
            // module invalid SPIR-V.
            return Err(ShaderError::UnsupportedState(
                "vertex compute Layer emulation (invalid SPIR-V)",
            ));
        }
        // Without a guest geometry stage, a generated one writes the layer.
        let layer_geometry = layer_output.filter(|_| {
            prepared_stage.linkage.last_in_vertex_pipeline
                && !input
                    .stages()
                    .iter()
                    .any(|stage| stage.stage() == Stage::Geometry)
        });
        if let Some(a) = vertex_a {
            let program_a = prepared
                .vertex_a
                .as_ref()
                .expect("captured vertex A was discovered");
            let fixed_a = super::super::FixedFunctionAttributes::new(
                program_a.usage().static_input_attributes,
                0,
                false,
                input.host(),
            );
            let context_a = InstructionContext::with_resources(a, input.host(), resources)
                .with_fixed_function(&fixed_a)
                .with_buffers(input.options().buffers);
            if let StageProgram::Maxwell(program_a) = program_a {
                crate::maxwell::vertex::reserve_resources(
                    program_a,
                    &context_a,
                    resources,
                    input.host(),
                    input.options().pool_handles,
                    &mut registry,
                    &mut allocator,
                )?;
            }
            let b_memory = registry.register_local_memory(stage, prepared_stage.program.usage());
            let a_memory = registry.register_local_memory(a, program_a.usage());
            crate::maxwell::vertex::set_local_memory(&mut functions, b_memory);
            let mut a_functions =
                program_a.assemble(&context_a, input.host(), resources, prepared.writes)?;
            if !input.host().layer_vertex_tessellation {
                for function in &mut a_functions {
                    // Vertex A has no next-stage attribute allocation.
                    if let Some(location) = fixed_a.layer_location(true) {
                        remap_layer(&mut function.graph, location);
                    }
                }
            }
            crate::maxwell::vertex::set_local_memory(&mut a_functions, a_memory);
            functions = crate::maxwell::vertex::combine(a_functions, functions)
                .map_err(ShaderError::Graph)?;
            queries_constant_buffer_use |= context_a.queried_constant_buffer_use();
        }
        let assembled = finalize_program(functions).map_err(ShaderError::Assembly)?;
        let mut definitions =
            GraphicsDefinitions::capture(stage, input.host(), input.options().address_translation);
        definitions.input_indexed = prepared_stage.program.usage().input_indexed;
        definitions.centroid_inputs = prepared_stage.program.usage().centroid_inputs;
        if stage.stage() == Stage::Fragment {
            definitions.per_primitive_inputs = per_primitive_inputs(input)?;
            // Indexed inputs are declared as one array, which cannot be
            // per primitive at some locations only.
            if definitions.input_indexed && definitions.per_primitive_inputs != 0 {
                return Err(ShaderError::UnsupportedState(
                    "indexed fragment inputs with per-primitive inputs",
                ));
            }
        }
        definitions.output_indexed = prepared_stage.program.usage().output_indexed;
        // The subgroup usage is recorded when instructions are discovered, so a
        // SHFL or VOTE counts even if optimization later removes it.
        definitions.require_full_quads = stage.stage() == Stage::Fragment
            && input.host().quad_control
            && prepared_stage.program.usage().features & super::super::Usage::SUBGROUP != 0;
        definitions.float_model = prepared_stage.program.usage().float_model(stage.isa());
        let mut header = definitions.header.clone();
        header.max_output_vertices = prepared_stage.geometry_max_output_vertices;
        definitions.header = &header;
        let vertex_compute =
            (prepared.vertex_as_compute && stage.stage() == Stage::Vertex).then(|| {
                vtg::VertexCompute::new(
                    prepared_stage.program.usage(),
                    definitions.state,
                    input.host(),
                    &mut registry,
                )
            });
        let geometry_compute = (prepared.geometry_as_compute && stage.stage() == Stage::Geometry)
            .then(|| {
                let vertex_usage = prepared.stages[0].program.usage();
                let mut usage = prepared_stage.program.usage().clone();
                if header.geometry_passthrough {
                    usage.output_attributes |= vertex_usage.output_attributes;
                    usage.clip_distances_written |= vertex_usage.clip_distances_written;
                    usage.features |= vertex_usage.features;
                }
                vtg::GeometryCompute::new(&usage, vertex_usage, definitions, &mut registry)
            });
        let function_count = assembled.functions.len();
        let mut graphs = Vec::with_capacity(function_count);
        let mut helpers = HelperFunctionManager::new(
            function_count,
            stage.stage(),
            crate::ampere::FragmentMovement::Shuffle,
        );
        let mut warnings = Vec::new();
        let mut uses_draw_parameters = false;
        let writes_rate = source_usage.features & Usage::SHADING_RATE_INDEX != 0;
        let mut constant_rate = None;
        let declared =
            texture::declared_shapes(assembled.functions.iter().map(|function| &function.graph));
        for (index, function) in assembled.functions.into_iter().enumerate() {
            warnings.extend(function.warnings);
            let mut graph =
                ssa::rename(function.graph, &BTreeMap::new()).map_err(ShaderError::Graph)?;
            super::super::optimizer::prepare(&mut graph);
            if writes_rate {
                let rate = take_shading_rate_stores(&mut graph);
                if index == 0 && stage.stage() == Stage::Vertex {
                    constant_rate = rate.constant;
                } else if rate.written && rate.constant != constant_rate {
                    constant_rate = None;
                }
            }
            if stage.stage() == Stage::Vertex {
                uses_draw_parameters |= super::super::draw_parameters::uses(&graph.graph);
                if definitions.state.constant_buffer_draw_parameters {
                    returns::draw_parameters(&mut graph)?;
                }
            }
            warnings.extend(
                legalize_global_memory(
                    &mut graph,
                    &mut registry,
                    &mut allocator,
                    resources,
                    input.host(),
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
                resources,
                input.host(),
                input.options().pool_handles,
                &declared,
            )?);
            if stage.stage() == Stage::Fragment {
                super::super::hoisted_derivatives::run(&mut graph, input.host())?;
                super::super::optimizer::fragment_coord(&mut graph);
            }
            super::super::optimizer::normalize(&mut graph);
            graphs.push(graph);
        }
        {
            registry
                .register_graph_constant_buffers(&mut allocator, &graphs)
                .map_err(ShaderError::Resource)?;
        }
        let reads_draw_parameter_words = graphs
            .iter()
            .any(super::super::draw_parameters::uses_buffer);
        if definitions.state.indirect_draw_parameters
            && stage.stage() != Stage::Fragment
            && reads_draw_parameter_words
        {
            registry
                .indirect_draw_parameters(&allocator)
                .map_err(ShaderError::Resource)?;
        }
        let vertex_inputs = (input.options().analyze_vertex_inputs
            && stage.stage() == Stage::Vertex
            && vertex_compute.is_none())
        .then(|| super::super::input_usage::analyze(&graphs, input.host().shader_float64));
        texture::assign_scales(&mut graphs, &registry, stage.stage())?;
        let mut program = helpers.finish(graphs, assembled.registers, input.host())?;
        definitions.early_fragment_tests = stage.stage() == Stage::Fragment
            && fragment_tests::before_shading(
                definitions,
                prepared_stage.program.usage(),
                program.graphs(),
            );
        if let Some(compute) = vertex_compute {
            for (index, function) in program
                .functions
                .iter_mut()
                .take(function_count)
                .enumerate()
            {
                compute.transform(&mut function.graph, definitions.state, index == 0)?;
            }
            let mut compute_header = header.clone();
            compute_header.stage = Stage::Compute;
            let compute_definitions = GraphicsDefinitions {
                header: &compute_header,
                feedback: &TransformFeedback::Disabled,
                input_indexed: false,
                centroid_inputs: 0,
                output_indexed: false,
                ..definitions
            };
            let mut shader = prepare_graphics_shader(
                compute_definitions,
                &StageLinkage::default(),
                program,
                registry,
                None,
                warnings,
            )?;
            shader.metadata.graphics_transform = Some(GraphicsTransform {
                original_stage: Stage::Vertex,
                // The input map starts with every user location.
                input_words_per_invocation: 4 + 1 + 32 * 4,
                output_words_per_invocation: compute.output.len() as u32,
            });
            shader.metadata.uses_draw_parameters = uses_draw_parameters;
            shader.metadata.reads_draw_parameter_words = reads_draw_parameter_words;
            let vertex_attributes = vertex_read_attributes(
                Stage::Vertex,
                &source_usage,
                prepared.vertex_a.as_ref().map(|a| a.usage()),
            );
            source_info(
                &mut shader,
                &source_usage,
                constant_rate,
                definitions.header.fragment_output_map,
                queries_constant_buffer_use,
                vertex_attributes,
                depth_clip_emulation,
            );
            vertex_as_compute = Some(shader);
            if !prepared.geometry_as_compute {
                stages.push(generate_compute_vertex(
                    definitions,
                    &compute.output,
                    true,
                    &prepared_stage.linkage,
                )?);
            }
        } else if let Some(compute) = geometry_compute {
            for (index, function) in program
                .functions
                .iter_mut()
                .take(function_count)
                .enumerate()
            {
                compute.transform(&mut function.graph, index == 0)?;
            }
            let mut compute_header = header.clone();
            compute_header.stage = Stage::Compute;
            let compute_definitions = GraphicsDefinitions {
                header: &compute_header,
                feedback: &TransformFeedback::Disabled,
                input_indexed: false,
                centroid_inputs: 0,
                output_indexed: false,
                ..definitions
            };
            let mut shader = prepare_graphics_shader(
                compute_definitions,
                &StageLinkage::default(),
                program,
                registry,
                None,
                warnings,
            )?;
            shader.metadata.graphics_transform = Some(GraphicsTransform {
                original_stage: Stage::Geometry,
                input_words_per_invocation: compute.input.len() as u32,
                output_words_per_invocation: compute.output.len() as u32,
            });
            shader.metadata.reads_draw_parameter_words = reads_draw_parameter_words;
            source_info(
                &mut shader,
                &source_usage,
                constant_rate,
                definitions.header.fragment_output_map,
                queries_constant_buffer_use,
                0,
                depth_clip_emulation,
            );
            geometry_as_compute = Some(shader);
            stages.push(generate_compute_vertex(
                definitions,
                &compute.output,
                false,
                &prepared_stage.linkage,
            )?);
        } else {
            let mut mesh = mesh_layout(stage, input)?;
            if let (Some(layout), Some(limits)) = (&mut mesh, input.host().mesh.as_ref())
                && stage.stage() == Stage::Mesh
                && !converts_mesh_depth(definitions.state, input.host())
            {
                layout.store_attributes_directly(
                    program
                        .functions
                        .iter_mut()
                        .map(|function| &mut function.graph),
                    limits,
                )?;
            }
            let stored_payload_words = mesh
                .as_ref()
                .filter(|layout| {
                    stage.stage() == Stage::Task
                        && layout.payload == crate::mesh::TaskPayload::Stored
                })
                .map(|layout| layout.payload_words);
            let mut linkage = prepared_stage.linkage.clone();
            linkage.geometry_follows |= layer_geometry.is_some();
            let mut shader = prepare_graphics_shader(
                definitions,
                &linkage,
                program,
                registry,
                vertex_inputs,
                warnings,
            )?;
            shader.generation.mesh = mesh;
            shader.metadata.uses_draw_parameters = uses_draw_parameters;
            shader.metadata.reads_draw_parameter_words = reads_draw_parameter_words;
            let vertex_attributes = vertex_read_attributes(
                stage.stage(),
                &source_usage,
                prepared.vertex_a.as_ref().map(|a| a.usage()),
            );
            source_info(
                &mut shader,
                &source_usage,
                constant_rate,
                definitions.header.fragment_output_map,
                queries_constant_buffer_use,
                vertex_attributes,
                depth_clip_emulation,
            );
            match stored_payload_words {
                Some(words) => {
                    shader.metadata.task_payload_words = words;
                    task_as_compute = Some(shader);
                }
                None => stages.push(shader),
            }
        }
        if let Some(layer_location) = layer_geometry {
            stages.push(generate_layer_geometry(
                definitions,
                layer_location,
                prepared_stage.program.usage().output_attributes | (1 << layer_location),
            )?);
        }
    }
    if let crate::blocks::BufferForm::Blocks(heaps) = input.options().buffers {
        size_heaps_and_metadata(
            heaps,
            stages
                .iter_mut()
                .chain(&mut vertex_as_compute)
                .chain(&mut geometry_as_compute)
                .chain(&mut task_as_compute),
        )?;
    }
    for stage in stages.iter_mut().chain(&mut task_as_compute) {
        stage.metadata.binding_warnings = allocator.warnings().to_vec();
        if let Some(source) = prepared
            .stages
            .iter()
            .find(|source| source.stage == stage.stage)
        {
            stage.metadata.source_code_bytes = source.program.code_size();
            stage.metadata.source_cb1_bytes = source.program.cb1_data_size();
            stage.metadata.source_cb1_words = source.program.cb1_offsets().to_vec();
            if stage.stage == Stage::Vertex
                && let Some(a) = &prepared.vertex_a
            {
                stage
                    .metadata
                    .source_cb1_words
                    .extend(a.cb1_offsets().iter().copied());
                stage.metadata.source_cb1_words.sort_unstable();
                stage.metadata.source_cb1_words.dedup();
            }
            if stage.stage == Stage::Vertex {
                stage.metadata.source_cb1_bytes = stage
                    .metadata
                    .source_cb1_bytes
                    .max(prepared.vertex_a.as_ref().map_or(0, |a| a.cb1_data_size()));
            }
            if stage.stage == Stage::Vertex {
                stage.metadata.vertex_a_code_bytes = prepared
                    .vertex_a
                    .as_ref()
                    .map_or(0, |source| source.code_size());
            }
        }
    }
    if let Some(shader) = &mut vertex_as_compute {
        shader.metadata.binding_warnings = allocator.warnings().to_vec();
        shader.metadata.source_code_bytes = prepared
            .stages
            .iter()
            .find(|source| source.stage == Stage::Vertex)
            .map_or(0, |source| source.program.code_size());
        shader.metadata.source_cb1_bytes = prepared
            .stages
            .iter()
            .find(|source| source.stage == Stage::Vertex)
            .map_or(0, |source| source.program.cb1_data_size());
        shader.metadata.source_cb1_words = prepared
            .stages
            .iter()
            .find(|s| s.stage == Stage::Vertex)
            .map_or_else(Vec::new, |s| s.program.cb1_offsets().to_vec());
        if let Some(a) = &prepared.vertex_a {
            shader
                .metadata
                .source_cb1_words
                .extend(a.cb1_offsets().iter().copied());
            shader.metadata.source_cb1_words.sort_unstable();
            shader.metadata.source_cb1_words.dedup();
        }
        shader.metadata.source_cb1_bytes = shader
            .metadata
            .source_cb1_bytes
            .max(prepared.vertex_a.as_ref().map_or(0, |a| a.cb1_data_size()));
        shader.metadata.vertex_a_code_bytes = prepared
            .vertex_a
            .as_ref()
            .map_or(0, |source| source.code_size());
    }
    if let Some(shader) = &mut geometry_as_compute {
        shader.metadata.source_cb1_words = prepared
            .stages
            .iter()
            .find(|s| s.stage == Stage::Geometry)
            .map_or_else(Vec::new, |s| s.program.cb1_offsets().to_vec());
        shader.metadata.binding_warnings = allocator.warnings().to_vec();
        shader.metadata.source_code_bytes = prepared
            .stages
            .iter()
            .find(|source| source.stage == Stage::Geometry)
            .map_or(0, |source| source.program.code_size());
        shader.metadata.source_cb1_bytes = prepared
            .stages
            .iter()
            .find(|source| source.stage == Stage::Geometry)
            .map_or(0, |source| source.program.cb1_data_size());
    }
    Ok(PreparedGraphicsProgram {
        stages,
        vertex_as_compute,
        geometry_as_compute,
        task_as_compute,
    })
}

/// Sizes the pool heaps of the prepared stages `shaders` of a program for what the whole
/// program's layout declares, and gives the stages' metadata those lengths.
fn size_heaps_and_metadata<'a>(
    heaps: crate::blocks::PoolHeaps,
    shaders: impl Iterator<Item = &'a mut PreparedGraphicsShader>,
) -> Result<(), ShaderError> {
    let mut shaders: Vec<_> = shaders.collect();
    let mut registries: Vec<_> = shaders
        .iter_mut()
        .map(|shader| &mut shader.generation.registry)
        .collect();
    heaps.size_heaps(&mut registries)?;
    for shader in shaders {
        let registry = &shader.generation.registry;
        shader.metadata.textures = registry.texture_descriptors(true);
        shader.metadata.images = registry.image_descriptors(true);
    }
    Ok(())
}

impl CompilationInput {
    /// Whether the stages form a graphics group that translation accepts: a
    /// vertex pipeline, which starts with its vertex stage and has both
    /// tessellation stages or neither, or a mesh pipeline, which is an
    /// optional task stage, its mesh stage and an optional fragment stage,
    /// each translated with the mesh state.
    pub fn is_graphics_group(&self) -> bool {
        let stages = self.stages();
        let has = |wanted| stages.iter().any(|stage| stage.stage() == wanted);
        let mesh = |stage: &StageCapture| matches!(stage.parameters(), StageParameters::Graphics { state, .. } if state.mesh.is_some());
        let kinds: Vec<Stage> = stages.iter().map(|stage| stage.stage()).collect();
        match kinds.as_slice() {
            [Stage::Vertex, ..] => {
                !has(Stage::Compute)
                    && !has(Stage::Task)
                    && !has(Stage::Mesh)
                    && has(Stage::TessellationControl) == has(Stage::TessellationEvaluation)
            }
            [Stage::Task, Stage::Mesh, rest @ ..] | [Stage::Mesh, rest @ ..] => {
                self.vertex_a().is_none()
                    && stages.iter().all(mesh)
                    && rest.iter().all(|&stage| stage == Stage::Fragment)
            }
            _ => false,
        }
    }
}

/// The generic locations the fragment stage of `input` reads per primitive:
/// those of the vectors its mesh stage's pass-through header enables.
fn per_primitive_inputs(input: &CompilationInput) -> Result<u32, ShaderError> {
    let headers = input
        .stages()
        .iter()
        .find_map(|stage| match stage.parameters() {
            StageParameters::Graphics { header, .. } => Some((
                stage.raw_graphics_header()?,
                header.primitive_header.as_ref()?,
            )),
            StageParameters::Compute(_) => None,
        });
    headers.map_or(Ok(0), |(header, primitive_header)| {
        crate::mesh::fragment_per_primitive_locations(header, primitive_header)
    })
}

/// The layout a task or mesh stage of `input` is translated with.
fn mesh_layout(
    stage: &StageCapture,
    input: &CompilationInput,
) -> Result<Option<crate::mesh::MeshLayout>, ShaderError> {
    if !matches!(stage.stage(), Stage::Task | Stage::Mesh) {
        return Ok(None);
    }
    let task_stage = input.options().task_stage;
    // The stored payloads' address is in the pushed block.
    if task_stage == crate::TaskStage::Compute
        && !matches!(
            input.options().buffers,
            crate::blocks::BufferForm::Blocks(_)
        )
    {
        return Err(ShaderError::UnsupportedState(
            "task programs run as compute outside the block form",
        ));
    }
    let StageParameters::Graphics { header, state } = stage.parameters() else {
        unreachable!();
    };
    let mesh = state
        .mesh
        .as_ref()
        .expect("a mesh pipeline stage has the mesh state");
    let program = match stage.stage() {
        Stage::Task => crate::mesh::MeshProgram::Task,
        _ => crate::mesh::MeshProgram::Mesh {
            header: stage.raw_graphics_header().expect("graphics stage header"),
            primitive_header: header.primitive_header.as_ref(),
            task: input
                .stages()
                .iter()
                .any(|stage| stage.stage() == Stage::Task),
        },
    };
    crate::mesh::MeshLayout::new(mesh, &program, input.host().mesh.as_ref(), task_stage).map(Some)
}

/// Whether a mesh program maps its positions' depth from the guest's
/// [-1, 1] range, which needs each position's w when its z is written.
fn converts_mesh_depth(state: &GraphicsState, host: &HostCapabilities) -> bool {
    state.depth_mode && !host.depth_clip_control
}

fn primitive_width(topology: u8) -> u32 {
    match topology {
        6 => 2,
        7 => 3,
        _ => 1,
    }
}

struct ShadingRateStores {
    written: bool,
    constant: Option<u8>,
}

/// A vertex invocation sets a fixed palette if its entry block sets it and
/// every other store agrees. Other control flow uses the shared palette.
fn take_shading_rate_stores(graph: &mut SsaGraph) -> ShadingRateStores {
    let mut written = false;
    let mut constant = None;
    for (index, block) in graph.graph.blocks.iter_mut().enumerate() {
        block.operations.retain(|op| {
            if op.opcode != Opcode::StoreShadingRateIndex {
                return true;
            }
            let value = match op.sources[0] {
                Value::Constant(index @ 0..16) => Some(index as u8),
                _ => None,
            };
            if !written && index == 0 {
                constant = value;
            } else if value != constant {
                constant = None;
            }
            written = true;
            false
        });
    }
    ShadingRateStores { written, constant }
}

fn stage_read_attributes(usage: &super::super::Usage) -> u32 {
    if usage.input_indexed {
        u32::MAX
    } else {
        usage.input_attributes
    }
}

fn vertex_read_attributes(
    stage: Stage,
    usage: &super::super::Usage,
    vertex_a: Option<&super::super::Usage>,
) -> u32 {
    if stage != Stage::Vertex {
        return 0;
    }
    stage_read_attributes(usage) | vertex_a.map_or(0, stage_read_attributes)
}

fn source_info(
    shader: &mut PreparedGraphicsShader,
    usage: &super::super::Usage,
    constant_rate: Option<u8>,
    output_map: u32,
    queries_constant_buffer_use: bool,
    read_vertex_attributes: u32,
    uses_depth_clip_emulation: bool,
) {
    use super::super::Usage;
    shader.metadata.queries_constant_buffer_use = queries_constant_buffer_use;
    shader.metadata.read_vertex_attributes = read_vertex_attributes;
    shader.metadata.uses_instance_id = usage.features & Usage::INSTANCE_ID != 0;
    shader.metadata.uses_primitive_id = usage.uses_primitive_id;
    shader.metadata.uses_depth_clip_emulation = uses_depth_clip_emulation;
    shader.metadata.uses_topology_constant = usage.features & Usage::TOPOLOGY_CONSTANT != 0;
    shader.metadata.clip_distances_written = usage.clip_distances_written;
    shader.metadata.constant_shading_rate_index = constant_rate;
    shader.metadata.writes_shading_rate_index = usage.features & Usage::SHADING_RATE_INDEX != 0;
    shader.metadata.writes_viewport_index =
        usage.features & (Usage::VIEWPORT_INDEX | Usage::VIEWPORT_MASK) != 0;
    shader.metadata.uses_rt_layer = usage.features & Usage::RT_LAYER != 0;
    shader.metadata.uses_frag_coord = usage.features & Usage::FRAG_COORD_XY != 0;
    shader.metadata.fragment_output_map = output_map;
}

fn prepare_graphics_shader(
    definitions: GraphicsDefinitions<'_>,
    linkage: &StageLinkage,
    program: ShaderIrProgram,
    registry: ResourceRegistry,
    vertex_inputs: Option<VertexInputUsage>,
    warnings: Vec<String>,
) -> Result<PreparedGraphicsShader, ShaderError> {
    let GraphicsDefinitions {
        header,
        state,
        host,
        ..
    } = definitions;
    registry.check_buffer_form()?;
    validate::validate(
        &program.functions,
        &registry,
        header.local_memory_bytes,
        0,
        host,
        Some(definitions),
    )?;
    let (metadata, interfaces, support, feedback_enabled) = {
        let graphs = program.graphs();
        let interfaces =
            interfaces::InterfacePlan::new(graphs.clone(), Some(definitions), Some(linkage))?;
        let support =
            texture::uses_support(graphs.clone()) || registry.reads_indirect_draw_parameters();
        let io = interfaces.io;
        let graphics_execution = match definitions.stage() {
            Stage::Geometry => Some(GraphicsExecution::Geometry {
                input: state.topology,
                output: match header.output_topology {
                    1 => GeometryOutputTopology::Points,
                    6 => GeometryOutputTopology::LineStrip,
                    7 => GeometryOutputTopology::TriangleStrip,
                    _ => unreachable!(),
                },
                invocations: header.threads_per_input_primitive,
                max_output_vertices: header.max_output_vertices,
                io,
            }),
            Stage::TessellationControl => Some(GraphicsExecution::TessellationControl {
                output_vertices: header.threads_per_input_primitive,
                io,
            }),
            Stage::TessellationEvaluation => Some(GraphicsExecution::TessellationEvaluation {
                tessellation: state.tessellation,
                io,
            }),
            _ => None,
        };
        let fragment_interlock = host.fragment_shader_interlock
            && graphs
                .clone()
                .flat_map(|g| &g.graph.blocks)
                .flat_map(|b| &b.operations)
                .any(|op| matches!(op.opcode, Opcode::InterlockBegin | Opcode::InterlockEnd));
        let feedback_enabled = linkage.last_in_vertex_pipeline
            && definitions
                .feedback
                .native_layout(host.transform_feedback)
                .is_some();
        let metadata = ShaderMetadata {
            source_code_bytes: 0,
            source_cb1_bytes: 0,
            source_cb1_words: vec![],
            vertex_a_code_bytes: 0,
            generated_resources: registry.generated_resources().to_vec(),
            graphics_transform: None,
            task_payload_words: 0,
            vertex_inputs,
            read_vertex_attributes: 0,
            fragment_interlock,
            early_fragment_tests: definitions.early_fragment_tests,
            uses_draw_parameters: false,
            reads_draw_parameter_words: false,
            reads_group_counts: false,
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
            geometry_vertices_per_primitive: primitive_width(header.output_topology),
            geometry_max_output_vertices: header.max_output_vertices,
            threads_per_input_primitive: header.threads_per_input_primitive,
            subgroup: subgroup_requirements(
                graphs.clone(),
                host.subgroup_size,
                host.subgroup_uniform_address,
            ),
            sampled_image_samplers: sampled_image_samplers(graphs.clone()),
            uses_float64: uses_float64(&program, host),
            dual_source_blend: interfaces.dual_source_blend,
            graphics_execution,
            transform_feedback: feedback_enabled.then_some(interfaces.feedback.clone()),
            support_buffer: support.then_some(SUPPORT_BUFFER_BINDING),
            global_addresses: device_address::GlobalAddressUse::of(graphs.clone()),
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
            warnings,
            binding_warnings: Vec::new(),
            local_memory_bytes: header.local_memory_bytes,
            shared_memory_bytes: 0,
        };
        (metadata, interfaces, support, feedback_enabled)
    };
    Ok(PreparedGraphicsShader {
        stage: definitions.stage(),
        metadata,
        generation: GraphicsGeneration {
            header: header.clone(),
            state: state.clone(),
            host: *host,
            feedback: definitions.feedback.clone(),
            linkage: linkage.clone(),
            input_indexed: definitions.input_indexed,
            output_indexed: definitions.output_indexed,
            centroid_inputs: definitions.centroid_inputs,
            per_primitive_inputs: definitions.per_primitive_inputs,
            require_full_quads: definitions.require_full_quads,
            early_fragment_tests: definitions.early_fragment_tests,
            float_model: definitions.float_model,
            address_translation: definitions.address_translation,
            program,
            registry,
            interfaces,
            support,
            feedback_enabled,
            mesh: None,
        },
    })
}
struct GraphicsGeneration {
    header: GraphicsHeader,
    state: GraphicsState,
    host: HostCapabilities,
    feedback: TransformFeedback,
    linkage: StageLinkage,
    input_indexed: bool,
    output_indexed: bool,
    centroid_inputs: u32,
    per_primitive_inputs: u32,
    require_full_quads: bool,
    early_fragment_tests: bool,
    float_model: crate::stage_program::FloatModel,
    address_translation: crate::AddressTranslation,
    program: ShaderIrProgram,
    registry: ResourceRegistry,
    interfaces: interfaces::InterfacePlan,
    support: bool,
    feedback_enabled: bool,
    mesh: Option<crate::mesh::MeshLayout>,
}
impl GraphicsGeneration {
    fn generate(self) -> Result<Box<[u32]>, ShaderError> {
        let Self {
            header,
            state,
            host,
            feedback,
            linkage,
            input_indexed,
            output_indexed,
            centroid_inputs,
            per_primitive_inputs,
            require_full_quads,
            early_fragment_tests,
            float_model,
            address_translation,
            program,
            registry,
            interfaces,
            support,
            feedback_enabled,
            mesh,
        } = self;
        let stage = header.stage;
        let definitions = GraphicsDefinitions {
            header: &header,
            state: &state,
            host: &host,
            feedback: &feedback,
            input_indexed,
            output_indexed,
            centroid_inputs,
            per_primitive_inputs,
            require_full_quads,
            early_fragment_tests,
            float_model,
            address_translation,
        };
        let functions = program.structure(
            &host,
            super::exited_invocations::Workgroup {
                stage,
                invocations: mesh.as_ref().map(|layout| layout.threads),
            },
        )?;
        let mut e = Emitter::new(
            &program.functions,
            &host,
            float_model,
            registry.buffers(),
            address_translation,
        );
        e.stage = stage;
        e.declare_resources(
            &registry,
            memory::MemorySizes {
                local_bytes: header.local_memory_bytes,
                ..Default::default()
            },
        );
        // SPV_EXT_mesh_shader, which mesh stages and per-primitive fragment
        // inputs use, requires SPIR-V 1.4.
        let mesh_shading = mesh.is_some() || per_primitive_inputs != 0;
        if mesh_shading {
            e.b.set_version(1, 4);
        }
        let task_as_compute = mesh
            .as_ref()
            .is_some_and(|layout| layout.payload == crate::mesh::TaskPayload::Stored)
            && stage == Stage::Task;
        if let Some(layout) = mesh {
            let convert_depth = converts_mesh_depth(&state, &host);
            e.declare_mesh(mesh::MeshModule::new(layout, convert_depth));
        }
        e.declare_images(&registry, support);
        e.declare_interfaces(
            program.graphs(),
            Some(definitions),
            Some(&linkage),
            &interfaces,
        );
        e.declare_payload_slot();
        interlock::declare(
            &mut e.b,
            e.function_ids[0],
            program.graphs(),
            e.fragment_interlock,
        );
        if feedback_enabled {
            e.b.capability(spv::Capability::TransformFeedback);
            e.b.execution_mode(e.function_ids[0], spv::ExecutionMode::Xfb, []);
        }
        for (index, function) in functions.into_iter().enumerate() {
            e.function(index, function);
        }
        e.b.entry_point(
            match definitions.stage() {
                Stage::Vertex => spv::ExecutionModel::Vertex,
                Stage::TessellationControl => spv::ExecutionModel::TessellationControl,
                Stage::TessellationEvaluation => spv::ExecutionModel::TessellationEvaluation,
                Stage::Geometry => spv::ExecutionModel::Geometry,
                Stage::Fragment => spv::ExecutionModel::Fragment,
                Stage::Compute => spv::ExecutionModel::GLCompute,
                Stage::Task if task_as_compute => spv::ExecutionModel::GLCompute,
                Stage::Task => spv::ExecutionModel::TaskEXT,
                Stage::Mesh => spv::ExecutionModel::MeshEXT,
            },
            e.function_ids[0],
            "main",
            &e.interfaces,
        );
        graphics_execution_modes(&mut e, definitions);
        if mesh_shading {
            e.list_global_interfaces();
        }

        Ok(e.assemble())
    }
}

fn graphics_execution_modes(e: &mut Emitter, definitions: GraphicsDefinitions<'_>) {
    let GraphicsDefinitions { header, state, .. } = definitions;
    match definitions.stage() {
        Stage::Compute => {
            e.b.execution_mode(
                e.function_ids[0],
                spv::ExecutionMode::LocalSize,
                [32, 32, 1],
            );
        }
        Stage::TessellationControl => {
            e.b.capability(spv::Capability::Tessellation);
            e.b.execution_mode(
                e.function_ids[0],
                spv::ExecutionMode::OutputVertices,
                [header.threads_per_input_primitive],
            );
        }
        Stage::TessellationEvaluation => {
            e.b.capability(spv::Capability::Tessellation);
            for mode in [
                match state.tessellation.patch {
                    TessellationPatch::Isolines => spv::ExecutionMode::Isolines,
                    TessellationPatch::Triangles => spv::ExecutionMode::Triangles,
                    TessellationPatch::Quads => spv::ExecutionMode::Quads,
                },
                match state.tessellation.spacing {
                    TessellationSpacing::Equal => spv::ExecutionMode::SpacingEqual,
                    TessellationSpacing::FractionalEven => {
                        spv::ExecutionMode::SpacingFractionalEven
                    }
                    TessellationSpacing::FractionalOdd => spv::ExecutionMode::SpacingFractionalOdd,
                },
                if state.tessellation.counter_clockwise {
                    spv::ExecutionMode::VertexOrderCcw
                } else {
                    spv::ExecutionMode::VertexOrderCw
                },
            ] {
                e.b.execution_mode(e.function_ids[0], mode, []);
            }
            if state.tessellation.point_mode {
                e.b.execution_mode(e.function_ids[0], spv::ExecutionMode::PointMode, []);
            }
        }
        Stage::Task | Stage::Mesh => {
            use crate::mesh::MeshTopology;
            let layout = e.mesh.as_ref().expect("declared mesh module").layout();
            let (threads, vertices, primitives, topology) = (
                layout.threads,
                layout.max_vertices,
                layout.max_primitives,
                layout.topology,
            );
            let entry = e.function_ids[0];
            e.b.execution_mode(entry, spv::ExecutionMode::LocalSize, [threads, 1, 1]);
            if definitions.stage() == Stage::Mesh {
                e.b.execution_mode(entry, spv::ExecutionMode::OutputVertices, [vertices]);
                e.b.execution_mode(entry, spv::ExecutionMode::OutputPrimitivesEXT, [primitives]);
                let output = match topology {
                    MeshTopology::Points => spv::ExecutionMode::OutputPoints,
                    MeshTopology::Triangles => spv::ExecutionMode::OutputTrianglesEXT,
                };
                e.b.execution_mode(entry, output, []);
            }
        }
        Stage::Geometry => {
            e.b.capability(spv::Capability::Geometry);
            e.b.execution_mode(
                e.function_ids[0],
                match state.topology {
                    InputTopology::Points => spv::ExecutionMode::InputPoints,
                    InputTopology::Lines => spv::ExecutionMode::InputLines,
                    InputTopology::LinesAdjacency => spv::ExecutionMode::InputLinesAdjacency,
                    InputTopology::Triangles => spv::ExecutionMode::Triangles,
                    InputTopology::TrianglesAdjacency => {
                        spv::ExecutionMode::InputTrianglesAdjacency
                    }
                },
                [],
            );
            e.b.execution_mode(
                e.function_ids[0],
                spv::ExecutionMode::Invocations,
                [header.threads_per_input_primitive],
            );
            e.b.execution_mode(
                e.function_ids[0],
                match header.output_topology {
                    1 => spv::ExecutionMode::OutputPoints,
                    6 => spv::ExecutionMode::OutputLineStrip,
                    7 => spv::ExecutionMode::OutputTriangleStrip,
                    _ => unreachable!(),
                },
                [],
            );
            e.b.execution_mode(
                e.function_ids[0],
                spv::ExecutionMode::OutputVertices,
                [header.max_output_vertices],
            );
        }
        _ => {}
    }
    if definitions.stage() == Stage::Fragment {
        e.b.execution_mode(e.function_ids[0], spv::ExecutionMode::OriginUpperLeft, []);
        if header.fragment_depth {
            e.b.execution_mode(e.function_ids[0], spv::ExecutionMode::DepthReplacing, []);
        }
        if state.early_z_force || definitions.early_fragment_tests {
            e.b.execution_mode(
                e.function_ids[0],
                spv::ExecutionMode::EarlyFragmentTests,
                [],
            );
        }
        if definitions.require_full_quads {
            e.b.capability(spv::Capability::QuadControlKHR);
            e.b.extension("SPV_KHR_quad_control");
            e.b.execution_mode(
                e.function_ids[0],
                spv::ExecutionMode::RequireFullQuadsKHR,
                [],
            );
        }
    }
    e.emit_float_modes();
}

fn generate_compute_vertex(
    previous: GraphicsDefinitions<'_>,
    output: &[(Attribute, u8)],
    instanced: bool,
    guest: &StageLinkage,
) -> Result<PreparedGraphicsShader, ShaderError> {
    let mut header = previous.header.clone();
    header.stage = Stage::Vertex;
    header.local_memory_bytes = 0;
    let definitions = GraphicsDefinitions {
        header: &header,
        input_indexed: false,
        centroid_inputs: 0,
        output_indexed: false,
        ..previous
    };
    let feedback_emulated = !previous.host.transform_feedback
        && matches!(previous.feedback, TransformFeedback::Enabled(_));
    let mut registry = ResourceRegistry::new(Stage::Vertex, feedback_emulated, true);
    let output_binding = registry.generated_resource(GeneratedResourceRole::VertexOutput, false);
    let mut builder = IrBuilder::with_next_local(0);
    let mut vertex = builder.emit(
        Opcode::LoadInput {
            builtin: spv::BuiltIn::VertexIndex,
            component: 0,
        },
        [],
    );
    if instanced {
        registry.generated_resource(GeneratedResourceRole::VertexInfo, false);
        let count = vtg::info(&mut builder, 0);
        let instance = builder.emit(
            Opcode::LoadInput {
                builtin: spv::BuiltIn::InstanceIndex,
                component: 0,
            },
            [],
        );
        let instance = builder.binary(Opcode::Multiply, instance, count);
        vertex = builder.binary(Opcode::Add, instance, vertex);
    }
    let base = builder.binary(
        Opcode::Multiply,
        vertex,
        Value::Constant(output.len() as u32),
    );
    for (offset, &(attribute, component)) in output.iter().enumerate() {
        let offset = builder.binary(Opcode::Add, base, Value::Constant(offset as u32));
        let value = builder.emit(
            Opcode::LoadStorage {
                binding: output_binding.binding,
                volatility: crate::ir::Volatility::Plain,
            },
            [offset],
        );
        builder.effect(
            Opcode::StoreAttribute {
                attribute,
                component,
            },
            [value],
        );
    }
    let graph = ssa::rename(
        cfg::ControlFlowGraph {
            blocks: vec![cfg::Block {
                operations: builder.operations,
                terminator: Terminator::Return,
            }],
        },
        &BTreeMap::new(),
    )
    .map_err(ShaderError::Graph)?;
    // The proxy places stream output copies as the guest stage would: none
    // when a geometry stage follows, and away from the locations the next
    // stage reads.
    let linkage = StageLinkage {
        last_in_vertex_pipeline: true,
        geometry_follows: guest.geometry_follows,
        next_input_locations: guest.next_input_locations,
        ..Default::default()
    };
    let mut shader = prepare_graphics_shader(
        definitions,
        &linkage,
        ShaderIrProgram::single(graph),
        registry,
        None,
        Vec::new(),
    )?;
    // The proxy is a new vertex shader: it clears the geometry execution counts but keeps the
    // guest stage's output topology for primitive width.
    shader.metadata.geometry_max_output_vertices = 0;
    shader.metadata.threads_per_input_primitive = 0;
    Ok(shader)
}

fn remap_layer(graph: &mut cfg::ControlFlowGraph, location: u8) -> bool {
    let mut used = false;
    for operation in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.operations)
    {
        match &mut operation.opcode {
            Opcode::StoreAttribute {
                attribute,
                component,
            }
            | Opcode::LoadAttribute {
                attribute,
                component,
                output: true,
            } if *attribute == Attribute::BuiltIn(spv::BuiltIn::Layer) => {
                *attribute = Attribute::User(location);
                *component = 1;
                used = true;
            }
            _ => {}
        }
    }
    used
}

fn generate_layer_geometry(
    previous: GraphicsDefinitions<'_>,
    layer_location: u8,
    attributes: u32,
) -> Result<PreparedGraphicsShader, ShaderError> {
    let mut header = previous.header.clone();
    header.stage = Stage::Geometry;
    header.threads_per_input_primitive = 1;
    header.geometry_passthrough = false;
    header.local_memory_bytes = 0;
    header.max_output_vertices = previous.state.topology.vertex_count_without_adjacency();
    header.output_topology = match previous.state.topology {
        InputTopology::Points => 1,
        InputTopology::Lines | InputTopology::LinesAdjacency => 6,
        _ => 7,
    };
    let definitions = GraphicsDefinitions {
        header: &header,
        feedback: &TransformFeedback::Disabled,
        input_indexed: false,
        centroid_inputs: 0,
        output_indexed: false,
        ..previous
    };
    let mut builder = IrBuilder::with_next_local(0);
    for vertex in 0..header.max_output_vertices {
        for location in (0..32).filter(|location| attributes & (1 << location) != 0) {
            for component in 0..4 {
                let value = builder.emit(
                    Opcode::LoadVertexAttribute {
                        attribute: Attribute::User(location),
                        component,
                        output: false,
                    },
                    [Value::Constant(vertex)],
                );
                let (attribute, component) = if location == layer_location && component == 1 {
                    (Attribute::BuiltIn(spv::BuiltIn::Layer), 0)
                } else {
                    (Attribute::User(location), component)
                };
                builder.effect(
                    Opcode::StoreAttribute {
                        attribute,
                        component,
                    },
                    [value],
                );
            }
        }
        for component in 0..4 {
            let value = builder.emit(
                Opcode::LoadVertexAttribute {
                    attribute: Attribute::BuiltIn(spv::BuiltIn::Position),
                    component,
                    output: false,
                },
                [Value::Constant(vertex)],
            );
            builder.effect(
                Opcode::StoreAttribute {
                    attribute: Attribute::BuiltIn(spv::BuiltIn::Position),
                    component,
                },
                [value],
            );
        }
        builder.effect(Opcode::EmitVertex, []);
    }
    builder.effect(Opcode::EndPrimitive, []);
    let graph = cfg::ControlFlowGraph {
        blocks: vec![cfg::Block {
            operations: builder.operations,
            terminator: Terminator::Return,
        }],
    };
    let graph = ssa::rename(graph, &BTreeMap::new()).map_err(ShaderError::Graph)?;
    let mut shader = prepare_graphics_shader(
        definitions,
        &StageLinkage::default(),
        ShaderIrProgram::single(graph),
        ResourceRegistry::new(Stage::Geometry, false, false),
        None,
        Vec::new(),
    )?;
    shader.metadata.uses_rt_layer = true;
    shader.metadata.geometry_vertices_per_primitive =
        primitive_width(previous.header.output_topology);
    Ok(shader)
}

fn validate_state(stage: &StageCapture, host: &HostCapabilities) -> Result<(), ShaderError> {
    let StageParameters::Graphics { header, state } = stage.parameters() else {
        return Err(ShaderError::UnsupportedStage(stage.stage()));
    };
    let unsupported = if header.geometry_passthrough && host.geometry_shader_passthrough {
        Some("NV geometry passthrough (invalid SPIR-V)")
    } else if (header.stage == Stage::TessellationControl
        && !(1..=32).contains(&header.threads_per_input_primitive))
        || (header.stage == Stage::Geometry
            && (header.threads_per_input_primitive == 0
                || (!header.geometry_passthrough && header.max_output_vertices == 0)
                || !matches!(header.output_topology, 1 | 6 | 7)))
    {
        Some("graphics stage execution modes")
    } else if header.stage == Stage::Fragment && !state.origin_upper_left {
        Some("Vulkan fragment coordinate origin (invalid SPIR-V)")
    } else if header.stage == Stage::Fragment
        && (0..8).any(|target| {
            header.writes_color_target(target) && state.fragment_output_types[target] & 0x3f > 2
        })
    {
        Some("fragment output conversion")
    } else if header.stage == Stage::Vertex
        && state
            .attribute_types
            .iter()
            .any(|ty| ty & 7 > 4 && ty & 8 == 0)
    {
        Some("vertex attribute conversion")
    } else {
        None
    };
    if let Some(state) = unsupported {
        Err(ShaderError::UnsupportedState(state))
    } else {
        interfaces::feedback_layout(stage, host)?;
        Ok(())
    }
}

/// What `stage_io` added to one function of a stage.
#[derive(Default)]
struct StageIo {
    warnings: Vec<String>,
    /// Whether a position transform was inserted, which is where the guest's
    /// depth mode is applied.
    transforms_position: bool,
}

fn stage_io(
    graph: &mut cfg::ControlFlowGraph,
    stage: &StageCapture,
    prepared: &super::super::PreparedStage,
    host: &HostCapabilities,
    registry: &mut ResourceRegistry,
    main: bool,
    initialize_outputs: bool,
) -> Result<StageIo, ShaderError> {
    let linkage = &prepared.linkage;
    let StageParameters::Graphics { header, state } = stage.parameters() else {
        unreachable!();
    };
    if matches!(header.stage, Stage::Task | Stage::Mesh) {
        if main {
            converge_returns(graph);
        }
        return Ok(StageIo::default());
    }
    let next = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .flat_map(|op| &op.destinations)
        .filter_map(|value| {
            if let Value::Local(local) = value {
                Some(local + 1)
            } else {
                None
            }
        })
        .max()
        .unwrap_or(0);
    let mut b = IrBuilder::with_next_local(next);
    let pushed = registry.buffers() != crate::blocks::StageBuffers::Descriptors;
    if main && state.sets_point_size(header.stage) {
        let point_size = if pushed {
            b.emit(Opcode::LoadPushed(PushedValue::PointSize), [])
        } else {
            Value::Constant(state.point_size_bits)
        };
        b.effect(
            Opcode::StoreAttribute {
                attribute: Attribute::BuiltIn(spv::BuiltIn::PointSize),
                component: 0,
            },
            [point_size],
        );
    }
    if header.stage == Stage::Vertex && main && initialize_outputs {
        for component in 0..4 {
            b.effect(
                Opcode::StoreAttribute {
                    attribute: Attribute::BuiltIn(spv::BuiltIn::Position),
                    component,
                },
                [Value::Constant(if component == 3 {
                    1f32.to_bits()
                } else {
                    0
                })],
            );
        }
        if prepared.program.usage().clip_distances_written != 0 {
            for component in 0..8 {
                b.effect(
                    Opcode::StoreAttribute {
                        attribute: Attribute::BuiltIn(spv::BuiltIn::ClipDistance),
                        component,
                    },
                    [Value::Constant(0)],
                );
            }
        }
    }
    if header.stage != Stage::Fragment && main && initialize_outputs {
        if linkage.next_uses_fixed_attributes {
            for location in prepared.fixed_function.initialized_outputs() {
                for component in 0..4 {
                    store_output(
                        &mut b,
                        header.stage,
                        Attribute::User(location),
                        component,
                        Value::Constant(if component == 3 { 1f32.to_bits() } else { 0 }),
                    );
                }
            }
        }
        for component in 0..128 {
            if linkage.next_input_components & (1u128 << component) != 0 {
                store_output(
                    &mut b,
                    header.stage,
                    Attribute::User(component / 4),
                    component & 3,
                    Value::Constant(if component & 3 == 3 {
                        1f32.to_bits()
                    } else {
                        0
                    }),
                );
            }
        }
        for &location in &linkage.next_input_per_patch {
            for component in 0..4 {
                b.effect(
                    Opcode::StoreAttribute {
                        attribute: Attribute::PatchUser(location),
                        component,
                    },
                    [Value::Constant(if component == 3 {
                        1f32.to_bits()
                    } else {
                        0
                    })],
                );
            }
        }
    }
    let mut initial = std::mem::take(&mut b.operations);
    initial.append(&mut graph.blocks[0].operations);
    graph.blocks[0].operations = initial;
    if !main && header.stage != Stage::Geometry {
        return Ok(StageIo {
            warnings: b.warnings,
            transforms_position: false,
        });
    }
    if header.stage == Stage::Fragment {
        returns::fragment(graph, &mut b, (header, state, pushed), host);
        return Ok(StageIo {
            warnings: b.warnings,
            transforms_position: false,
        });
    }
    let mut transforms_position = false;
    for block in &mut graph.blocks {
        if header.stage == Stage::Geometry && linkage.last_in_vertex_pipeline {
            let operations = std::mem::take(&mut block.operations);
            for operation in operations {
                if operation.opcode == Opcode::EmitVertex {
                    transform_position(&mut b, state, host);
                    transforms_position = true;
                }
                b.operations.push(operation);
            }
            block.operations = std::mem::take(&mut b.operations);
        }
        if block.terminator != Terminator::Return {
            continue;
        }
        if header.stage == Stage::Geometry && header.geometry_passthrough && main {
            geometry_passthrough(&mut b, state.topology, linkage.passthrough_attributes);
        } else if linkage.last_in_vertex_pipeline
            && matches!(header.stage, Stage::Vertex | Stage::TessellationEvaluation)
        {
            if header.stage == Stage::Vertex && !host.transform_feedback {
                super::super::transform_feedback::append(
                    &mut b,
                    stage.resources().transform_feedback(),
                    host,
                    registry,
                )?;
            }
            transform_position(&mut b, state, host);
            transforms_position = true;
        }
        block.operations.append(&mut b.operations);
    }
    Ok(StageIo {
        warnings: b.warnings,
        transforms_position,
    })
}

/// Every return of a task or mesh entry function jumps to one final return,
/// which every invocation reaches: the mesh epilogue emitted there
/// synchronizes the workgroup before writing its outputs.
fn converge_returns(graph: &mut cfg::ControlFlowGraph) {
    let end = graph.blocks.len();
    for block in &mut graph.blocks {
        if block.terminator == Terminator::Return {
            block.terminator = Terminator::Jump(end);
        }
    }
    graph.blocks.push(cfg::Block {
        operations: Vec::new(),
        terminator: Terminator::Return,
    });
}

fn geometry_passthrough(b: &mut IrBuilder, topology: InputTopology, attributes: u32) {
    let (start, end, step) = match topology {
        InputTopology::LinesAdjacency => (1, 3, 1),
        InputTopology::TrianglesAdjacency => (0, 6, 2),
        _ => (0, topology.vertex_count_without_adjacency(), 1),
    };
    for vertex in (start..end).step_by(step) {
        for attribute in std::iter::once(Attribute::BuiltIn(spv::BuiltIn::Position)).chain(
            (0..32)
                .filter(|location| attributes & (1 << location) != 0)
                .map(Attribute::User),
        ) {
            for component in 0..4 {
                let value = b.emit(
                    Opcode::LoadVertexAttribute {
                        attribute,
                        component,
                        output: false,
                    },
                    [Value::Constant(vertex)],
                );
                b.effect(
                    Opcode::StoreAttribute {
                        attribute,
                        component,
                    },
                    [value],
                );
            }
        }
        // The preceding stage has already transformed these positions.
        b.effect(Opcode::EmitVertex, []);
    }
    b.effect(Opcode::EndPrimitive, []);
}

fn store_output(
    b: &mut IrBuilder,
    stage: Stage,
    attribute: Attribute,
    component: u8,
    value: Value,
) {
    if stage == Stage::TessellationControl {
        let invocation = b.emit(
            Opcode::LoadInput {
                builtin: spv::BuiltIn::InvocationId,
                component: 0,
            },
            [],
        );
        b.effect(
            Opcode::StoreVertexAttribute {
                attribute,
                component,
            },
            [invocation, value],
        );
    } else {
        b.effect(
            Opcode::StoreAttribute {
                attribute,
                component,
            },
            [value],
        );
    }
}

fn transform_position(b: &mut IrBuilder, state: &GraphicsState, host: &HostCapabilities) {
    let position = Attribute::BuiltIn(spv::BuiltIn::Position);
    if state.viewport_transform_disabled {
        for component in 0..2 {
            let value = b.emit(
                Opcode::LoadAttribute {
                    attribute: position,
                    component,
                    output: true,
                },
                [],
            );
            let scale = b.emit(
                Opcode::LoadSupport,
                [Value::Constant(36 + u32::from(component))],
            );
            let value = b.emit(
                Opcode::FusedMultiplyAddF32,
                [value, scale, Value::Constant((-1f32).to_bits())],
            );
            b.effect(
                Opcode::StoreAttribute {
                    attribute: position,
                    component,
                },
                [value],
            );
        }
    } else if state.viewport_swizzle != 0 {
        let values: Vec<_> = (0..4)
            .map(|component| {
                b.emit(
                    Opcode::LoadAttribute {
                        attribute: position,
                        component,
                        output: true,
                    },
                    [],
                )
            })
            .collect();
        for component in 0..4 {
            let select = (state.viewport_swizzle >> (component * 3)) & 7;
            let mut value = values[(select >> 1) as usize];
            if select & 1 != 0 {
                value = b.unary(Opcode::NegateF32, value);
            }
            b.effect(
                Opcode::StoreAttribute {
                    attribute: position,
                    component,
                },
                [value],
            );
        }
    }
    if state.depth_mode && !host.depth_clip_control {
        let z = b.emit(
            Opcode::LoadAttribute {
                attribute: position,
                component: 2,
                output: true,
            },
            [],
        );
        let w = b.emit(
            Opcode::LoadAttribute {
                attribute: position,
                component: 3,
                output: true,
            },
            [],
        );
        let half = Value::Constant(0.5f32.to_bits());
        let half_w = b.binary(Opcode::MultiplyF32, w, half);
        let z = b.emit(Opcode::FusedMultiplyAddF32, [z, half, half_w]);
        b.effect(
            Opcode::StoreAttribute {
                attribute: position,
                component: 2,
            },
            [z],
        );
    }
}
