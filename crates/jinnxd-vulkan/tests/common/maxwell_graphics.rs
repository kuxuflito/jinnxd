use jinnxd_shader::spirv;
use jinnxd_shader::{
    AlphaTest, BindingLimits, BindingPolicy, CompilationInput, CompileOptions, GraphicsState,
    HostCapabilities, InputTopology, ResourceCapture, Stage, StageCapture, Tessellation,
    TessellationPatch, TessellationSpacing, TextureKey, TextureState, TransformFeedback,
    TransformFeedbackBuffer,
};

pub const EXIT: u64 = 0xe300_0000_0007_000f;

pub fn state() -> GraphicsState {
    GraphicsState {
        early_z_force: false,
        topology: InputTopology::Triangles,
        tessellation: Tessellation::default(),
        alpha_to_coverage: false,
        alpha_to_coverage_dither: false,
        viewport_transform_disabled: false,
        depth_mode: false,
        program_point_size: false,
        point_size_bits: 1f32.to_bits(),
        alpha_test: AlphaTest::Always,
        alpha_test_reference_bits: 0,
        attribute_types: [0; 32],
        constant_buffer_draw_parameters: false,
        indirect_draw_parameters: false,
        fragment_output_types: [0; 8],
        dual_source_blend: false,
        y_negate: false,
        origin_upper_left: true,
        halve_primitive_id: false,
        viewport_swizzle: 0,
        mesh: None,
    }
}
pub fn policy() -> BindingPolicy {
    BindingPolicy {
        constant_buffers: BindingLimits {
            set: 0,
            per_stage: 18,
        },
        storage_buffers: BindingLimits {
            set: 1,
            per_stage: 16,
        },
        textures: BindingLimits {
            set: 2,
            per_stage: 32,
        },
        images: BindingLimits {
            set: 3,
            per_stage: 8,
        },
        extra_set_base: 4,
        extra_sets: 4,
    }
}
pub fn stage(
    stage: Stage,
    code: &[u64],
    state: GraphicsState,
    output_map: u32,
    interpolation: u8,
) -> StageCapture {
    let resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        TransformFeedback::Disabled,
    )
    .unwrap();
    stage_with_resources(stage, code, state, output_map, interpolation, resources)
}
pub fn stage_with_resources(
    stage: Stage,
    code: &[u64],
    state: GraphicsState,
    output_map: u32,
    interpolation: u8,
    resources: ResourceCapture,
) -> StageCapture {
    let mut words = vec![0; 10];
    words[0] = match stage {
        Stage::Vertex => 1 << 10,
        Stage::Fragment => 5 << 10,
        _ => panic!("unsupported test stage"),
    };
    words[3] = u64::from(interpolation);
    words[9] = u64::from(output_map);
    words.push(0);
    for &word in code {
        if words.len() % 4 == 2 {
            words.push(0);
        }
        words.push(word);
    }
    StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Maxwell,
        &words,
        &[],
        state,
        resources,
    )
    .unwrap()
}
pub fn group(
    host: HostCapabilities,
    vertex: StageCapture,
    fragment: StageCapture,
) -> CompilationInput {
    CompilationInput::graphics(
        vec![vertex, fragment],
        None,
        host,
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap()
}
pub fn minimal(host: HostCapabilities) -> CompilationInput {
    group(
        host,
        stage(Stage::Vertex, &[EXIT], state(), 0, 0),
        stage(Stage::Fragment, &[EXIT], state(), 0, 0),
    )
}
pub fn mov(register: u8, bits: u32) -> u64 {
    0x0100_0000_0007_f000 | u64::from(register) | (u64::from(bits) << 20)
}
pub fn capture(host: HostCapabilities) -> CompilationInput {
    // Four-component ALD input location 0, followed by AST Position.
    let vertex = stage(
        Stage::Vertex,
        &[0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, EXIT],
        state(),
        0,
        0,
    );
    let fragment = stage(
        Stage::Fragment,
        &[
            mov(0, 1f32.to_bits()),
            mov(1, 0),
            mov(2, 0),
            mov(3, 1f32.to_bits()),
            EXIT,
        ],
        state(),
        15,
        0,
    );
    group(host, vertex, fragment)
}

pub fn recorded(input: &serde_json::Value, host: HostCapabilities) -> CompilationInput {
    recorded_with_textures(input, host, &[])
}

pub fn recorded_with_textures(
    input: &serde_json::Value,
    host: HostCapabilities,
    textures: &[(TextureKey, TextureState)],
) -> CompilationInput {
    recorded_with_state(input, host, textures, |_| {})
}

/// The recorded input with `edit` applied to the graphics state of every stage.
pub fn recorded_with_state(
    input: &serde_json::Value,
    mut host: HostCapabilities,
    textures: &[(TextureKey, TextureState)],
    edit: impl FnOnce(&mut GraphicsState),
) -> CompilationInput {
    if let Some(value) = input["subgroup_size"].as_u64() {
        host.subgroup_size = value.try_into().unwrap();
    }
    if let Some(value) = input["non_constant_texture_offset"].as_bool() {
        host.non_constant_texture_offset = value;
    }
    if let Some(value) = input["gather_bias_precision"].as_u64() {
        host.gather_bias_precision = value.try_into().unwrap();
    }
    if let Some(value) = input["texture_gather_offsets"].as_bool() {
        host.texture_gather_offsets = value;
    }
    let flag = |name: &str| input[name].as_bool().unwrap_or(false);
    host.vertex_store_and_atomics &= !flag("vertex_as_compute");
    host.geometry_shaders &= !flag("geometry_as_compute");
    host.layer_vertex_tessellation &= !flag("layer_geometry");
    if let Some(value) = input["depth_remap"].as_bool() {
        host.depth_clip_control = !value;
    }
    if let Some(value) = input["scaled_vertex_fallback"].as_bool() {
        host.scaled_vertex_formats = !value;
    }
    if let Some(value) = input["fragment_interlock"].as_bool() {
        host.fragment_shader_interlock = value;
    }
    if let Some(value) = input["quad_divergent_implicit_lod"].as_bool() {
        host.quad_divergent_implicit_lod = value;
    }
    if let Some(value) = input["shader_float64"].as_bool() {
        host.shader_float64 = value;
    }
    let mut captured_state = state();
    captured_state.depth_mode = flag("depth_mode");
    captured_state.alpha_to_coverage = flag("alpha_to_coverage");
    captured_state.alpha_to_coverage_dither = flag("alpha_to_coverage_dither");
    captured_state.viewport_transform_disabled = flag("viewport_transform_disabled");
    captured_state.constant_buffer_draw_parameters = flag("constant_buffer_draw_parameters");
    captured_state.dual_source_blend = flag("dual_source_blend");
    captured_state.y_negate = flag("y_negate");
    captured_state.origin_upper_left = input["origin_upper_left"].as_bool().unwrap_or(true);
    captured_state.alpha_test_reference_bits =
        input["alpha_test_reference_bits"].as_u64().unwrap_or(0) as u32;
    captured_state.alpha_test = match input["alpha_test"].as_u64().unwrap_or(8) {
        1 => AlphaTest::Never,
        2 => AlphaTest::Less,
        3 => AlphaTest::Equal,
        4 => AlphaTest::LessOrEqual,
        5 => AlphaTest::Greater,
        6 => AlphaTest::NotEqual,
        7 => AlphaTest::GreaterOrEqual,
        8 => AlphaTest::Always,
        _ => panic!("invalid captured alpha test"),
    };
    host.bgra_formats &= !flag("bgra_fallback");
    captured_state.viewport_swizzle = input["viewport_swizzle"].as_u64().unwrap_or(0) as u32;
    captured_state.topology = match input["topology"].as_u64().unwrap_or(3) {
        0 => InputTopology::Points,
        1 => InputTopology::Lines,
        2 => InputTopology::LinesAdjacency,
        3 => InputTopology::Triangles,
        4 => InputTopology::TrianglesAdjacency,
        _ => panic!("invalid captured topology"),
    };
    captured_state.tessellation.patch = match input["tessellation_patch"].as_u64().unwrap_or(1) {
        0 => TessellationPatch::Isolines,
        1 => TessellationPatch::Triangles,
        2 => TessellationPatch::Quads,
        _ => panic!("invalid captured tessellation patch"),
    };
    captured_state.tessellation.spacing = match input["tessellation_spacing"].as_u64().unwrap_or(0)
    {
        0 => TessellationSpacing::Equal,
        1 => TessellationSpacing::FractionalEven,
        2 => TessellationSpacing::FractionalOdd,
        _ => panic!("invalid captured tessellation spacing"),
    };
    captured_state.tessellation.counter_clockwise = flag("tessellation_clockwise");
    captured_state.halve_primitive_id = flag("halve_primitive_id");
    if input["geometry_passthrough_host"].is_boolean() {
        host.geometry_shader_passthrough = flag("geometry_passthrough_host");
    }
    for (name, destination) in [
        (
            "attribute_types",
            captured_state.attribute_types.as_mut_slice(),
        ),
        (
            "fragment_output_types",
            captured_state.fragment_output_types.as_mut_slice(),
        ),
    ] {
        if let Some(types) = input[name].as_array() {
            for (destination, value) in destination.iter_mut().zip(types) {
                *destination = value.as_u64().unwrap() as u8;
            }
        }
    }
    edit(&mut captured_state);
    let feedback =
        input["transform_feedback"]
            .as_array()
            .map_or(TransformFeedback::Disabled, |buffers| {
                TransformFeedback::Enabled(std::array::from_fn(|index| {
                    let Some(buffer) = buffers.get(index) else {
                        return TransformFeedbackBuffer::capture(&[], 0);
                    };
                    let locations: Vec<_> = buffer["locations"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|value| value.as_u64().unwrap() as u8)
                        .collect();
                    TransformFeedbackBuffer::capture(
                        &locations,
                        buffer["stride"].as_u64().unwrap() as u32,
                    )
                }))
            });
    let cb1: Vec<_> = input["cb1"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|value| value.as_u64().unwrap() as u8)
        .collect();
    let capture = |name: &str| {
        let words: Vec<_> = input[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
            .collect();
        StageCapture::graphics(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &cb1,
            captured_state.clone(),
            ResourceCapture::capture(
                1,
                false,
                &[Some(65_536); 18],
                0,
                0,
                textures,
                feedback.clone(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    CompilationInput::graphics(
        [
            "vertex_words",
            "tessellation_control_words",
            "tessellation_evaluation_words",
            "geometry_words",
            "fragment_words",
        ]
        .into_iter()
        .filter(|name| input[*name].is_array())
        .map(capture)
        .collect(),
        input["vertex_a_words"]
            .is_array()
            .then(|| capture("vertex_a_words")),
        host,
        policy(),
        CompileOptions {
            analyze_vertex_inputs: flag("analyze_vertex_inputs"),
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap()
}

pub fn feedback_declarations(words: &[u32]) -> Vec<spirv::TransformFeedbackDeclaration> {
    use rspirv::{
        dr::Operand,
        spirv::{Decoration, Op},
    };
    use std::collections::BTreeMap;
    let module = rspirv::dr::load_words(words).unwrap();
    let definitions: BTreeMap<_, _> = module
        .types_global_values
        .iter()
        .filter_map(|instruction| instruction.result_id.map(|id| (id, instruction)))
        .collect();
    fn size(id: u32, definitions: &BTreeMap<u32, &rspirv::dr::Instruction>) -> u32 {
        let instruction = definitions[&id];
        match (instruction.class.opcode, instruction.operands.as_slice()) {
            (Op::TypeFloat, [Operand::LiteralBit32(bits)])
            | (Op::TypeInt, [Operand::LiteralBit32(bits), _]) => bits / 8,
            (Op::TypeVector, [Operand::IdRef(element), Operand::LiteralBit32(count)]) => {
                size(*element, definitions) * count
            }
            (Op::TypeArray, [Operand::IdRef(element), Operand::IdRef(count)]) => {
                let count = match definitions[count].operands[0] {
                    Operand::LiteralBit32(count) => count,
                    ref other => panic!("unsupported feedback array length: {other:?}"),
                };
                size(*element, definitions) * count
            }
            _ => panic!("unsupported feedback witness type: {instruction:?}"),
        }
    }
    let mut decorations = BTreeMap::<(u32, Option<u32>), BTreeMap<Decoration, u32>>::new();
    for instruction in &module.annotations {
        let (key, kind, value) = match instruction.operands.as_slice() {
            [
                Operand::IdRef(id),
                Operand::Decoration(kind),
                Operand::LiteralBit32(value),
            ] => ((*id, None), *kind, *value),
            [
                Operand::IdRef(id),
                Operand::LiteralBit32(member),
                Operand::Decoration(kind),
                Operand::LiteralBit32(value),
            ] => ((*id, Some(*member)), *kind, *value),
            _ => continue,
        };
        decorations.entry(key).or_default().insert(kind, value);
    }
    let mut emitted = BTreeMap::<u32, spirv::TransformFeedbackDeclaration>::new();
    for ((id, member), decorations) in decorations {
        let Some(&buffer) = decorations.get(&Decoration::XfbBuffer) else {
            continue;
        };
        let stride = decorations[&Decoration::XfbStride];
        let offset = decorations[&Decoration::Offset];
        let ty = if let Some(member) = member {
            match definitions[&id].operands[member as usize] {
                Operand::IdRef(ty) => ty,
                ref other => panic!("{other:?}"),
            }
        } else {
            let pointer = definitions[&id].result_type.unwrap();
            match definitions[&pointer].operands[1] {
                Operand::IdRef(ty) => ty,
                ref other => panic!("{other:?}"),
            }
        };
        let data_size = offset + size(ty, &definitions);
        emitted
            .entry(buffer)
            .and_modify(|declaration| {
                assert_eq!(declaration.stride, stride);
                declaration.data_size = declaration.data_size.max(data_size);
            })
            .or_insert(spirv::TransformFeedbackDeclaration {
                buffer,
                stride,
                data_size,
            });
    }
    emitted.into_values().collect()
}
