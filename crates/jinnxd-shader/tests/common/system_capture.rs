use jinnxd_shader::{
    AlphaTest, ComputeState, GraphicsState, HostCapabilities, InputTopology, MeshLimits,
    ResourceCapture, Stage, StageCapture, Tessellation, TransformFeedback,
};

pub fn recorded_stage(value: &str) -> Stage {
    match value {
        "Compute" => Stage::Compute,
        "Vertex" => Stage::Vertex,
        "TessellationControl" => Stage::TessellationControl,
        "TessellationEvaluation" => Stage::TessellationEvaluation,
        "Geometry" => Stage::Geometry,
        "Fragment" => Stage::Fragment,
        other => panic!("uncaptured stage {other}"),
    }
}

pub fn recorded_topology(value: &str) -> InputTopology {
    match value {
        "Points" => InputTopology::Points,
        "Lines" => InputTopology::Lines,
        "LinesAdjacency" => InputTopology::LinesAdjacency,
        "Triangles" => InputTopology::Triangles,
        "TrianglesAdjacency" => InputTopology::TrianglesAdjacency,
        other => panic!("uncaptured topology {other}"),
    }
}

pub fn read(lane: u32, builtin: rspirv::spirv::BuiltIn, component: u8) -> u32 {
    use rspirv::spirv::BuiltIn::*;
    match builtin {
        SubgroupLocalInvocationId => lane,
        LocalInvocationId => [3, 4, 5][usize::from(component)],
        WorkgroupId => [0x8000_0000, u32::MAX, 7][usize::from(component)],
        InvocationId => 0x8000_0001,
        PatchVertices => 13,
        HelperInvocation => u32::MAX,
        SubgroupEqMask | SubgroupLtMask | SubgroupLeMask | SubgroupGtMask | SubgroupGeMask => {
            [0x1111_1111, 0x2222_2222, 0x4444_4444, 0x8888_8888][usize::from(component)]
        }
        other => panic!("uncaptured input {other:?}"),
    }
}

pub fn host(subgroup_size: u32) -> HostCapabilities {
    HostCapabilities {
        gather_bias_precision: 0,
        reduced_precision: false,
        front_facing_bug: false,
        vector_indexing_bug: false,
        storage_buffer_offset_alignment: 16,
        subgroup_size,
        compute_warp_subgroups: false,
        exact_half_conversion: false,
        shared_rounding_mode: false,
        mixed_dot_product: false,
        max_compute_shared_memory: 48 * 1024,
        bgra_formats: true,
        fragment_shader_interlock: true,
        fragment_shader_ordering_intel: false,
        geometry_shaders: true,
        geometry_shader_passthrough: true,
        image_load_formatted: true,
        layer_vertex_tessellation: true,
        non_constant_texture_offset: true,
        scaled_vertex_formats: true,
        separate_samplers: true,
        shader_ballot: true,
        quad_control: false,
        quad_divergent_implicit_lod: true,
        unorm_output_rounding: true,
        nan_coordinates: jinnxd_shader::NanCoordinates::Unknown,
        shader_float64: true,
        shader_non_uniform_indexing: true,
        snorm_buffer_texture_formats: true,
        texture_gather_offsets: true,
        texture_gather_offset_range: [-8, 7],
        texture_shadow_lod: true,
        transform_feedback: true,
        viewport_index_vertex_tessellation: true,
        viewport_mask: true,
        depth_clip_control: true,
        vertex_store_and_atomics: true,
        device_addresses: false,
        // The minimums `VK_EXT_mesh_shader` guarantees.
        mesh: Some(MeshLimits {
            output_vertices: 256,
            output_primitives: 256,
            task_payload_bytes: 16384,
            mesh_shared_bytes: 28672,
            mesh_payload_and_shared_bytes: 28672,
            mesh_workgroups: 65535,
            output_memory_bytes: 32768,
            vertex_granularity: 32,
            primitive_granularity: 32,
            output_components: 128,
        }),
        fragment_shading_rate: false,
        float32_denorm_flush: false,
        float32_denorm_preserve: false,
        float32_signed_zero_inf_nan_preserve: false,
        subgroup_uniform_address: false,
        subgroup_clustered: false,
        dont_inline_address_translations: false,
        linear_compute_lanes: false,
        ballots_include_inactive_lanes: false,
        words_from_stage_blocks: false,
    }
}

pub fn stage(stage: Stage, topology: InputTopology, code: &[u64]) -> StageCapture {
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
    stage_with_resources(stage, topology, code, resources)
}

pub fn stage_with_resources(
    stage: Stage,
    topology: InputTopology,
    code: &[u64],
    resources: ResourceCapture,
) -> StageCapture {
    stage_parameters(stage, topology, code, resources, 0, 0, None)
}

/// A geometry stage running `code`, with one thread per input triangle and
/// a triangle strip of up to three vertices out; a passthrough stage when
/// `passthrough` is set.
pub fn geometry(code: &[u64], resources: ResourceCapture, passthrough: bool) -> StageCapture {
    stage_parameters(
        Stage::Geometry,
        InputTopology::Triangles,
        code,
        resources,
        0,
        0,
        Some(passthrough),
    )
}

pub fn stage_with_memory(
    stage: Stage,
    topology: InputTopology,
    code: &[u64],
    local: u32,
    shared: u32,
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
    stage_parameters(stage, topology, code, resources, local, shared, None)
}

fn stage_parameters(
    stage: Stage,
    topology: InputTopology,
    code: &[u64],
    resources: ResourceCapture,
    local: u32,
    shared: u32,
    geometry: Option<bool>,
) -> StageCapture {
    if stage == Stage::Compute {
        return StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            code,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: local,
                shared_memory_bytes: shared,
            },
            resources,
        )
        .unwrap();
    }
    let graphics = GraphicsState {
        early_z_force: false,
        topology,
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
    };
    let stage = match stage {
        Stage::Vertex => 1,
        Stage::TessellationControl => 2,
        Stage::TessellationEvaluation => 3,
        Stage::Geometry => 4,
        Stage::Fragment => 5,
        Stage::Compute | Stage::Task | Stage::Mesh => unreachable!(),
    };
    let mut words = vec![0; 10];
    words[0] = stage << 10;
    words[1] = u64::from(local);
    if let Some(passthrough) = geometry {
        // Header words 0 and 2 to 4: the passthrough flag, one thread per
        // input primitive, triangle strip output, three output vertices.
        words[0] |= u64::from(passthrough) << 24;
        words[1] |= 1 << 24 | 7 << 56;
        words[2] = 3;
    }
    words.extend_from_slice(code);
    StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Maxwell,
        &words,
        &[],
        graphics,
        resources,
    )
    .unwrap()
}
