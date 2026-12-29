use crate::spirv;
use crate::stage_program::Usage;
use crate::{
    AlphaTest, BindingLimits, BindingPolicy, CaptureError, CompilationInput, CompileOptions,
    ComputeState, GraphicsState, HostCapabilities, InputTopology, ResourceCapture, StageCapture,
    StageParameters, Tessellation, TransformFeedback, TransformFeedbackBuffer,
};

fn host() -> HostCapabilities {
    HostCapabilities {
        gather_bias_precision: 0,
        reduced_precision: false,
        front_facing_bug: false,
        vector_indexing_bug: false,
        storage_buffer_offset_alignment: 16,
        subgroup_size: 32,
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
        nan_coordinates: crate::NanCoordinates::Unknown,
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
        mesh: None,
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
fn graphics() -> GraphicsState {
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
fn policy() -> BindingPolicy {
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
fn resources(feedback: TransformFeedback) -> ResourceCapture {
    ResourceCapture::capture(0, false, &[None; 18], 0, 0, &[], feedback).unwrap()
}
fn stage(
    stage: u64,
    passthrough: bool,
    instructions: &[u64],
    feedback: TransformFeedback,
) -> StageCapture {
    let mut words = vec![0; 10];
    words[0] = (stage << 10) | (u64::from(passthrough) << 24);
    words[1] = (7 << 56) | (3 << 24);
    words[2] = 20;
    words.extend_from_slice(instructions);
    StageCapture::graphics(
        crate::ShaderIsa::Maxwell,
        &words,
        &[],
        graphics(),
        resources(feedback),
    )
    .unwrap()
}
const EXIT: u64 = 0xe30000000007000f;

#[test]
fn patch_exhaustion_keeps_discovery_order_and_identity_fallback() {
    let mut code = vec![0];
    for instruction in (0..31)
        .map(|location| 0xeff000000007ff00 | ((0x80 + location * 16) << 20))
        .chain([0xeff000008a07ff00, 0xeff000008807ff00, EXIT])
    {
        if code.len().is_multiple_of(4) {
            code.push(0);
        }
        code.push(instruction);
    }
    let control = stage(2, false, &code, TransformFeedback::Disabled);
    let evaluation = stage(
        3,
        false,
        &[0, 0xefd800008a07ff00, 0xefd800008807ff00, EXIT],
        TransformFeedback::Disabled,
    );
    let input = CompilationInput::graphics(
        vec![control, evaluation],
        None,
        host(),
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let result =
        crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&input))
            .unwrap();
    for stage in &result.stages {
        assert_eq!(stage.linkage.per_patch_location(8), 31);
        assert_eq!(stage.linkage.per_patch_location(6), 6);
        assert_eq!(stage.linkage.per_patch_location(5), 5);
    }
}

#[test]
fn stage_linking_and_capability_selection_match_the_recording() {
    let recording = match std::env::var("SHADER_PREPARATION_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-preparation.jsonl").to_owned(),
    };
    let mut count = 0;
    for line in recording.lines() {
        let expected: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &expected["input"];
        let id = input["id"].as_str().unwrap();
        let mut capabilities = host();
        capabilities.transform_feedback = input["host"]["transform_feedback"].as_bool().unwrap();
        capabilities.vertex_store_and_atomics =
            input["host"]["vertex_store_and_atomics"].as_bool().unwrap();
        capabilities.geometry_shaders = input["host"]["geometry_shaders"].as_bool().unwrap();
        let mut state = graphics();
        state.topology = match input["topology"].as_str().unwrap() {
            "Points" => InputTopology::Points,
            "Lines" => InputTopology::Lines,
            "LinesAdjacency" => InputTopology::LinesAdjacency,
            "Triangles" => InputTopology::Triangles,
            "TrianglesAdjacency" => InputTopology::TrianglesAdjacency,
            other => panic!("unknown topology {other}"),
        };
        let feedback = input["feedback"].as_array().unwrap();
        let feedback = if feedback.is_empty() {
            TransformFeedback::Disabled
        } else {
            TransformFeedback::Enabled(std::array::from_fn(|index| {
                let locations: Vec<_> = feedback[index]["locations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u8)
                    .collect();
                TransformFeedbackBuffer::capture(
                    &locations,
                    feedback[index]["stride"].as_u64().unwrap() as u32,
                )
            }))
        };
        let capture = |value: &serde_json::Value| {
            let words: Vec<_> = value
                .as_array()
                .unwrap()
                .iter()
                .map(|w| u64::from_str_radix(w.as_str().unwrap(), 16).unwrap())
                .collect();
            StageCapture::graphics(
                crate::ShaderIsa::Maxwell,
                &words,
                &[],
                state.clone(),
                resources(feedback.clone()),
            )
            .unwrap()
        };
        let stages = input["stages"]
            .as_array()
            .unwrap()
            .iter()
            .map(capture)
            .collect();
        let a = input.get("vertex_a").map(capture);
        let captured = CompilationInput::graphics(
            stages,
            a,
            capabilities,
            policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: crate::blocks::BufferForm::Descriptors,
                address_translation: crate::AddressTranslation::Tables,
                task_stage: crate::TaskStage::Native,
            },
        )
        .unwrap();
        let actual =
            crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&captured))
                .unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(
            actual.vertex_as_compute,
            expected["vertex_as_compute"].as_bool().unwrap(),
            "{id}"
        );
        assert_eq!(
            actual.geometry_as_compute,
            expected["geometry_as_compute"].as_bool().unwrap(),
            "{id}"
        );
        if let Some(a) = &actual.vertex_a {
            assert_eq!(
                a.usage().features & Usage::STORE != 0,
                expected["vertex_a_has_store"].as_bool().unwrap(),
                "{id}"
            );
        }
        let expected_stages = expected["stages"].as_array().unwrap();
        assert_eq!(actual.stages.len(), expected_stages.len(), "{id}");
        for (stage, expected) in actual.stages.iter().zip(expected_stages) {
            assert_eq!(
                format!("{:?}", stage.stage),
                expected["stage"].as_str().unwrap(),
                "{id}"
            );
            for (name, value) in [
                ("input_attributes", stage.program.usage().input_attributes),
                ("output_attributes", stage.program.usage().output_attributes),
                (
                    "passthrough_attributes",
                    stage.linkage.passthrough_attributes,
                ),
                (
                    "geometry_max_output_vertices",
                    stage.geometry_max_output_vertices,
                ),
            ] {
                assert_eq!(
                    u64::from(value),
                    expected[name].as_u64().unwrap(),
                    "{id}, {name}"
                );
            }
            for (name, value) in [
                ("input_components", stage.program.usage().input_components),
                ("next_input_components", stage.linkage.next_input_components),
            ] {
                assert_eq!(
                    value,
                    expected[name].as_str().unwrap().parse::<u128>().unwrap(),
                    "{id}, {name}"
                );
            }
            assert_eq!(
                stage.linkage.last_in_vertex_pipeline,
                expected["last_in_vertex_pipeline"].as_bool().unwrap(),
                "{id}"
            );
            assert_eq!(
                stage.has_store,
                expected["has_store"].as_bool().unwrap(),
                "{id}"
            );
            assert_eq!(
                stage.linkage.next_uses_fixed_attributes,
                expected["next_uses_fixed_attributes"].as_bool().unwrap(),
                "{id}"
            );
            for (name, value) in [
                ("output_per_patch", &stage.program.usage().output_per_patch),
                ("next_input_per_patch", &stage.linkage.next_input_per_patch),
            ] {
                let wanted: std::collections::BTreeSet<_> = expected[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u8)
                    .collect();
                assert_eq!(value, &wanted, "{id}, {name}");
            }
            for (attribute, expected_location) in expected["per_patch_locations"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
            {
                assert_eq!(
                    u64::from(stage.linkage.per_patch_location(attribute as u8)),
                    expected_location.as_u64().unwrap(),
                    "{id}, patch {attribute}"
                );
            }
            let actual_locations: std::collections::BTreeSet<_> = stage
                .linkage
                .per_patch_locations
                .values()
                .map(|v| u64::from(*v))
                .collect();
            let recorded_locations: std::collections::BTreeSet<_> = stage
                .linkage
                .per_patch_locations
                .keys()
                .map(|attribute| {
                    expected["per_patch_locations"][usize::from(*attribute)]
                        .as_u64()
                        .unwrap()
                })
                .collect();
            assert_eq!(
                actual_locations, recorded_locations,
                "{id}, patch locations"
            );
            assert_eq!(
                actual_locations.len(),
                stage.linkage.per_patch_locations.len(),
                "{id}, patch aliases"
            );
            for location in actual_locations {
                assert_eq!(
                    stage.program.usage().output_attributes & (1 << location),
                    0,
                    "{id}, occupied patch location"
                );
            }
        }
        for pair in actual.stages.windows(2) {
            for attribute in &pair[1].program.usage().input_per_patch {
                assert_eq!(
                    pair[0].linkage.per_patch_locations.get(attribute),
                    pair[1].linkage.per_patch_locations.get(attribute),
                    "{id}, patch producer/consumer {attribute}"
                );
            }
        }
        count += 1;
    }
    assert!(count > 0, "no original stage preparation evidence");
    println!("Compared {count} original stage preparation cases");
}

#[test]
fn passthrough_geometry_keeps_masks_and_last_vertex_stage() {
    let vertex = stage(
        1,
        false,
        &[0, 0xeff000000907ff00, EXIT],
        TransformFeedback::Disabled,
    );
    let geometry = stage(
        4,
        true,
        &[0, 0xefd800000a07ff00, EXIT],
        TransformFeedback::Disabled,
    );
    let fragment = stage(
        5,
        false,
        &[0, 0xefd800000b07ff00, EXIT],
        TransformFeedback::Disabled,
    );
    let input = CompilationInput::graphics(
        vec![vertex, geometry, fragment],
        None,
        host(),
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let prepared =
        crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&input))
            .unwrap();
    assert!(prepared.stages[0].linkage.last_in_vertex_pipeline);
    assert!(prepared.stages[1].linkage.last_in_vertex_pipeline);
    assert!(!prepared.stages[2].linkage.last_in_vertex_pipeline);
    assert_eq!(prepared.stages[0].program.usage().output_attributes, 6);
    assert_eq!(prepared.stages[1].linkage.passthrough_attributes, 8);
    assert_eq!(prepared.stages[1].geometry_max_output_vertices, 3);
    assert!(!prepared.vertex_as_compute);
    assert!(!prepared.geometry_as_compute);
}

#[test]
fn storage_and_feedback_capabilities_select_compute_fallbacks() {
    let mut capabilities = host();
    capabilities.vertex_store_and_atomics = false;
    let vertex = stage(
        1,
        false,
        &[0, 0xeed8000000070000, EXIT],
        TransformFeedback::Disabled,
    );
    let input = CompilationInput::graphics(
        vec![vertex],
        None,
        capabilities,
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    assert!(
        crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&input))
            .unwrap()
            .vertex_as_compute
    );

    capabilities = host();
    capabilities.geometry_shaders = false;
    let vertex = stage(1, false, &[0, EXIT], TransformFeedback::Disabled);
    let geometry = stage(4, false, &[0, EXIT], TransformFeedback::Disabled);
    let input = CompilationInput::graphics(
        vec![vertex, geometry],
        None,
        capabilities,
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let prepared =
        crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&input))
            .unwrap();
    assert!(prepared.vertex_as_compute && prepared.geometry_as_compute);
    assert!(!prepared.stages[0].linkage.last_in_vertex_pipeline);

    capabilities = host();
    capabilities.vertex_store_and_atomics = false;
    capabilities.transform_feedback = false;
    let feedback = TransformFeedback::Enabled(std::array::from_fn(|_| {
        TransformFeedbackBuffer::capture(&[32], 4)
    }));
    let vertex = stage(1, false, &[0, EXIT], feedback);
    let input = CompilationInput::graphics(
        vec![vertex],
        None,
        capabilities,
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    assert!(
        crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&input))
            .unwrap()
            .vertex_as_compute
    );
}

#[test]
fn vertex_a_store_selection_uses_the_vertex_b_condition() {
    let mut capabilities = host();
    capabilities.vertex_store_and_atomics = false;
    let a = stage(
        1,
        false,
        &[0, 0xeed8000000070000, EXIT],
        TransformFeedback::Disabled,
    );
    let b = stage(1, false, &[0, EXIT], TransformFeedback::Disabled);
    let input = CompilationInput::graphics(
        vec![b],
        Some(a),
        capabilities,
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let prepared =
        crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&input))
            .unwrap();
    assert_ne!(
        prepared.vertex_a.unwrap().usage().features & Usage::STORE,
        0
    );
    assert!(!prepared.vertex_as_compute);
}

#[test]
fn complete_capture_rejects_mixed_or_unordered_stage_groups() {
    let vertex = stage(1, false, &[0, EXIT], TransformFeedback::Disabled);
    let fragment = stage(5, false, &[0, EXIT], TransformFeedback::Disabled);
    assert_eq!(
        CompilationInput::graphics(
            vec![fragment, vertex],
            None,
            host(),
            policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: crate::blocks::BufferForm::Descriptors,
                address_translation: crate::AddressTranslation::Tables,
                task_stage: crate::TaskStage::Native,
            }
        ),
        Err(CaptureError::InvalidStageGroup)
    );
    // Capture keeps a zero local size; translation rejects it.
    let zero = ComputeState {
        local_size: [1, 0, 1],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    };
    let stage = StageCapture::compute(
        crate::ShaderIsa::Maxwell,
        &[0, EXIT],
        &[],
        zero,
        resources(TransformFeedback::Disabled),
    )
    .unwrap();
    assert_eq!(stage.parameters(), &StageParameters::Compute(zero));
    let input = CompilationInput::compute(
        stage,
        host(),
        policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    assert!(matches!(
        spirv::compile_compute(&input),
        Err(spirv::ShaderError::InvalidLocalSize([1, 0, 1]))
    ));
}
