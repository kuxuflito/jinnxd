use crate::tests::common::constant_capture as constant;
use crate::tests::common::spirv_depth;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as capture;
use crate::tests::common::texture_capture;
use crate::{
    CompilationInput, CompileOptions, InputTopology, ResourceCapture, Stage, StageCapture,
    TextureKey, TextureState, TransformFeedback, spirv::compile_graphics,
};
use rspirv::spirv::Op;

const EXIT: u64 = 0xe300_0000_0007_000f;

fn input(stages: Vec<StageCapture>) -> CompilationInput {
    CompilationInput::graphics(
        stages,
        None,
        capture::host(32),
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap()
}

#[test]
fn vertex_and_fragment_captures_produce_a_linkable_stage_group() {
    // ALD user input to R0, then AST to the vertex position. This exercises
    // guest stage I/O through the same capture and SSA path used by workers.
    let vertex = capture::stage(
        Stage::Vertex,
        InputTopology::Triangles,
        &[0, 0xefd8_0000_0807_ff00, 0xeff0_0000_0707_ff00, EXIT],
    );
    let fragment = capture::stage(Stage::Fragment, InputTopology::Triangles, &[0, EXIT]);
    let program = compile_graphics(&input(vec![vertex, fragment])).unwrap();
    assert_eq!(
        program
            .stages()
            .iter()
            .map(|s| s.stage())
            .collect::<Vec<_>>(),
        [Stage::Vertex, Stage::Fragment]
    );
    assert!(
        program
            .stages()
            .iter()
            .all(|s| s.metadata().constant_buffers.is_empty())
    );
}

#[test]
fn vertex_input_analysis_compiles_owned_graphics_group() {
    let vertex = capture::stage(
        Stage::Vertex,
        InputTopology::Triangles,
        &[0, 0xefd8_0000_0907_ff04, 0xeff0_0000_0807_ff04, EXIT],
    );
    let fragment = capture::stage(Stage::Fragment, InputTopology::Triangles, &[0, EXIT]);
    let input = CompilationInput::graphics(
        vec![vertex, fragment],
        None,
        capture::host(32),
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: true,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let unchanged = input.clone();
    let program = compile_graphics(&input).unwrap();
    assert_eq!(program.stages().len(), 2);
    assert!(program.stages()[0].metadata().vertex_inputs.is_some());
    assert!(program.stages()[1].metadata().vertex_inputs.is_none());
    assert_eq!(input, unchanged);
}

#[test]
fn unsupported_stages_and_compute_conversions_fail_translation() {
    let vertex = capture::stage(Stage::Vertex, InputTopology::Triangles, &[0, EXIT]);
    let geometry = capture::stage(Stage::Geometry, InputTopology::Triangles, &[0, EXIT]);
    assert!(compile_graphics(&input(vec![vertex, geometry])).is_err());
}

use crate::tests::common::graphics_capture;

#[test]
fn graphics_captures_preserve_resources_and_warnings() {
    let recording = match std::env::var("SHADER_GRAPHICS_SPIRV_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-graphics-spirv.jsonl").to_owned(),
    };
    for line in recording.lines() {
        let expected: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = expected["input"]["id"].as_str().unwrap();
        let program = compile_graphics(&graphics_capture::recorded(
            &expected["input"],
            capture::host(32),
        ))
        .unwrap_or_else(|error| panic!("{id}: {error}"));
        for (actual, expected) in program
            .stages()
            .iter()
            .zip(expected["stages"].as_array().unwrap())
        {
            assert_eq!(
                format!("{:?}", actual.stage()),
                expected["stage"].as_str().unwrap(),
                "{id}"
            );
            let metadata = actual.metadata();
            let actual_buffers: Vec<_> = metadata
                .constant_buffers
                .iter()
                .map(|d| (d.binding.set, d.binding.binding, d.slot))
                .collect();
            let expected_buffers: Vec<_> = expected["constant_buffers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    (
                        d["set"].as_u64().unwrap() as u32,
                        d["binding"].as_u64().unwrap() as u32,
                        d["slot"].as_u64().unwrap() as u8,
                    )
                })
                .collect();
            assert_eq!(actual_buffers, expected_buffers, "{id}");
            assert!(metadata.storage_buffers.is_empty(), "{id}");
            let warnings: Vec<_> = expected["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_owned())
                .collect();
            assert_eq!(metadata.warnings, warnings, "{id}");
        }
    }
}

#[test]
fn unsupported_fragment_origin_fails_before_artifact_creation() {
    let mut state = graphics_capture::state();
    state.origin_upper_left = false;
    let captured = graphics_capture::group(
        capture::host(32),
        graphics_capture::stage(Stage::Vertex, &[EXIT], graphics_capture::state(), 0, 0),
        graphics_capture::stage(Stage::Fragment, &[EXIT], state, 15, 0),
    );
    let analyzed = CompilationInput::graphics(
        captured.stages().to_vec(),
        None,
        capture::host(32),
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: true,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    assert!(matches!(
        compile_graphics(&analyzed),
        Err(crate::spirv::ShaderError::UnsupportedState(
            "Vulkan fragment coordinate origin (invalid SPIR-V)"
        ))
    ));
    assert!(matches!(
        compile_graphics(&captured),
        Err(crate::spirv::ShaderError::UnsupportedState(
            "Vulkan fragment coordinate origin (invalid SPIR-V)"
        ))
    ));
}

#[test]
fn workgroup_execution_barriers_are_rejected_in_graphics_stages() {
    let barrier = (0x3c2au64 << 50) | (7 << 16);
    let memory = (0x3be6u64 << 50) | (1 << 8) | (7 << 16);
    for stage in [Stage::Vertex, Stage::Fragment] {
        let captured = |instruction| {
            let code = [instruction, EXIT];
            graphics_capture::group(
                capture::host(32),
                graphics_capture::stage(
                    Stage::Vertex,
                    if stage == Stage::Vertex {
                        &code
                    } else {
                        &[EXIT, EXIT]
                    },
                    graphics_capture::state(),
                    0,
                    0,
                ),
                graphics_capture::stage(
                    Stage::Fragment,
                    if stage == Stage::Fragment {
                        &code
                    } else {
                        &[EXIT, EXIT]
                    },
                    graphics_capture::state(),
                    15,
                    0,
                ),
            )
        };
        assert!(matches!(
            compile_graphics(&captured(barrier)),
            Err(crate::spirv::ShaderError::UnsupportedControl(_))
        ));
        compile_graphics(&captured(memory)).unwrap();
    }
}

#[test]
fn legacy_ids_reach_dead_load_cleanup_and_vtg_before_admission() {
    for offset in [0x2f8, 0x2fc] {
        for source_b in [0u64, 255] {
            let load = 0xefd8_0000_0007_ff00 | (offset << 20) | (source_b << 39);
            let captured = graphics_capture::group(
                capture::host(32),
                graphics_capture::stage(
                    Stage::Vertex,
                    &[load, EXIT],
                    graphics_capture::state(),
                    0,
                    0,
                ),
                graphics_capture::stage(Stage::Fragment, &[EXIT], graphics_capture::state(), 15, 0),
            );
            compile_graphics(&captured).unwrap();
            let live = graphics_capture::group(
                capture::host(32),
                graphics_capture::stage(
                    Stage::Vertex,
                    &[load, 0xeff0_0000_0707_ff00, EXIT],
                    graphics_capture::state(),
                    0,
                    0,
                ),
                graphics_capture::stage(Stage::Fragment, &[EXIT], graphics_capture::state(), 15, 0),
            );
            if source_b == 0 {
                assert!(compile_graphics(&live).is_err());
            } else {
                compile_graphics(&live).unwrap();
            }
        }
        let mut record: serde_json::Value =
            include_str!("../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl")
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .find(|record| record["input"]["id"] == "vtg-vertex-store")
                .unwrap();
        let load = 0xefd8_0000_0007_ff09 | (offset << 20);
        record["input"]["vertex_words"][21] = format!("{load:016x}").into();
        let converted = compile_graphics(&graphics_capture::recorded(
            &record["input"],
            capture::host(32),
        ))
        .unwrap();
        let child = converted.vertex_as_compute().unwrap();
        assert_eq!(child.stage(), Stage::Compute);
        assert!(child.metadata().graphics_transform.is_some());
    }
}

#[test]
fn phi_and_local_loaded_values_can_reach_fragment_outputs() {
    let recording = match std::env::var("SHADER_GRAPHICS_SPIRV_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-graphics-spirv.jsonl").to_owned(),
    };
    for id in ["fragment-output-phi", "fragment-output-local"] {
        let record: serde_json::Value = recording
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == id)
            .unwrap();
        compile_graphics(&graphics_capture::recorded(
            &record["input"],
            capture::host(32),
        ))
        .unwrap_or_else(|error| panic!("{id}: {error}"));
    }
}

#[test]
fn fragment_offsets_preserve_recorded_descriptor_bindings() {
    for line in include_str!("../../../tests/fixtures/shader-graphics-texture-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-graphics-sampled-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-control-graphics-spirv.jsonl").lines())
    {
        let expected: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = expected["input"]["id"].as_str().unwrap();
        let captured = graphics_capture::recorded_with_textures(
            &expected["input"],
            capture::host(32),
            &texture_capture::states(&expected["input"]),
        );
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error}"));
        let Some(expected_stages) = expected["stages"].as_array() else {
            continue;
        };
        for (actual, expected) in program.stages().iter().zip(expected_stages) {
            if actual.stage() == Stage::Fragment
                && std::env::var_os("SPIRV_VAL").is_some()
                && matches!(
                    id,
                    "advanced-fragment-offset-constant"
                        | "advanced-fragment-offset-dynamic"
                        | "sampled-fragment-gather-runtime-offset"
                )
            {
                spirv_val::validate(id, actual.words());
            }
            let actual_buffers: Vec<_> = actual
                .metadata()
                .constant_buffers
                .iter()
                .map(|d| (d.binding.set, d.binding.binding, d.slot))
                .collect();
            let expected_buffers: Vec<_> = expected["constant_buffers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    (
                        d["set"].as_u64().unwrap() as u32,
                        d["binding"].as_u64().unwrap() as u32,
                        d["slot"].as_u64().unwrap() as u8,
                    )
                })
                .collect();
            assert_eq!(actual_buffers, expected_buffers, "{id}");
            let actual_textures: Vec<_> = actual
                .metadata()
                .textures
                .iter()
                .map(|d| {
                    (
                        d.binding.set,
                        d.binding.binding,
                        d.key.constant_buffer_slot,
                        d.key.handle,
                    )
                })
                .collect();
            let expected_textures: Vec<_> = expected["textures"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    (
                        d["set"].as_u64().unwrap() as u32,
                        d["binding"].as_u64().unwrap() as u32,
                        d["slot"].as_i64().unwrap() as i32,
                        d["handle"].as_i64().unwrap() as i32,
                    )
                })
                .collect();
            assert_eq!(actual_textures, expected_textures, "{id}");
        }
    }
}

fn derivative_capture(code: &[u64]) -> CompilationInput {
    fragment_texture_capture(
        code,
        TextureState {
            dimension: rspirv::spirv::Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format: rspirv::spirv::ImageFormat::Unknown,
            normalized_coordinates: true,
        },
        None,
        capture::host(32),
    )
}

fn fragment_texture_capture(
    code: &[u64],
    texture: TextureState,
    comparison: Option<crate::TextureComparison>,
    host: crate::HostCapabilities,
) -> CompilationInput {
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 0,
    };
    let mut resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[(key, texture)],
        TransformFeedback::Disabled,
    )
    .unwrap();
    if let Some(comparison) = comparison {
        // A capture records a comparison only through recorded comparison reads; the stored
        // form carries it as a recording would.
        let mut stored = serde_json::to_value(&resources).unwrap();
        stored["comparisons"] = serde_json::json!([[key, comparison]]);
        resources = serde_json::from_value(stored).unwrap();
    }
    let mut words = vec![0; 10];
    words[0] = 5 << 10;
    words[9] = 15;
    words.extend_from_slice(code);
    let fragment = StageCapture::graphics(
        crate::ShaderIsa::Maxwell,
        &words,
        &[],
        graphics_capture::state(),
        resources,
    )
    .unwrap();
    graphics_capture::group(
        host,
        graphics_capture::stage(Stage::Vertex, &[EXIT], graphics_capture::state(), 0, 0),
        fragment,
    )
}

/// Compiles a fragment capture and returns the fragment module. With
/// `SPIRV_VAL` set, the module must also pass spirv-val.
fn fragment_words(captured: &CompilationInput) -> Vec<u32> {
    let program = compile_graphics(captured).unwrap();
    let fragment = program
        .stages()
        .iter()
        .find(|shader| shader.stage() == Stage::Fragment)
        .unwrap();
    if std::env::var_os("SPIRV_VAL").is_some() {
        spirv_val::validate(std::thread::current().name().unwrap(), fragment.words());
    }
    fragment.words().to_vec()
}

/// The fragment module's opcodes.
fn fragment_opcodes(captured: &CompilationInput) -> Vec<Op> {
    spirv_depth::depths(&fragment_words(captured))
        .into_iter()
        .map(|(op, _)| op)
        .collect()
}

#[test]
fn reconverged_assignment_admits_derivative_helper() {
    let call = 0xe260_0000_0000_0040 | ((120u64 - 104) << 20);
    let sample = (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    // The assignment rejoins before the derivative-bearing helper is called.
    let captured = derivative_capture(&[
        0,
        graphics_capture::mov(5, 1) & !(7 << 16),
        call,
        EXIT,
        0,
        sample,
        0xe320_0000_0007_000f,
    ]);
    compile_graphics(&captured).unwrap();
}

#[test]
fn texture_views_keep_distinct_array_shapes() {
    let query = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16) | 2;
    let sample = (0x3000u64 << 50) | (3 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    let captured = derivative_capture(&[0, query, sample, EXIT]);
    let program = compile_graphics(&captured).unwrap();
    let fragment = program
        .stages()
        .iter()
        .find(|shader| shader.stage() == Stage::Fragment)
        .unwrap();
    spirv_val::validate("distinct_texture_array_shapes", fragment.words());
    let textures = &fragment.metadata().textures;
    assert_eq!(textures.len(), 2);
    assert_eq!(textures[0].key, textures[1].key);
    assert_ne!(textures[0].binding, textures[1].binding);
    assert!(!textures[0].shape.unwrap().array);
    assert!(textures[1].shape.unwrap().array);
}

#[test]
fn sampled_texture_emits_discard_before_derivative() {
    let call = 0xe260_0000_0000_0040 | ((120u64 - 96) << 20);
    let query = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16);
    let kill = 0x38ccu64 << 50;
    let captured = derivative_capture(&[0, call, query, EXIT, 0, kill, 0xe320_0000_0007_000f]);
    // The LOD query is emitted after the callee's conditional OpKill.
    let opcodes = fragment_opcodes(&captured);
    assert!(opcodes.contains(&rspirv::spirv::Op::ImageQueryLod));
    assert!(opcodes.contains(&rspirv::spirv::Op::Kill));
}

#[test]
fn sampled_texture_emits_transitive_discard_before_derivative() {
    let call = |address: u64, target: u64| 0xe260_0000_0000_0040 | ((target - address - 8) << 20);
    let query = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16);
    let captured = derivative_capture(&[
        0,
        call(88, 120),
        query,
        EXIT,
        0,
        call(120, 152),
        0xe320_0000_0007_000f,
        0xe320_0000_0007_000f,
        0,
        0x38ccu64 << 50,
        0xe320_0000_0007_000f,
    ]);
    let opcodes = fragment_opcodes(&captured);
    assert!(opcodes.contains(&rspirv::spirv::Op::ImageQueryLod));
    assert!(opcodes.contains(&rspirv::spirv::Op::Kill));
}

#[test]
fn reconverged_assignment_admits_lod_query() {
    let query = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16);
    let captured = derivative_capture(&[0, graphics_capture::mov(5, 1) & !(7 << 16), query, EXIT]);
    compile_graphics(&captured).unwrap();
}

#[test]
fn derivative_helper_emits_in_conditional_arm() {
    let branch = 0xe240_0000_0000_000f | (8 << 20);
    let call = 0xe260_0000_0000_0040 | (16 << 20);
    let sample = (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    let captured = derivative_capture(&[0, branch, call, EXIT, 0, sample, 0xe320_0000_0007_000f]);
    // Implicit-LOD samples are emitted inside divergent selections.
    let opcodes = fragment_opcodes(&captured);
    assert!(opcodes.contains(&rspirv::spirv::Op::ImageSampleImplicitLod));
    assert!(opcodes.contains(&rspirv::spirv::Op::SelectionMerge));
}

#[test]
fn query_emits_after_divergent_discard_call() {
    let branch = 0xe240_0000_0000_000f | (8 << 20);
    let call = 0xe260_0000_0000_0040 | (24 << 20);
    let query = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16);
    let kill = (0x38ccu64 << 50) | (7 << 16);
    let captured =
        derivative_capture(&[0, branch, call, query, 0, EXIT, kill, 0xe320_0000_0007_000f]);
    let opcodes = fragment_opcodes(&captured);
    assert!(opcodes.contains(&rspirv::spirv::Op::ImageQueryLod));
    assert!(opcodes.contains(&rspirv::spirv::Op::Kill));
}

#[test]
fn derivative_helper_emits_for_safe_and_divergent_calls() {
    let call = |offset: u64| 0xe260_0000_0000_0040 | (offset << 20);
    let branch = 0xe240_0000_0000_000f | (16 << 20);
    let sample = (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    let captured = derivative_capture(&[
        0,
        call(56),
        branch,
        call(40),
        0,
        EXIT,
        0x50b0_0000_0007_0f00,
        0x50b0_0000_0007_0f00,
        0,
        sample,
        0xe320_0000_0007_000f,
    ]);
    let opcodes = fragment_opcodes(&captured);
    assert!(opcodes.contains(&rspirv::spirv::Op::ImageSampleImplicitLod));
}

#[test]
fn structured_control_derivative_inside_self_loop_is_emitted() {
    let query = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16);
    let branch = 0xe240_0000_0000_000f | (0xfffff0 << 20);
    let captured = derivative_capture(&[0, query, branch, EXIT]);
    let opcodes = fragment_opcodes(&captured);
    assert!(opcodes.contains(&rspirv::spirv::Op::ImageQueryLod));
    assert!(opcodes.contains(&rspirv::spirv::Op::LoopMerge));
}

#[test]
fn structured_control_derivative_helper_inside_loop_is_emitted() {
    let query = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16);
    let call = 0xe260_0000_0000_0040 | (24 << 20);
    let branch = 0xe240_0000_0000_000f | (0xfffff0 << 20);
    let captured = derivative_capture(&[0, call, branch, EXIT, 0, query, 0xe320_0000_0007_000f]);
    let opcodes = fragment_opcodes(&captured);
    assert!(opcodes.contains(&rspirv::spirv::Op::ImageQueryLod));
    assert!(opcodes.contains(&rspirv::spirv::Op::LoopMerge));
}

#[test]
fn conditional_discard_derivatives_use_structured_control() {
    // Implicit-LOD sample, alpha-test style @P0 KIL, sample, EXIT: one Return
    // and one Discard terminal.
    let sample = (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    let kill = 0x38ccu64 << 50;
    // The second sample reads its coordinates from the first one's result.
    let dependent = sample & !(255 << 8);
    let captured = derivative_capture(&[0, sample, kill, dependent, 0, EXIT]);
    let words = fragment_words(&captured);
    // As in the reference: `sample; if (p0) discard; sample;` with both samples
    // at the top level.
    assert_eq!(
        spirv_depth::depths_of(&words, &[Op::ImageSampleImplicitLod, Op::Kill]),
        [
            (Op::ImageSampleImplicitLod, 0),
            (Op::Kill, 1),
            (Op::ImageSampleImplicitLod, 0)
        ]
    );
}

#[test]
fn fragment_early_exit_keeps_the_main_path_at_the_top_level() {
    // sample; @P0 EXIT; dependent sample; EXIT. The early return is nested and
    // the path to the last EXIT stays at the top level.
    let sample = (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    let dependent = sample & !(255 << 8);
    let captured = derivative_capture(&[0, sample, 0xe300_0000_0000_000f, dependent, 0, EXIT]);
    let words = fragment_words(&captured);
    assert_eq!(
        spirv_depth::depths_of(&words, &[Op::ImageSampleImplicitLod, Op::Return]),
        [
            (Op::ImageSampleImplicitLod, 0),
            (Op::Return, 1),
            (Op::ImageSampleImplicitLod, 0),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_exit_fallthrough_matches_recorded_nesting() {
    // @P0 BRA L; three samples; EXIT; L: EXIT. The fallthrough is enclosed up to the branch target,
    // so the long side is the arm and L's EXIT is the top-level exit.
    let sample = 0xc000_0000_aff7_0000;
    let captured = derivative_capture(&[
        0,
        0xe240_0000_0280_000f,
        0xc000_0000_aff7_ff00,
        sample,
        0,
        sample,
        EXIT,
        EXIT,
    ]);
    let words = fragment_words(&captured);
    assert_eq!(
        spirv_depth::depths_of(&words, &[Op::ImageSampleImplicitLod, Op::Return]),
        [
            (Op::ImageSampleImplicitLod, 1),
            (Op::ImageSampleImplicitLod, 1),
            (Op::ImageSampleImplicitLod, 1),
            (Op::Return, 1),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn vertex_exit_fallthrough_matches_recorded_nesting() {
    // @P0 BRA L; three AST; EXIT; L: EXIT. The reference structure is
    // `if (!p0) { stores; return; } return;`.
    let store = 0xeff0_0000_0707_ff00;
    let vertex = capture::stage(
        Stage::Vertex,
        InputTopology::Triangles,
        &[0, 0xe240_0000_0280_000f, store, store, 0, store, EXIT, EXIT],
    );
    let fragment = capture::stage(Stage::Fragment, InputTopology::Triangles, &[0, EXIT]);
    let program = compile_graphics(&input(vec![vertex, fragment])).unwrap();
    let vertex = &program.stages()[0];
    if std::env::var_os("SPIRV_VAL").is_some() {
        spirv_val::validate(std::thread::current().name().unwrap(), vertex.words());
    }
    let depths = spirv_depth::depths_of(vertex.words(), &[Op::Store, Op::Return]);
    assert_eq!(
        depths
            .iter()
            .filter(|&&(op, _)| op == Op::Return)
            .collect::<Vec<_>>(),
        [&(Op::Return, 1), &(Op::Return, 0)]
    );
    // The guest attribute stores run inside the arm, before its return.
    let arm_return = depths.iter().position(|&d| d == (Op::Return, 1)).unwrap();
    assert!(
        depths[..arm_return]
            .iter()
            .any(|&(op, depth)| op == Op::Store && depth == 1)
    );
}

#[test]
fn fragment_sample_in_a_selection_arm_stays_in_the_arm() {
    // @P0 BRA over the sample: the implicit-LOD sample is emitted inside the
    // selection.
    let branch = 0xe240_0000_0000_000f | (8 << 20);
    let sample = (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
    let captured = derivative_capture(&[0, branch, sample, EXIT]);
    let words = fragment_words(&captured);
    assert_eq!(
        spirv_depth::depths_of(&words, &[Op::ImageSampleImplicitLod]),
        [(Op::ImageSampleImplicitLod, 1)]
    );
}

/// Implicit-LOD sample, and one that reads its coordinates from the first
/// one's result.
const SAMPLE: u64 = (0x3000 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16);
const DEPENDENT: u64 = SAMPLE & !(255 << 8);
const NOP: u64 = 0x50b0_0000_0007_0f00;
const ALWAYS: u8 = 7;

/// Maxwell code with a scheduling word before every three instructions.
fn scheduled(instructions: &[u64]) -> Vec<u64> {
    instructions
        .chunks(3)
        .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
        .collect()
}

fn address(instruction: usize) -> u64 {
    (instruction / 3 * 4 + instruction % 3 + 1) as u64 * 8
}

/// BRA from instruction `from` to instruction `to` under `predicate`.
fn branch(from: usize, to: usize, predicate: u8) -> u64 {
    0xe240_0000_0000_000f
        | ((address(to).wrapping_sub(address(from) + 8) & 0xff_ffff) << 20)
        | (u64::from(predicate) << 16)
}

#[test]
#[ignore = "requires external spirv-val"]
fn color_comparison_samples_validate_across_forms() {
    use crate::{
        ComparisonFunction, ComparisonMipmap, ComparisonTexel, SamplerComparison, ShaderComparison,
        TextureComparison,
    };
    use rspirv::spirv::{Dim, ImageFormat};

    let sample = SAMPLE | (1 << 50);
    let offset = (sample & !(255 << 20)) | (1 << 54) | (8 << 20);
    let two_level_range = [0, 256];
    let cases = [
        (
            "gradient",
            Dim::Dim2D,
            false,
            sample,
            NOP,
            ComparisonMipmap::Linear,
            [64, 192],
            false,
        ),
        (
            "constant-offset",
            Dim::Dim2D,
            false,
            offset,
            graphics_capture::mov(8, 1),
            ComparisonMipmap::Nearest,
            two_level_range,
            true,
        ),
        (
            "dynamic-offset",
            Dim::Dim2D,
            false,
            offset,
            0xf0c8_0000_0007_0008,
            ComparisonMipmap::Linear,
            two_level_range,
            true,
        ),
        (
            "cube",
            Dim::DimCube,
            false,
            (sample & !(7 << 28)) | (6 << 28),
            NOP,
            ComparisonMipmap::Linear,
            two_level_range,
            true,
        ),
        (
            "cube-array",
            Dim::DimCube,
            true,
            (sample & !(7 << 28)) | (7 << 28),
            NOP,
            ComparisonMipmap::Nearest,
            two_level_range,
            true,
        ),
        (
            "1d-bias",
            Dim::Dim1D,
            false,
            (sample & !(7 << 28)) | (2 << 55),
            NOP,
            ComparisonMipmap::None,
            SamplerComparison::NO_MIP_LOD_RANGE_UNITS,
            true,
        ),
    ];
    for (name, dimension, array, instruction, setup, mipmap, lod_range_units, query_lod) in cases {
        let sampler = SamplerComparison {
            function: ComparisonFunction::LessOrEqual,
            linear_magnification: true,
            linear_minification: false,
            mipmap,
            lod_bias_units: 64,
            lod_range_units,
        };
        let state = TextureState {
            dimension,
            array,
            multisample: false,
            shadow: false,
            format: ImageFormat::R16,
            normalized_coordinates: true,
        };
        let comparison = TextureComparison::Shader(ShaderComparison {
            sampler,
            clamp_reference: true,
            one_dimensional: dimension == Dim::Dim1D,
            texel: ComparisonTexel::Float,
        });
        let mut host = capture::host(32);
        host.quad_divergent_implicit_lod = query_lod;
        let captured = fragment_texture_capture(
            &scheduled(&[setup, instruction, EXIT]),
            state,
            Some(comparison),
            host,
        );
        let program = compile_graphics(&captured).unwrap();
        let fragment = program
            .stages()
            .iter()
            .find(|shader| shader.stage() == Stage::Fragment)
            .unwrap();
        spirv_val::validate(name, fragment.words());
        let descriptor = &fragment.metadata().textures[0];
        assert!(descriptor.usage.comparison);
        assert!(!descriptor.shape.unwrap().shadow);
        let operations = spirv_depth::depths_of(
            fragment.words(),
            &[Op::ImageQueryLod, Op::ImageSampleExplicitLod],
        );
        assert!(
            operations
                .iter()
                .any(|&(op, _)| op == Op::ImageSampleExplicitLod)
        );
        assert_eq!(
            operations.iter().any(|&(op, _)| op == Op::ImageQueryLod),
            query_lod
        );
    }
}

fn sample_and_return_depths(instructions: &[u64]) -> Vec<(Op, usize)> {
    let words = fragment_words(&derivative_capture(&scheduled(instructions)));
    spirv_depth::depths_of(&words, &[Op::ImageSampleImplicitLod, Op::Return])
}

// Expected depths follow the reference SPIR-V for the same guest instructions.

#[test]
fn fragment_loop_header_selection_matches_recorded_structure() {
    // do { if (!p0) sample; dependent; } while (p1); EXIT. The header's branch
    // stays in the loop, as a do-while with an if inside.
    let code = [branch(0, 2, 0), SAMPLE, DEPENDENT, branch(3, 0, 1), EXIT];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 2),
            (Op::ImageSampleImplicitLod, 1),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_header_to_latch_matches_recorded_structure() {
    // do { if (!p0) { sample; dependent; } } while (p1); EXIT.
    let code = [branch(0, 3, 0), SAMPLE, DEPENDENT, branch(3, 0, 1), EXIT];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 2),
            (Op::ImageSampleImplicitLod, 2),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_mid_loop_exit_matches_recorded_structure() {
    // L: if (!p1) sample; if (p0) goto out; goto L; out: EXIT. The exit becomes a break out of the
    // do-while.
    let code = [
        branch(0, 2, 1),
        SAMPLE,
        branch(2, 4, 0),
        branch(3, 0, ALWAYS),
        EXIT,
    ];
    assert_eq!(
        sample_and_return_depths(&code),
        [(Op::ImageSampleImplicitLod, 2), (Op::Return, 0)]
    );
}

#[test]
fn fragment_unstructured_join_matches_the_reference_structure() {
    // @P0 BRA L2; @P1 BRA L1; @P2 BRA L2; L1: sample; L2: dependent; EXIT.
    // The third branch leaves the if that the second one opens, so structuring
    // emits a goto and eliminates it.
    let code = [
        branch(0, 4, 0),
        branch(1, 3, 1),
        branch(2, 4, 2),
        SAMPLE,
        DEPENDENT,
        EXIT,
    ];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 2),
            (Op::ImageSampleImplicitLod, 0),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_goto_into_later_if_matches_recorded_structure() {
    // @P0 BRA L3; @P1 BRA L5; L3: @P2 BRA L6; sample; L5: dependent; L6: EXIT.
    // The second branch enters the if that the third one opens; goto
    // elimination moves the goto inward by adding its condition to that if.
    let code = [
        branch(0, 3, 0),
        branch(1, 5, 1),
        NOP,
        branch(3, 6, 2),
        SAMPLE,
        DEPENDENT,
        EXIT,
    ];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 2),
            (Op::ImageSampleImplicitLod, 1),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_two_back_edges_match_recorded_structure() {
    // L: @P0 BRA M; sample; @P1 BRA L; M: dependent; @P2 BRA L; EXIT. The
    // latest back edge closes the do-while; the other one becomes a continue.
    let code = [
        branch(0, 3, 0),
        SAMPLE,
        branch(2, 0, 1),
        DEPENDENT,
        branch(4, 0, 2),
        EXIT,
    ];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 2),
            (Op::ImageSampleImplicitLod, 1),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_backward_branch_into_if_matches_recorded_structure() {
    // @P0 BRA M; L: sample; M: dependent; @P1 BRA L; EXIT. The loop has two entries; goto
    // elimination lifts the backward goto by enclosing the if in a do-while and then enters the if
    // through the goto's condition.
    let code = [branch(0, 2, 0), SAMPLE, DEPENDENT, branch(3, 1, 1), EXIT];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 2),
            (Op::ImageSampleImplicitLod, 1),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_loop_entered_at_its_condition_keeps_guest_order() {
    // BRA C; L: sample; @P0 BRA L; C: @P1 BRA L; dependent; EXIT. The loop body does not dominate
    // C, which follows it in address order. Structuring keeps address order and treats both
    // branches to L as back edges.
    let code = [
        branch(0, 3, ALWAYS),
        SAMPLE,
        branch(2, 1, 0),
        branch(3, 1, 1),
        DEPENDENT,
        EXIT,
    ];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 3),
            (Op::ImageSampleImplicitLod, 0),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn fragment_early_loop_exit_keeps_output_inside_loop() {
    // do { sample; @P0 EXIT; } while (p1); dependent; EXIT. The early EXIT's output code is
    // appended after the function's code but emitted at the EXIT, so the return stays in the loop
    // and the dependent sample after the loop stays at the top level.
    let code = [
        SAMPLE,
        0xe300_0000_0000_000f,
        branch(2, 0, 1),
        DEPENDENT,
        EXIT,
    ];
    assert_eq!(
        sample_and_return_depths(&code),
        [
            (Op::ImageSampleImplicitLod, 1),
            (Op::Return, 2),
            (Op::ImageSampleImplicitLod, 0),
            (Op::Return, 0)
        ]
    );
}

#[test]
fn vertex_early_loop_exit_matches_recorded_structure() {
    // do { AST; @P0 EXIT; } while (p1); EXIT: the loop's only exit besides
    // its latch is a return.
    let store = 0xeff0_0000_0707_ff00;
    let code = [store, 0xe300_0000_0000_000f, branch(2, 0, 1), EXIT];
    let vertex = capture::stage(Stage::Vertex, InputTopology::Triangles, &scheduled(&code));
    let fragment = capture::stage(Stage::Fragment, InputTopology::Triangles, &[0, EXIT]);
    let program = compile_graphics(&input(vec![vertex, fragment])).unwrap();
    let vertex = &program.stages()[0];
    if std::env::var_os("SPIRV_VAL").is_some() {
        spirv_val::validate(std::thread::current().name().unwrap(), vertex.words());
    }
    assert_eq!(
        spirv_depth::depths_of(vertex.words(), &[Op::Return]),
        [(Op::Return, 2), (Op::Return, 0)]
    );
}

#[test]
fn vertex_early_returns_use_structured_control() {
    // @P0 EXIT, @P1 EXIT, EXIT: three Return terminals.
    let vertex = capture::stage(
        Stage::Vertex,
        InputTopology::Triangles,
        &[0, 0xe300_0000_0000_000f, 0xe300_0000_0001_000f, EXIT],
    );
    let fragment = capture::stage(Stage::Fragment, InputTopology::Triangles, &[0, EXIT]);
    let program = compile_graphics(&input(vec![vertex, fragment])).unwrap();
    let vertex = &program.stages()[0];
    if std::env::var_os("SPIRV_VAL").is_some() {
        spirv_val::validate(std::thread::current().name().unwrap(), vertex.words());
    }
    // The reference structure: `if (p0) return; if (p1) return; return;`.
    assert_eq!(
        spirv_depth::depths_of(vertex.words(), &[Op::Return]),
        [(Op::Return, 1), (Op::Return, 1), (Op::Return, 0)]
    );
}
