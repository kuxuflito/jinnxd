use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use crate::{
    AlphaTest, Binding, BufferDescriptor, CompilationInput, GraphicsDependencies, GraphicsHeader,
    GraphicsState, InputTopology, ResourceCapture, Stage, StageCapture, StageParameters,
    TessellationPatch, TessellationSpacing, TransformFeedback,
    spirv::{self, compile_graphics},
};

#[test]
fn captured_stage_state_produces_owned_artifacts() {
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/shader-stage-state-spirv.jsonl"),
    )
    .unwrap();
    let mut count = 0;
    for line in text.lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = capture::recorded(&record["input"], system::host(32));
        let preserved = input.clone();
        let result = compile_graphics(&input).unwrap();
        assert_eq!(input, preserved);
        assert_eq!(
            result.stages().len(),
            record["stages"].as_array().unwrap().len()
        );
        count += 1;
    }
    assert_eq!(count, 4);
}

/// Draw-state changes, each confined to related fields and kept within the
/// values translation accepts for the stages that read them.
const STATE_CHANGES: &[fn(&mut GraphicsState)] = &[
    |s| s.early_z_force = !s.early_z_force,
    |s| {
        s.alpha_to_coverage = true;
        s.alpha_to_coverage_dither = true;
    },
    |s| s.alpha_to_coverage = true,
    |s| {
        s.alpha_test = AlphaTest::Greater;
        s.alpha_test_reference_bits = 0.5f32.to_bits();
    },
    // With both alpha tests Always, the fragment stage ignores the reference.
    |s| s.alpha_test_reference_bits = 0.5f32.to_bits(),
    |s| s.fragment_output_types = [1; 8],
    |s| s.fragment_output_types = [3; 8],
    |s| s.dual_source_blend = !s.dual_source_blend,
    |s| s.origin_upper_left = false,
    |s| s.attribute_types = [1; 32],
    |s| s.attribute_types = [5; 32],
    |s| s.point_size_bits = 2f32.to_bits(),
    |s| s.constant_buffer_draw_parameters = !s.constant_buffer_draw_parameters,
    |s| s.topology = InputTopology::Lines,
    |s| {
        s.tessellation.patch = TessellationPatch::Quads;
        s.tessellation.spacing = TessellationSpacing::FractionalOdd;
        s.tessellation.counter_clockwise = !s.tessellation.counter_clockwise;
    },
    |s| s.tessellation.point_mode = !s.tessellation.point_mode,
    |s| s.viewport_transform_disabled = !s.viewport_transform_disabled,
    |s| s.depth_mode = !s.depth_mode,
    |s| s.viewport_swizzle = 3330,
    |s| s.program_point_size = !s.program_point_size,
];

fn stage_state(stage: &StageCapture) -> (&GraphicsHeader, &GraphicsState) {
    let StageParameters::Graphics { header, state } = stage.parameters() else {
        panic!("graphics stage expected");
    };
    (header, state)
}

/// Whenever the graphics dependencies accept a changed state for a stage, the
/// stage translates to the same SPIR-V under it, and a group they accept for
/// every stage translates successfully.
#[test]
fn accepted_state_changes_keep_each_stage_spirv() {
    let mut cases = Vec::new();
    // Every stage-state record, and a group with all five graphics stages.
    for (fixture, selected) in [
        ("shader-stage-state-spirv.jsonl", "stage-state-"),
        (
            "shader-stage-pipeline-spirv.jsonl",
            "stage-tessellation-geometry",
        ),
    ] {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(fixture),
        )
        .unwrap();
        for line in text.lines() {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            if record["input"]["id"]
                .as_str()
                .unwrap()
                .starts_with(selected)
            {
                cases.push(record["input"].clone());
            }
        }
    }
    // A program without a fragment stage reads no fragment state.
    let mut vertex_only = cases[0].clone();
    vertex_only
        .as_object_mut()
        .unwrap()
        .remove("fragment_words");
    cases.push(vertex_only);
    assert_eq!(cases.len(), 6);

    let mut checked = std::collections::BTreeSet::new();
    for case in &cases {
        let input = capture::recorded(case, system::host(32));
        let program = compile_graphics(&input).unwrap();
        let dependencies = GraphicsDependencies::from_compiled(&program);
        for change in STATE_CHANGES {
            let changed = capture::recorded_with_state(case, system::host(32), &[], change);
            let accepted: Vec<_> = input
                .stages()
                .iter()
                .zip(changed.stages())
                .map(|(old, new)| {
                    let (header, old) = stage_state(old);
                    dependencies.matches(header, old, stage_state(new).1)
                })
                .collect();
            let Ok(changed_program) = compile_graphics(&changed) else {
                assert!(
                    accepted.contains(&false),
                    "{}: rejected state accepted",
                    case["id"]
                );
                continue;
            };
            for (capture, _) in input.stages().iter().zip(&accepted).filter(|(_, a)| **a) {
                let stage = capture.stage();
                let words = |program: &spirv::GraphicsProgram| {
                    program
                        .stages()
                        .iter()
                        .find(|shader| shader.stage() == stage)
                        .map(|shader| shader.words().to_vec())
                };
                assert_eq!(
                    words(&program),
                    words(&changed_program),
                    "{}: {stage:?}",
                    case["id"]
                );
                checked.insert(format!("{stage:?}"));
            }
        }
    }
    assert_eq!(checked.len(), 5, "{checked:?}");
}

/// A translation whose stages were captured with different vertex input types
/// serves a draw whose stages all carry the vertex stage's types.
#[test]
fn fragment_state_is_not_compared_on_vertex_inputs() {
    let mut integer_inputs = capture::state();
    integer_inputs.attribute_types = [2; 32];
    let recorded = vertex_fragment(capture::state(), integer_inputs.clone());
    let program = compile_graphics(&recorded).unwrap();
    let specialization = recorded.successful_specialization(&program).unwrap();

    assert!(specialization.matches(&vertex_fragment(capture::state(), capture::state())));
    // The vertex stage reads location 0, so its type stays part of identity.
    assert!(!specialization.matches(&vertex_fragment(integer_inputs.clone(), integer_inputs)));
}

/// The fragment stage compares output types only for the color targets it
/// writes; an unwritten target's type does not reach its SPIR-V.
#[test]
fn fragment_compares_only_written_output_types() {
    let recorded = vertex_fragment(capture::state(), capture::state());
    let program = compile_graphics(&recorded).unwrap();
    let specialization = recorded.successful_specialization(&program).unwrap();
    let fragment = |program: &spirv::GraphicsProgram| {
        program
            .stages()
            .iter()
            .find(|shader| shader.stage() == Stage::Fragment)
            .map(|shader| shader.words().to_vec())
    };

    // The fragment shader writes target 0 only. Type 3 has no output
    // conversion, so translation would reject it on a written target.
    let mut unwritten = capture::state();
    unwritten.fragment_output_types[1..].fill(3);
    let changed = vertex_fragment(capture::state(), unwritten);
    assert!(specialization.matches(&changed));
    assert_eq!(
        fragment(&program),
        fragment(&compile_graphics(&changed).unwrap())
    );

    let mut written = capture::state();
    written.fragment_output_types[0] = 2;
    assert!(!specialization.matches(&vertex_fragment(capture::state(), written)));
}

/// A geometry stage translated as compute applies the depth mode to the
/// positions it emits when the host cannot clip in the guest's depth range,
/// so the depth mode stays part of its identity.
#[test]
fn compute_geometry_keys_depth_mode_without_depth_clip_control() {
    let geometry = include_str!("../../../tests/fixtures/shader-stage-pipeline-spirv.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|record| record["input"]["id"] == "stage-geometry-triangle")
        .unwrap()["input"]
        .clone();
    let mut host = system::host(32);
    host.geometry_shaders = false;
    host.depth_clip_control = false;
    let input = capture::recorded(&geometry, host);
    let program = compile_graphics(&input).unwrap();
    assert!(program.geometry_as_compute().is_some());
    let dependencies = GraphicsDependencies::from_compiled(&program);
    let stage = input
        .stages()
        .iter()
        .find(|stage| stage.stage() == Stage::Geometry)
        .unwrap();
    let (header, captured) = stage_state(stage);
    let mut changed = captured.clone();
    changed.depth_mode = !changed.depth_mode;
    assert!(!dependencies.matches(header, captured, &changed));
}

/// A program translated with unaligned storage buffers records that flag
/// when only its fragment stage declares storage buffers.
#[test]
fn unaligned_storage_buffers_come_from_the_stage_reading_them() {
    struct FragmentStorage {
        vertex: spirv::ShaderMetadata,
        fragment: spirv::ShaderMetadata,
    }
    impl spirv::CompiledShaderMetadata for FragmentStorage {
        fn stage_metadata(&self, stage: Stage) -> Option<&spirv::ShaderMetadata> {
            match stage {
                Stage::Vertex => Some(&self.vertex),
                Stage::Fragment => Some(&self.fragment),
                _ => None,
            }
        }
    }
    let unaligned =
        ResourceCapture::capture(0, true, &[None; 18], 0, 0, &[], TransformFeedback::Disabled)
            .unwrap();
    let input = vertex_fragment_with_resources(capture::state(), capture::state(), unaligned);
    let program = compile_graphics(&input).unwrap();
    assert_eq!(
        input
            .specialization_only(&program)
            .unaligned_storage_buffers(),
        None
    );

    let metadata = |stage| {
        spirv::CompiledShaderMetadata::stage_metadata(&program, stage)
            .unwrap()
            .clone()
    };
    let mut fragment = metadata(Stage::Fragment);
    fragment.storage_buffers.push(BufferDescriptor {
        binding: Binding { set: 0, binding: 2 },
        slot: 0,
        constant_buffer_slot: 0,
        constant_buffer_offset: 0,
        write: false,
        reads: Default::default(),
    });
    let compiled = FragmentStorage {
        vertex: metadata(Stage::Vertex),
        fragment,
    };
    assert_eq!(
        input
            .specialization_only(&compiled)
            .unaligned_storage_buffers(),
        Some(true)
    );
}

/// A vertex stage reading input location 0 and a fragment stage writing all
/// four components of color target 0.
fn vertex_fragment(vertex: GraphicsState, fragment: GraphicsState) -> CompilationInput {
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
    vertex_fragment_with_resources(vertex, fragment, resources)
}

fn vertex_fragment_with_resources(
    vertex: GraphicsState,
    fragment: GraphicsState,
    resources: ResourceCapture,
) -> CompilationInput {
    // Four-component ALD input location 0, followed by AST Position.
    let vertex_code = [0xefd9_8000_0807_ff00, 0xeff1_8000_0707_ff00, capture::EXIT];
    let fragment_code = [
        capture::mov(0, 1f32.to_bits()),
        capture::mov(1, 0),
        capture::mov(2, 0),
        capture::mov(3, 1f32.to_bits()),
        capture::EXIT,
    ];
    capture::group(
        system::host(32),
        capture::stage_with_resources(Stage::Vertex, &vertex_code, vertex, 0, 0, resources.clone()),
        capture::stage_with_resources(Stage::Fragment, &fragment_code, fragment, 15, 0, resources),
    )
}
