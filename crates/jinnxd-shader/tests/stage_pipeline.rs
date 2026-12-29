use crate::spirv;
use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;
use crate::tests::common::texture_capture;
use crate::{
    CaptureError, CompilationInput, CompileOptions, ResourceCapture, Stage, StageCapture,
    StageParameters, TransformFeedback, spirv::compile_graphics,
};
use rspirv::{
    dr::{Operand, load_words},
    spirv as spv,
};

#[test]
fn geometry_emits_vertices_through_linked_graphics_compilation() {
    let vertex = capture::stage(Stage::Vertex, &[capture::EXIT], capture::state(), 0, 0);
    let fragment = capture::stage(Stage::Fragment, &[capture::EXIT], capture::state(), 0, 0);
    let mut words = vec![0u64; 10];
    words[0] = 4 << 10;
    words[1] = (1 << 24) | (7 << 56);
    words[2] = 3;
    words.extend_from_slice(&[0, 0xfbe0_0080_0007_ff00, capture::EXIT]);
    let geometry = StageCapture::graphics(
        crate::ShaderIsa::Maxwell,
        &words,
        &[],
        capture::state(),
        ResourceCapture::capture(
            0,
            false,
            &[None; 18],
            0,
            0,
            &[],
            TransformFeedback::Disabled,
        )
        .unwrap(),
    )
    .unwrap();
    let input = CompilationInput::graphics(
        vec![vertex, geometry, fragment],
        None,
        system::host(32),
        capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let program = compile_graphics(&input).unwrap();
    let geometry = &program.stages()[1];
    let module = load_words(geometry.words()).unwrap();
    assert_eq!(
        module.entry_points[0].operands[0],
        Operand::ExecutionModel(spv::ExecutionModel::Geometry)
    );
    assert!(
        module
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .any(|i| i.class.opcode == spv::Op::EmitVertex)
    );
    assert!(module.execution_modes.iter().any(|i| i.operands[1..]
        == [
            Operand::ExecutionMode(spv::ExecutionMode::OutputVertices),
            Operand::LiteralBit32(3)
        ]));
}

#[test]
fn linked_stages_and_final_feedback_match_recorded_modules() {
    for line in include_str!("../../../tests/fixtures/shader-stage-pipeline-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let captured = capture::recorded_with_textures(
            input,
            system::host(32),
            &texture_capture::states(input),
        );
        if id == "stage-tessellation-barrier" {
            assert!(matches!(
                compile_graphics(&captured),
                Err(spirv::ShaderError::UnsupportedControl(
                    "tessellation control barrier uses unsupported workgroup memory scope"
                ))
            ));
            continue;
        }
        if id == "stage-geometry-passthrough-1" {
            let xfb_stages: Vec<_> = record["stages"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|shader| {
                    let words: Vec<_> = shader["spirv"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u32)
                        .collect();
                    load_words(&words)
                        .unwrap()
                        .execution_modes
                        .iter()
                        .any(|i| {
                            i.operands.get(1)
                                == Some(&Operand::ExecutionMode(spv::ExecutionMode::Xfb))
                        })
                        .then(|| shader["stage"].as_str().unwrap().to_owned())
                })
                .collect();
            assert_eq!(xfb_stages, ["Vertex", "Geometry"], "{id}");
            assert!(
                matches!(
                    compile_graphics(&captured),
                    Err(spirv::ShaderError::UnsupportedState(
                        "NV geometry passthrough (invalid SPIR-V)"
                    ))
                ),
                "{id}"
            );
            continue;
        }
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error:?}"));
        if id == "stage-geometry-passthrough-0" {
            let geometry = load_words(program.stages()[1].words()).unwrap();
            let emitted = geometry
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .flat_map(|block| &block.instructions)
                .filter(|instruction| instruction.class.opcode == spv::Op::EmitVertex)
                .count();
            assert_eq!(
                emitted, 3,
                "triangle fallback forwards three input vertices"
            );
            assert!(program.stages()[0].metadata().transform_feedback.is_some());
            assert!(program.stages()[1].metadata().transform_feedback.is_some());
        }
        for (rust, recorded) in program
            .stages()
            .iter()
            .zip(record["stages"].as_array().unwrap())
        {
            let words: Vec<_> = recorded["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let module = load_words(&words).unwrap();
            let actual = load_words(rust.words()).unwrap();
            if id.contains("review-storage") && !id.ends_with("-live") {
                let images = rust
                    .metadata()
                    .images
                    .iter()
                    .map(|image| {
                        assert!(image.usage.image_atomic && image.usage.image_store);
                        (
                            image.binding.set,
                            image.binding.binding,
                            image.key.constant_buffer_slot,
                            image.key.handle,
                            format!("{:?}", image.format),
                        )
                    })
                    .collect::<Vec<_>>();
                let recorded_images = recorded["images"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|image| {
                        (
                            image["set"].as_u64().unwrap() as u32,
                            image["binding"].as_u64().unwrap() as u32,
                            image["slot"].as_i64().unwrap() as i32,
                            image["handle"].as_i64().unwrap() as i32,
                            image["format"].as_str().unwrap().to_owned(),
                        )
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    images,
                    recorded_images,
                    "{id}: retained image declarations {:?}",
                    rust.stage()
                );
            }

            if id == "stage-tessellation-builtins" && rust.stage() == Stage::TessellationEvaluation
            {
                let recorded_warnings: Vec<_> = recorded["warnings"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|warning| warning.as_str().unwrap().to_owned())
                    .collect();
                assert_eq!(rust.metadata().warnings, recorded_warnings, "{id}");
            }
            if let Some(execution) = rust.metadata().graphics_execution {
                use crate::spirv::GraphicsExecution;
                let io = match execution {
                    GraphicsExecution::Geometry { io, .. }
                    | GraphicsExecution::TessellationControl { io, .. }
                    | GraphicsExecution::TessellationEvaluation { io, .. } => io,
                };
                if id.ends_with("builtins") {
                    assert!(
                        io.point_size && io.clip_distance,
                        "{id}: {:?}",
                        rust.stage()
                    );
                }
                let locations = |class| {
                    actual
                        .annotations
                        .iter()
                        .filter_map(|decoration| match decoration.operands.as_slice() {
                            [
                                Operand::IdRef(variable),
                                Operand::Decoration(spv::Decoration::Location),
                                Operand::LiteralBit32(location),
                            ] if actual.types_global_values.iter().any(|declaration| {
                                declaration.class.opcode == spv::Op::Variable
                                    && declaration.result_id == Some(*variable)
                                    && declaration.operands.first()
                                        == Some(&Operand::StorageClass(class))
                            }) =>
                            {
                                Some(location + 1)
                            }
                            _ => None,
                        })
                        .max()
                        .unwrap_or(0)
                };
                assert_eq!(
                    io.input_locations,
                    locations(spv::StorageClass::Input),
                    "{id}"
                );
                assert_eq!(
                    io.output_locations,
                    locations(spv::StorageClass::Output),
                    "{id}"
                );
            }
            assert_eq!(
                actual.entry_points[0].operands[0], module.entry_points[0].operands[0],
                "{id}"
            );
            let modes = |module: &rspirv::dr::Module| {
                let mut modes: Vec<_> = module
                    .execution_modes
                    .iter()
                    .map(|i| format!("{:?}", &i.operands[1..]))
                    .collect();
                modes.sort();
                modes
            };
            // The recording does not declare the early fragment tests the stage declares on its
            // own.
            let mut actual_modes = modes(&actual);
            let forced = captured.stages().iter().any(|stage| {
                stage.stage() == rust.stage()
                    && matches!(
                        stage.parameters(),
                        StageParameters::Graphics { state, .. } if state.early_z_force
                    )
            });
            if rust.metadata().early_fragment_tests && !forced {
                actual_modes.retain(|mode| mode != "[ExecutionMode(EarlyFragmentTests)]");
            }
            assert_eq!(actual_modes, modes(&module), "{id}: {:?}", rust.stage());
            let enabled = module.execution_modes.iter().any(|i| {
                i.operands.get(1) == Some(&Operand::ExecutionMode(spv::ExecutionMode::Xfb))
            });
            assert_eq!(
                enabled,
                rust.metadata().transform_feedback.is_some(),
                "{id}: {:?}",
                rust.stage()
            );
            if enabled {
                assert_eq!(
                    rust.metadata().transform_feedback.as_ref().unwrap(),
                    &capture::feedback_declarations(&words),
                    "{id}"
                );
            }
            assert_eq!(
                capture::feedback_declarations(rust.words()),
                capture::feedback_declarations(&words),
                "{id}: {:?}",
                rust.stage()
            );
        }
    }
}

#[test]
fn incomplete_tessellation_and_invalid_stage_modes_are_rejected() {
    let records: Vec<serde_json::Value> =
        include_str!("../../../tests/fixtures/shader-stage-pipeline-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    let tessellation = &records
        .iter()
        .find(|r| r["input"]["id"] == "stage-tessellation-1-0-0")
        .unwrap()["input"];
    let captured = capture::recorded(tessellation, system::host(32));
    for missing in [Stage::TessellationControl, Stage::TessellationEvaluation] {
        let input = CompilationInput::graphics(
            captured
                .stages()
                .iter()
                .filter(|s| s.stage() != missing)
                .cloned()
                .collect(),
            None,
            *captured.host(),
            capture::policy(),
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
            compile_graphics(&input),
            Err(spirv::ShaderError::Capture(CaptureError::InvalidStageGroup))
        ));
    }
    for threads in [0, 33] {
        let mut input = tessellation.clone();
        input["tessellation_control_words"][1] = format!("{:016x}", threads << 24).into();
        assert!(matches!(
            compile_graphics(&capture::recorded(&input, system::host(32))),
            Err(spirv::ShaderError::UnsupportedState(
                "graphics stage execution modes"
            ))
        ));
    }
    let geometry = &records
        .iter()
        .find(|r| r["input"]["id"] == "stage-geometry-triangle")
        .unwrap()["input"];
    let mut host = system::host(32);
    host.geometry_shaders = false;
    let converted = compile_graphics(&capture::recorded(geometry, host)).unwrap();
    assert_eq!(
        converted.vertex_as_compute().unwrap().stage(),
        Stage::Compute
    );
    assert_eq!(
        converted.geometry_as_compute().unwrap().stage(),
        Stage::Compute
    );
    assert!(
        !converted
            .stages()
            .iter()
            .any(|shader| shader.stage() == Stage::Geometry)
    );
}

#[test]
#[ignore = "requires SPIRV_VAL"]
fn linked_stage_modules_validate_with_external_tool() {
    let validator = std::env::var("SPIRV_VAL").expect("SPIRV_VAL is required");
    let directory = std::env::var("TMPDIR").unwrap();
    for line in include_str!("../../../tests/fixtures/shader-stage-pipeline-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        if id == "stage-geometry-passthrough-1"
            || id == "stage-tessellation-barrier"
            || (id.contains("review-storage") && !id.ends_with("-live"))
        {
            for (index, shader) in record["stages"].as_array().unwrap().iter().enumerate() {
                let words: Vec<_> = shader["spirv"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let path =
                    std::path::Path::new(&directory).join(format!("{id}-{index}-recorded.spv"));
                std::fs::write(
                    &path,
                    words
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let result = std::process::Command::new(&validator)
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&path)
                    .output()
                    .unwrap();
                let diagnostic = String::from_utf8_lossy(&result.stderr);
                if id == "stage-tessellation-barrier" && index == 1 {
                    assert!(
                        !result.status.success(),
                        "recorded TCS barrier unexpectedly validated"
                    );
                    assert!(
                        diagnostic.contains("VUID-StandaloneSpirv-ExecutionModel-07320"),
                        "{id}/{index}/recorded: {diagnostic}"
                    );
                    assert!(
                        diagnostic.contains(
                            "Workgroup Memory Scope can't be used with TessellationControl"
                        ),
                        "{id}/{index}/recorded: {diagnostic}"
                    );
                } else if id == "stage-geometry-passthrough-1" && index == 1 {
                    assert!(
                        !result.status.success(),
                        "recorded NV passthrough unexpectedly validated"
                    );
                    assert!(
                        diagnostic.contains("decorated with PassthroughNV multiple times"),
                        "{id}/{index}/recorded: {diagnostic}"
                    );
                } else {
                    assert!(
                        result.status.success(),
                        "{id}/{index}/recorded: {diagnostic}"
                    );
                }
            }
            continue;
        }
        let program = compile_graphics(&capture::recorded_with_textures(
            input,
            system::host(32),
            &texture_capture::states(input),
        ))
        .unwrap();
        for (index, rust) in program.stages().iter().enumerate() {
            let recorded: Vec<_> = record["stages"][index]["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            for (name, words) in [("recorded", &recorded[..]), ("rust", rust.words())] {
                let path =
                    std::path::Path::new(&directory).join(format!("{id}-{index}-{name}.spv"));
                let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                std::fs::write(&path, bytes).unwrap();
                let result = std::process::Command::new(&validator)
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&path)
                    .output()
                    .unwrap();
                assert!(
                    result.status.success(),
                    "{id}/{index}/{name}: {}",
                    String::from_utf8_lossy(&result.stderr)
                );
            }
        }
    }
}

#[test]
fn debug_unused_geometry_image_atomic_retains_its_update() {
    let record: serde_json::Value =
        include_str!("../../../tests/fixtures/shader-stage-pipeline-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "stage-geometry-review-storage-debug")
            .unwrap();
    let input = capture::recorded_with_textures(
        &record["input"],
        system::host(32),
        &texture_capture::states(&record["input"]),
    );
    let program = compile_graphics(&input).unwrap();
    let geometry = program
        .stages()
        .iter()
        .find(|stage| stage.stage() == Stage::Geometry)
        .unwrap();
    let module = load_words(geometry.words()).unwrap();
    assert!(
        module
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.instructions)
            .any(|instruction| instruction.class.opcode == spv::Op::AtomicExchange)
    );
    let image = &geometry.metadata().images[0];
    assert!(image.usage.image_atomic && image.usage.image_store);
    assert_eq!(image.format, spv::ImageFormat::R32ui);
    assert_eq!((image.binding.set, image.binding.binding), (3, 32));
}
