use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use crate::spirv::compile_graphics;

fn compile_case(case: &str) {
    for line in
        include_str!("../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl").lines()
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        if id != case {
            continue;
        }
        let captured = capture::recorded(&record["input"], system::host(32));
        let unchanged = captured.clone();
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!(
            program.stages().len(),
            record["stages"].as_array().unwrap().len(),
            "{id}"
        );
        for (rust, recorded) in program
            .stages()
            .iter()
            .zip(record["stages"].as_array().unwrap())
        {
            assert_eq!(
                format!("{:?}", rust.stage()),
                recorded["stage"].as_str().unwrap(),
                "{id}"
            );
            if recorded["stage"] == "Vertex" {
                assert_eq!(
                    rust.metadata().geometry_vertices_per_primitive,
                    if id == "vtg-geometry-triangle" { 3 } else { 1 }
                );
                assert_eq!(rust.metadata().geometry_max_output_vertices, 0);
                assert_eq!(rust.metadata().threads_per_input_primitive, 0);
            } else if recorded["stage"] == "Geometry" {
                // This count follows the guest vertex stage's topology,
                // independently of the generated triangle output.
                assert_eq!(rust.metadata().geometry_vertices_per_primitive, 1);
                assert_eq!(rust.metadata().geometry_max_output_vertices, 3);
                assert_eq!(rust.metadata().threads_per_input_primitive, 1);
            }
        }
        for (rust, recorded) in [
            (program.vertex_as_compute(), &record["vertex_as_compute"]),
            (
                program.geometry_as_compute(),
                &record["geometry_as_compute"],
            ),
        ] {
            assert_eq!(
                rust.is_some(),
                !recorded.is_null(),
                "{id}: companion ownership"
            );
            if let Some(shader) = rust {
                assert_eq!(shader.stage(), crate::Stage::Compute);
                let transform = shader.metadata().graphics_transform.unwrap();
                if transform.original_stage == crate::Stage::Geometry {
                    assert_eq!(shader.metadata().geometry_vertices_per_primitive, 3);
                    assert_eq!(shader.metadata().geometry_max_output_vertices, 3);
                    assert_eq!(shader.metadata().threads_per_input_primitive, 1);
                }
                assert_eq!(
                    u64::from(transform.input_words_per_invocation),
                    recorded["input_words_per_invocation"].as_u64().unwrap()
                );
                assert_eq!(
                    u64::from(transform.output_words_per_invocation),
                    recorded["output_words_per_invocation"].as_u64().unwrap()
                );
            }
        }
        assert_eq!(captured, unchanged, "{id}: immutable capture");
        return;
    }
    panic!("missing recorded capture {case}");
}

#[test]
fn vertex_store_transform_owns_companion_and_graphics_stages() {
    compile_case("vtg-vertex-store");
}
#[test]
fn geometry_transform_compiles_companions_and_graphics_stages() {
    compile_case("vtg-geometry-triangle");
}
#[test]
fn layer_transform_compiles_geometry_and_forwarded_stages() {
    compile_case("layer-generated-geometry");
}

#[test]
fn combined_layer_emulation_keeps_unaffected_vertex_conversion() {
    let record: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/shader-graphics-transform-combined-spirv.jsonl"
    ))
    .unwrap();
    let captured = capture::recorded(&record["input"], system::host(32));
    let unchanged = captured.clone();
    assert!(matches!(
        compile_graphics(&captured),
        Err(crate::spirv::ShaderError::UnsupportedState(
            "vertex compute Layer emulation (invalid SPIR-V)"
        ))
    ));
    assert_eq!(captured, unchanged);
    let mut unaffected: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    unaffected["input"]["layer_geometry"] = true.into();
    let captured = capture::recorded(&unaffected["input"], system::host(32));
    assert!(
        !captured.host().vertex_store_and_atomics && !captured.host().layer_vertex_tessellation
    );
    let program = compile_graphics(&captured).unwrap();
    assert!(program.vertex_as_compute().is_some());
    assert_eq!(program.stages().len(), 2);
}

#[test]
#[ignore = "requires SPIRV_VAL"]
fn combined_sources_preserve_compute_output_invalidity() {
    let record: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/shader-graphics-transform-combined-spirv.jsonl"
    ))
    .unwrap();
    for (index, shader) in record["stages"]
        .as_array()
        .unwrap()
        .iter()
        .chain(std::iter::once(&record["vertex_as_compute"]))
        .enumerate()
    {
        let path = std::env::temp_dir().join(format!(
            "combined-transform-{}-{index}.spv",
            std::process::id()
        ));
        let bytes: Vec<_> = shader["spirv"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| (word.as_u64().unwrap() as u32).to_le_bytes())
            .collect();
        std::fs::write(&path, bytes).unwrap();
        let output =
            std::process::Command::new(std::env::var_os("SPIRV_VAL").expect("external validator"))
                .args(["--target-env", "vulkan1.1"])
                .arg(&path)
                .output()
                .unwrap();
        std::fs::remove_file(path).unwrap();
        if shader["stage"] == "Compute" {
            assert!(!output.status.success());
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(
                error.contains("VUID-StandaloneSpirv-None-04644")
                    && error.contains("Output Storage Class"),
                "{error}"
            );
        } else {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

#[test]
fn vertex_topology_usage_survives_native_and_compute_lowering() {
    let original: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    for converted in [false, true] {
        for consumes_topology in [false, true] {
            let mut record = original.clone();
            record["input"]["vertex_as_compute"] = converted.into();
            if consumes_topology {
                record["input"]["vertex_words"][11] = "f0c8000001d70000".into();
            }
            let input = capture::recorded(&record["input"], system::host(32));
            let program = compile_graphics(&input).unwrap();
            let shader = if converted {
                program.vertex_as_compute().unwrap()
            } else {
                program
                    .stages()
                    .iter()
                    .find(|stage| stage.stage() == crate::Stage::Vertex)
                    .unwrap()
            };
            assert_eq!(shader.metadata().uses_topology_constant, consumes_topology);
            let mut legacy = serde_json::to_value(shader.metadata()).unwrap();
            legacy
                .as_object_mut()
                .unwrap()
                .remove("uses_topology_constant");
            let legacy: crate::spirv::ShaderMetadata = serde_json::from_value(legacy).unwrap();
            assert!(legacy.uses_topology_constant);
        }
    }
}
