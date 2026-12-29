use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use crate::{Stage, spirv::compile_graphics};
use rspirv::{dr::load_words, spirv as spv};

#[test]
fn normalization_keeps_recorded_resources_and_feedback() {
    for line in include_str!("../../../tests/fixtures/shader-program-normalization-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-optimizer-history-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-compiler-boundary-spirv.jsonl").lines())
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        let captured = capture::recorded(&record["input"], system::host(32));
        let unchanged = captured.clone();
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error}"));
        for (rust, recorded) in program
            .stages()
            .iter()
            .zip(record["stages"].as_array().unwrap())
        {
            let buffers: Vec<_> = rust.metadata().constant_buffers.iter().map(|descriptor|
                serde_json::json!({"set":descriptor.binding.set,"binding":descriptor.binding.binding,"slot":descriptor.slot})
            ).collect();
            assert_eq!(
                serde_json::json!(buffers),
                recorded["constant_buffers"],
                "{id}: {:?}",
                rust.stage()
            );
            let storage: Vec<_> = rust.metadata().storage_buffers.iter().map(|descriptor|
                serde_json::json!({"set":descriptor.binding.set,"binding":descriptor.binding.binding,
                    "slot":descriptor.slot,"constant_buffer_slot":descriptor.constant_buffer_slot,
                    "constant_buffer_offset":descriptor.constant_buffer_offset,"write":descriptor.write})
            ).collect();
            assert_eq!(
                serde_json::json!(storage),
                recorded["storage_buffers"],
                "{id}: storage descriptors"
            );
            if id.starts_with("graphics-atomic-") && rust.stage() == Stage::Vertex {
                assert_eq!(
                    rust.metadata().constant_buffers.len(),
                    1,
                    "{id}: final CB use"
                );
                assert_eq!(
                    rust.metadata().constant_buffers[0].slot,
                    1,
                    "{id}: atomic data operand"
                );
            }
            let words: Vec<_> = recorded["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(
                capture::feedback_declarations(rust.words()),
                capture::feedback_declarations(&words),
                "{id}: {:?}",
                rust.stage()
            );
            if rust.stage() == Stage::Geometry {
                let actual = load_words(rust.words()).unwrap();
                let expected = load_words(&words).unwrap();
                let emitted = |module: &rspirv::dr::Module| {
                    module
                        .all_inst_iter()
                        .filter(|instruction| instruction.class.opcode == spv::Op::EmitVertex)
                        .count()
                };
                assert_eq!(
                    emitted(&actual),
                    emitted(&expected),
                    "{id}: main and private returns"
                );
                let maximum = |module: &rspirv::dr::Module| {
                    module
                        .execution_modes
                        .iter()
                        .find(|mode| {
                            mode.operands.get(1)
                                == Some(&rspirv::dr::Operand::ExecutionMode(
                                    spv::ExecutionMode::OutputVertices,
                                ))
                        })
                        .unwrap()
                        .operands[2]
                        .clone()
                };
                assert_eq!(
                    maximum(&actual),
                    maximum(&expected),
                    "{id}: adjacency output count"
                );
            }
        }
        assert_eq!(captured, unchanged, "{id}: immutable capture");
    }
}

#[test]
#[ignore = "requires SPIRV_VAL"]
fn normalized_recorded_and_emitted_modules_validate() {
    let validator = std::env::var_os("SPIRV_VAL").expect("SPIRV_VAL is required");
    for line in include_str!("../../../tests/fixtures/shader-program-normalization-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-input-analysis-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-optimizer-history-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-compiler-boundary-spirv.jsonl").lines())
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        let captured = capture::recorded(&record["input"], system::host(32));
        let program = compile_graphics(&captured).unwrap();
        let original: Vec<Vec<u32>> = record["stages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|stage| {
                stage["spirv"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|word| word.as_u64().unwrap() as u32)
                    .collect()
            })
            .collect();
        for (index, words) in program
            .stages()
            .iter()
            .map(|stage| stage.words())
            .chain(original.iter().map(Vec::as_slice))
            .enumerate()
        {
            let path = std::env::temp_dir()
                .join(format!("program-{}-{id}-{index}.spv", std::process::id()));
            std::fs::write(
                &path,
                words
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let result = std::process::Command::new(&validator)
                .args(["--target-env", "vulkan1.1"])
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(
                result.status.success(),
                "{id} module{index}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }
}
