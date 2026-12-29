use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

fn validate(program: &crate::spirv::GraphicsProgram) {
    let Some(validator) = std::env::var_os("SPIRV_VAL") else {
        return;
    };
    let directory = std::env::var_os("TMPDIR").expect("bounded shader test output directory");
    for (index, shader) in program
        .stages()
        .iter()
        .chain(program.vertex_as_compute())
        .enumerate()
    {
        let path = std::path::PathBuf::from(&directory).join(format!(
            "feedback-emulated-{}-{index}.spv",
            std::process::id()
        ));
        std::fs::write(
            &path,
            shader
                .words()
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
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn software_feedback_reserves_buffers_and_keeps_draw_usage() {
    use crate::{GeneratedResourceRole, spirv::compile_graphics};
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-feedback-emulated-spirv.jsonl").trim(),
    )
    .unwrap();
    let mut host = system::host(32);
    host.transform_feedback = false;
    let input = capture::recorded(&record["input"], host);
    let preserved = input.clone();
    let program = compile_graphics(&input).unwrap();
    validate(&program);
    assert_eq!(input, preserved);
    assert!(program.vertex_as_compute().is_none());
    for (rust, recorded) in program
        .stages()
        .iter()
        .zip(record["stages"].as_array().unwrap())
    {
        let metadata = rust.metadata();
        assert!(metadata.transform_feedback.is_none());
        assert!(metadata.warnings.is_empty());
        assert_eq!(
            metadata.uses_draw_parameters,
            recorded["uses_draw_parameters"].as_bool().unwrap()
        );
        let resources = &metadata.generated_resources;
        assert_eq!(resources.len(), 4);
        for (index, resource) in resources.iter().enumerate() {
            assert_eq!(
                resource.role,
                GeneratedResourceRole::TransformFeedback(index as u8)
            );
            assert_eq!(
                (
                    resource.binding.set,
                    resource.binding.binding,
                    resource.write
                ),
                (1, index as u32, true)
            );
        }
        assert!(recorded["storage_buffers"].as_array().unwrap().is_empty());
        let words: Vec<_> = recorded["spirv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| word.as_u64().unwrap() as u32)
            .collect();
        let module = rspirv::dr::load_words(&words).unwrap();
        let storage: std::collections::BTreeSet<_> = module
            .types_global_values
            .iter()
            .filter(|instruction| {
                instruction.class.opcode == rspirv::spirv::Op::Variable
                    && matches!(
                        instruction.operands.first(),
                        Some(rspirv::dr::Operand::StorageClass(
                            rspirv::spirv::StorageClass::StorageBuffer
                                | rspirv::spirv::StorageClass::Uniform
                        ))
                    )
            })
            .filter_map(|instruction| instruction.result_id)
            .collect();
        let storage: std::collections::BTreeSet<_> = module
            .annotations
            .iter()
            .filter_map(|instruction| match instruction.operands.as_slice() {
                [
                    rspirv::dr::Operand::IdRef(variable),
                    rspirv::dr::Operand::Decoration(rspirv::spirv::Decoration::DescriptorSet),
                    rspirv::dr::Operand::LiteralBit32(1),
                ] if storage.contains(variable) => Some(*variable),
                _ => None,
            })
            .collect();
        let mut bindings: Vec<_> = module
            .annotations
            .iter()
            .filter_map(|instruction| match instruction.operands.as_slice() {
                [
                    rspirv::dr::Operand::IdRef(variable),
                    rspirv::dr::Operand::Decoration(rspirv::spirv::Decoration::Binding),
                    rspirv::dr::Operand::LiteralBit32(binding),
                ] if storage.contains(variable) => Some(*binding),
                _ => None,
            })
            .collect();
        bindings.sort_unstable();
        assert_eq!(bindings, [0, 1, 2, 3]);
    }

    let mut compute_host = *input.host();
    compute_host.vertex_store_and_atomics = false;
    let compute = compile_graphics(&capture::recorded(&record["input"], compute_host)).unwrap();
    validate(&compute);
    let child = compute.vertex_as_compute().unwrap();
    assert!(child.metadata().uses_draw_parameters);
    assert!(!compute.stages()[0].metadata().uses_draw_parameters);
    let output = child
        .metadata()
        .generated_resources
        .iter()
        .find(|resource| resource.role == GeneratedResourceRole::VertexOutput)
        .unwrap();
    assert_eq!((output.binding.binding, output.write), (4, true));
    let passthrough = compute.stages()[0]
        .metadata()
        .generated_resources
        .iter()
        .find(|resource| resource.role == GeneratedResourceRole::VertexOutput)
        .unwrap();
    assert_eq!((passthrough.binding.binding, passthrough.write), (4, false));
}
