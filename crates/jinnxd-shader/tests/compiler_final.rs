use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;
use crate::tests::common::texture_capture;

#[test]
fn compiler_applies_hoisting_and_float64_input_policy() {
    use crate::spirv::compile_graphics;
    use rspirv::{dr::Operand, spirv as spv};
    for line in include_str!("../../../tests/fixtures/shader-compiler-final-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = capture::recorded_with_textures(
            &record["input"],
            system::host(32),
            &texture_capture::states(&record["input"]),
        );
        let preserved = input.clone();
        let compiled = compile_graphics(&input).unwrap();
        assert_eq!(input, preserved);
        if record["input"]["id"] == "sampled-fragment-hoisted-bias" {
            let module = rspirv::dr::load_words(compiled.stages()[1].words()).unwrap();
            assert!(
                module
                    .capabilities
                    .iter()
                    .any(|instruction| instruction.operands
                        == [Operand::Capability(spv::Capability::DerivativeControl)])
            );
            let operations: Vec<_> = module
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .flat_map(|block| &block.instructions)
                .collect();
            assert!(
                operations
                    .iter()
                    .any(|instruction| instruction.class.opcode == spv::Op::DPdxCoarse)
            );
            assert!(
                operations
                    .iter()
                    .any(|instruction| instruction.class.opcode == spv::Op::DPdyCoarse)
            );
            assert!(operations.iter().any(|instruction| {
                instruction.class.opcode == spv::Op::ImageSampleExplicitLod
                    && instruction
                        .operands
                        .contains(&Operand::ImageOperands(spv::ImageOperands::GRAD))
            }));
            assert!(
                !operations
                    .iter()
                    .any(|instruction| instruction.class.opcode == spv::Op::ImageSampleImplicitLod)
            );
        } else {
            let recorded = &record["stages"][0];
            assert!(!input.host().shader_float64);
            assert!(!compiled.stages()[0].metadata().uses_float64);
            let usage = compiled.stages()[0].metadata().vertex_inputs.unwrap();
            assert_eq!(
                (usage.integer, usage.float),
                (
                    recorded["integer_used_input_attributes"].as_u64().unwrap() as u32,
                    recorded["float_used_input_attributes"].as_u64().unwrap() as u32,
                )
            );
            assert_eq!((usage.signed | usage.unsigned) & !usage.integer, 0);
        }
        if let Some(validator) = std::env::var_os("SPIRV_VAL") {
            for (index, shader) in compiled.stages().iter().enumerate() {
                let path = std::path::PathBuf::from(std::env::var_os("TMPDIR").unwrap())
                    .join(format!("compiler-final-{}-{index}.spv", std::process::id()));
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
    }
}
