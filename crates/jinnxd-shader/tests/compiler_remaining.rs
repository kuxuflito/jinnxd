use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

#[test]
fn recorded_interfaces_and_joined_compute_own_artifact_info() {
    let records: Vec<serde_json::Value> =
        include_str!("../../../tests/fixtures/shader-compiler-remaining-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    assert_eq!(records.len(), 2);
    for record in records {
        let input = capture::recorded(&record["input"], system::host(32));
        let preserved = input.clone();
        let compiled = crate::spirv::compile_graphics(&input).unwrap();
        assert_eq!(input, preserved);
        assert_eq!(
            compiled.stages().len(),
            record["stages"].as_array().unwrap().len()
        );
        for (shader, recorded) in compiled
            .stages()
            .iter()
            .zip(record["stages"].as_array().unwrap())
            .chain(
                compiled.vertex_as_compute().zip(
                    record
                        .get("vertex_as_compute")
                        .filter(|value| !value.is_null()),
                ),
            )
        {
            let info = shader.metadata();
            assert_eq!(
                info.uses_instance_id,
                recorded["uses_instance_id"].as_bool().unwrap()
            );
            assert_eq!(
                info.clip_distances_written,
                recorded["clip_distances_written"].as_u64().unwrap() as u8
            );
            assert_eq!(
                info.uses_rt_layer,
                recorded["uses_rt_layer"].as_bool().unwrap()
            );
            assert_eq!(
                info.uses_frag_coord,
                recorded["uses_frag_coord"].as_bool().unwrap()
            );
            assert_eq!(
                info.fragment_output_map,
                recorded["fragment_output_map"].as_u64().unwrap() as u32
            );
            if let Some(validator) = std::env::var_os("SPIRV_VAL") {
                let path = std::path::PathBuf::from(std::env::var_os("TMPDIR").unwrap())
                    .join("compiler-remaining.spv");
                std::fs::write(
                    &path,
                    shader
                        .words()
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let result = std::process::Command::new(validator)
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
        if record["input"]["vertex_as_compute"] == true {
            assert!(input.vertex_a().is_some());
            let compute = compiled.vertex_as_compute().unwrap();
            assert_eq!(
                compute
                    .metadata()
                    .graphics_transform
                    .unwrap()
                    .output_words_per_invocation,
                record["vertex_as_compute"]["output_words_per_invocation"]
                    .as_u64()
                    .unwrap() as u32
            );
            assert_eq!(
                compute.metadata().textures.len(),
                record["vertex_as_compute"]["textures"]
                    .as_array()
                    .unwrap()
                    .len()
            );
            assert!(!compiled.stages()[0].metadata().uses_draw_parameters);
        } else {
            assert!(compiled.vertex_as_compute().is_none());
            assert_eq!(compiled.stages()[0].metadata().clip_distances_written, 1);
            let feedback = compiled.stages()[0]
                .metadata()
                .transform_feedback
                .as_ref()
                .unwrap();
            assert_eq!((feedback[0].stride, feedback[0].data_size), (40, 32));
        }
    }
}

#[test]
fn fixed_defaults_keep_location_sixteen_with_reserved_inputs() {
    use rspirv::{dr::Operand, spirv as spv};
    let mut record: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-compiler-remaining-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    for word in record["input"]["fragment_words"].as_array_mut().unwrap() {
        let instruction = u64::from_str_radix(word.as_str().unwrap(), 16).unwrap();
        if instruction >> 60 == 14 && instruction & 255 == 0 {
            *word = format!("{:016x}", (instruction & !(0x3ff << 28)) | (0x90 << 28)).into();
        }
    }
    let input = capture::recorded(&record["input"], system::host(32));
    let prepared =
        crate::stage_program::prepare_queries(&crate::queries::QueryInput::snapshot(&input))
            .unwrap();
    assert!(prepared.stages[0].linkage.next_uses_fixed_attributes);
    assert_eq!(
        prepared.stages[1].program.usage().static_input_attributes,
        3
    );
    let compiled = crate::spirv::compile_graphics(&input).unwrap();
    let module = rspirv::dr::load_words(compiled.stages()[0].words()).unwrap();
    assert!(module.annotations.iter().any(|instruction| matches!(
        instruction.operands.as_slice(),
        [
            Operand::IdRef(_),
            Operand::Decoration(spv::Decoration::Location),
            Operand::LiteralBit32(16)
        ]
    )));
}
