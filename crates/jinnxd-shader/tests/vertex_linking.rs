use crate::spirv;
use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;
use crate::tests::common::texture_capture;

use crate::{
    CaptureError, CompilationInput, CompileOptions, ResourceCapture, Stage, StageCapture,
    TextureKey, TextureState, TransformFeedback, spirv::compile_graphics,
};
use rspirv::{dr::Operand, spirv as spv};

#[test]
fn paired_resource_reservations_and_uses_match_recording() {
    for line in include_str!("../../../tests/fixtures/shader-vertex-resource-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        let captured = capture::recorded_with_textures(
            &record["input"],
            system::host(32),
            &texture_capture::states(&record["input"]),
        );
        let unchanged = captured.clone();
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error}"));
        let actual = program.stages()[0].metadata();
        let recorded = &record["stages"][0];
        let buffers: Vec<_> = actual.constant_buffers.iter().map(|d|
            serde_json::json!({"set": d.binding.set, "binding": d.binding.binding, "slot": d.slot})
        ).collect();
        assert_eq!(
            serde_json::json!(buffers),
            recorded["constant_buffers"],
            "{id}: final uses"
        );
        let textures: Vec<_> = actual
            .textures
            .iter()
            .map(|d| {
                (
                    d.binding.set,
                    d.binding.binding,
                    d.key.constant_buffer_slot,
                    d.key.handle,
                    d.array_length,
                )
            })
            .collect();
        let expected_textures: Vec<_> = recorded["textures"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| {
                (
                    d["set"].as_u64().unwrap() as u32,
                    d["binding"].as_u64().unwrap() as u32,
                    d["slot"].as_i64().unwrap() as i32,
                    d["handle"].as_i64().unwrap() as i32,
                    d["count"].as_u64().unwrap() as u32,
                )
            })
            .collect();
        assert_eq!(
            textures, expected_textures,
            "{id}: duplicate texture identity and order"
        );

        // Limit diagnostics expose reservations, including loads removed later.
        let mut policy = captured.bindings();
        policy.constant_buffers.per_stage = 0;
        let limited = CompilationInput::graphics(
            captured.stages().to_vec(),
            captured.vertex_a().cloned(),
            *captured.host(),
            policy,
            captured.options(),
        )
        .unwrap();
        let limited = compile_graphics(&limited).unwrap();
        let reserved: Vec<_> = limited.stages()[0]
            .metadata()
            .binding_warnings
            .iter()
            .filter(|warning| warning.set == policy.constant_buffers.set)
            .map(|warning| warning.index)
            .collect();
        let expected: Vec<_> = recorded["constant_buffer_reservations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|reservation| reservation["slot"].as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            reserved, expected,
            "{id}: B before A, then combined final uses"
        );
        assert_eq!(captured, unchanged);
    }
}

#[test]
fn valid_pairs_compile_and_recursive_mapping_is_rejected() {
    for line in include_str!("../../../tests/fixtures/shader-vertex-pair-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = capture::recorded(&record["input"], system::host(32));
        let unchanged = input.clone();
        let result = compile_graphics(&input);
        let id = record["input"]["id"].as_str().unwrap();
        if record["validation"] == "source-invalid-recursion" {
            assert!(
                matches!(
                    result,
                    Err(spirv::ShaderError::UnsupportedControl(
                        "recursive shader functions"
                    ))
                ),
                "{id}: {result:?}"
            );
        } else {
            let program = result.unwrap_or_else(|error| panic!("{id}: {error}"));
            assert_eq!(program.stages().len(), 2, "{id}");
            assert!(
                program.stages()[0].metadata().transform_feedback.is_some(),
                "{id}"
            );
            assert!(
                program.stages()[1].metadata().transform_feedback.is_none(),
                "{id}"
            );
            let module = rspirv::dr::load_words(program.stages()[0].words()).unwrap();
            if id == "vertex-pair-local-banks-size4" {
                let arrays = module
                    .types_global_values
                    .iter()
                    .filter(|instruction| {
                        instruction.class.opcode == spv::Op::Variable
                            && instruction.operands.first()
                                == Some(&Operand::StorageClass(spv::StorageClass::Private))
                    })
                    .count();
                assert_eq!(arrays, 2, "A and B must own distinct private allocations");
            }
        }
        assert_eq!(
            input, unchanged,
            "{id}: compilation changed its owned input"
        );
    }
}

#[test]
fn component_forwarding_removes_matching_host_vertex_input() {
    let state = capture::state();
    let a = capture::stage(
        Stage::Vertex,
        &[capture::mov(4, 11), 0xeff0_0000_0907_ff04, capture::EXIT],
        state.clone(),
        0,
        0,
    );
    let b = capture::stage(
        Stage::Vertex,
        &[
            0xefd9_8000_0807_ff00,
            0xeff1_8000_0707_ff00,
            0xefd8_0000_0907_ff04,
            0xeff0_0000_0807_ff04,
            capture::EXIT,
        ],
        state,
        0,
        0,
    );
    let input = CompilationInput::graphics(
        vec![b],
        Some(a),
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
    let result = compile_graphics(&input).unwrap();
    let module = rspirv::dr::load_words(result.stages()[0].words()).unwrap();
    let inputs: Vec<_> = module
        .types_global_values
        .iter()
        .filter(|instruction| {
            instruction.class.opcode == spv::Op::Variable
                && instruction.operands.first()
                    == Some(&Operand::StorageClass(spv::StorageClass::Input))
        })
        .filter_map(|instruction| instruction.result_id)
        .collect();
    let locations: Vec<_> = module
        .annotations
        .iter()
        .filter_map(|instruction| match instruction.operands.as_slice() {
            [
                Operand::IdRef(id),
                Operand::Decoration(spv::Decoration::Location),
                Operand::LiteralBit32(location),
            ] if inputs.contains(id) => Some(*location),
            _ => None,
        })
        .collect();
    assert_eq!(locations, [0]);
    assert_eq!(result.stages().len(), 1);
}

fn pair_resources(
    length: Option<u32>,
    mask: u32,
    textures: &[(TextureKey, TextureState)],
) -> ResourceCapture {
    let mut lengths = [None; 18];
    lengths[2] = length;
    ResourceCapture::capture(
        mask,
        false,
        &lengths,
        1,
        1,
        textures,
        TransformFeedback::Disabled,
    )
    .unwrap()
}

fn pair_stage(code: &[u64], resources: ResourceCapture) -> StageCapture {
    let mut words = vec![0; 10];
    words[0] = 1 << 10;
    words.extend(
        code.chunks(3)
            .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied())),
    );
    StageCapture::graphics(
        crate::ShaderIsa::Maxwell,
        &words,
        &[],
        capture::state(),
        resources,
    )
    .unwrap()
}

fn pair_input(a: StageCapture, b: StageCapture) -> CompilationInput {
    CompilationInput::graphics(
        vec![b],
        Some(a),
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
    .unwrap()
}

#[test]
fn partial_capture_supplies_other_program_indexed_lookup() {
    let b_code = [
        0xefd8_0000_0807_ff10, // Dynamic host input supplies the byte offset.
        0xef90_0000_0000_0000 | (4 << 48) | (2 << 36) | (16 << 8) | (7 << 16) | 6,
        capture::mov(1, 0),
        capture::mov(2, 1),
        (0x3740 << 50) | (2 << 28) | (6 << 20) | (1 << 31) | (1 << 8) | (7 << 16) | 4,
        0xeff0_0000_0807_ff04,
        capture::EXIT,
    ];
    for (a_length, b_length) in [(Some(3), None), (None, Some(3))] {
        let input = pair_input(
            pair_stage(&[capture::EXIT], pair_resources(a_length, 5, &[])),
            pair_stage(&b_code, pair_resources(b_length, 5, &[])),
        );
        let unchanged = input.clone();
        let program = compile_graphics(&input).unwrap();
        assert_eq!(program.stages()[0].metadata().textures[0].array_length, 3);
        assert_eq!(input, unchanged);
    }
}

#[test]
fn conflicting_answers_do_not_poison_later_compilation() {
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 4,
    };
    let texture = TextureState {
        dimension: spv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: spv::ImageFormat::Unknown,
        normalized_coordinates: true,
    };
    let conflicts = [
        (
            pair_resources(Some(3), 5, &[]),
            pair_resources(Some(4), 5, &[]),
            CaptureError::ConflictingVertexState("constant buffer array length"),
        ),
        (
            pair_resources(None, 5, &[]),
            pair_resources(None, 1, &[]),
            CaptureError::ConflictingVertexState("resource queries"),
        ),
        (
            pair_resources(None, 5, &[(key, texture)]),
            pair_resources(
                None,
                5,
                &[(
                    key,
                    TextureState {
                        normalized_coordinates: false,
                        ..texture
                    },
                )],
            ),
            CaptureError::ConflictingTexture(key),
        ),
    ];
    for (a, b, expected) in conflicts {
        let input = pair_input(
            pair_stage(&[capture::EXIT], a),
            pair_stage(&[capture::EXIT], b),
        );
        let unchanged = input.clone();
        assert!(
            matches!(compile_graphics(&input), Err(spirv::ShaderError::Capture(error)) if error == expected)
        );
        assert_eq!(input, unchanged);
    }
    compile_graphics(&pair_input(
        pair_stage(&[capture::EXIT], pair_resources(None, 5, &[])),
        pair_stage(&[capture::EXIT], pair_resources(None, 5, &[])),
    ))
    .unwrap();
}

#[test]
fn owned_pairs_survive_adapter_drop_and_concurrent_compilation() {
    let input = {
        let record: serde_json::Value = serde_json::from_str(
            include_str!("../../../tests/fixtures/shader-vertex-pair-spirv.jsonl")
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        capture::recorded(&record["input"], system::host(32))
    };
    let unchanged = input.clone();
    let first = compile_graphics(&input).unwrap();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..2)
            .map(|_| scope.spawn(|| compile_graphics(&input).unwrap()))
            .collect();
        for worker in workers {
            let result = worker.join().unwrap();
            for (actual, expected) in result.stages().iter().zip(first.stages()) {
                assert_eq!(actual.stage(), expected.stage());
                assert_eq!(actual.metadata(), expected.metadata());
            }
        }
    });
    assert_eq!(input, unchanged);
}

#[test]
fn either_direct_buffer_load_uses_common_texture_answer() {
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 0,
    };
    let state = TextureState {
        dimension: spv::Dim::DimBuffer,
        array: false,
        multisample: false,
        shadow: false,
        format: spv::ImageFormat::Unknown,
        normalized_coordinates: true,
    };
    let load = [
        capture::mov(1, 0),
        (0x3700 << 50) | 4 | (1 << 8) | (7 << 16) | (255 << 20) | (1 << 31),
        0xeff0_0000_0807_ff04,
        capture::EXIT,
    ];
    let forward = [0xefd8_0000_0807_ff04, 0xeff0_0000_0807_ff04, capture::EXIT];
    for (a_code, b_code, a_textures, b_textures) in [
        (&load[..], &forward[..], &[][..], &[(key, state)][..]),
        (
            &[capture::EXIT][..],
            &load[..],
            &[(key, state)][..],
            &[][..],
        ),
    ] {
        let input = pair_input(
            pair_stage(a_code, pair_resources(None, 5, a_textures)),
            pair_stage(b_code, pair_resources(None, 5, b_textures)),
        );
        let unchanged = input.clone();
        let result = compile_graphics(&input).unwrap();
        let descriptors = &result.stages()[0].metadata().textures;
        assert_eq!(descriptors.len(), 1);
        assert_eq!(descriptors[0].shape.unwrap().dimension, spv::Dim::DimBuffer);
        assert_eq!(input, unchanged);
    }
}
