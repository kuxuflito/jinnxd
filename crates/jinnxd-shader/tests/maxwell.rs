use crate::{
    DiscoveryError, DiscoveryInput, Stage,
    maxwell::{Encoding, InstructionName, discover, identify},
};

#[test]
fn discovers_calls_and_reconvergence_without_dead_words() {
    // SSY -> 40; conditional BRA -> 40; SYNC consumes SSY; EXIT.
    let words = [
        0,
        0xe290000001870000,
        0xe24000000100000f,
        0xf0f800000007000f,
        0,
        0xe30000000007000f,
    ];
    let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Vertex)).unwrap();
    let flow: Vec<_> = program.functions[0]
        .blocks
        .iter()
        .map(|block| (block.address, block.successors.clone()))
        .collect();
    assert_eq!(flow, [(8, vec![24, 40]), (24, vec![40]), (40, vec![])]);
    assert_eq!(program.functions[0].blocks[1].reconvergence, [(8, 40)]);

    // CAL at 8 calls the function at 40, continuing at 16.
    let words = [
        0,
        0xe260000001800040,
        0xe30000000007000f,
        u64::MAX,
        0,
        0xe32000000007000f,
    ];
    let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
    assert_eq!(
        program
            .functions
            .iter()
            .map(|f| f.address)
            .collect::<Vec<_>>(),
        [8, 40]
    );
    assert_eq!(program.functions[1].callers, [8]);
    assert_eq!(program.code_size, 48);
}

#[test]
fn indirect_branch_needs_cb1_and_discovers_jump_table_entries() {
    let words = [
        0,
        0x3820038000270000,
        0x3848000000270000,
        0xef90001001070000,
        0,
        0xe25000000007000f,
        0xe30000000007000f,
        0xe30000000007000f,
    ];
    let error = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap_err();
    assert_eq!(
        error,
        DiscoveryError::MissingCb1 {
            offset: 16,
            size: 4
        }
    );
    let mut cb1 = [0u8; 28];
    cb1[16..20].copy_from_slice(&0u32.to_le_bytes());
    cb1[20..24].copy_from_slice(&8u32.to_le_bytes());
    cb1[24..28].copy_from_slice(&8u32.to_le_bytes());
    let input = DiscoveryInput::capture(&words, &cb1, Stage::Compute);
    cb1.fill(0xff);
    let program = discover(&input).unwrap();
    assert_eq!(program.cb1_data_size, 28);
    assert_eq!(program.functions[0].blocks[0].successors, [48, 56]);
}

#[test]
fn distinguishes_operand_forms_and_overlapping_encodings() {
    for (word, name, encoding) in [
        (0x5c58000000000000, InstructionName::Fadd, Encoding::FaddR),
        (0x3858000000000000, InstructionName::Fadd, Encoding::FaddI),
        (0x4c58000000000000, InstructionName::Fadd, Encoding::FaddC),
        (0x8000000000000000, InstructionName::Ld, Encoding::Ld),
        (0xef48000000000000, InstructionName::Lds, Encoding::Lds),
        (
            0x0000000000000000,
            InstructionName::Invalid,
            Encoding::Invalid,
        ),
    ] {
        let instruction = identify(24, word);
        assert_eq!(instruction.name, name, "word {word:016x}");
        assert_eq!(instruction.encoding, encoding, "word {word:016x}");
    }
}

#[test]
fn decoder_matches_the_recording_for_every_opcode_class() {
    let recording = match std::env::var("SHADER_INSTRUCTION_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-instructions.jsonl").to_owned(),
    };
    let mut next = 0;
    for line in recording.lines() {
        let range: serde_json::Value = serde_json::from_str(line).unwrap();
        let start = range["start"].as_u64().unwrap();
        let end = range["end"].as_u64().unwrap();
        assert_eq!(start, next, "missing opcode coverage");
        assert!(start < end && end <= 16384);
        for index in start..end {
            // The low bits are ignored by instruction identification. Exercise
            // both zero and set bits to catch accidental extended masks.
            for low in [0, (1 << 50) - 1] {
                let decoded = identify(0, (index << 50) | low);
                assert_eq!(
                    format!("{:?}", decoded.name),
                    range["name"].as_str().unwrap().replace('_', "")
                );
                assert_eq!(
                    format!("{:?}", decoded.encoding),
                    range["encoding"].as_str().unwrap()
                );
                assert_eq!(
                    u64::from(decoded.properties),
                    range["properties"].as_u64().unwrap()
                );
            }
        }
        next = end;
    }
    assert_eq!(next, 16384, "incomplete opcode coverage");
}

#[test]
fn missing_code_and_unaligned_targets_are_not_partial_programs() {
    assert_eq!(
        discover(&DiscoveryInput::capture(
            &[0, 0xe24000000187000f],
            &[],
            Stage::Compute
        )),
        Err(DiscoveryError::MissingCode(40))
    );
    assert_eq!(
        discover(&DiscoveryInput::capture(
            &[0, 0xe24000000017000f],
            &[],
            Stage::Compute
        )),
        Err(DiscoveryError::UnalignedTarget(17))
    );
    let mut words = [0, 0xe30000000007000f];
    let input = DiscoveryInput::capture(&words, &[], Stage::Compute);
    words.fill(u64::MAX);
    assert_eq!(discover(&input).unwrap().code_size, 16);
}

#[test]
fn clip_distance_metadata_requires_exact_component_addresses() {
    for (word, expected) in [
        (0xeff000002c17ff00, 0),
        (0xeff180002c17ff00, 0),
        (0xeff180002bc7ff00, 7),
        (0xeff180002dc7ff00, 0x80),
    ] {
        let program = discover(&DiscoveryInput::capture(
            &[0, word, 0xe30000000007000f],
            &[],
            Stage::Vertex,
        ))
        .unwrap();
        assert_eq!(
            program.usage.clip_distances_written, expected,
            "{word:016x}"
        );
    }
}

#[test]
fn function_graph_and_attribute_discovery_match_the_recording() {
    let recording = match std::env::var("SHADER_DISCOVERY_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-discovery.jsonl").to_owned(),
    };
    let mut cases = std::collections::BTreeSet::new();
    for line in recording.lines() {
        let case: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = case["id"].as_str().unwrap();
        assert!(cases.insert(id.to_owned()));
        let words: Vec<_> = case["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| u64::from_str_radix(w.as_str().unwrap(), 16).unwrap())
            .collect();
        let cb1: Vec<_> = case["cb1"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let stage = match case["stage"].as_str().unwrap() {
            "Compute" => Stage::Compute,
            "Vertex" => Stage::Vertex,
            "TessellationControl" => Stage::TessellationControl,
            "TessellationEvaluation" => Stage::TessellationEvaluation,
            "Geometry" => Stage::Geometry,
            "Fragment" => Stage::Fragment,
            other => panic!("unknown stage {other}"),
        };
        let program = discover(&DiscoveryInput::capture(&words, &cb1, stage))
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(
            program.code_size,
            case["code_size"].as_u64().unwrap(),
            "{id}"
        );
        assert_eq!(
            u64::from(program.cb1_data_size),
            case["cb1_data_size"].as_u64().unwrap(),
            "{id}"
        );
        let expected_functions = case["functions"].as_array().unwrap();
        assert_eq!(program.functions.len(), expected_functions.len(), "{id}");
        for (function, expected) in program.functions.iter().zip(expected_functions) {
            assert_eq!(
                function.address,
                expected["address"].as_u64().unwrap(),
                "{id}"
            );
            let expected_blocks = expected["blocks"].as_array().unwrap();
            assert_eq!(function.blocks.len(), expected_blocks.len(), "{id}");
            for (block, expected) in function.blocks.iter().zip(expected_blocks) {
                assert_eq!(block.address, expected["address"].as_u64().unwrap(), "{id}");
                let successors: Vec<_> = expected["successors"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                assert_eq!(
                    block.successors, successors,
                    "{id}, block {}",
                    block.address
                );
                let reconvergence: Vec<_> = expected["reconvergence"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| (v[0].as_u64().unwrap(), v[1].as_u64().unwrap()))
                    .collect();
                assert_eq!(
                    block.reconvergence, reconvergence,
                    "{id}, block {}",
                    block.address
                );
                let instructions = expected["instructions"].as_array().unwrap();
                assert_eq!(block.instructions.len(), instructions.len(), "{id}");
                for (op, expected) in block.instructions.iter().zip(instructions) {
                    assert_eq!(op.address, expected["address"].as_u64().unwrap(), "{id}");
                    assert_eq!(
                        format!("{:?}", op.name),
                        expected["name"].as_str().unwrap().replace('_', ""),
                        "{id}"
                    );
                    assert_eq!(
                        format!("{:?}", op.encoding),
                        expected["encoding"].as_str().unwrap(),
                        "{id}"
                    );
                    assert_eq!(
                        u64::from(op.properties),
                        expected["properties"].as_u64().unwrap(),
                        "{id}"
                    );
                }
            }
        }
        let expected = &case["usage"];
        let usage = &program.usage;
        for (field, actual) in [
            ("input_attributes", usage.input_attributes),
            ("output_attributes", usage.output_attributes),
            ("features", usage.features),
            (
                "clip_distances_written",
                u32::from(usage.clip_distances_written),
            ),
        ] {
            assert_eq!(
                u64::from(actual),
                expected[field].as_u64().unwrap(),
                "{id}, {field}"
            );
        }
        assert_eq!(
            usage.input_components,
            expected["input_components"]
                .as_str()
                .unwrap()
                .parse::<u128>()
                .unwrap(),
            "{id}"
        );
        assert_eq!(
            usage.input_indexed,
            expected["input_indexed"].as_bool().unwrap(),
            "{id}"
        );
        assert_eq!(
            usage.output_indexed,
            expected["output_indexed"].as_bool().unwrap(),
            "{id}"
        );
        for (field, actual) in [
            ("input_per_patch", &usage.input_per_patch),
            ("output_per_patch", &usage.output_per_patch),
        ] {
            let wanted: std::collections::BTreeSet<_> = expected[field]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(actual, &wanted, "{id}, {field}");
        }
        for (field, actual) in [
            ("input_per_patch_order", &usage.input_per_patch_order),
            ("output_per_patch_order", &usage.output_per_patch_order),
        ] {
            let wanted: Vec<_> = expected[field]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(actual, &wanted, "{id}, {field}");
        }
    }
    assert!(!cases.is_empty(), "no discovery evidence");
    println!("Compared {} original discovery cases", cases.len());
}
