use super::lower_instruction;
use crate::tests::common::memory_capture as memory;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::tests::common::system_capture as capture;
use crate::{DiscoveryInput, Stage};

use crate::{
    InputTopology,
    ir::{Guard, InstructionBody, MemorySpace, MemoryWidth, Opcode},
    maxwell::*,
};
use serde_json::Value as Json;

fn word(prefix: u64, size: u64, data: u64, source: u64, offset: u64) -> u64 {
    (prefix << 50) | (size << 48) | data | (source << 8) | (offset << 20) | (7 << 16)
}

#[test]
fn local_word_load_preserves_all_unwritten_registers() {
    let instruction = identify(8, word(0x3bd0, 4, 6, 2, 0));
    assert_eq!(instruction.encoding, Encoding::Ldl);
    let body = lower_instruction(instruction).unwrap();
    let mut state = [0x5555_aaaa; 266];
    state[2] = 4;
    let mut expected = state;
    expected[6] = 0x1234_5678;
    scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
        assert_eq!(
            opcode,
            Opcode::LoadMemory {
                space: MemorySpace::Local(0)
            }
        );
        assert_eq!(operands, [1]);
        0x1234_5678
    });
    assert_eq!(state, expected);
}

#[test]
fn local_vector_loads_snapshot_aliases_and_wrap_byte_addresses() {
    let body = lower_instruction(identify(8, word(0x3bd0, 6, 2, 2, 0))).unwrap();
    let mut state = [0x5555_aaaa; 266];
    state[2] = 0xffff_fffc;
    let mut expected = state;
    for (index, offset) in [0x3fff_ffff, 0, 1, 2].into_iter().enumerate() {
        expected[2 + index] = memory::initial(MemorySpace::Local(0), offset);
    }
    let mut memory = memory::Memory::default();
    scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
        memory.access(opcode, operands)
    });
    assert_eq!(state, expected);
    assert_eq!(
        memory
            .accesses
            .iter()
            .map(|(_, operands)| operands[0])
            .collect::<Vec<_>>(),
        [0x3fff_ffff, 0, 1, 2]
    );
}

#[test]
fn vector_stores_repeat_the_starting_data_register_at_rz() {
    for prefix in [0x3bd4, 0x3bd6] {
        let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
        let host = capture::host(32);
        let body = lower_instruction_with_context(
            identify(8, word(prefix, 6, 253, 2, 0)),
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = 0xffff_fffc;
        state[253] = 11;
        state[254] = 22;
        let expected = state;
        let mut memory = memory::Memory::default();
        scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
            memory.access(opcode, operands)
        });
        assert_eq!(state, expected);
        assert_eq!(
            memory
                .accesses
                .iter()
                .map(|(_, operands)| operands.clone())
                .collect::<Vec<_>>(),
            [vec![0x3fff_ffff, 11], vec![0, 22], vec![1, 11], vec![2, 11]]
        );
    }
}

#[test]
fn subword_stores_preserve_neighbors_and_shared_width() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    for (prefix, space) in [
        (0x3bd4, MemorySpace::Local(0)),
        (0x3bd6, MemorySpace::Shared),
    ] {
        let body = lower_instruction_with_context(
            identify(8, word(prefix, 2, 6, 2, 0)),
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = 2;
        state[6] = 0xabcd_1234;
        let expected = state;
        let mut memory = memory::Memory::default();
        memory.words.insert((space, 0), 0x8877_6655);
        scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
            memory.access(opcode, operands)
        });
        assert_eq!(state, expected);
        assert_eq!(memory.words[&(space, 0)], 0x1234_6655);
        if space == MemorySpace::Local(0) {
            assert_eq!(
                memory.accesses,
                [
                    (Opcode::LoadMemory { space }, vec![0]),
                    (
                        Opcode::StoreMemory {
                            space,
                            width: MemoryWidth::Word
                        },
                        vec![0, 0x1234_6655]
                    )
                ]
            );
        } else {
            assert_eq!(
                memory.accesses,
                [(
                    Opcode::StoreMemory {
                        space,
                        width: MemoryWidth::Half
                    },
                    vec![2, 0xabcd_1234]
                )]
            );
        }
    }
}

#[test]
fn shared_memory_checks_stage_first_and_skips_inverted_pt() {
    for prefix in [0x3bd2, 0x3bd6] {
        let instruction = identify(8, word(prefix, 7, 6, 2, 0));
        assert!(lower_instruction(instruction).is_err());
        assert!(
            lower_instruction(identify(8, instruction.word | (1 << 19)))
                .unwrap()
                .operations
                .is_empty()
        );
        let stage = capture::stage(Stage::Fragment, InputTopology::Points, &[]);
        let host = capture::host(32);
        let body = lower_instruction_with_context(
            instruction,
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        assert!(body.operations.is_empty());
        assert_eq!(
            body.warnings,
            [format!(
                "{:?} instruction is not valid on \"Fragment\" stage.",
                instruction.encoding
            )]
        );
    }
}

#[test]
fn memory_rejects_halfword_insertions_past_word_end() {
    for prefix in [0x3bd4, 0x3bd6] {
        let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
        let host = capture::host(32);
        let body = lower_instruction_with_context(
            identify(8, word(prefix, 2, 6, 2, 0)),
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = 3;
        let mut memory = memory::Memory::default();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
                    memory.access(opcode, operands)
                });
            }))
            .is_err()
        );
        assert!(memory.words.is_empty());
    }
}

#[test]
fn local_shared_memory_matches_recorded_effects_and_allocations() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let mut cases = 0;
    let mut undefined_checked = std::collections::BTreeSet::new();
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        let encoding = record["input"]["encoding"].as_str().unwrap();
        if !matches!(encoding, "Ldl" | "Lds" | "Stl" | "Sts") {
            continue;
        }
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let word = u64::from_str_radix(input["word"].as_str().unwrap(), 16).unwrap();
        assert_eq!(record["encoding"], encoding, "recorded decoding: {id}");
        assert_eq!(
            format!("{:?}", identify(8, word).encoding),
            encoding,
            "native decoding: {id}"
        );
        let stage = capture::recorded_stage(input["stage"].as_str().unwrap());
        let stage_capture = capture::stage_with_memory(
            stage,
            InputTopology::Points,
            &[],
            input["local_memory_bytes"].as_u64().unwrap() as u32,
            input["shared_memory_bytes"].as_u64().unwrap() as u32,
        );
        let host = capture::host(32);
        let body = lower_instruction_with_context(
            identify(8, word),
            &crate::tests::common::context::instruction_context(&stage_capture, &host),
        )
        .unwrap();
        let predicate = record["fields"]["Pred"].as_u64().unwrap() as u8;
        let inverted = record["fields"]["PredInv"].as_bool().unwrap();
        let guard = match (predicate, inverted) {
            (7, false) => Guard::Always,
            (7, true) => Guard::Never,
            (index, inverted) => Guard::Predicate { index, inverted },
        };
        assert_eq!(body.guard, guard, "{id}");
        assert_eq!(
            serde_json::to_value(&body.warnings).unwrap(),
            record["warnings"],
            "{id}"
        );
        let raw = record["operations"].as_array().unwrap();
        let stores: Vec<_> = raw.iter().filter(|op| op["storage"] == "Output").collect();
        if stage == Stage::Vertex {
            assert_eq!(stores.len(), 1);
            assert_eq!(stores[0]["io"], "PointSize");
            assert_eq!(stores[0]["sources"][1]["value"], 1f32.to_bits());
        } else {
            assert!(stores.is_empty());
        }
        if let Guard::Predicate { index, inverted } = guard {
            let branch = raw
                .iter()
                .find(|op| {
                    op["opcode"]
                        == if inverted {
                            "BranchIfTrue"
                        } else {
                            "BranchIfFalse"
                        }
                })
                .unwrap();
            assert_eq!(branch["sources"][0]["index"], index);
        }
        let mut next_local = recorded::next_local(raw.iter().cloned());
        let operations = raw
            .iter()
            .filter(|op| {
                op["storage"] != "Output"
                    && !matches!(
                        op["opcode"].as_str().unwrap(),
                        "MarkLabel" | "BranchIfTrue" | "BranchIfFalse" | "Return" | "Branch"
                    )
            })
            .flat_map(|op| recorded::operations(op, &mut next_local))
            .collect();
        let original = InstructionBody {
            address: 8,
            guard,
            operations,
            warnings: Vec::new(),
        };
        let discovered = discover(&DiscoveryInput::capture(
            &[0, word, 0xe30000000007000f],
            &[],
            stage,
        ))
        .unwrap();
        assert_eq!(
            discovered.usage.features,
            record["features"].as_u64().unwrap() as u32,
            "{id}"
        );
        memory::check_local_allocation(
            &stage_capture,
            &discovered.usage,
            &record["memoryAnalysis"],
        );
        for address in [
            0,
            1,
            2,
            3,
            0xffff_fffc,
            0xffff_ffff,
            0x7fff_ffff,
            0x8000_0000,
        ] {
            for predicate in [0, u32::MAX] {
                let mut native = [0x5555_aaaa; 266];
                native[2] = address;
                native[255] = predicate;
                let source_address = if (word >> 8) as u8 == 255 { 0 } else { address };
                let offset = ((word >> 20) as i32) << 8 >> 8;
                let byte = source_address.wrapping_add(offset as u32) & 3;
                let enabled = match guard {
                    Guard::Always => true,
                    Guard::Never => false,
                    Guard::Predicate { inverted, .. } => (predicate != 0) != inverted,
                };
                // Subword stores are assumed aligned; this insertion has no defined word result.
                if enabled
                    && matches!(encoding, "Stl" | "Sts")
                    && ((word >> 48) & 7) >> 1 == 1
                    && byte == 3
                    && (encoding == "Stl" || stage == Stage::Compute)
                {
                    if undefined_checked.insert(encoding.to_owned()) {
                        for candidate in [&body, &original] {
                            let mut state = native;
                            let mut memory = memory::Memory::default();
                            assert!(
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    scalar::evaluate_with_memory(
                                        candidate,
                                        &mut state,
                                        |opcode, operands| memory.access(opcode, operands),
                                    );
                                }))
                                .is_err(),
                                "undefined insertion: {id}"
                            );
                            assert!(memory.words.is_empty());
                            assert_eq!(state, native);
                        }
                    }
                    continue;
                }
                let mut reference = native;
                let mut native_memory = memory::Memory::default();
                let mut recorded_memory = memory::Memory::default();
                scalar::evaluate_with_memory(&body, &mut native, |opcode, operands| {
                    native_memory.access(opcode, operands)
                });
                scalar::evaluate_with_memory(&original, &mut reference, |opcode, operands| {
                    recorded_memory.access(opcode, operands)
                });
                assert_eq!(
                    native, reference,
                    "{id}, address {address:x}, predicate {predicate:x}"
                );
                assert_eq!(
                    native_memory, recorded_memory,
                    "{id}, address {address:x}, predicate {predicate:x}"
                );
            }
        }
        cases += 1;
    }
    assert_eq!(cases, 3296);
    assert_eq!(undefined_checked.len(), 2);
    println!("Compared {cases} recorded local/shared memory operations");
}
