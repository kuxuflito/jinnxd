use super::lower_instruction;
use crate::tests::common::memory_capture as memory;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::tests::common::system_capture as capture;
use crate::{DiscoveryInput, Stage};

use crate::{
    InputTopology,
    ir::{AtomicOperation, Guard, InstructionBody, MemorySpace, Opcode},
    maxwell::*,
};
use serde_json::Value as Json;

fn word(
    operation: u64,
    size: u64,
    destination: u64,
    address: u64,
    data: u64,
    immediate: u64,
) -> u64 {
    (0x3b00 << 50)
        | (operation << 52)
        | (size << 28)
        | destination
        | (address << 8)
        | (data << 20)
        | (immediate << 30)
        | (7 << 16)
}

#[test]
fn shared_atomic_add_returns_the_old_word_and_wraps_its_update() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    let instruction = identify(8, word(0, 0, 6, 2, 3, 0x3fffff));
    assert_eq!(instruction.encoding, Encoding::Atoms);
    let body = lower_instruction_with_context(
        instruction,
        &crate::tests::common::context::instruction_context(&stage, &host),
    )
    .unwrap();
    assert!(body.warnings.is_empty());
    let mut state = [0x5555_aaaa; 266];
    state[2] = 7;
    state[3] = 3;
    let mut expected = state;
    expected[6] = 0xffff_fffe;
    let mut memory = memory::Memory::default();
    memory.words.insert((MemorySpace::Shared, 0), 0xffff_fffe);
    scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
        memory.access(opcode, operands)
    });
    assert_eq!(state, expected);
    assert_eq!(memory.words[&(MemorySpace::Shared, 0)], 1);
    assert_eq!(
        memory.accesses,
        [(
            Opcode::AtomicMemory {
                space: MemorySpace::Shared,
                operation: AtomicOperation::Add,
                scope: rspirv::spirv::Scope::Device,
                semantics: rspirv::spirv::MemorySemantics::empty()
            },
            vec![0, 3]
        )]
    );
}

#[test]
fn shared_atomics_handle_signed_extremes_and_return_old_words() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    for (operation, size, expected) in [
        (0, 0, 0x8000_0001),
        (1, 0, 1),
        (1, 1, 0x8000_0000),
        (2, 0, 0x8000_0000),
        (2, 1, 1),
        (5, 0, 0),
        (6, 0, 0x8000_0001),
        (7, 0, 0x8000_0001),
        (8, 0, 1),
    ] {
        let body = lower_instruction_with_context(
            identify(8, word(operation, size, 6, 2, 3, 0)),
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = 0;
        state[3] = 1;
        let mut expected_state = state;
        expected_state[6] = 0x8000_0000;
        let mut memory = memory::Memory::default();
        memory.words.insert((MemorySpace::Shared, 0), 0x8000_0000);
        scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
            memory.access(opcode, operands)
        });
        assert_eq!(state, expected_state);
        assert_eq!(
            memory.words[&(MemorySpace::Shared, 0)],
            expected,
            "operation {operation}, size {size}"
        );
    }
}

#[test]
fn shared_atomics_snapshot_aliases_and_keep_rz_memory_effects() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    for destination in [2, 255] {
        let body = lower_instruction_with_context(
            identify(8, word(0, 0, destination, 2, 2, 0x3fffff)),
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = 7;
        let mut expected = state;
        if destination == 2 {
            expected[2] = 5;
        }
        let mut memory = memory::Memory::default();
        memory.words.insert((MemorySpace::Shared, 0), 5);
        scalar::evaluate_with_memory(&body, &mut state, |opcode, operands| {
            memory.access(opcode, operands)
        });
        assert_eq!(state, expected);
        assert_eq!(memory.words[&(MemorySpace::Shared, 0)], 12);
        assert_eq!(memory.accesses.len(), 1);
    }
}

#[test]
fn unsupported_shared_atomics_warn_and_zero_without_memory() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    for (operation, size, warning) in [
        (0, 2, "Invalid reduction type: U64."),
        (1, 3, "Invalid reduction type: S64."),
        (3, 3, "Invalid atomic operation: Inc."),
        (10, 0, "Invalid atomic operation: Safeadd."),
    ] {
        let body = lower_instruction_with_context(
            identify(8, word(operation, size, 6, 2, 3, 0)),
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let mut state = [0x5555_aaaa; 266];
        let mut expected = state;
        expected[6] = 0;
        scalar::evaluate_with_memory(&body, &mut state, |_, _| {
            panic!("unsupported operation accessed memory")
        });
        assert_eq!(state, expected);
        assert_eq!(body.warnings, [warning]);
    }
}

#[test]
fn shared_atomic_stage_checks_precede_modes_and_pt_skip() {
    let instruction = identify(8, word(3, 3, 6, 2, 3, 0));
    assert!(lower_instruction(instruction).is_err());
    assert!(
        lower_instruction(identify(8, instruction.word | (1 << 19)))
            .unwrap()
            .operations
            .is_empty()
    );
    let stage = capture::stage(Stage::Vertex, InputTopology::Points, &[]);
    let host = capture::host(32);
    let body = lower_instruction_with_context(
        instruction,
        &crate::tests::common::context::instruction_context(&stage, &host),
    )
    .unwrap();
    assert!(body.operations.is_empty());
    assert_eq!(
        body.warnings,
        ["Atoms instruction is not valid on \"Vertex\" stage."]
    );
}

#[test]
fn shared_atomics_match_recorded_effects_and_partial_operations() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let mut cases = 0;
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        if record["input"]["encoding"] != "Atoms" {
            continue;
        }
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let word = u64::from_str_radix(input["word"].as_str().unwrap(), 16).unwrap();
        let stage = capture::recorded_stage(input["stage"].as_str().unwrap());
        let stage_capture = capture::stage_with_memory(stage, InputTopology::Points, &[], 0, 4099);
        let host = capture::host(32);
        let instruction = identify(8, word);
        assert_eq!(instruction.encoding, Encoding::Atoms, "{id}");
        assert_eq!(record["encoding"], "Atoms", "{id}");
        let body = lower_instruction_with_context(
            instruction,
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
        for address in [0, 1, 3, 4, 0xffff_fffc, 0xffff_ffff, 0x8000_0000] {
            for predicate in [0, u32::MAX] {
                for data in [0, 1, u32::MAX, 0x8000_0000] {
                    let mut native = [0x5555_aaaa; 266];
                    native[2] = address;
                    native[3] = data;
                    native[255] = predicate;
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
                        "{id}, address {address:x}, data {data:x}, predicate {predicate:x}"
                    );
                    assert_eq!(
                        native_memory, recorded_memory,
                        "{id}, address {address:x}, data {data:x}, predicate {predicate:x}"
                    );
                }
            }
        }
        cases += 1;
    }
    assert_eq!(cases, 4224);
    println!("Compared {cases} recorded shared atomic instructions");
}
