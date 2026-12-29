use super::lower_instruction;
use crate::tests::common::constant_capture as constant;
use crate::tests::common::constant_resources;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::tests::common::system_capture as capture;
use crate::{
    BindingAllocator, InputTopology, ResourceError, ResourceRegistry, Stage,
    ir::{Guard, InstructionBody},
    maxwell::*,
};
use constant::{memory, resources};
use serde_json::Value as Json;
use std::collections::BTreeMap;

fn word(size: u64, destination: u64, source: u64, slot: u64, offset: u64, mode: u64) -> u64 {
    0xef90000000000000
        | (size << 48)
        | destination
        | (source << 8)
        | (7 << 16)
        | (slot << 36)
        | (offset << 20)
        | (mode << 44)
}

#[test]
fn constant_load_sign_extends_bytes_and_keeps_other_registers() {
    let body = lower_instruction(identify(8, word(1, 6, 2, 1, 0, 0))).unwrap();
    let mut state = [0x5555_aaaa; 266];
    state[2] = 1;
    let mut expected = state;
    expected[6] = 0xffff_ff80;
    scalar::evaluate(&body, &mut state, |slot, offset| {
        assert_eq!((slot, offset), (1, 0));
        0x0000_8000
    });
    assert_eq!(state, expected);
}

#[test]
fn paired_constant_loads_snapshot_address_aliases() {
    let stage = capture::stage_with_resources(
        Stage::Compute,
        InputTopology::Points,
        &[],
        resources((1 << 1) | (1 << 17)),
    );
    let host = capture::host(32);
    let context = crate::tests::common::context::instruction_context(&stage, &host);
    for size in 0..6 {
        for mode in 0..4 {
            for destination in [2, 6, 254, 255] {
                for offset in [0, 1, 0x7fff, 0x8000, 0xffff] {
                    for a in [
                        0u32,
                        1,
                        2,
                        3,
                        0xffff_fffc,
                        0x0001_0001,
                        0x0010_0002,
                        0x0020_0003,
                    ] {
                        let body = lower_instruction_with_context(
                            identify(8, word(size, destination, 2, 1, offset, mode)),
                            &context,
                        )
                        .unwrap();
                        let mut state = [0x5555_aaaa; 266];
                        state[2] = a;
                        let mut expected = state;
                        let indexed = mode >= 2;
                        let selected = if indexed { 1 + (a >> 16) } else { 1 };
                        let address = (if indexed { a & 0xffff } else { a })
                            .wrapping_add(offset as u16 as i16 as u32);
                        let mut expected_reads = Vec::new();
                        for index in 0..if size == 5 { 2 } else { 1 } {
                            let destination = destination as usize + index;
                            if destination == 255 {
                                break;
                            }
                            let word = (address >> 2).wrapping_add(index as u32);
                            let mut value = if indexed {
                                for slot in [1, 17] {
                                    expected_reads.push((slot, word));
                                }
                                if matches!(selected, 1 | 17) {
                                    memory(selected as u8, word)
                                } else {
                                    0
                                }
                            } else {
                                expected_reads.push((1, word));
                                memory(1, word)
                            };
                            if size < 4 {
                                value >>= (address & 3) * 8;
                                value = match size {
                                    0 => u32::from(value as u8),
                                    1 => value as u8 as i8 as i32 as u32,
                                    2 => u32::from(value as u16),
                                    _ => value as u16 as i16 as i32 as u32,
                                };
                            }
                            expected[destination] = value;
                        }
                        let reads = std::cell::RefCell::new(Vec::new());
                        scalar::evaluate_with_constant_buffers(&body, &mut state, |slot, word| {
                            reads.borrow_mut().push((slot, word));
                            memory(slot, word)
                        });
                        assert_eq!(
                            state, expected,
                            "size {size}, mode {mode}, destination {destination}, offset {offset:x}, address {a:x}"
                        );
                        assert_eq!(*reads.borrow(), expected_reads);
                    }
                }
            }
        }
    }
}

#[test]
fn indexed_constant_load_captures_only_emitted_loads() {
    let word = word(4, 6, 2, 1, 0, 2);
    assert!(lower_instruction(identify(8, word)).is_err());
    assert!(
        lower_instruction(identify(8, word | (1 << 19)))
            .unwrap()
            .operations
            .is_empty()
    );
    assert!(lower_instruction(identify(8, (word & !255) | 255)).is_ok());
    for size in [6, 7] {
        let body = lower_instruction(identify(8, (word & !(7 << 48)) | (size << 48))).unwrap();
        assert!(body.operations.is_empty());
        assert_eq!(
            body.warnings,
            [format!(
                "Invalid LDC size: {}.",
                if size == 6 { "B128" } else { "7" }
            )]
        );
    }
    let stage =
        capture::stage_with_resources(Stage::Compute, InputTopology::Points, &[], resources(0));
    let host = capture::host(32);
    let body = lower_instruction_with_context(
        identify(8, word),
        &crate::tests::common::context::instruction_context(&stage, &host),
    )
    .unwrap();
    let mut state = [0x5555_aaaa; 266];
    scalar::evaluate_with_constant_buffers(&body, &mut state, |_, _| {
        panic!("empty capture must not read memory")
    });
    assert_eq!(state[6], 0);
}

#[test]
fn constant_load_rejects_out_of_range_resource_slots() {
    for slot in 18..32 {
        let body = lower_instruction(identify(8, word(4, 6, 2, slot, 0, 0))).unwrap();
        let mut allocator = BindingAllocator::new(constant::policy());
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        assert_eq!(
            registry.register_constant_buffers(&mut allocator, &body.operations),
            Err(ResourceError::InvalidConstantBuffer(slot as u32))
        );
        assert!(registry.constant_buffer_descriptors().is_empty());
    }
}

#[test]
fn constant_load_matches_recorded_words_and_resources() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let mut cases = 0;
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        if record["input"]["encoding"] != "Ldc" {
            continue;
        }
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let word = u64::from_str_radix(input["word"].as_str().unwrap(), 16).unwrap();
        let stage = input["stage"]
            .as_str()
            .map(capture::recorded_stage)
            .unwrap_or(Stage::Compute);
        let capture = capture::stage_with_resources(
            stage,
            InputTopology::Points,
            &[],
            resources(input["constant_buffer_use"].as_u64().unwrap() as u32),
        );
        let host = capture::host(32);
        let body = lower_instruction_with_context(
            identify(8, word),
            &crate::tests::common::context::instruction_context(&capture, &host),
        )
        .unwrap();
        let predicate = record["fields"]["Pred"].as_u64().unwrap() as u8;
        let inverse = record["fields"]["PredInv"].as_bool().unwrap();
        let guard = match (predicate, inverse) {
            (7, false) => Guard::Always,
            (7, true) => Guard::Never,
            (index, inverted) => Guard::Predicate { index, inverted },
        };
        assert_eq!(body.guard, guard);
        assert_eq!(
            serde_json::to_value(&body.warnings).unwrap(),
            record["warnings"],
            "{id}"
        );
        let resource_analysis = &record["resourceAnalysis"];
        let bindings: BTreeMap<_, _> = resource_analysis["bindings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|binding| {
                (
                    binding["binding"].as_u64().unwrap() as u32,
                    binding["slot"].as_u64().unwrap() as u8,
                )
            })
            .collect();
        let raw = record["operations"].as_array().unwrap();
        let stores: Vec<_> = raw.iter().filter(|op| op["opcode"] == "Store").collect();
        if stage == Stage::Vertex {
            assert_eq!(stores.len(), 1);
            assert_eq!(stores[0]["storage"], "Output");
            assert_eq!(stores[0]["io"], "PointSize");
            assert_eq!(stores[0]["sources"][1]["value"], 1f32.to_bits());
        } else {
            assert!(stores.is_empty());
        }
        if let Guard::Predicate { index, inverted } = guard {
            let branch = raw
                .iter()
                .find(|op| {
                    matches!(
                        op["opcode"].as_str().unwrap(),
                        "BranchIfTrue" | "BranchIfFalse"
                    )
                })
                .unwrap();
            assert_eq!(branch["sources"][0]["index"], index);
            assert_eq!(
                branch["opcode"],
                if inverted {
                    "BranchIfTrue"
                } else {
                    "BranchIfFalse"
                }
            );
        }
        let mut next = recorded::next_local(raw.iter().cloned());
        let original = InstructionBody {
            address: 8,
            guard,
            warnings: vec![],
            operations: raw
                .iter()
                .filter(|op| {
                    !matches!(
                        op["opcode"].as_str().unwrap(),
                        "MarkLabel" | "Return" | "BranchIfTrue" | "BranchIfFalse" | "Store"
                    )
                })
                .flat_map(|op| recorded::operations_with_constant_buffers(op, &mut next, &bindings))
                .collect(),
        };
        constant_resources::check_resources(
            stage,
            &body.operations.iter().collect::<Vec<_>>(),
            resource_analysis,
        );
        for address in [
            0,
            1,
            2,
            3,
            0xffff_fffc,
            0x0001_0001,
            0x0010_0002,
            0x0020_0003,
        ] {
            for predicate in [0, u32::MAX] {
                let mut native = [0x5555_aaaa; 266];
                native[2] = address;
                native[255] = predicate;
                let mut reference = native;
                let native_reads = std::cell::RefCell::new(Vec::new());
                let recorded_reads = std::cell::RefCell::new(Vec::new());
                scalar::evaluate_with_constant_buffers(&body, &mut native, |slot, word| {
                    native_reads.borrow_mut().push((slot, word));
                    memory(slot, word)
                });
                scalar::evaluate_with_constant_buffers(&original, &mut reference, |slot, word| {
                    recorded_reads.borrow_mut().push((slot, word));
                    memory(slot, word)
                });
                assert_eq!(
                    native, reference,
                    "{id}, address {address:x}, predicate {predicate:x}"
                );
                assert_eq!(
                    *native_reads.borrow(),
                    *recorded_reads.borrow(),
                    "read order: {id}"
                );
            }
        }
        cases += 1;
    }
    assert_eq!(cases, 2048);
    println!("Compared {cases} recorded constant loads");
}
