use crate::BindingAllocator;
use crate::tests::common::constant_capture as constant;
use crate::tests::common::constant_resources;
use crate::tests::common::memory_capture as memory;
use crate::tests::common::program;
use crate::tests::common::recorded;
use crate::tests::common::storage_capture as storage;
use crate::tests::common::system_capture as capture;
use crate::tests::common::wave;

use crate::{
    DiscoveryInput, Stage,
    cfg::Terminator,
    ir::{Opcode, Operation, Register, Value},
    maxwell::{AssemblyError, assemble_program_with_context, discover, identify},
    ssa::rename,
};
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};

fn register(index: u64) -> Value {
    match index {
        0..255 => Value::gpr(index as u8),
        255..262 => Value::predicate((index - 255) as u8),
        262..266 => Value::Register(Register::Flag((index - 262) as u8)),
        _ => panic!("invalid observed register"),
    }
}

fn registers(values: &Json) -> Vec<Register> {
    values
        .as_array()
        .unwrap()
        .iter()
        .map(|value| {
            let index = value["index"].as_u64().unwrap() as u8;
            match value["kind"].as_str().unwrap() {
                "Gpr" => Register::Gpr(index),
                "Predicate" => Register::Predicate(index),
                "Flag" => Register::Flag(index),
                other => panic!("unexpected original register {other}"),
            }
        })
        .collect()
}

#[test]
fn ordinary_calls_preserve_original_context_and_returned_words() {
    let recording = match std::env::var("SHADER_FUNCTION_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => [
            include_str!("../../../tests/fixtures/shader-functions.jsonl"),
            include_str!("../../../tests/fixtures/shader-global-functions.jsonl"),
        ]
        .concat(),
    };
    let mut guards = BTreeSet::new();
    let mut kinds = BTreeSet::new();
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let kind = input["kind"].as_str().unwrap();
        kinds.insert(kind.to_owned());
        let words: Vec<_> = input["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        for function in record["decoded"].as_array().unwrap() {
            assert_eq!(function["type"], "User", "{id}");
            for op in function["instructions"].as_array().unwrap() {
                let address = op["address"].as_u64().unwrap();
                assert_eq!(
                    format!(
                        "{:?}",
                        identify(address, words[address as usize / 8]).encoding
                    ),
                    op["encoding"].as_str().unwrap(),
                    "{id}"
                );
            }
        }
        if kind == "guards" || kind == "no-continuation" {
            let call = record["decoded"][0]["instructions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|op| op["encoding"] == "Cal")
                .unwrap();
            let returned = &record["decoded"][1]["instructions"][0];
            assert_eq!(returned["encoding"], "Ret", "{id}");
            assert_eq!(call["predicate"], input["call_predicate"], "{id}");
            assert_eq!(call["inverted"], input["call_inverted"], "{id}");
            assert_eq!(returned["predicate"], input["return_predicate"], "{id}");
            assert_eq!(returned["inverted"], input["return_inverted"], "{id}");
            assert_eq!(
                record["decoded"][0]["instructions"][2]["immediate"], input["predicate_seed"],
                "{id}"
            );
            guards.insert((
                call["predicate"].as_u64().unwrap(),
                call["inverted"].as_bool().unwrap(),
                returned["predicate"].as_u64().unwrap(),
                returned["inverted"].as_bool().unwrap(),
                input["predicate_seed"].as_u64().unwrap(),
            ));
        }
        let stage = input["stage"]
            .as_str()
            .map(capture::recorded_stage)
            .unwrap_or(Stage::Compute);
        let discovered = discover(&DiscoveryInput::capture(&words, &[], stage)).unwrap();
        // A generic store writes global memory, which the recording does not count.
        let generic_store = record["decoded"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|function| function["instructions"].as_array().unwrap())
            .any(|op| op["encoding"] == "St");
        assert_eq!(
            discovered.usage.features,
            record["features"].as_u64().unwrap() as u32
                | if generic_store {
                    crate::Usage::STORE
                } else {
                    0
                },
            "features: {id}"
        );
        if kind == "no-continuation" {
            assert_eq!(
                crate::maxwell::assemble_raw_program(&discovered, None)
                    .and_then(crate::maxwell::finalize_program),
                Err(AssemblyError::MissingFallthrough(8)),
                "{id}"
            );
            assert!(
                record["functions"][0]["blocks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|block| block["terminal"] != "return"),
                "{id}"
            );
            let last = record["functions"][0]["blocks"]
                .as_array()
                .unwrap()
                .last()
                .unwrap();
            assert_eq!(last["terminal"], "jump-next", "{id}");
            assert!(last["next"].is_null(), "{id}");
            continue;
        }
        if kind == "global-rz-boundary" {
            assert!(
                matches!(crate::maxwell::assemble_raw_program(&discovered, None).and_then(crate::maxwell::finalize_program), Err(AssemblyError::Lowering(error)) if error.encoding == crate::maxwell::Encoding::Ld),
                "{id}"
            );
            if input["shape"].as_str().unwrap().starts_with("callee") {
                let callee = &record["functions"][1];
                assert!(
                    registers(&callee["inputs"]).contains(&Register::Gpr(255)),
                    "{id}"
                );
                assert!(
                    callee["blocks"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .flat_map(|block| block["operations"].as_array().unwrap())
                        .any(|op| op["opcode"] == "Copy"
                            && op["destinations"][0]["kind"] == "constant"
                            && op["destinations"][0]["value"] == 0
                            && op["sources"][0]["kind"] == "argument"),
                    "{id}"
                );
            } else {
                let graph = recorded::graph(&record["functions"][0]["blocks"]);
                let mut addresses = Vec::new();
                let output = program::execute_functions_with_memory(
                    &[graph],
                    &[(0, 2)],
                    |opcode, operands| {
                        assert_eq!(
                            opcode,
                            Opcode::LoadGlobal {
                                data_type: crate::ir::MemoryLoadType::Word,
                                volatility: crate::ir::Volatility::Plain,
                                words: 1,
                            }
                        );
                        addresses.push(operands.to_vec());
                        0x100u32.wrapping_add(operands[0])
                    },
                );
                let seed = input["seed"].as_u64().unwrap();
                assert_eq!(output[1], if seed == 1 { u32::MAX } else { 0 }, "{id}");
                if input["shape"] == "main" {
                    assert_eq!(addresses, [vec![output[1], 0]], "{id}");
                    assert_eq!(output[0], 0x100u32.wrapping_add(output[1]));
                } else if seed == 1 {
                    assert_eq!(addresses, [vec![0, 0]], "{id}");
                    assert_eq!(output[0], 0x100);
                } else {
                    assert!(addresses.is_empty());
                    assert_eq!(output[0], 99);
                }
            }
            continue;
        }
        let stage_capture = if matches!(kind, "local-shared-memory" | "shared-atomic") {
            capture::stage_with_memory(
                stage,
                crate::InputTopology::Points,
                &words,
                input["local_memory_bytes"].as_u64().unwrap() as u32,
                input["shared_memory_bytes"].as_u64().unwrap() as u32,
            )
        } else {
            capture::stage_with_resources(
                stage,
                crate::InputTopology::Points,
                &words,
                constant::resources(input["constant_buffer_use"].as_u64().unwrap_or(0) as u32),
            )
        };
        let host = capture::host(input["subgroup_size"].as_u64().unwrap_or(32) as u32);
        let mut assembled = if matches!(
            kind,
            "system-values"
                | "vote"
                | "shuffle"
                | "constant-load"
                | "local-shared-memory"
                | "shared-atomic"
        ) {
            if (kind != "constant-load" || input["mode"] == 2)
                && (kind != "local-shared-memory" || input["shared"] == true)
            {
                assert!(
                    crate::maxwell::assemble_raw_program(&discovered, None)
                        .and_then(crate::maxwell::finalize_program)
                        .is_err(),
                    "{id}"
                );
            }
            assemble_program_with_context(
                &discovered,
                &crate::tests::common::context::instruction_context(&stage_capture, &host),
            )
            .unwrap()
        } else {
            crate::maxwell::assemble_raw_program(&discovered, None)
                .and_then(crate::maxwell::finalize_program)
                .unwrap()
        };
        let recorded_functions = record["functions"].as_array().unwrap();
        assert_eq!(assembled.functions.len(), recorded_functions.len(), "{id}");
        let warnings: Vec<_> = assembled
            .functions
            .iter()
            .flat_map(|function| function.warnings.iter().cloned())
            .collect();
        if kind != "global-memory" {
            assert_eq!(
                serde_json::to_value(&warnings).unwrap(),
                record["warnings"],
                "{id}"
            );
        }
        for (native, original) in assembled.registers.iter().zip(recorded_functions) {
            assert_eq!(
                native.inputs,
                registers(&original["inputs"]),
                "inputs: {id}"
            );
            assert_eq!(
                native.outputs,
                registers(&original["outputs"]),
                "outputs: {id}"
            );
        }
        let outputs = input["outputs"].as_array().unwrap();
        for block in &mut assembled.functions[0].graph.blocks {
            if block.terminator == Terminator::Return {
                for (index, output) in outputs.iter().enumerate() {
                    block.operations.push(Operation {
                        opcode: Opcode::Copy,
                        destinations: Box::new([Value::Argument(index.try_into().unwrap())]),
                        sources: Box::new([register(output.as_u64().unwrap())]),
                    });
                }
            }
        }
        let graphs: Vec<_> = assembled
            .functions
            .into_iter()
            .map(|function| rename(function.graph, &BTreeMap::new()).unwrap())
            .collect();
        let mut counts: Vec<_> = assembled
            .registers
            .iter()
            .map(|registers| (registers.inputs.len(), registers.outputs.len()))
            .collect();
        counts[0].1 = outputs.len();
        let bindings: BTreeMap<_, _> = record["resourceAnalysis"]["bindings"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|binding| {
                (
                    binding["binding"].as_u64().unwrap() as u32,
                    binding["slot"].as_u64().unwrap() as u8,
                )
            })
            .collect();
        let original: Vec<_> = recorded_functions
            .iter()
            .map(|function| recorded::graph_with_constant_buffers(&function["blocks"], &bindings))
            .collect();
        if kind == "global-memory" {
            use crate::{
                HelperFunctionManager, ResourceCapture, ResourceRegistry, TransformFeedback,
                legalize_global_memory,
            };
            let resources = ResourceCapture::capture(
                0,
                input["unaligned_storage"].as_bool().unwrap(),
                &[None; 18],
                0,
                0,
                &[],
                TransformFeedback::Disabled,
            )
            .unwrap();
            let mut host = host;
            host.storage_buffer_offset_alignment =
                input["storage_alignment"].as_u64().unwrap() as u32;
            let mut allocator = BindingAllocator::new(constant::policy());
            let mut registry = ResourceRegistry::new(stage, false, false);
            let mut graphs = graphs;
            let mut helpers = HelperFunctionManager::new(
                graphs.len(),
                stage,
                crate::ampere::FragmentMovement::Shuffle,
            );
            for graph in &mut graphs {
                legalize_global_memory(
                    graph,
                    &mut registry,
                    &mut allocator,
                    &resources,
                    &host,
                    crate::AddressTranslation::Tables,
                    &mut helpers,
                    crate::ShaderIsa::Maxwell,
                )
                .unwrap();
            }
            assert_eq!(
                serde_json::to_value(warnings).unwrap(),
                record["warnings"],
                "{id}"
            );
            let descriptors: Vec<_> = registry.storage_buffer_descriptors().iter().map(|descriptor| serde_json::json!({
                "set": descriptor.binding.set, "binding": descriptor.binding.binding, "slot": descriptor.slot,
                "constant_buffer_slot": descriptor.constant_buffer_slot, "constant_buffer_offset": descriptor.constant_buffer_offset, "write": descriptor.write })).collect();
            assert_eq!(
                serde_json::to_value(descriptors).unwrap(),
                record["storageAnalysis"],
                "{id}"
            );
            let operations: Vec<_> = graphs
                .iter()
                .flat_map(|graph| graph.graph.blocks.iter())
                .flat_map(|block| block.operations.iter())
                .collect();
            constant_resources::check_resources(stage, &operations, &record["resourceAnalysis"]);
            let (graphs, native_counts) =
                program::complete_functions(graphs, &counts, helpers, &capture::host(32));
            let mut recorded_graphs = original;
            let mut recorded_counts = counts.clone();
            for helper in record["helpers"].as_array().unwrap() {
                recorded_graphs.push(recorded::graph_with_constant_buffers(
                    &helper["blocks"],
                    &bindings,
                ));
                recorded_counts.push((
                    helper["inputs"].as_u64().unwrap() as usize,
                    helper["outputs"].as_u64().unwrap() as usize
                        + usize::from(helper["returnsValue"].as_bool().unwrap()),
                ));
            }
            let cb = |slot: u8, word: u32| {
                assert_eq!(slot, 0);
                if word == input["base_word"].as_u64().unwrap() as u32 {
                    0x123
                } else {
                    2
                }
            };
            let mut native_memory = storage::Storage::default();
            let mut recorded_memory = storage::Storage::default();
            let native = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                program::execute_functions_with_memory_and_constant_buffers(
                    &graphs,
                    &native_counts,
                    cb,
                    |opcode, operands| native_memory.access(opcode, operands),
                )
            }));
            let original = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                program::execute_functions_with_memory_and_constant_buffers(
                    &recorded_graphs,
                    &recorded_counts,
                    cb,
                    |opcode, operands| recorded_memory.access(opcode, operands),
                )
            }));
            let byte_offset = 5
                + input["offset"].as_i64().unwrap()
                + if input["unaligned_storage"] == true {
                    i64::from(0x123 & (host.storage_buffer_offset_alignment - 1))
                } else {
                    0
                };
            let cross_word_halfword = matches!(input["encoding"].as_str().unwrap(), "St" | "Stg")
                && matches!(input["size"].as_u64().unwrap(), 2 | 3)
                && byte_offset & 3 == 3
                && input["placement"] != "callee-argument"
                && input["base_word"] == 8;
            if cross_word_halfword {
                for evaluation in [native, original] {
                    let error =
                        evaluation.expect_err("cross-word field must be rejected by the evaluator");
                    let message = error
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| error.downcast_ref::<String>().map(String::as_str));
                    assert_eq!(message, Some("undefined bitfield input"), "{id}");
                }
                assert!(native_memory.writes.is_empty() && recorded_memory.writes.is_empty());
            } else {
                assert!(
                    native.is_ok() && original.is_ok(),
                    "evaluation failed in {id}"
                );
                assert_eq!(native.unwrap(), original.unwrap(), "{id}");
            }
            assert_eq!(native_memory, recorded_memory, "{id}");
            continue;
        }
        if kind == "shared-atomic" {
            use crate::ir::MemorySpace;
            let mut native_memory = memory::Memory::default();
            let mut recorded_memory = memory::Memory::default();
            native_memory
                .words
                .insert((MemorySpace::Shared, 0), 0x8000_0000);
            recorded_memory
                .words
                .insert((MemorySpace::Shared, 0), 0x8000_0000);
            let native =
                program::execute_functions_with_memory(&graphs, &counts, |opcode, operands| {
                    native_memory.access(opcode, operands)
                });
            assert_eq!(
                native,
                program::execute_functions_with_memory(&original, &counts, |opcode, operands| {
                    recorded_memory.access(opcode, operands)
                }),
                "{id}"
            );
            assert_eq!(native_memory, recorded_memory, "{id}");
            let enabled = input["guarded"] == false || input["seed"] == 1;
            let operation = input["operation"].as_u64().unwrap();
            let signed = input["size"] == 1;
            let valid = input["size"].as_u64().unwrap() < 2
                && matches!(operation, 0 | 1 | 2 | 5 | 6 | 7 | 8);
            let aliased = input["data"] == 6;
            let data = if aliased { 99u32 } else { 1 };
            let first = match operation {
                0 => 0x8000_0000u32.wrapping_add(data),
                1 if signed => 0x8000_0000,
                1 => data,
                2 if signed => data,
                2 => 0x8000_0000,
                5 => 0,
                6 | 7 => 0x8000_0000 | data,
                8 => data,
                _ => 0,
            };
            let final_word = if enabled && valid {
                match operation {
                    0 => first.wrapping_add(if aliased { 0x8000_0000 } else { 1 }),
                    1 if signed => 0x8000_0000,
                    1 => data,
                    2 if signed => data,
                    2 => 0x8000_0000,
                    5 => 0,
                    6 => first,
                    7 => {
                        if aliased {
                            data
                        } else {
                            0x8000_0000
                        }
                    }
                    8 => {
                        if aliased {
                            0x8000_0000
                        } else {
                            1
                        }
                    }
                    _ => unreachable!(),
                }
            } else {
                0x8000_0000
            };
            assert_eq!(native[5], final_word, "final memory: {id}");
            assert_eq!(
                native_memory.words[&(MemorySpace::Shared, 0)],
                final_word,
                "{id}"
            );
            let result = if input["destination"] == 6 && enabled {
                if valid { first } else { 0 }
            } else {
                99
            };
            assert_eq!(native[6], result, "old word: {id}");
            assert_eq!(native[1], result.wrapping_add(1), "{id}");
            assert_eq!(
                native_memory.accesses.len(),
                if enabled && valid { 3 } else { 1 },
                "{id}"
            );
            memory::check_local_allocation(
                &stage_capture,
                &discovered.usage,
                &record["memoryAnalysis"],
            );
            continue;
        }
        if kind == "local-shared-memory" {
            let mut native_memory = memory::Memory::default();
            let mut recorded_memory = memory::Memory::default();
            let native =
                program::execute_functions_with_memory(&graphs, &counts, |opcode, operands| {
                    native_memory.access(opcode, operands)
                });
            assert_eq!(
                native,
                program::execute_functions_with_memory(&original, &counts, |opcode, operands| {
                    recorded_memory.access(opcode, operands)
                }),
                "{id}"
            );
            assert_eq!(native_memory, recorded_memory, "{id}");
            assert_eq!(native[1], native[6].wrapping_add(1), "{id}");
            assert_eq!(native[6], native[7], "stored alias word: {id}");
            let enabled = input["guarded"] == false || input["seed"] == 1;
            let count = match input["size"].as_u64().unwrap() {
                5 => 2,
                6 => 4,
                _ => 1,
            };
            let local_subword = input["shared"] == false && input["size"].as_u64().unwrap() < 4;
            assert_eq!(
                native_memory.accesses.len(),
                2 * (2
                    + count
                    + if enabled {
                        count + usize::from(local_subword)
                    } else {
                        0
                    }),
                "{id}"
            );
            let space = if input["shared"] == true {
                crate::ir::MemorySpace::Shared
            } else {
                crate::ir::MemorySpace::Local(0)
            };
            let last = &native_memory.accesses[native_memory.accesses.len() - 2..];
            assert_eq!(
                last[0].0,
                Opcode::StoreMemory {
                    space,
                    width: crate::ir::MemoryWidth::Word
                }
            );
            assert_eq!(last[1].0, Opcode::LoadMemory { space });
            assert_eq!(last[0].1[0], last[1].1[0]);
            assert_eq!(native[6], native_memory.words[&(space, last[1].1[0])]);
            memory::check_local_allocation(
                &stage_capture,
                &discovered.usage,
                &record["memoryAnalysis"],
            );
            continue;
        }
        if kind == "constant-load" {
            let paired = input["size"] == 5;
            let guarded = input["guarded"] == true;
            let mut expected_inputs = vec![Register::Gpr(2)];
            let mut expected_outputs = vec![Register::Gpr(6)];
            if guarded {
                expected_inputs.push(Register::Gpr(6));
            }
            if paired {
                expected_outputs.push(Register::Gpr(7));
                if guarded {
                    expected_inputs.push(Register::Gpr(7));
                }
            }
            if guarded {
                expected_inputs.push(Register::Predicate(0));
            }
            assert_eq!(assembled.registers[1].inputs, expected_inputs, "{id}");
            assert_eq!(assembled.registers[1].outputs, expected_outputs, "{id}");
            let native_reads = std::cell::RefCell::new(Vec::new());
            let recorded_reads = std::cell::RefCell::new(Vec::new());
            let native =
                program::execute_functions_with_constant_buffers(&graphs, &counts, |slot, word| {
                    native_reads.borrow_mut().push((slot, word));
                    constant::memory(slot, word)
                });
            let original = program::execute_functions_with_constant_buffers(
                &original,
                &counts,
                |slot, word| {
                    recorded_reads.borrow_mut().push((slot, word));
                    constant::memory(slot, word)
                },
            );
            assert_eq!(native, original, "{id}");
            assert_eq!(
                native_reads.into_inner(),
                recorded_reads.into_inner(),
                "read order: {id}"
            );
            let source_address = input["srca"].as_u64().unwrap() as u32;
            let indexed = input["mode"] == 2;
            let slot = if indexed {
                1 + (source_address >> 16)
            } else {
                1
            };
            let address = (if indexed {
                source_address & 0xffff
            } else {
                source_address
            })
            .wrapping_add(input["offset"].as_u64().unwrap() as u16 as i16 as u32);
            let enabled = !guarded || input["seed"] == 1;
            for index in 0..if paired { 2 } else { 1 } {
                let mut word = if slot == 1 || slot == 17 {
                    constant::memory(slot as u8, (address >> 2).wrapping_add(index))
                } else {
                    0
                };
                match input["size"].as_u64().unwrap() {
                    1 => word = ((word >> ((address & 3) * 8)) as u8 as i8 as i32) as u32,
                    3 => word = ((word >> ((address & 3) * 8)) as u16 as i16 as i32) as u32,
                    _ => {}
                }
                assert_eq!(
                    native[6 + index as usize],
                    if enabled { word } else { 99 + index },
                    "{id}"
                );
            }
            assert_eq!(native[1], native[6].wrapping_add(1), "{id}");
            assert_eq!(native[5], native[7].wrapping_add(1), "{id}");
            assert_eq!(native[4], 9u32.wrapping_add(constant::memory(7, 2)), "{id}");
            let operations: Vec<_> = graphs
                .iter()
                .flat_map(|graph| &graph.graph.blocks)
                .flat_map(|block| &block.operations)
                .collect();
            constant_resources::check_resources(stage, &operations, &record["resourceAnalysis"]);
            continue;
        }
        if kind == "shuffle" {
            let mut expected_inputs = vec![Register::Gpr(2)];
            if input["b_fixed"] == false {
                expected_inputs.push(Register::Gpr(3));
            }
            if input["c_fixed"] == false {
                expected_inputs.push(Register::Gpr(4));
            }
            if input["guarded"] == true {
                expected_inputs.extend([Register::Gpr(6), Register::Predicate(0)]);
            }
            assert_eq!(assembled.registers[1].inputs, expected_inputs, "{id}");
            let observe_word = input["observe_word"] != false;
            let expected_outputs = if observe_word {
                vec![Register::Gpr(6), Register::Predicate(0)]
            } else {
                vec![Register::Predicate(0)]
            };
            assert_eq!(assembled.registers[1].outputs, expected_outputs, "{id}");
            assert_eq!(
                discovered.usage.features,
                crate::stage_program::Usage::SHUFFLE | crate::stage_program::Usage::SUBGROUP
            );
            for value in record["resourceCounts"].as_object().unwrap().values() {
                assert_eq!(value, 0, "SHFL registers no descriptors: {id}");
            }
            let helpers = record["helpers"].as_array().unwrap();
            assert_eq!(helpers.len(), 1, "{id}");
            let mode = input["mode"].as_u64().unwrap();
            assert_eq!(
                helpers[0]["name"],
                ["Shuffle", "ShuffleUp", "ShuffleDown", "ShuffleXor"][mode as usize]
            );
            assert_eq!(helpers[0]["returnsValue"], true);
            let mut original = original;
            let mut recorded_counts = counts.clone();
            for helper in helpers {
                assert_eq!(helper["inputs"], 3);
                assert_eq!(helper["outputs"], 1);
                original.push(recorded::graph(&helper["blocks"]));
                recorded_counts.push((3, 2));
            }
            let native = wave::execute_functions(&graphs, &counts, host.subgroup_size as usize);
            assert_eq!(
                native,
                wave::execute_functions(&original, &recorded_counts, host.subgroup_size as usize),
                "{id}"
            );
            for (lane, &word) in native[6].iter().enumerate() {
                let logical = lane as u32 & 31;
                let index = input["index"].as_u64().unwrap() as u32;
                let mask = input["mask"].as_u64().unwrap() as u32;
                let segment = (mask >> 8) & 31;
                let minimum = logical & segment;
                let maximum = ((mask & 31) & !segment) | minimum;
                let selected = match mode {
                    0 => (index & !segment) | minimum,
                    1 => logical.wrapping_sub(index),
                    2 => logical.wrapping_add(index),
                    _ => logical ^ index,
                };
                let executed = input["guarded"] != true || input["guard_seed"] == 1;
                let valid = executed
                    && if mode == 1 {
                        selected as i32 >= minimum as i32
                    } else {
                        selected <= maximum
                    };
                let physical = if host.subgroup_size <= 32 {
                    selected
                } else {
                    (lane as u32 & 0x60) | selected
                };
                let expected = if !observe_word || !executed {
                    99
                } else {
                    0x7fc0_0000
                        + if valid {
                            if host.subgroup_size <= 32 {
                                physical
                            } else {
                                physical & 31
                            }
                        } else if host.subgroup_size <= 32 {
                            lane as u32
                        } else {
                            logical
                        }
                };
                assert_eq!(word, u64::from(expected), "{id}, lane {lane}");
                assert_eq!(
                    native[1][lane],
                    u64::from(expected + 1),
                    "{id}, lane {lane}"
                );
                assert_eq!(
                    native[5][lane],
                    if valid { 11 } else { 22 },
                    "{id}, lane {lane}"
                );
                assert_eq!(
                    native[9][lane],
                    u64::from(if valid { u32::MAX } else { 0 }),
                    "{id}, lane {lane}"
                );
            }
            continue;
        }
        if kind == "synchronization" {
            assert_eq!(
                assembled.registers[1].inputs,
                [Register::Predicate(0)],
                "{id}"
            );
            assert!(assembled.registers[1].outputs.is_empty(), "{id}");
            for value in record["resourceCounts"].as_object().unwrap().values() {
                assert_eq!(value, 0, "synchronization registers no descriptors: {id}");
            }
            let mut native_trace = Vec::new();
            let mut recorded_trace = Vec::new();
            let native = program::execute_functions_with_effects(
                &graphs,
                &counts,
                |_, _| unreachable!(),
                |effect| native_trace.push(effect),
            );
            assert_eq!(
                native,
                program::execute_functions_with_effects(
                    &original,
                    &counts,
                    |_, _| unreachable!(),
                    |effect| recorded_trace.push(effect)
                ),
                "{id}"
            );
            assert_eq!(native_trace, recorded_trace, "effect order: {id}");
            let fence = |scope| Opcode::Synchronize {
                execution_scope: None,
                memory_scope: scope,
                semantics: rspirv::spirv::MemorySemantics::from_bits_retain(3400),
            };
            let workgroup = fence(rspirv::spirv::Scope::Workgroup);
            let device = fence(rspirv::spirv::Scope::Device);
            let selected = if (input["seed"] == 1) != input["inverted"].as_bool().unwrap() {
                Opcode::Synchronize {
                    execution_scope: Some(rspirv::spirv::Scope::Workgroup),
                    memory_scope: rspirv::spirv::Scope::Workgroup,
                    semantics: rspirv::spirv::MemorySemantics::from_bits_retain(264),
                }
            } else if input["memory_scope"] == 0 {
                workgroup
            } else {
                device
            };
            assert_eq!(
                native_trace,
                [workgroup, selected, device, device, selected, device],
                "{id}"
            );
            assert_eq!(native[1], 11, "{id}");
            assert_eq!(
                record["warnings"],
                serde_json::json!(["Invalid barrier mode: SyncAll."]),
                "{id}"
            );
            continue;
        }
        if kind == "swizzle-add" {
            let writes_word = input["destination"] == 6;
            let writes_flags = input["write_cc"] == true;
            let conditional = input["guard"] != 7;
            let mut expected_inputs = vec![Register::Gpr(2), Register::Gpr(3)];
            let mut expected_outputs = Vec::new();
            if writes_word {
                expected_outputs.push(Register::Gpr(6));
                if conditional {
                    expected_inputs.push(Register::Gpr(6));
                }
            }
            if conditional {
                expected_inputs.push(Register::Predicate(0));
            }
            if writes_flags {
                expected_outputs.extend([Register::Flag(0), Register::Flag(1)]);
                if conditional {
                    expected_inputs.extend([Register::Flag(0), Register::Flag(1)]);
                }
            }
            assert_eq!(assembled.registers[1].inputs, expected_inputs, "{id}");
            assert_eq!(assembled.registers[1].outputs, expected_outputs, "{id}");
            for value in record["resourceCounts"].as_object().unwrap().values() {
                assert_eq!(value, 0, "FSWZADD registers no descriptors: {id}");
            }
            let native = wave::execute_functions(&graphs, &counts, host.subgroup_size as usize);
            assert_eq!(
                native,
                wave::execute_functions(&original, &counts, host.subgroup_size as usize),
                "{id}"
            );
            let enabled =
                !conditional || ((input["seed"] == 1) != input["inverted"].as_bool().unwrap());
            for lane in 0..host.subgroup_size as usize {
                let result: f32 = [5.0, 1.0, -1.0, 3.0][lane % 4];
                let word = if enabled && writes_word {
                    result.to_bits()
                } else {
                    99
                };
                assert_eq!(native[6][lane], u64::from(word), "{id}, lane {lane}");
                assert_eq!(
                    native[1][lane],
                    u64::from(word.wrapping_add(1)),
                    "{id}, lane {lane}"
                );
                assert_eq!(
                    native[16][lane],
                    if enabled && writes_flags && !writes_word {
                        u64::from(u32::MAX)
                    } else {
                        0
                    },
                    "Z: {id}, lane {lane}"
                );
                assert_eq!(
                    native[17][lane],
                    if enabled && writes_flags && writes_word && result < 0.0 {
                        u64::from(u32::MAX)
                    } else {
                        0
                    },
                    "N: {id}, lane {lane}"
                );
            }
            continue;
        }
        if kind == "vote" {
            assert_eq!(
                assembled.registers[1].inputs,
                [Register::Predicate(0)],
                "{id}"
            );
            assert_eq!(
                assembled.registers[1].outputs,
                [Register::Gpr(6), Register::Predicate(0)],
                "{id}"
            );
            assert_eq!(
                discovered.usage.features,
                crate::stage_program::Usage::SUBGROUP
            );
            for value in record["resourceCounts"].as_object().unwrap().values() {
                assert_eq!(value, 0, "VOTE registers no descriptors: {id}");
            }
            let native = wave::execute_functions(&graphs, &counts, host.subgroup_size as usize);
            assert_eq!(
                native,
                wave::execute_functions(&original, &counts, host.subgroup_size as usize),
                "{id}"
            );
            let voted = input["mode"] == 1;
            let mask = if input["source_inverted"] == true {
                if host.subgroup_size == 16 {
                    0x5555
                } else {
                    0x5555_5555
                }
            } else if voted {
                if host.subgroup_size == 16 {
                    0xffff
                } else {
                    u32::MAX
                }
            } else {
                0
            };
            for (lane, &ballot) in native[6].iter().enumerate() {
                assert_eq!(ballot, u64::from(mask), "{id}, lane {lane}");
                assert_eq!(
                    native[1][lane],
                    u64::from(mask.wrapping_add(1)),
                    "{id}, lane {lane}"
                );
                assert_eq!(
                    native[5][lane],
                    if voted { 11 } else { 22 },
                    "{id}, lane {lane}"
                );
                assert_eq!(
                    native[9][lane],
                    u64::from(if voted { u32::MAX } else { 0 }),
                    "{id}, lane {lane}"
                );
            }
            continue;
        }
        let result =
            program::execute_functions_with_inputs(&graphs, &counts, |builtin, component| {
                capture::read(96, builtin, component)
            });
        assert_eq!(
            result,
            program::execute_functions_with_inputs(&original, &counts, |builtin, component| {
                capture::read(96, builtin, component)
            }),
            "{id}"
        );
        match kind {
            "system-resource-stubs" => {
                assert!(assembled.registers[1].inputs.is_empty(), "{id}");
                assert!(assembled.registers[1].outputs.is_empty(), "{id}");
                assert_eq!(
                    discovered.usage.features,
                    crate::stage_program::Usage::SHARED_MEMORY | crate::stage_program::Usage::STORE
                );
                for value in record["resourceCounts"].as_object().unwrap().values() {
                    assert_eq!(
                        value, 0,
                        "unimplemented-instruction stubs register no descriptors: {id}"
                    );
                }
                assert_eq!(record["warnings"].as_array().unwrap().len(), 20);
                assert_eq!(&result[1..5], &[0, 13, 17, 19]);
                assert_eq!(result[6], 5);
                assert_eq!(&result[16..20], &[u32::MAX, 0, u32::MAX, 0]);
            }
            "isberd" => {
                assert_eq!(assembled.registers[1].inputs, [Register::Gpr(2)]);
                assert_eq!(assembled.registers[1].outputs, [Register::Gpr(6)]);
                assert_eq!(result[6], 0x8000_0001);
                assert_eq!(result[1], 0x8000_0002);
                assert!(record["warnings"].as_array().unwrap().is_empty());
            }
            "system-values" => {
                assert!(assembled.registers[1].inputs.is_empty(), "{id}");
                assert_eq!(
                    assembled.registers[1].outputs,
                    (2..=5).map(Register::Gpr).collect::<Vec<_>>(),
                    "{id}"
                );
                for value in record["resourceCounts"].as_object().unwrap().values() {
                    assert_eq!(value, 0, "S2R does not register descriptors: {id}");
                }
                assert_eq!(result[2], 0x1404_0003);
                assert_eq!(result[3], 0x8000_0000);
                assert_eq!(result[6], 0x1404_0004);
                assert_eq!(result[5], if host.subgroup_size <= 32 { 96 } else { 0 });
                assert_eq!(
                    result[4],
                    if host.subgroup_size <= 32 {
                        0x1111_1111
                    } else if host.subgroup_size == 64 {
                        0x2222_2222
                    } else {
                        0x8888_8888
                    }
                );
                for lane in [0, 31, 32, 63, 64, 95, 96, 127, 128] {
                    assert_eq!(
                        program::execute_functions_with_inputs(
                            &graphs,
                            &counts,
                            |builtin, component| capture::read(lane, builtin, component)
                        ),
                        program::execute_functions_with_inputs(
                            &original,
                            &counts,
                            |builtin, component| capture::read(lane, builtin, component)
                        ),
                        "{id}, lane {lane}"
                    );
                }
            }
            "guards" => {
                let returned = (input["return_predicate"] == 7 || input["predicate_seed"] == 1)
                    != input["return_inverted"].as_bool().unwrap();
                assert_eq!(result[1], if returned { 9 } else { 10 }, "{id}");
            }
            "multi-result" => {
                assert_eq!(result[3], 0);
                assert_eq!(result[16], u32::MAX);
                assert_eq!(result[18], u32::MAX);
            }
            "repeated" => assert_eq!(result[1], 11),
            "callee-loop" => assert_eq!(result[1], 3),
            "nested" => {
                assert_eq!(result[1], 9);
                assert_eq!(result[4], 10);
            }
            "float-results" => assert_eq!(result[4], 6f32.to_bits()),
            "float-predicates" => {
                assert_eq!(result[5], 11);
                assert_eq!(&result[9..11], &[u32::MAX, 0]);
            }
            "packed-half-predicates" => {
                assert_eq!(result[4], u32::MAX);
                assert_eq!(result[6], u32::MAX);
                assert_eq!(&result[9..11], &[u32::MAX; 2]);
            }
            "video" => {
                assert_eq!(result[1], 43);
                assert_eq!(result[4], 44);
                assert_eq!(&result[5..7], &[43; 2]);
                assert_eq!(&result[9..11], &[u32::MAX, 0]);
            }
            "video-boundaries" => {
                assert_eq!(result[5], 0);
                assert_eq!(result[6], u32::MAX);
                assert_eq!(&result[9..11], &[0, u32::MAX]);
            }
            "video-unsigned-saturation" => {
                assert_eq!(result[1], 1);
                assert_eq!(result[5], 1);
                assert_eq!(result[6], 0);
            }
            "scalar-stubs" => {
                assert!(assembled.registers[1].inputs.is_empty());
                assert!(assembled.registers[1].outputs.is_empty());
                assert_eq!(&result[1..5], &[0, 13, 17, 19]);
                assert_eq!(result[6], 5);
                assert_eq!(&result[16..20], &[u32::MAX, 0, u32::MAX, 0]);
            }
            "packed-half" => {
                assert_eq!(result[6], 0x4600_4400);
                assert_eq!(result[4], 6f32.to_bits());
                assert_eq!(result[5], 6);
            }
            "multifunction" => {
                assert_eq!(result[3], 3f32.to_bits());
                assert_eq!(result[4], 8f32.to_bits());
                assert_eq!(result[5], 8);
            }
            "floating-conversions" => {
                assert_eq!(result[3], 0x3e00);
                assert_eq!(result[4], 1.5f32.to_bits());
                assert_eq!(result[5], 2);
            }
            "integer-conversion" => {
                assert_eq!(result[4], 127);
                assert_eq!(result[5], 128);
                assert_eq!(&result[16..18], &[0, 0]);
            }
            "double-results" => {
                assert_eq!(result[6], 1);
                assert_eq!(result[5], 0x3fe8_0000);
            }
            "double-selection" => {
                assert_eq!(result[3], 1);
                assert_eq!(result[5], 0x3ff8_0000);
                assert_eq!(&result[9..11], &[u32::MAX, 0]);
            }
            other => panic!("unexpected function case {other}"),
        }
    }
    for kind in [
        "guards",
        "no-continuation",
        "multi-result",
        "repeated",
        "nested",
        "callee-loop",
        "float-results",
        "float-predicates",
        "integer-conversion",
        "floating-conversions",
        "multifunction",
        "packed-half",
        "packed-half-predicates",
        "video",
        "video-boundaries",
        "video-unsigned-saturation",
        "scalar-stubs",
        "system-resource-stubs",
        "isberd",
        "vote",
        "shuffle",
        "swizzle-add",
        "synchronization",
        "constant-load",
        "local-shared-memory",
        "shared-atomic",
        "global-rz-boundary",
        "global-memory",
        "double-results",
        "double-selection",
    ] {
        assert!(kinds.contains(kind));
    }
    for (cp, ci) in [(0, false), (0, true), (7, false), (7, true)] {
        for (rp, ri) in [(0, false), (0, true), (7, false), (7, true)] {
            for seed in [0, 1] {
                assert!(
                    guards.contains(&(cp, ci, rp, ri, seed)),
                    "missing call/return guard {cp}/{ci}/{rp}/{ri}/{seed}"
                );
            }
        }
    }
}
