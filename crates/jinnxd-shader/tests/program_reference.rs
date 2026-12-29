use super::assemble_function;
use crate::tests::common::program;
use crate::tests::common::recorded;

use crate::{
    DiscoveryInput, Stage,
    cfg::{Block, ControlFlowGraph, Terminator},
    context::register_context,
    ir::{Opcode, Operation, Register, Value},
    maxwell::{discover, identify},
    ssa::{SsaGraph, rename},
};
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};

fn register(index: u64) -> Value {
    match index {
        0..255 => Value::gpr(index as u8),
        255..262 => Value::predicate((index - 255) as u8),
        262..266 => Value::Register(Register::Flag((index - 262) as u8)),
        _ => panic!("invalid observed word"),
    }
}

fn recorded_graph(record: &Json) -> SsaGraph {
    let blocks: Vec<_> = record["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| {
            let next = || block["next"].as_u64().unwrap() as usize;
            let branch = || block["branch"].as_u64().unwrap() as usize;
            let terminator = match block["terminal"].as_str().unwrap() {
                "return" => Terminator::Return,
                "jump" => Terminator::Jump(branch()),
                "jump-next" => Terminator::Jump(next()),
                "branch" => Terminator::Branch {
                    condition: recorded::operand(&block["condition"]),
                    when_true: branch(),
                    when_false: next(),
                },
                "branch-not" => Terminator::Branch {
                    condition: recorded::operand(&block["condition"]),
                    when_true: next(),
                    when_false: branch(),
                },
                other => panic!("invalid recorded terminator {other}"),
            };
            Block {
                operations: block["operations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(recorded::operation)
                    .collect(),
                terminator,
            }
        })
        .collect();
    SsaGraph {
        phis: vec![Vec::new(); blocks.len()],
        graph: ControlFlowGraph { blocks },
    }
}

#[test]
fn cfg_ssa_and_phi_removal_preserve_recorded_outputs() {
    let recording = match std::env::var("SHADER_PROGRAM_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-program.jsonl").to_owned(),
    };
    let mut kinds = BTreeSet::new();
    let mut conditions = BTreeSet::new();
    let mut branch_forms = BTreeSet::new();
    let mut reconvergence_forms = BTreeSet::new();
    let mut push_forms = BTreeSet::new();
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        kinds.insert(input["kind"].as_str().unwrap().to_owned());
        if input["kind"] == "branch" || input["kind"] == "exit" {
            let form = if input["kind"] == "branch" {
                "Bra"
            } else {
                "Exit"
            };
            let instruction = record["decoded"]
                .as_array()
                .unwrap()
                .iter()
                .find(|op| op["encoding"] == form)
                .unwrap();
            assert_eq!(
                instruction["condition"], input["condition"],
                "recorded condition: {id}"
            );
            if form == "Bra" {
                assert_eq!(
                    instruction["predicate"], input["predicate"],
                    "recorded guard: {id}"
                );
                assert_eq!(
                    instruction["inverted"], input["inverted"],
                    "recorded inverse guard: {id}"
                );
                assert_eq!(
                    record["decoded"][0]["immediate"], input["flags"],
                    "recorded flag seed: {id}"
                );
                branch_forms.insert((
                    instruction["condition"].as_u64().unwrap(),
                    instruction["predicate"].as_u64().unwrap(),
                    instruction["inverted"].as_bool().unwrap(),
                    record["decoded"][0]["immediate"].as_u64().unwrap(),
                ));
            }
            conditions.insert((
                input["kind"].as_str().unwrap().to_owned(),
                instruction["condition"].as_u64().unwrap(),
            ));
        }
        let words: Vec<_> = input["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        for decoded in record["decoded"].as_array().unwrap() {
            let address = decoded["address"].as_u64().unwrap();
            assert_eq!(
                format!(
                    "{:?}",
                    identify(address, words[address as usize / 8]).encoding
                ),
                decoded["encoding"].as_str().unwrap(),
                "{id}"
            );
        }
        if let Some(condition) = input["condition"].as_u64()
            && input["kind"] == "reconvergence"
        {
            let encoding = match input["flow"].as_str().unwrap() {
                "sync" => "Sync",
                "break" => "Brk",
                "continue" => "Cont",
                other => panic!("unexpected flow {other}"),
            };
            let pop = record["decoded"]
                .as_array()
                .unwrap()
                .iter()
                .find(|op| op["encoding"] == encoding)
                .unwrap();
            assert_eq!(pop["condition"], condition, "{id}");
            assert_eq!(pop["predicate"], input["predicate"], "{id}");
            assert_eq!(pop["inverted"], input["inverted"], "{id}");
            assert_eq!(
                record["decoded"][0]["immediate"], input["predicate_seed"],
                "{id}"
            );
            reconvergence_forms.insert((
                encoding,
                condition,
                pop["predicate"].as_u64().unwrap(),
                pop["inverted"].as_bool().unwrap(),
                input["predicate_seed"].as_u64().unwrap(),
            ));
        }
        if input["kind"] == "reconvergence-push" {
            let encoding = match input["flow"].as_str().unwrap() {
                "sync" => "Ssy",
                "break" => "Pbk",
                "continue" => "Pcnt",
                other => panic!("unexpected push {other}"),
            };
            let push = record["decoded"]
                .as_array()
                .unwrap()
                .iter()
                .find(|op| op["encoding"] == encoding)
                .unwrap();
            assert_eq!(push["predicate"], input["predicate"], "{id}");
            assert_eq!(push["inverted"], input["inverted"], "{id}");
            assert_eq!(
                record["decoded"][0]["immediate"], input["predicate_seed"],
                "{id}"
            );
            push_forms.insert((
                encoding,
                push["predicate"].as_u64().unwrap(),
                push["inverted"].as_bool().unwrap(),
                input["predicate_seed"].as_u64().unwrap(),
            ));
        }
        let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
        let mut assembled = assemble_function(&program.functions[0], true).unwrap();
        let registers = register_context(&assembled.graph).unwrap();
        let recorded_registers = |name| {
            record["registerContext"][name]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| {
                    let index = value["index"].as_u64().unwrap() as u8;
                    match value["kind"].as_str().unwrap() {
                        "Gpr" => Register::Gpr(index),
                        "Predicate" => Register::Predicate(index),
                        "Flag" => Register::Flag(index),
                        other => panic!("unexpected recorded register kind {other}"),
                    }
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            registers.inputs,
            recorded_registers("inputs"),
            "inputs: {id}"
        );
        assert_eq!(
            registers.outputs,
            recorded_registers("outputs"),
            "outputs: {id}"
        );
        assert_eq!(
            serde_json::to_value(&assembled.warnings).unwrap(),
            record["warnings"],
            "{id}"
        );
        if input["kind"] == "no-return" {
            assert!(
                registers.outputs.is_empty(),
                "no return output arguments: {id}"
            );
            assert!(
                assembled
                    .graph
                    .blocks
                    .iter()
                    .all(|block| block.terminator != Terminator::Return)
            );
            assert!(
                record["blocks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|block| block["terminal"] != "return")
            );
            continue;
        }
        let outputs = input["outputs"].as_array().unwrap();
        for block in &mut assembled.graph.blocks {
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
        let native = rename(assembled.graph, &BTreeMap::new()).unwrap();
        let result = program::execute(&native, &[], outputs.len());
        assert_eq!(
            result,
            program::execute(&recorded_graph(&record), &[], outputs.len()),
            "{id}"
        );
        if input["kind"] == "reconvergence-push" {
            assert_eq!(result[4], 22, "{id}");
        }
        if input["kind"] == "reconvergence" {
            match input["flow"].as_str().unwrap() {
                "nested" => assert_eq!(result[4], 12, "{id}"),
                "entry-loop" => assert_eq!(result[4], 3, "{id}"),
                _ if input["condition"] == 15 => {
                    let taken = (input["predicate"] == 7 || input["predicate_seed"] == 1)
                        != input["inverted"].as_bool().unwrap();
                    assert_eq!(result[4], if taken { 22 } else { 11 }, "{id}");
                }
                _ => {}
            }
        }
    }
    for kind in [
        "branch",
        "exit",
        "loop",
        "entry-loop",
        "self-guard",
        "extended",
        "no-return",
        "reconvergence",
        "reconvergence-push",
    ] {
        assert!(kinds.contains(kind), "missing program kind {kind}");
    }
    for (pop, push) in [("Sync", "Ssy"), ("Brk", "Pbk"), ("Cont", "Pcnt")] {
        for (pred, inverted) in [(0, false), (0, true), (7, false), (7, true)] {
            for seed in [0, 1] {
                assert!(push_forms.contains(&(push, pred, inverted, seed)));
                for condition in 0..32 {
                    assert!(reconvergence_forms.contains(&(pop, condition, pred, inverted, seed)));
                }
            }
        }
    }
    for kind in ["branch", "exit"] {
        for condition in 0..32 {
            assert!(
                conditions.contains(&(kind.to_owned(), condition)),
                "missing {kind} condition {condition}"
            );
        }
    }
    for condition in 0..32 {
        for flags in 0..16 {
            assert!(
                branch_forms.contains(&(condition, 7, false, flags)),
                "missing branch condition {condition} with flags {flags}"
            );
        }
        for (predicate, inverted) in [(0, false), (0, true), (7, false), (7, true)] {
            assert!(
                branch_forms.contains(&(condition, predicate, inverted, 0)),
                "missing branch condition {condition} with guard {predicate}/{inverted}"
            );
        }
    }
}
