use super::lower_instruction;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::{
    ir::{Guard, InstructionBody, Opcode},
    maxwell::identify,
};
use rspirv::spirv::{MemorySemantics, Scope};
use serde_json::Value as Json;
use std::collections::BTreeSet;

fn synchronization(execution_scope: Option<Scope>, memory_scope: Scope, semantics: u32) -> Opcode {
    Opcode::Synchronize {
        execution_scope,
        memory_scope,
        semantics: MemorySemantics::from_bits_retain(semantics),
    }
}

#[test]
fn synchronization_forms_are_lowered_without_register_results() {
    for (word, expected) in [
        (
            0xf0a8000000070000,
            vec![synchronization(
                Some(Scope::Workgroup),
                Scope::Workgroup,
                264,
            )],
        ),
        (0xf0f0000000070000, vec![]),
        (
            0xef98000000070000,
            vec![synchronization(None, Scope::Workgroup, 3400)],
        ),
        (
            0xef98000000070100,
            vec![synchronization(None, Scope::Device, 3400)],
        ),
        (
            0xef98000000070200,
            vec![synchronization(None, Scope::Device, 3400)],
        ),
        (
            0xef98000000070300,
            vec![synchronization(None, Scope::Device, 3400)],
        ),
    ] {
        let body = lower_instruction(identify(8, word)).unwrap();
        let mut state = [0xdead_beef; 266];
        let mut trace = Vec::new();
        scalar::evaluate_with_effects(
            &body,
            &mut state,
            |_, _| unreachable!(),
            |_, _| unreachable!(),
            |effect| trace.push(effect),
        );
        assert_eq!(trace, expected);
        assert_eq!(state, [0xdead_beef; 266]);
        for operation in &body.operations {
            assert!(operation.destinations.is_empty());
            assert!(operation.sources.is_empty());
        }
    }
}

#[test]
#[should_panic(expected = "uncaptured effect")]
fn synchronization_requires_explicit_development_effect_capture() {
    let body = lower_instruction(identify(8, 0xf0a8000000070000)).unwrap();
    scalar::evaluate(&body, &mut [0; 266], |_, _| unreachable!());
}

#[test]
fn synchronization_guards_and_rejected_modes_preserve_state() {
    for mode in 0..8 {
        for predicate in [0, 7] {
            for inverse in [false, true] {
                let word = 0xf0a8000000000000
                    | (mode << 32)
                    | (predicate << 16)
                    | (u64::from(inverse) << 19);
                let body = lower_instruction(identify(8, word)).unwrap();
                let never = predicate == 7 && inverse;
                assert_eq!(body.warnings.len(), usize::from(mode != 0 && !never));
                for seed in [0, u32::MAX] {
                    let mut state = [0xdead_beef; 266];
                    state[255] = seed;
                    let before = state;
                    let mut trace = Vec::new();
                    scalar::evaluate_with_effects(
                        &body,
                        &mut state,
                        |_, _| unreachable!(),
                        |_, _| unreachable!(),
                        |effect| trace.push(effect),
                    );
                    assert_eq!(state, before);
                    assert_eq!(
                        trace.len(),
                        usize::from(mode == 0 && ((predicate == 7 || seed != 0) != inverse))
                    );
                }
            }
        }
    }
}

#[test]
fn synchronization_matches_recorded_effects_warnings_and_guards() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let mut coverage = BTreeSet::new();
    let mut cases = 0;
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        let form = record["input"]["encoding"].as_str().unwrap();
        if !matches!(form, "Bar" | "Depbar" | "Membar") {
            continue;
        }
        let id = record["input"]["id"].as_str().unwrap();
        let word = u64::from_str_radix(record["input"]["word"].as_str().unwrap(), 16).unwrap();
        let instruction = identify(8, word);
        assert_eq!(format!("{:?}", instruction.encoding), form);
        assert_eq!(record["encoding"], form);
        let body = lower_instruction(instruction).unwrap();
        let fields = &record["fields"];
        let predicate = fields["Pred"].as_u64().unwrap() as u8;
        let inverse = fields["PredInv"].as_bool().unwrap();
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
        let raw = record["operations"].as_array().unwrap();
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
        let original = InstructionBody {
            address: 8,
            guard,
            warnings: vec![],
            operations: raw
                .iter()
                .filter(|op| {
                    !matches!(
                        op["opcode"].as_str().unwrap(),
                        "MarkLabel" | "Return" | "BranchIfTrue" | "BranchIfFalse"
                    )
                })
                .map(recorded::operation)
                .collect(),
        };
        for seed in [0, u32::MAX] {
            let mut state = [0xdead_beef; 266];
            state[255] = seed;
            let before = state;
            let mut native_trace = Vec::new();
            let mut recorded_trace = Vec::new();
            scalar::evaluate_with_effects(
                &body,
                &mut state,
                |_, _| unreachable!(),
                |_, _| unreachable!(),
                |effect| native_trace.push(effect),
            );
            assert_eq!(state, before);
            scalar::evaluate_with_effects(
                &original,
                &mut state,
                |_, _| unreachable!(),
                |_, _| unreachable!(),
                |effect| recorded_trace.push(effect),
            );
            assert_eq!(state, before);
            assert_eq!(native_trace, recorded_trace, "{id}, predicate {seed}");
        }
        let mode = if form == "Bar" {
            fields["BarOp"].to_string()
        } else if form == "Membar" {
            fields["Membar"].to_string()
        } else {
            fields["Sbid"].to_string()
        };
        coverage.insert((form.to_owned(), mode, predicate, inverse));
        cases += 1;
    }
    assert_eq!(cases, 768);
    assert_eq!(coverage.len(), (8 + 4 + 8) * 4);
    println!("Compared {cases} recorded synchronization cases");
}
