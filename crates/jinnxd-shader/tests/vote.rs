use super::lower_instruction;
use crate::Stage;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::tests::common::system_capture as capture;
use crate::tests::common::wave;

use crate::{
    InputTopology,
    ir::{Guard, InstructionBody},
    maxwell::*,
};
use serde_json::Value as Json;
use std::collections::BTreeSet;

#[test]
fn votes_match_the_recording_with_captured_invocations() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let mut coverage = BTreeSet::new();
    let mut cases = 0;
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        if input["encoding"] != "Vote" {
            continue;
        }
        let id = input["id"].as_str().unwrap();
        let word = u64::from_str_radix(input["word"].as_str().unwrap(), 16).unwrap();
        let host = capture::host(input["subgroup_size"].as_u64().unwrap() as u32);
        let instruction = identify(8, word);
        assert_eq!(instruction.encoding, Encoding::Vote, "{id}");
        assert_eq!(record["encoding"], "Vote", "{id}");
        let body = lower_instruction_with_context(
            instruction,
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let raw = record["operations"].as_array().unwrap();
        let branches: Vec<_> = raw
            .iter()
            .filter(|op| {
                matches!(
                    op["opcode"].as_str().unwrap(),
                    "BranchIfTrue" | "BranchIfFalse"
                )
            })
            .collect();
        if let Guard::Predicate { index, inverted } = body.guard {
            assert_eq!(branches.len(), 1, "{id}");
            assert_eq!(
                branches[0]["opcode"],
                if inverted {
                    "BranchIfTrue"
                } else {
                    "BranchIfFalse"
                },
                "{id}"
            );
            assert_eq!(branches[0]["sources"][0]["kind"], "Predicate", "{id}");
            assert_eq!(branches[0]["sources"][0]["index"], index, "{id}");
        } else {
            assert!(branches.is_empty(), "{id}");
        }
        let original = InstructionBody {
            address: 8,
            guard: body.guard,
            warnings: Vec::new(),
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
        assert_eq!(
            serde_json::to_value(&body.warnings).unwrap(),
            record["warnings"],
            "{id}"
        );
        for pattern in 0..4 {
            let mut native = vec![[0x5555_aaaa; 266]; host.subgroup_size as usize];
            for (lane, state) in native.iter_mut().enumerate() {
                for predicate in 0..7 {
                    let enabled = match pattern {
                        0 => false,
                        1 => true,
                        2 => (lane + predicate) % 3 == 0,
                        _ => lane / 32 % 2 == 0 && (lane + predicate) % 4 != 0,
                    };
                    state[255 + predicate] = if enabled { u32::MAX } else { 0 };
                }
            }
            let mut reference = native.clone();
            wave::evaluate(&body, &mut native);
            wave::evaluate(&original, &mut reference);
            assert_eq!(native, reference, "{id}, pattern {pattern}");
        }
        coverage.insert((
            host.subgroup_size,
            (word >> 48) & 3,
            (word >> 39) & 7,
            word & (1 << 42) != 0,
            (word >> 45) & 7,
            word as u8,
        ));
        cases += 1;
    }
    assert_eq!(coverage.len(), 5 * 4 * 4 * 2 * 4 * 2);
    println!("Compared {cases} recorded VOTE cases with captured invocations");
}

fn word(mode: u64, source: u64, inverted: bool, destination: u64, ballot: u64) -> u64 {
    (0x1436 << 50)
        | ballot
        | (7 << 16)
        | (source << 39)
        | (u64::from(inverted) << 42)
        | (destination << 45)
        | (mode << 48)
}

#[test]
fn votes_keep_active_invocations_and_predicate_ballot_order() {
    for subgroup in [16, 32, 64, 128, 256] {
        for mode in 0..=3 {
            for (source, destination) in [(0, 0), (0, 1), (0, 7), (7, 0), (7, 7)] {
                for inverted in [false, true] {
                    for guarded in [false, true] {
                        let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
                        let host = capture::host(subgroup);
                        let mut encoded = word(mode, source, inverted, destination, 6);
                        if guarded {
                            encoded = (encoded & !(7 << 16)) | (1 << 16);
                        }
                        let body = lower_instruction_with_context(
                            identify(8, encoded),
                            &crate::tests::common::context::instruction_context(&stage, &host),
                        )
                        .unwrap();
                        let mut states = vec![[0x5555_aaaa; 266]; subgroup as usize];
                        for (lane, state) in states.iter_mut().enumerate() {
                            state[255] = if lane % 3 == 0 { u32::MAX } else { 0 };
                            state[256] = if lane % 4 != 0 { u32::MAX } else { 0 };
                        }
                        let original = states.clone();
                        let active: Vec<_> = original
                            .iter()
                            .map(|state| !guarded || state[256] != 0)
                            .collect();
                        wave::evaluate(&body, &mut states);
                        for (lane, state) in states.iter().enumerate() {
                            if !active[lane] {
                                assert_eq!(*state, original[lane]);
                                continue;
                            }
                            let element = if subgroup <= 32 || lane / 32 >= 4 {
                                0
                            } else {
                                lane / 32
                            };
                            let start = element * 32;
                            let end = (start + 32).min(subgroup as usize);
                            let values: Vec<_> = (start..end)
                                .filter(|&lane| active[lane])
                                .map(|lane| (source == 7 || original[lane][255] != 0) != inverted)
                                .collect();
                            let all = values.iter().all(|&value| value);
                            let any = values.iter().any(|&value| value);
                            let voted = match mode {
                                0 => all,
                                1 => any,
                                2 => all || !any,
                                _ => false,
                            };
                            let ballot = (start..end).fold(0u32, |mask, other| {
                                let value = if mode != 3
                                    && source == destination
                                    && source != 7
                                    && !inverted
                                {
                                    voted
                                } else {
                                    (source == 7 || original[other][255] != 0) != inverted
                                };
                                mask | (u32::from(active[other] && value) << (other - start))
                            });
                            let mut expected = original[lane];
                            expected[6] = ballot;
                            if mode != 3 && destination != 7 {
                                expected[255 + destination as usize] =
                                    if voted { u32::MAX } else { 0 };
                            }
                            assert_eq!(
                                *state, expected,
                                "subgroup {subgroup}, mode {mode}, lane {lane}, source {source}, destination {destination}, inverted {inverted}, guarded {guarded}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn invalid_vote_mode_without_ballot_destination_only_warns() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    let instruction = identify(8, (0x1436 << 50) | 255 | (7 << 16) | (7 << 39) | (3 << 48));
    let body = lower_instruction_with_context(
        instruction,
        &crate::tests::common::context::instruction_context(&stage, &host),
    )
    .unwrap();
    assert!(body.operations.is_empty());
    assert_eq!(body.warnings, ["Invalid vote operation: 3."]);
    let mut state = [0x5555_aaaa; 266];
    let expected = state;
    scalar::evaluate(&body, &mut state, |_, _| unreachable!());
    assert_eq!(state, expected);
}

#[test]
fn live_votes_need_host_context_and_inverted_pt_skips_emission() {
    let encoded = word(1, 0, false, 0, 6);
    let instruction = identify(8, encoded);
    assert_eq!(
        lower_instruction(instruction),
        Err(LoweringError {
            address: 8,
            encoding: Encoding::Vote
        })
    );
    let skipped = lower_instruction(identify(8, encoded | (1 << 19))).unwrap();
    assert_eq!(skipped.guard, Guard::Never);
    assert!(skipped.operations.is_empty());
    assert!(skipped.warnings.is_empty());
}
