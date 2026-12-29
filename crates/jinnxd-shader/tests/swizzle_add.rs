use super::lower_instruction;
use crate::tests::common::recorded;
use crate::tests::common::scalar;

use crate::{
    ir::{Guard, InstructionBody},
    maxwell::*,
};

use serde_json::Value as Json;
use std::collections::BTreeSet;

fn word(mask: u64, destination: u64, cc: bool) -> u64 {
    (0x143e << 50)
        | destination
        | (2 << 8)
        | (3 << 20)
        | (7 << 16)
        | (mask << 28)
        | (u64::from(cc) << 47)
}

#[test]
fn swizzle_add_uses_each_lane_coefficient_and_destination_flags() {
    for destination in [2, 3, 6, 255] {
        let body = lower_instruction(identify(8, word(0xe4, destination, true))).unwrap();
        for lane in 0..8 {
            let mut state = [0x5555_aaaa; 266];
            state[2] = 2f32.to_bits();
            state[3] = 3f32.to_bits();
            let mut expected = state;
            let result: f32 = [5.0, 1.0, -1.0, 3.0][lane as usize % 4];
            if destination != 255 {
                expected[destination as usize] = result.to_bits();
            }
            expected[262] = if destination == 255 { u32::MAX } else { 0 };
            expected[263] = if destination != 255 && result < 0.0 {
                u32::MAX
            } else {
                0
            };
            scalar::evaluate_with_inputs(
                &body,
                &mut state,
                |_, _| unreachable!(),
                |builtin, component| {
                    assert_eq!(builtin, rspirv::spirv::BuiltIn::SubgroupLocalInvocationId);
                    assert_eq!(component, 0);
                    lane
                },
            );
            assert_eq!(state, expected, "destination {destination}, lane {lane}");
        }
    }
}

#[test]
fn swizzle_add_preserves_zero_products_and_small_float_results() {
    let body = lower_instruction(identify(8, word(0xff, 6, true))).unwrap();
    for (a, b, expected) in [
        (0x7f80_0000, 3f32.to_bits(), None),
        (0x7fc1_2345, 3f32.to_bits(), None),
        ((-1f32).to_bits(), 0x8000_0000, Some(0x8000_0000)),
        (1f32.to_bits(), 0x8000_0000, Some(0)),
        (1, 1, Some(1)),
    ] {
        let mut state = [0x5555_aaaa; 266];
        state[2] = a;
        state[3] = b;
        scalar::evaluate_with_inputs(&body, &mut state, |_, _| unreachable!(), |_, _| 0);
        if let Some(expected) = expected {
            assert_eq!(state[6], expected);
        } else {
            assert!(f32::from_bits(state[6]).is_nan());
        }
        assert_eq!(
            state[262],
            if expected.is_some_and(|word| word & 0x7fff_ffff == 0) {
                u32::MAX
            } else {
                0
            }
        );
        assert_eq!(state[263], 0);
    }
    let body = lower_instruction(identify(
        8,
        word(0, 6, false) | (1 << 44) | (3 << 39) | (1 << 38),
    ))
    .unwrap();
    for (a, b, expected) in [(1, 1, 2), (1f32.to_bits(), 0x3380_0000, 1f32.to_bits())] {
        let mut state = [0x5555_aaaa; 266];
        state[2] = a;
        state[3] = b;
        scalar::evaluate_with_inputs(&body, &mut state, |_, _| unreachable!(), |_, _| 0);
        assert_eq!(state[6], expected);
        assert_eq!(&state[262..266], &[0x5555_aaaa; 4]);
    }
}

#[test]
fn swizzle_add_matches_recorded_expressions_and_register_writes() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let mut cases = 0;
    let mut masks = BTreeSet::new();
    let mut modifiers = BTreeSet::new();
    let mut sources = BTreeSet::new();
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        if record["input"]["encoding"] != "Fswzadd" {
            continue;
        }
        let id = record["input"]["id"].as_str().unwrap();
        let word = u64::from_str_radix(record["input"]["word"].as_str().unwrap(), 16).unwrap();
        let body = lower_instruction(identify(8, word)).unwrap();
        let predicate = record["fields"]["Pred"].as_u64().unwrap() as u8;
        let inverted = record["fields"]["PredInv"].as_bool().unwrap();
        let guard = match (predicate, inverted) {
            (7, false) => Guard::Always,
            (7, true) => Guard::Never,
            (index, inverted) => Guard::Predicate { index, inverted },
        };
        assert_eq!(body.guard, guard, "guard: {id}");
        masks.insert(((word >> 28) & 255, (word >> 47) & 1));
        sources.insert((
            (word >> 8) as u8,
            (word >> 20) as u8,
            (word >> 47) & 1,
            word as u8,
            (word >> 16) & 15,
        ));
        modifiers.insert((
            (word >> 39) & 3,
            (word >> 44) & 1,
            (word >> 38) & 1,
            word as u8,
            (word >> 16) & 15,
        ));
        let raw = record["operations"].as_array().unwrap();
        let mut next = recorded::next_local(raw.iter().cloned());
        let original = InstructionBody {
            address: 8,
            guard,
            warnings: Vec::new(),
            operations: raw
                .iter()
                .filter(|op| {
                    !matches!(
                        op["opcode"].as_str().unwrap(),
                        "MarkLabel" | "Return" | "BranchIfTrue" | "BranchIfFalse"
                    )
                })
                .flat_map(|op| recorded::operations(op, &mut next))
                .collect(),
        };
        assert_eq!(
            serde_json::to_value(&body.warnings).unwrap(),
            record["warnings"],
            "{id}"
        );
        if let Guard::Predicate { index, inverted } = body.guard {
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
        for lane in [0, 1, 2, 3, 31, 32, 127, 128] {
            for (a, b) in [
                (2f32.to_bits(), 3f32.to_bits()),
                (0, 0x8000_0000),
                (0x8000_0000, 0),
                (1, 0x8000_0001),
                (0x0080_0000, 0x0000_0001),
                (0x7f80_0000, 0x3f80_0000),
                (0xff80_0000, 0x7f80_0000),
                (0x7fc1_2345, 0x3f80_0000),
            ] {
                for guard in [0, u32::MAX] {
                    let mut native = [0x5555_aaaa; 266];
                    native[2] = a;
                    native[3] = b;
                    native[255] = guard;
                    let mut reference = native;
                    let read = |builtin, component| {
                        assert_eq!(builtin, rspirv::spirv::BuiltIn::SubgroupLocalInvocationId);
                        assert_eq!(component, 0);
                        lane
                    };
                    scalar::evaluate_with_inputs(&body, &mut native, |_, _| unreachable!(), read);
                    scalar::evaluate_with_inputs(
                        &original,
                        &mut reference,
                        |_, _| unreachable!(),
                        read,
                    );
                    assert_eq!(
                        native, reference,
                        "{id}, lane {lane}, a {a:x}, b {b:x}, guard {guard:x}"
                    );
                }
            }
        }
        cases += 1;
    }
    assert_eq!(cases, 864);
    assert_eq!(masks.len(), 512);
    for (a, b) in [(2, 3), (255, 3), (2, 255), (255, 255), (3, 2), (2, 2)] {
        for cc in 0..2 {
            for destination in [6, 255] {
                for guard in [0, 8, 7, 15] {
                    assert!(sources.contains(&(a, b, cc, destination, guard)));
                }
            }
        }
    }
    for round in 0..4 {
        for ftz in 0..2 {
            for ndv in 0..2 {
                for destination in [2, 3, 6, 255] {
                    for guard in [0, 8, 7, 15] {
                        assert!(modifiers.contains(&(round, ftz, ndv, destination, guard)));
                    }
                }
            }
        }
    }
    println!("Compared {cases} recorded swizzle-add expressions");
}
