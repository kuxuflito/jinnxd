use super::lower_instruction;
use crate::Stage;
use crate::tests::common::system_capture as capture;
use crate::tests::common::wave;

use crate::{InputTopology, maxwell::*};

fn encoded(mode: u64, index: u64, mask: u64) -> u64 {
    (0x3bc4 << 50)
        | 6
        | (2 << 8)
        | (7 << 16)
        | (index << 20)
        | (1 << 28)
        | (1 << 29)
        | (mode << 30)
        | (mask << 34)
}

#[test]
fn shuffle_modes_keep_word_bits_and_return_boundary_validity() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    for subgroup in [32, 64, 128, 256] {
        let host = capture::host(subgroup);
        for mode in 0..4 {
            let body = lower_instruction_with_context(
                identify(8, encoded(mode, 1, 31)),
                &crate::tests::common::context::instruction_context(&stage, &host),
            )
            .unwrap();
            let mut states = vec![[0x5555_aaaa; 266]; subgroup as usize];
            for (lane, state) in states.iter_mut().enumerate() {
                state[2] = 0x8000_0000 | lane as u32;
            }
            let original = states.clone();
            wave::evaluate(&body, &mut states);
            for (lane, state) in states.iter().enumerate() {
                let logical = lane as u32 & 31;
                let source = match mode {
                    0 => 1,
                    1 => logical.wrapping_sub(1),
                    2 => logical + 1,
                    _ => logical ^ 1,
                };
                let valid = if mode == 1 {
                    source as i32 >= 0
                } else {
                    source <= 31
                };
                let physical = if subgroup <= 32 {
                    source
                } else {
                    (lane as u32 & 0x60) | source
                };
                let mut expected = original[lane];
                expected[6] = if valid {
                    original[physical as usize][2]
                } else {
                    original[lane][2]
                };
                expected[255] = if valid { u32::MAX } else { 0 };
                assert_eq!(
                    *state, expected,
                    "subgroup {subgroup}, mode {mode}, lane {lane}"
                );
            }
        }
    }
}

#[test]
fn shuffle_inputs_keep_aliases_guards_and_segment_boundaries() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(64);
    for destination in [2, 3, 4, 6, 255] {
        for predicate in [1, 7] {
            let word = (0x3bc4 << 50)
                | destination
                | (2 << 8)
                | (1 << 16)
                | (3 << 20)
                | (3 << 30)
                | (4 << 39)
                | (predicate << 48);
            let body = lower_instruction_with_context(
                identify(8, word),
                &crate::tests::common::context::instruction_context(&stage, &host),
            )
            .unwrap();
            let mut states = vec![[0x5555_aaaa; 266]; 64];
            for (lane, state) in states.iter_mut().enumerate() {
                state[2] = 0x7fc0_0000 | lane as u32;
                state[3] = 1;
                state[4] = 0x101f;
                state[256] = if lane % 32 < 16 { u32::MAX } else { 0 };
            }
            let original = states.clone();
            wave::evaluate(&body, &mut states);
            for (lane, state) in states.iter().enumerate() {
                let mut expected = original[lane];
                if lane % 32 < 16 {
                    if destination != 255 {
                        expected[destination as usize] = original[lane ^ 1][2];
                    }
                    if predicate != 7 {
                        expected[255 + predicate as usize] = u32::MAX;
                    }
                }
                assert_eq!(
                    *state, expected,
                    "destination {destination}, predicate {predicate}, lane {lane}"
                );
            }
        }
    }
}

#[test]
fn shuffle_up_wraps_signed_validity_and_discards_unused_words() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    for index in [0, 31, 32, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX] {
        let word = (0x3bc4 << 50)
            | 255
            | (2 << 8)
            | (7 << 16)
            | (3 << 20)
            | (1 << 29)
            | (1 << 30)
            | (31 << 34);
        let body = lower_instruction_with_context(
            identify(8, word),
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let mut states = vec![[0x5555_aaaa; 266]; 32];
        for state in &mut states {
            state[3] = index;
        }
        let original = states.clone();
        wave::evaluate(&body, &mut states);
        for (lane, state) in states.iter().enumerate() {
            let mut expected = original[lane];
            expected[255] = if ((lane as u32).wrapping_sub(index) as i32) >= 0 {
                u32::MAX
            } else {
                0
            };
            assert_eq!(*state, expected, "index {index:x}, lane {lane}");
        }
    }
}

#[test]
#[should_panic(expected = "undefined shuffle source became observable")]
fn inactive_shuffle_sources_require_capture() {
    let stage = capture::stage(Stage::Compute, InputTopology::Points, &[]);
    let host = capture::host(32);
    let word = (encoded(0, 1, 31) & !(7 << 16)) | (1 << 16);
    let body = lower_instruction_with_context(
        identify(8, word),
        &crate::tests::common::context::instruction_context(&stage, &host),
    )
    .unwrap();
    let mut states = vec![[0; 266]; 32];
    states[0][256] = u32::MAX;
    wave::evaluate(&body, &mut states);
}

#[test]
fn live_shuffle_requires_host_capture_and_inverted_pt_skips_it() {
    let word = encoded(0, 1, 31);
    assert_eq!(
        lower_instruction(identify(8, word)),
        Err(LoweringError {
            address: 8,
            encoding: Encoding::Shfl
        })
    );
    let body = lower_instruction(identify(8, word | (1 << 19))).unwrap();
    assert_eq!(body.guard, crate::ir::Guard::Never);
    assert!(body.operations.is_empty());
}

fn undefined_shuffle() -> crate::ir::Operation {
    use crate::ir::{Opcode, Operation, Value};
    Operation {
        opcode: Opcode::Shuffle,
        destinations: Box::new([Value::Local(0)]),
        sources: Box::new([Value::Constant(7), Value::Constant(32)]),
    }
}

#[test]
fn undefined_shuffle_predicates_cannot_choose_a_value_or_vote() {
    use crate::ir::{Guard, InstructionBody, Opcode, Operation, Value};
    for opcode in [
        Opcode::ConditionalSelect,
        Opcode::VoteAll,
        Opcode::VoteAny,
        Opcode::VoteAllEqual,
        Opcode::Ballot { component: 0 },
        Opcode::Ballot { component: 1 },
        Opcode::Ballot { component: 3 },
    ] {
        let sources: Box<[Value]> = if opcode == Opcode::ConditionalSelect {
            Box::new([Value::Local(0), Value::Constant(11), Value::Constant(22)])
        } else {
            Box::new([Value::Local(0)])
        };
        let body = InstructionBody {
            address: 8,
            guard: Guard::Always,
            warnings: Vec::new(),
            operations: vec![
                undefined_shuffle(),
                Operation {
                    opcode,
                    destinations: Box::new([Value::gpr(6)]),
                    sources,
                },
            ],
        };
        let error =
            std::panic::catch_unwind(|| wave::evaluate(&body, &mut [[0; 266]; 32])).unwrap_err();
        let message = error
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| error.downcast_ref::<&str>().copied())
            .unwrap();
        assert!(
            message.contains("undefined subgroup"),
            "{opcode:?}: {message}"
        );
    }
}

#[test]
fn undefined_shuffle_data_in_an_unselected_arm_is_discarded() {
    use crate::ir::{Guard, InstructionBody, Opcode, Operation, Value};
    for condition in [0, u32::MAX] {
        let data = if condition == 0 {
            [Value::Local(0), Value::Constant(22)]
        } else {
            [Value::Constant(11), Value::Local(0)]
        };
        let body = InstructionBody {
            address: 8,
            guard: Guard::Always,
            warnings: Vec::new(),
            operations: vec![
                undefined_shuffle(),
                Operation {
                    opcode: Opcode::ConditionalSelect,
                    destinations: Box::new([Value::gpr(6)]),
                    sources: Box::new([Value::Constant(condition), data[0], data[1]]),
                },
            ],
        };
        let mut states = [[0; 266]; 32];
        wave::evaluate(&body, &mut states);
        for state in states {
            assert_eq!(state[6], if condition == 0 { 22 } else { 11 });
        }
    }
}

#[test]
#[should_panic(expected = "undefined subgroup control predicate")]
fn undefined_shuffle_words_cannot_choose_a_control_flow_edge() {
    use crate::{
        cfg::{Block, ControlFlowGraph, Terminator},
        ir::{Opcode, Operation, Value},
        ssa::SsaGraph,
    };
    let result = |word| Block {
        operations: vec![Operation {
            opcode: Opcode::Copy,
            destinations: Box::new([Value::Argument(0)]),
            sources: Box::new([Value::Constant(word)]),
        }],
        terminator: Terminator::Return,
    };
    let graph = SsaGraph {
        phis: vec![Vec::new(); 3],
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![undefined_shuffle()],
                    terminator: Terminator::Branch {
                        condition: Value::Local(0),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                result(11),
                result(22),
            ],
        },
    };
    wave::execute_functions(&[graph], &[(0, 1)], 32);
}
