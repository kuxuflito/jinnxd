use crate::ir::{Guard, InstructionBody, Opcode, Register, Value};
use std::collections::BTreeMap;

const UNDEFINED_SHUFFLE: u64 = u64::MAX;

fn shuffle_results(
    mode: crate::ir::ShuffleMode,
    subgroup_size: u32,
    sources: &[Vec<u64>],
    active: &[bool],
) -> Vec<Vec<u64>> {
    use crate::ir::ShuffleMode;
    let mut words = Vec::new();
    let mut predicates = Vec::new();
    for (physical_lane, &enabled) in active.iter().enumerate() {
        let lane = if subgroup_size <= 32 {
            physical_lane as u32
        } else {
            physical_lane as u32 & 31
        };
        let index = sources[1][physical_lane] as u32;
        let mask = sources[2][physical_lane] as u32;
        let segment = (mask >> 8) & 31;
        let minimum = lane & segment;
        let maximum = ((mask & 31) & !segment) | minimum;
        let source = match mode {
            ShuffleMode::Index => (index & !segment) | minimum,
            ShuffleMode::Up => lane.wrapping_sub(index),
            ShuffleMode::Down => lane.wrapping_add(index),
            ShuffleMode::Xor => lane ^ index,
        };
        let valid = if mode == ShuffleMode::Up {
            source as i32 >= minimum as i32
        } else {
            source <= maximum
        };
        let physical = if subgroup_size <= 32 {
            source
        } else {
            source | (physical_lane as u32 & 0x60)
        } as usize;
        words.push(if !enabled {
            0
        } else if !valid {
            sources[0][physical_lane]
        } else if physical < active.len() && active[physical] {
            sources[0][physical]
        } else {
            UNDEFINED_SHUFFLE
        });
        predicates.push(u64::from(if valid { u32::MAX } else { 0 }));
    }
    vec![words, predicates]
}
fn operation_results(opcode: Opcode, sources: &[Vec<u64>], active: &[bool]) -> Vec<Vec<u64>> {
    match opcode {
        Opcode::WarpShuffle {
            mode,
            subgroup_size,
        } => shuffle_results(mode, subgroup_size, sources, active),
        Opcode::ShuffleXor { subgroup_size } => vec![
            shuffle_results(crate::ir::ShuffleMode::Xor, subgroup_size, sources, active).remove(0),
        ],
        _ => vec![results(opcode, sources, active)],
    }
}

fn results(opcode: Opcode, sources: &[Vec<u64>], active: &[bool]) -> Vec<u64> {
    let boolean = |value| u64::from(if value { u32::MAX } else { 0 });
    match opcode {
        Opcode::Shuffle => active
            .iter()
            .enumerate()
            .map(|(lane, &enabled)| {
                let source = sources[1][lane] as usize;
                if enabled && source < active.len() && active[source] {
                    sources[0][source]
                } else {
                    UNDEFINED_SHUFFLE
                }
            })
            .collect(),
        Opcode::SwizzleAdd => active
            .iter()
            .enumerate()
            .map(|(lane, &enabled)| {
                if enabled {
                    let inputs = sources
                        .iter()
                        .map(|source| source[lane])
                        .collect::<Vec<_>>();
                    if inputs.contains(&UNDEFINED_SHUFFLE) {
                        UNDEFINED_SHUFFLE
                    } else {
                        u64::from(super::scalar::swizzle_add(&inputs, lane as u32))
                    }
                } else {
                    0
                }
            })
            .collect(),
        Opcode::Ballot { component } => {
            for (&enabled, &value) in active.iter().zip(&sources[0]) {
                if enabled {
                    assert_ne!(value, UNDEFINED_SHUFFLE, "undefined subgroup predicate");
                }
            }
            let mut word = 0u32;
            for bit in 0..32 {
                let lane = usize::from(component) * 32 + bit;
                if lane < active.len() && active[lane] && sources[0][lane] != 0 {
                    word |= 1 << bit;
                }
            }
            vec![u64::from(word); active.len()]
        }
        Opcode::VoteAll | Opcode::VoteAny | Opcode::VoteAllEqual => {
            for (&enabled, &value) in active.iter().zip(&sources[0]) {
                if enabled {
                    assert_ne!(value, UNDEFINED_SHUFFLE, "undefined subgroup predicate");
                }
            }
            let votes: Vec<_> = active
                .iter()
                .zip(&sources[0])
                .filter_map(|(&active, &value)| active.then_some(value != 0))
                .collect();
            let all = votes.iter().all(|&value| value);
            let any = votes.iter().any(|&value| value);
            let value = match opcode {
                Opcode::VoteAll => all,
                Opcode::VoteAny => any,
                _ => all || !any,
            };
            vec![boolean(value); active.len()]
        }
        Opcode::LoadInput {
            builtin: rspirv::spirv::BuiltIn::SubgroupLocalInvocationId,
            component: 0,
        } => (0..active.len()).map(|lane| lane as u64).collect(),
        Opcode::LoadInput { .. } => panic!("uncaptured wave input {opcode:?}"),
        _ => active
            .iter()
            .enumerate()
            .map(|(lane, &active)| {
                if active {
                    let inputs: Vec<_> = sources.iter().map(|source| source[lane]).collect();
                    if opcode == Opcode::ConditionalSelect {
                        assert_ne!(
                            inputs[0], UNDEFINED_SHUFFLE,
                            "undefined subgroup selection predicate"
                        );
                    }
                    if !matches!(opcode, Opcode::Copy | Opcode::ConditionalSelect)
                        && inputs.contains(&UNDEFINED_SHUFFLE)
                    {
                        UNDEFINED_SHUFFLE
                    } else {
                        super::scalar::apply_bits(opcode, &inputs)
                    }
                } else {
                    0
                }
            })
            .collect(),
    }
}

pub fn evaluate(body: &InstructionBody, registers: &mut [[u32; 266]]) {
    let active: Vec<_> = registers
        .iter()
        .map(|state| match body.guard {
            Guard::Always => true,
            Guard::Never => false,
            Guard::Predicate { index, inverted } => {
                (state[255 + usize::from(index)] != 0) != inverted
            }
        })
        .collect();
    let mut locals = BTreeMap::<u32, Vec<u64>>::new();
    for operation in &body.operations {
        let sources: Vec<_> = operation
            .sources
            .iter()
            .map(|&value| {
                registers
                    .iter()
                    .enumerate()
                    .map(|(lane, state)| match value {
                        Value::Constant(value) => u64::from(value),
                        Value::Register(Register::Gpr(index)) => {
                            u64::from(state[usize::from(index)])
                        }
                        Value::Register(Register::Predicate(index)) => {
                            u64::from(state[255 + usize::from(index)])
                        }
                        Value::Register(Register::Flag(index)) => {
                            u64::from(state[262 + usize::from(index)])
                        }
                        Value::Local(index) => locals[&index][lane],
                        other => panic!("uncaptured wave value {other:?}"),
                    })
                    .collect()
            })
            .collect();
        let outputs = operation_results(operation.opcode, &sources, &active);
        assert_eq!(operation.destinations.len(), outputs.len());
        for (&destination, values) in operation.destinations.iter().zip(outputs) {
            match destination {
                Value::Local(index) => {
                    locals.insert(index, values);
                }
                Value::Constant(_) => {}
                destination => {
                    let index = match destination {
                        Value::Register(Register::Gpr(index)) => usize::from(index),
                        Value::Register(Register::Predicate(index)) => 255 + usize::from(index),
                        Value::Register(Register::Flag(index)) => 262 + usize::from(index),
                        other => panic!("unexpected wave destination {other:?}"),
                    };
                    for ((state, value), &active) in registers.iter_mut().zip(values).zip(&active) {
                        if active {
                            assert_ne!(
                                value, UNDEFINED_SHUFFLE,
                                "undefined shuffle source became observable"
                            );
                            state[index] = value as u32;
                        }
                    }
                }
            }
        }
    }
}

// Function fixtures execute uniform control flow; divergent scheduling is not modeled.
pub fn execute_functions(
    graphs: &[crate::ssa::SsaGraph],
    counts: &[(usize, usize)],
    subgroup_size: usize,
) -> Vec<Vec<u64>> {
    let outputs = run(graphs, counts, 0, &[], subgroup_size);
    assert!(
        outputs
            .iter()
            .flatten()
            .all(|&value| value != UNDEFINED_SHUFFLE),
        "undefined shuffle source became observable"
    );
    outputs
}

fn run(
    graphs: &[crate::ssa::SsaGraph],
    counts: &[(usize, usize)],
    function: usize,
    arguments: &[Vec<u64>],
    subgroup_size: usize,
) -> Vec<Vec<u64>> {
    use crate::cfg::Terminator;
    let graph = &graphs[function];
    let (inputs, output_count) = counts[function];
    assert_eq!(arguments.len(), inputs);
    let mut outputs = vec![vec![0; subgroup_size]; inputs + output_count];
    let mut locals = BTreeMap::<u32, Vec<u64>>::new();
    let active = vec![true; subgroup_size];
    let read = |locals: &BTreeMap<u32, Vec<u64>>, value| match value {
        Value::Constant(value) => vec![u64::from(value); subgroup_size],
        Value::Argument(index) => arguments[usize::from(index)].clone(),
        Value::Undefined => vec![0; subgroup_size],
        Value::Local(index) => locals[&index].clone(),
        other => panic!("uncaptured wave program input {other:?}"),
    };
    let (mut current, mut previous) = (0, None);
    for _ in 0..1000 {
        let incoming: Vec<_> = graph.phis[current]
            .iter()
            .map(|phi| {
                let value = phi
                    .incoming
                    .iter()
                    .find(|(block, _)| Some(*block) == previous)
                    .unwrap()
                    .1;
                (phi.destination, read(&locals, value))
            })
            .collect();
        locals.extend(incoming);
        let block = &graph.graph.blocks[current];
        for operation in &block.operations {
            if operation.opcode == Opcode::Comment {
                continue;
            }
            let sources: Vec<_> = operation
                .sources
                .iter()
                .map(|&value| read(&locals, value))
                .collect();
            let values = if let Opcode::Call(index) = operation.opcode {
                let index = index as usize;
                run(graphs, counts, index, &sources, subgroup_size)[counts[index].0..].to_vec()
            } else {
                operation_results(operation.opcode, &sources, &active)
            };
            assert_eq!(values.len(), operation.destinations.len());
            for (&destination, values) in operation.destinations.iter().zip(values) {
                match destination {
                    Value::Local(index) => {
                        locals.insert(index, values);
                    }
                    Value::Argument(index) => outputs[usize::from(index)] = values,
                    other => panic!("unresolved wave program destination {other:?}"),
                }
            }
        }
        let next = match block.terminator {
            Terminator::Jump(next) => next,
            Terminator::Branch {
                condition,
                when_true,
                when_false,
            } => {
                let values = read(&locals, condition);
                assert!(
                    values.iter().all(|&value| value != UNDEFINED_SHUFFLE),
                    "undefined subgroup control predicate"
                );
                let enabled = values[0] != 0;
                assert!(
                    values.iter().all(|&value| (value != 0) == enabled),
                    "divergent function fixture requires a captured scheduler"
                );
                if enabled { when_true } else { when_false }
            }
            Terminator::Return => return outputs,
            Terminator::ReturnValue(value) => return vec![read(&locals, value)],
            Terminator::Discard => panic!("unexpected wave program discard"),
        };
        previous = Some(current);
        current = next;
    }
    panic!("finite wave reference program did not return")
}
