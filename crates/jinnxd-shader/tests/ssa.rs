use crate::{
    cfg::{Block, ControlFlowGraph, GraphError, Terminator, dominance},
    ir::{Opcode, Operation, Register, Value},
    ssa::{SsaGraph, rename},
};
use std::collections::BTreeMap;

fn operation(opcode: Opcode, destination: Value, sources: &[Value]) -> Operation {
    Operation {
        opcode,
        destinations: Box::new([destination]),
        sources: sources.into(),
    }
}

fn evaluate(graph: &SsaGraph, arguments: &[u32]) -> u32 {
    let mut locals = BTreeMap::<u32, u32>::new();
    let read = |locals: &BTreeMap<u32, u32>, value| match value {
        Value::Undefined => 0,
        Value::Argument(index) => arguments[usize::from(index)],
        Value::Constant(value) => value,
        Value::Local(index) => locals[&index],
        other => panic!("unresolved SSA operand {other:?}"),
    };
    let (mut current, mut previous) = (0, None);
    for _ in 0..100 {
        let selected: Vec<_> = graph.phis[current]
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
        for (destination, value) in selected {
            locals.insert(destination, value);
        }
        let block = &graph.graph.blocks[current];
        for op in &block.operations {
            if op.opcode == Opcode::Comment {
                continue;
            }
            let a = read(&locals, op.sources[0]);
            let value = match op.opcode {
                Opcode::Copy => a,
                Opcode::Add => a.wrapping_add(read(&locals, op.sources[1])),
                Opcode::CompareLessU32 => {
                    if a < read(&locals, op.sources[1]) {
                        u32::MAX
                    } else {
                        0
                    }
                }
                other => panic!("unexpected test operation {other:?}"),
            };
            let Value::Local(index) = op.destinations[0] else {
                panic!("SSA destination")
            };
            locals.insert(index, value);
        }
        let next = match block.terminator {
            Terminator::Jump(next) => next,
            Terminator::Branch {
                condition,
                when_true,
                when_false,
            } => {
                if read(&locals, condition) != 0 {
                    when_true
                } else {
                    when_false
                }
            }
            Terminator::Return => {
                return read(&locals, block.operations.last().unwrap().destinations[0]);
            }
            Terminator::ReturnValue(value) => return read(&locals, value),
            Terminator::Discard => panic!("test discarded"),
        };
        previous = Some(current);
        current = next;
    }
    panic!("test loop did not terminate")
}

#[test]
fn diamond_phi_selects_the_value_from_the_executed_edge() {
    let graph = ControlFlowGraph {
        blocks: vec![
            Block {
                operations: vec![],
                terminator: Terminator::Branch {
                    condition: Value::Argument(0),
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: vec![operation(
                    Opcode::Copy,
                    Value::gpr(1),
                    &[Value::Constant(11)],
                )],
                terminator: Terminator::Jump(3),
            },
            Block {
                operations: vec![operation(
                    Opcode::Copy,
                    Value::gpr(1),
                    &[Value::Constant(22)],
                )],
                terminator: Terminator::Jump(3),
            },
            Block {
                operations: vec![operation(
                    Opcode::Add,
                    Value::gpr(2),
                    &[Value::gpr(1), Value::gpr(1)],
                )],
                terminator: Terminator::Return,
            },
        ],
    };
    let order = graph.order().unwrap();
    let dominance = dominance(&order);
    assert_eq!(dominance.immediate, [0, 0, 0, 0]);
    assert_eq!(
        dominance.frontiers[1].iter().copied().collect::<Vec<_>>(),
        [3]
    );
    let ssa = rename(graph, &BTreeMap::new()).unwrap();
    assert_eq!(ssa.phis[3].len(), 1);
    assert_eq!(evaluate(&ssa, &[1]), 22);
    assert_eq!(evaluate(&ssa, &[0]), 44);
}

#[test]
fn loop_phi_reads_backedge_before_definitions() {
    let graph = ControlFlowGraph {
        blocks: vec![
            Block {
                operations: vec![operation(
                    Opcode::Copy,
                    Value::gpr(0),
                    &[Value::Constant(0)],
                )],
                terminator: Terminator::Jump(1),
            },
            Block {
                operations: vec![
                    operation(
                        Opcode::Add,
                        Value::gpr(0),
                        &[Value::gpr(0), Value::Constant(1)],
                    ),
                    operation(
                        Opcode::CompareLessU32,
                        Value::Local(0),
                        &[Value::gpr(0), Value::Constant(3)],
                    ),
                ],
                terminator: Terminator::Branch {
                    condition: Value::Local(0),
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: vec![operation(Opcode::Copy, Value::gpr(1), &[Value::gpr(0)])],
                terminator: Terminator::Return,
            },
        ],
    };
    let ssa = rename(graph, &BTreeMap::new()).unwrap();
    assert_eq!(ssa.phis[1].len(), 1);
    assert_eq!(
        ssa.phis[1][0]
            .incoming
            .iter()
            .map(|(block, _)| *block)
            .collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(evaluate(&ssa, &[]), 3);
}

#[test]
fn entry_arguments_keep_flags_and_missing_values_undefined() {
    let graph = ControlFlowGraph {
        blocks: vec![Block {
            operations: vec![operation(
                Opcode::Add,
                Value::gpr(0),
                &[Value::Register(Register::Flag(2)), Value::gpr(17)],
            )],
            terminator: Terminator::Return,
        }],
    };
    let arguments = BTreeMap::from([(Register::Flag(2), Value::Argument(0))]);
    let ssa = rename(graph, &arguments).unwrap();
    assert_eq!(
        ssa.graph.blocks[0].operations[0].sources.as_ref(),
        [Value::Argument(0), Value::Undefined]
    );
    assert_eq!(evaluate(&ssa, &[u32::MAX]), u32::MAX);
}

#[test]
fn invalid_graphs_fail_before_register_renaming() {
    let empty = ControlFlowGraph { blocks: vec![] };
    assert_eq!(rename(empty, &BTreeMap::new()), Err(GraphError::Empty));
    let missing = ControlFlowGraph {
        blocks: vec![Block {
            operations: vec![],
            terminator: Terminator::Jump(1),
        }],
    };
    assert_eq!(
        rename(missing, &BTreeMap::new()),
        Err(GraphError::MissingTarget {
            block: 0,
            target: 1,
        })
    );
    let unreachable = ControlFlowGraph {
        blocks: vec![
            Block {
                operations: vec![],
                terminator: Terminator::Return,
            },
            Block {
                operations: vec![],
                terminator: Terminator::Jump(1),
            },
        ],
    };
    assert_eq!(
        rename(unreachable, &BTreeMap::new()),
        Err(GraphError::Unreachable(1))
    );
}

#[test]
fn entry_phis_need_invocation_edge_and_disjoint_arguments() {
    let graph = ControlFlowGraph {
        blocks: vec![
            Block {
                operations: vec![operation(Opcode::Copy, Value::gpr(1), &[Value::gpr(0)])],
                terminator: Terminator::Branch {
                    condition: Value::Argument(0),
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: vec![operation(
                    Opcode::Copy,
                    Value::gpr(0),
                    &[Value::Constant(1)],
                )],
                terminator: Terminator::Jump(0),
            },
            Block {
                operations: vec![operation(
                    Opcode::Copy,
                    Value::gpr(0),
                    &[Value::Constant(2)],
                )],
                terminator: Terminator::Jump(0),
            },
        ],
    };
    assert_eq!(rename(graph, &BTreeMap::new()), Err(GraphError::EntryPhi));
    let graph = ControlFlowGraph {
        blocks: vec![Block {
            operations: vec![operation(Opcode::Copy, Value::gpr(1), &[Value::gpr(0)])],
            terminator: Terminator::Return,
        }],
    };
    for value in [Value::Local(0), Value::gpr(17)] {
        assert_eq!(
            rename(graph.clone(), &BTreeMap::from([(Register::Gpr(0), value)])),
            Err(GraphError::InvalidArgument(Register::Gpr(0)))
        );
    }
}
