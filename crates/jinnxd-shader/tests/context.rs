use crate::tests::common::program;

use crate::{
    cfg::{Block, ControlFlowGraph, Terminator},
    context::{load_store_context, register_context},
    ir::{Opcode, Operation, Register, Value},
    ssa::rename,
};
use std::collections::BTreeMap;

fn copy(register: Register, source: Value) -> Operation {
    Operation {
        opcode: Opcode::Copy,
        destinations: Box::new([Value::Register(register)]),
        sources: Box::new([source]),
    }
}

#[test]
fn conditional_outputs_preserve_caller_words() {
    let mut graph = ControlFlowGraph {
        blocks: vec![
            Block {
                operations: vec![],
                terminator: Terminator::Branch {
                    condition: Value::predicate(0),
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: vec![copy(Register::Gpr(17), Value::Constant(99))],
                terminator: Terminator::Return,
            },
            Block {
                operations: vec![],
                terminator: Terminator::Return,
            },
        ],
    };
    let registers = register_context(&graph).unwrap();
    assert_eq!(
        registers.inputs,
        [Register::Gpr(17), Register::Predicate(0)]
    );
    assert_eq!(registers.outputs, [Register::Gpr(17)]);
    load_store_context(&mut graph, &registers).unwrap();
    let ssa = rename(graph, &BTreeMap::new()).unwrap();
    assert_eq!(program::execute(&ssa, &[31, 0], 3)[2], 31);
    assert_eq!(program::execute(&ssa, &[31, u32::MAX], 3)[2], 99);
}

#[test]
fn function_arguments_preserve_kind_order_and_write_timing() {
    let mut graph = ControlFlowGraph {
        blocks: vec![Block {
            operations: vec![
                copy(Register::Gpr(4), Value::gpr(254)),
                copy(Register::Gpr(254), Value::Constant(7)),
                copy(Register::Predicate(6), Value::Register(Register::Flag(2))),
            ],
            terminator: Terminator::Return,
        }],
    };
    let registers = register_context(&graph).unwrap();
    assert_eq!(registers.inputs, [Register::Gpr(254), Register::Flag(2)]);
    assert_eq!(
        registers.outputs,
        [Register::Gpr(4), Register::Gpr(254), Register::Predicate(6)]
    );
    load_store_context(&mut graph, &registers).unwrap();
    let ssa = rename(graph, &BTreeMap::new()).unwrap();
    assert_eq!(
        program::execute(&ssa, &[42, u32::MAX], 5)[2..],
        [42, 7, u32::MAX]
    );
}

#[test]
fn functions_without_returns_do_not_publish_output_arguments() {
    let graph = ControlFlowGraph {
        blocks: vec![
            Block {
                operations: vec![copy(Register::Gpr(1), Value::Constant(42))],
                terminator: Terminator::Jump(1),
            },
            Block {
                operations: vec![],
                terminator: Terminator::Jump(1),
            },
        ],
    };
    let registers = register_context(&graph).unwrap();
    assert_eq!(registers.inputs, [Register::Gpr(1)]);
    assert!(registers.outputs.is_empty());
}
