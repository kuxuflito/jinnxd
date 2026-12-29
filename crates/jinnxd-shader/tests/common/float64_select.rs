use crate::{cfg, ir, ssa};

pub fn select_graph(condition: ir::Value, mut operations: Vec<ir::Operation>) -> ssa::SsaGraph {
    use cfg::{Block, ControlFlowGraph, Terminator};
    use ir::{Opcode, Operation, Value};
    let op = |opcode, destination, sources: &[Value]| Operation {
        opcode,
        destinations: Box::new([Value::Local(destination)]),
        sources: sources.into(),
    };
    operations.extend([
        op(
            Opcode::PackF64,
            0,
            &[Value::Constant(0), Value::Constant(0x3ff00000)],
        ),
        op(
            Opcode::PackF64,
            1,
            &[Value::Constant(0), Value::Constant(0x40000000)],
        ),
        op(
            Opcode::ConditionalSelect,
            2,
            &[condition, Value::Local(0), Value::Local(1)],
        ),
        op(Opcode::UnpackF64Low, 3, &[Value::Local(2)]),
        op(Opcode::UnpackF64High, 4, &[Value::Local(2)]),
        op(
            Opcode::ConditionalSelect,
            5,
            &[condition, Value::Constant(11), Value::Constant(22)],
        ),
    ]);
    operations.extend((0..3).map(|offset| Operation {
        opcode: Opcode::StoreStorage {
            binding: 0,
            volatility: ir::Volatility::Plain,
        },
        destinations: Box::new([]),
        sources: Box::new([Value::Constant(offset), Value::Local(3 + offset)]),
    }));
    ssa::SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations,
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    }
}

pub fn static_select_cases() -> Vec<(&'static str, ssa::SsaGraph, [u32; 3])> {
    use ir::{Opcode, Operation, Value};
    [
        ("P7", u32::MAX, 0, [0, 0x3ff00000, 11]),
        ("inverted P7", u32::MAX, 1, [0, 0x40000000, 22]),
        ("zero", 0, 0, [0, 0x40000000, 22]),
        ("one complemented", 1, 1, [0, 0x3ff00000, 11]),
        ("noncanonical two", 2, 0, [0, 0x3ff00000, 11]),
        ("noncanonical sign bit", 0x80000000, 1, [0, 0x3ff00000, 11]),
        ("long complement chain", 0, 40, [0, 0x40000000, 22]),
    ]
    .into_iter()
    .map(|(name, value, inversions, expected)| {
        let mut operations = vec![Operation {
            opcode: Opcode::Copy,
            destinations: Box::new([Value::Local(100)]),
            sources: Box::new([Value::Constant(value)]),
        }];
        for i in 0..inversions {
            operations.push(Operation {
                opcode: Opcode::BitwiseNot,
                destinations: Box::new([Value::Local(101 + i)]),
                sources: Box::new([Value::Local(100 + i)]),
            });
        }
        operations.push(Operation {
            opcode: Opcode::Copy,
            destinations: Box::new([Value::Local(200)]),
            sources: Box::new([Value::Local(100 + inversions)]),
        });
        (name, select_graph(Value::Local(200), operations), expected)
    })
    .collect()
}
