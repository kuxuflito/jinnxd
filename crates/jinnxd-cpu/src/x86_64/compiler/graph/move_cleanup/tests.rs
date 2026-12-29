use super::*;
use crate::x86_64::compiler::graph::ir::{BasicBlock, Node};
use regalloc2::{Inst, InstRange, Operand, PRegSet, VReg};

fn copy(from: Place, to: Place) -> Allocated {
    Allocated::Move { from, to }
}

fn jump() -> Allocated {
    Allocated::Node {
        operation: Operation::Jump,
        places: Vec::new(),
    }
}

fn graph(blocks: &[Vec<Allocated>], successors: &[Vec<usize>]) -> Ir {
    let mut nodes = Vec::new();
    let mut source = Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        let start = nodes.len();
        for item in block {
            if let Allocated::Node { operation, .. } = item {
                nodes.push(Node {
                    operation: operation.clone(),
                    operands: Vec::new(),
                    clobbers: PRegSet::empty(),
                });
            }
        }
        source.push(BasicBlock {
            range: InstRange::new(Inst::new(start), Inst::new(nodes.len())),
            params: Vec::new(),
            arguments: Vec::new(),
            successors: successors[index].iter().copied().map(Block::new).collect(),
            predecessors: successors
                .iter()
                .enumerate()
                .filter_map(|(from, edges)| edges.contains(&index).then_some(Block::new(from)))
                .collect(),
        });
    }
    Ir {
        entry: 0x1000,
        nodes,
        blocks: source,
        split_edges: Vec::new(),
        homes: Vec::new(),
        mutable_homes: None,
        locals: None,
        values: 0,
        events: Vec::new(),
        targets: Vec::new(),
        linked: true,
        bounded: false,
        polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
        call_flags: Default::default(),
        native_memory: None,
    }
}

#[test]
fn loop_backedge_rejects_fill_but_keeps_unmodified_spill() {
    use Place::{Register as R, Stack as S};
    let mut blocks = vec![
        vec![copy(R(0), S(0)), copy(R(3), S(1)), jump()],
        vec![copy(S(0), R(0)), copy(S(1), R(3)), jump()],
        vec![copy(R(2), S(0)), jump()],
    ];
    let ir = graph(&blocks, &[vec![1], vec![2], vec![1]]);
    run(&ir, &mut blocks);
    assert!(matches!(
        blocks[1].as_slice(),
        [
            Allocated::Move {
                from: S(0),
                to: R(0),
            },
            Allocated::Node { .. }
        ]
    ));
    assert_eq!(blocks[0].len(), 3);
    assert_eq!(blocks[2].len(), 2);
}

#[test]
fn overlap_narrow_defs_and_clobbers_invalidate_fills() {
    use crate::{a64::Width, x86_64::compiler::ir::Operation as Scalar};
    use Place::{Register as R, Stack as S, VectorRegister as V, VectorStack as VS};
    let mut blocks = vec![vec![
        copy(V(0), VS(0)),
        copy(R(3), S(1)),
        copy(VS(0), V(0)),
        copy(R(0), S(2)),
        copy(R(2), S(3)),
        Allocated::Node {
            operation: Operation::Scalar(Scalar::Divide {
                width: Width::W32,
                signed: false,
            }),
            places: vec![R(0), R(1), R(0)],
        },
        copy(S(2), R(0)),
        copy(S(3), R(2)),
        copy(S(3), R(2)),
        jump(),
    ]];
    let mut ir = graph(&blocks, &[vec![]]);
    let value = VReg::new(0, RegClass::Int);
    ir.nodes[0].operands = vec![
        Operand::reg_use(value),
        Operand::reg_use(value),
        Operand::reg_def(value),
    ];
    ir.nodes[0].clobbers = [PReg::new(2, RegClass::Int)].into_iter().collect();
    run(&ir, &mut blocks);
    // The scalar store replaced the upper half of the vector slot. The divide
    // writes EAX and RDX; both full-width restores must survive. Only the last
    // duplicate restore is redundant.
    assert_eq!(blocks[0].len(), 9);
    assert!(matches!(
        blocks[0][2],
        Allocated::Move {
            from: VS(0),
            to: V(0)
        }
    ));
    assert!(matches!(
        blocks[0][6],
        Allocated::Move {
            from: S(2),
            to: R(0)
        }
    ));
    assert!(matches!(
        blocks[0][7],
        Allocated::Move {
            from: S(3),
            to: R(2)
        }
    ));
}

#[test]
fn pruning_redirects_routes_and_retains_guest_jump_blocks() {
    let successors = vec![vec![1, 2], vec![3], vec![3], vec![]];
    let blocks = vec![
        vec![Allocated::Node {
            operation: Operation::Transfer {
                targets: vec![(0x1010, Block::new(1)), (0x1020, Block::new(2))],
            },
            places: Vec::new(),
        }],
        vec![jump()],
        vec![jump()],
        vec![jump()],
    ];
    let mut ir = graph(&blocks, &successors);
    ir.split_edges = vec![Block::new(1)];
    let edges = empty_edges(&ir, &blocks);
    assert_eq!(edges, [(1, 3)]);
    let mut plan = Plan {
        entry: 0x1000,
        bindings: None,
        frame: 0,
        layout: super::super::frame::Frame::Helper,
        native_memory: None,
        checked_memory: false,
        accesses: Vec::new(),
        successors,
        blocks,
        targets: Vec::new(),
        linked: true,
        bounded: false,
        polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
        call_flags: Default::default(),
        context_homes: true,
        static_limit: 0,
        epilogues: Vec::new(),
    };
    prune_edges(&mut plan, &edges);
    assert_eq!(plan.blocks.len(), 3);
    assert_eq!(plan.successors, [vec![2, 1], vec![2], vec![]]);
    let Allocated::Node {
        operation: Operation::Transfer { targets },
        ..
    } = &plan.blocks[0][0]
    else {
        panic!("routed terminator retained")
    };
    assert_eq!(targets, &[(0x1010, Block::new(2)), (0x1020, Block::new(1))]);
}
