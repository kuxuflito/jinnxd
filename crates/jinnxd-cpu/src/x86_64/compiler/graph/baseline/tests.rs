use super::super::{CompiledGraph, ir::BasicBlock};
use super::*;
use crate::{
    guest::{ExecutionMode, GuestState, SemanticOptions},
    x86_64::{Abi, compiler::Optimization},
};
use regalloc2::{Block, RegClass};

#[test]
fn helper_written_read_only_home_reloads_across_guest_blocks() {
    // MOV V3.16B,V0.16B; B; FADD S0,S1,S2; B; MOV V4.16B,V0.16B; BRK.
    // V0 is read in two blocks but only the helper writes it. Its named
    // local must become invalid across the helper's outgoing edge.
    let words = [
        0x4ea01c03u32,
        0x14000001,
        0x1e222820,
        0x14000001,
        0x4ea01c04,
        0xd4200000,
    ];
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let descending = [
        words[4], words[5], words[2], 0x17fffffd, words[0], 0x17fffffd,
    ];
    let descending_bytes: Vec<_> = descending
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    for (entry, bytes) in [(0x1000, bytes), (0x1010, descending_bytes)] {
        for abi in [Abi::SystemV, Abi::Windows] {
            let graph = CompiledGraph::compile_linked_owned(
                0x1000,
                entry,
                ExecutionMode::A64,
                bytes.clone().into(),
                SemanticOptions {
                    fast_fp: false,
                    ..SemanticOptions::SSE2_FAST_FP
                },
                Optimization::Baseline,
                words.len() as u32,
                abi,
                false,
                None,
                None,
            )
            .unwrap();
            let mut state = GuestState {
                pc: entry,
                ..Default::default()
            };
            let old = [0xfedcba9876543210, 0x0123456789abcdef];
            state.registers.v[0] = old;
            state.registers.v[1] = [1.25f32.to_bits() as u64, 0];
            state.registers.v[2] = [2.5f32.to_bits() as u64, 0];
            let result = graph
                .execute_with_system(&mut state, crate::guest::SystemRegisters::default())
                .unwrap();
            assert!(result.event.is_some());
            assert_eq!(state.registers.v[3], old, "{abi:?}");
            assert_eq!(
                state.registers.v[0],
                [3.75f32.to_bits() as u64, 0],
                "{abi:?}"
            );
            assert_eq!(state.registers.v[4], state.registers.v[0], "{abi:?}");
        }
    }
}

// A scalar write is superseded by an overlapping vector write. The next
// block replaces that vector before the checkpoint needs both views.
fn overlapping_homes(snapshot_on_jump: bool) -> Ir {
    overlapping_homes_with_initial_read(snapshot_on_jump, false)
}

fn overlapping_homes_with_initial_read(snapshot_on_jump: bool, read_vector: bool) -> Ir {
    let context = VReg::new(0, RegClass::Int);
    let scalar = VReg::new(1, RegClass::Int);
    let vector = VReg::new(2, RegClass::Float);
    let replacement = VReg::new(3, RegClass::Float);
    let offset = crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, v));
    let mut program = Program::default();
    program.events.push((1, Event::Initialize { context }));
    if read_vector {
        program.append(
            0,
            [LocalEvent {
                point: 1,
                operation: LocalOperation::Read {
                    home: Home::Vector(offset),
                    value: replacement,
                    context,
                },
            }],
        );
    }
    program.events.push((2, Event::Start));
    program.append(
        0,
        [
            LocalEvent {
                point: 3,
                operation: LocalOperation::Write {
                    home: Home::Scalar(offset),
                    value: scalar,
                },
            },
            LocalEvent {
                point: 4,
                operation: LocalOperation::Write {
                    home: Home::Vector(offset),
                    value: vector,
                },
            },
        ],
    );
    if snapshot_on_jump {
        program.append(
            0,
            [LocalEvent {
                point: 4,
                operation: LocalOperation::Snapshot { context },
            }],
        );
    }
    program.events.push((5, Event::Start));
    program.append(
        0,
        [
            LocalEvent {
                point: 6,
                operation: LocalOperation::Write {
                    home: Home::Vector(offset),
                    value: replacement,
                },
            },
            LocalEvent {
                point: 6,
                operation: LocalOperation::Snapshot { context },
            },
        ],
    );
    let node = |operation, operands| Node {
        operation,
        operands,
        clobbers: PRegSet::empty(),
    };
    let block = |first, end, successors| BasicBlock {
        range: InstRange::new(Inst::new(first), Inst::new(end)),
        params: vec![],
        successors,
        predecessors: vec![],
        arguments: vec![],
    };
    Ir {
        entry: 0,
        nodes: vec![
            node(
                Operation::Scalar(Scalar::ContextArgument),
                vec![Operand::reg_def(context)],
            ),
            node(Operation::Jump, vec![]),
            node(
                Operation::Scalar(Scalar::Load(offset)),
                vec![Operand::reg_use(context), Operand::reg_def(scalar)],
            ),
            node(
                Operation::Scalar(Scalar::LoadVector(offset + 16)),
                vec![Operand::reg_use(context), Operand::reg_def(vector)],
            ),
            node(Operation::Jump, vec![]),
            node(
                Operation::Scalar(Scalar::LoadVector(offset + 32)),
                vec![Operand::reg_use(context), Operand::reg_def(replacement)],
            ),
            node(
                Operation::Checkpoint {
                    homes: Vec::new(),
                    pc: 0x1000,
                    poll: true,
                    nzcv: true,
                },
                vec![Operand::reg_use_at_end(context)],
            ),
        ],
        blocks: vec![
            block(0, 2, vec![Block::new(1)]),
            block(2, 5, vec![Block::new(2)]),
            block(5, 7, vec![]),
        ],
        homes: vec![Home::Context],
        mutable_homes: None,
        split_edges: Vec::new(),
        locals: Some(program),
        values: 4,
        events: vec![],
        targets: vec![],
        linked: true,
        bounded: false,
        polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
        call_flags: Default::default(),
        native_memory: None,
    }
}

#[test]
fn unused_jump_snapshot_keeps_aliases_invalid_until_checkpoint() {
    for snapshot_on_jump in [true, false] {
        let mut ir = overlapping_homes(snapshot_on_jump);
        ir.locals.as_mut().unwrap().finish();
        let program = ir.locals.as_ref().unwrap();
        let incoming = flow::incoming(&ir, program, &flow::postorder(&ir));
        let offset = crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, v));
        let scalar = program.indices[&Home::Scalar(offset)].0;
        let words = program.catalog.len().div_ceil(64);
        assert_eq!(incoming[2 * words + scalar / 64] & (1 << (scalar % 64)), 0);

        materialize(&mut ir);
        prune(&mut ir);
        let jump = &ir.nodes[ir.blocks[1].range.last().index()];
        assert!(matches!(jump.operation, Operation::Jump));
        assert!(jump.operands.is_empty());
        assert!(ir.blocks[1].range.iter().all(|inst| !matches!(
            ir.nodes[inst.index()].operation,
            Operation::Scalar(Scalar::StoreVector(_))
        )));
        let checkpoint = &ir.nodes[ir.blocks[2].range.last().index()];
        assert!(matches!(checkpoint.operation, Operation::Checkpoint { .. }));
        assert_eq!(checkpoint.operands.len(), 3);
        assert_eq!(
            ir.nodes
                .iter()
                .filter(|node| matches!(node.operation, Operation::Scalar(Scalar::StoreVector(_))))
                .count(),
            1
        );
    }
}

// Each block has a fixed instruction position even when its CFG order differs.
fn dataflow_graph(successors: &[Vec<usize>], kill: usize, read: usize) -> Ir {
    let mut ir = overlapping_homes(false);
    let scalar = VReg::new(0, RegClass::Int);
    let vector = VReg::new(1, RegClass::Float);
    let offset = crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, v));
    let mut program = Program::default();
    program.append(
        0,
        [LocalEvent {
            point: 0,
            operation: LocalOperation::Known {
                home: Home::Scalar(offset),
                value: scalar,
            },
        }],
    );
    program.append(
        0,
        [LocalEvent {
            point: kill,
            operation: LocalOperation::Write {
                home: Home::Vector(offset),
                value: vector,
            },
        }],
    );
    ir.nodes = successors
        .iter()
        .enumerate()
        .map(|(index, _)| Node {
            operation: Operation::Jump,
            operands: if index == read {
                vec![Operand::reg_use(scalar)]
            } else {
                vec![]
            },
            clobbers: PRegSet::empty(),
        })
        .collect();
    ir.blocks = successors
        .iter()
        .enumerate()
        .map(|(index, successors)| BasicBlock {
            range: InstRange::new(Inst::new(index), Inst::new(index + 1)),
            params: vec![],
            successors: successors.iter().copied().map(Block::new).collect(),
            predecessors: vec![],
            arguments: vec![],
        })
        .collect();
    ir.values = 2;
    program.finish();
    ir.locals = Some(program);
    ir
}

#[test]
fn dataflow_order_matches_numeric_order_on_reachable_blocks() {
    for descending in [false, true] {
        for count in [32, 128] {
            let chain: Vec<_> = if descending {
                (1..count).rev().collect()
            } else {
                (1..count).collect()
            };
            let mut edges = vec![vec![]; count];
            edges[0].push(chain[0]);
            for pair in chain.windows(2) {
                edges[pair[0]].push(pair[1]);
            }
            let ir = dataflow_graph(&edges, chain[0], *chain.last().unwrap());
            check_dataflow_orders(&ir);
            let program = ir.locals.as_ref().unwrap();
            let order = flow::postorder(&ir);
            assert_eq!(order.len(), count);
            let incoming = flow::incoming(&ir, program, &order);
            for &block in &chain[1..] {
                assert_eq!(incoming[block] & 1, 0);
            }
        }
    }
    // A resume edge bypasses a kill, a diamond merges it, and a backedge cycles.
    // A disconnected predecessor does not contribute to the reachable intersection.
    let ir = dataflow_graph(
        &[
            vec![4, 2],
            vec![3],
            vec![1],
            vec![2],
            vec![1],
            vec![1],
            vec![],
        ],
        4,
        3,
    );
    check_dataflow_orders(&ir);
    let order = flow::postorder(&ir);
    assert_eq!(order.len(), 5);
    assert_eq!(order, [2, 3, 1, 4, 0].map(Block::new));
    let program = ir.locals.as_ref().unwrap();
    let incoming = flow::incoming(&ir, program, &order);
    assert_eq!(incoming[1] & 1, 0);
    assert_ne!(incoming[5] & 1, 0);
    let ir = dataflow_graph(
        &[
            vec![4, 2],
            vec![3],
            vec![1],
            vec![2],
            vec![1],
            vec![1],
            vec![],
        ],
        5,
        3,
    );
    check_dataflow_orders(&ir);
    let program = ir.locals.as_ref().unwrap();
    let incoming = flow::incoming(&ir, program, &flow::postorder(&ir));
    assert_eq!(
        incoming[1] & 1,
        1,
        "disconnected predecessor must not kill the home"
    );
}

fn check_dataflow_orders(ir: &Ir) {
    let traversal = flow::postorder(ir);
    let mut numeric = traversal.clone();
    numeric.sort_unstable_by_key(|block| std::cmp::Reverse(block.index()));
    let program = ir.locals.as_ref().unwrap();
    assert_eq!(
        flow::incoming(ir, program, &traversal),
        flow::incoming(ir, program, &numeric),
    );
    let locals = [VReg::new(0, RegClass::Int), VReg::new(1, RegClass::Float)];
    let live = live_entry_homes(ir, &locals, &traversal);
    assert_eq!(live, live_entry_homes(ir, &locals, &numeric));
    assert_eq!(live, [true, false]);
}

#[test]
fn deferred_sync_resolves_later_homes_and_ignores_absent_homes() {
    let mut ir = overlapping_homes(false);
    let context = VReg::new(0, RegClass::Int);
    let offset = crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, v));
    let program = ir.locals.as_mut().unwrap();
    // The target is not interned when the synchronization is appended.
    let mut deferred = Program::default();
    deferred.append(
        0,
        [
            LocalEvent {
                point: 4,
                operation: LocalOperation::Synchronize {
                    home: Some(Home::Vector(offset)),
                    context,
                },
            },
            LocalEvent {
                point: 4,
                operation: LocalOperation::Synchronize {
                    home: Some(Home::Scalar(offset + 128)),
                    context,
                },
            },
        ],
    );
    program.events.splice(4..4, deferred.events);
    materialize(&mut ir);
    let stores: Vec<_> = ir.blocks[1]
        .range
        .iter()
        .filter_map(|inst| match ir.nodes[inst.index()].operation {
            Operation::Scalar(Scalar::StoreVector(offset)) => Some(offset),
            Operation::Scalar(Scalar::Store(_)) => panic!("absent synchronization wrote a scalar"),
            _ => None,
        })
        .collect();
    assert_eq!(stores, [offset]);
}

#[test]
fn snapshot_operands_follow_home_order_instead_of_local_order() {
    let mut ir = overlapping_homes_with_initial_read(false, true);
    materialize(&mut ir);
    let checkpoint = ir.nodes.last().unwrap();
    let locals = &ir.locals.as_ref().unwrap().locals;
    let snapshot: Vec<_> = checkpoint.operands[1..]
        .iter()
        .map(|operand| {
            locals
                .iter()
                .find(|(_, value)| *value == operand.vreg())
                .unwrap()
                .0
        })
        .collect();
    assert_eq!(snapshot, ir.homes[1..]);
    assert!(snapshot.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn unreachable_alias_writes_create_no_locals_or_snapshots() {
    let mut ir = overlapping_homes(false);
    ir.blocks[0].successors = vec![Block::new(2)];
    let postorder = materialize(&mut ir);
    assert_eq!(postorder, [Block::new(2), Block::new(0)]);
    let offset = crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, v));
    let locals = &ir.locals.as_ref().unwrap().locals;
    assert_eq!(locals.len(), 1);
    assert_eq!(locals[0].0, Home::Vector(offset));
    assert_eq!(ir.homes, [Home::Context, Home::Vector(offset)]);
    let checkpoint = &ir.nodes[ir.blocks[2].range.last().index()];
    assert!(matches!(checkpoint.operation, Operation::Checkpoint { .. }));
    assert_eq!(checkpoint.operands.len(), 2);
    assert_eq!(checkpoint.operands[1].vreg(), locals[0].1);
}

#[test]
fn decoded_external_call_continuation_publishes_its_homes() {
    use super::super::decode;
    // BL 0x2000; MOV X7,#42; MOV V5.16B,V6.16B; B 0x1000.
    // The call's continuation is emitted after the call returns, so the
    // continuation is reachable and its writes are published.
    let words = [0x94000400u32, 0xd2800547, 0x4ea61cc5, 0x17fffffd];
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let blocks = decode::discover_linked(
        0x1000,
        0x1000,
        ExecutionMode::A64,
        &bytes,
        SemanticOptions::SSE2_FAST_FP,
        words.len() as u32,
    )
    .unwrap()
    .0;
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].successors, [0x1004]);
    assert_eq!(blocks[1].pc, 0x1004);
    assert_eq!(blocks[1].successors, [0x1000]);
    for abi in [Abi::SystemV, Abi::Windows] {
        let ir = Ir::build_policy(0x1000, &blocks, Optimization::Baseline, true, false, abi);
        let homes: Vec<_> = ir
            .locals
            .as_ref()
            .unwrap()
            .locals
            .iter()
            .map(|(home, _)| *home)
            .collect();
        let scalar = Home::Scalar(
            crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, x)) + 7 * 8,
        );
        let vector = Home::Vector(
            crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, v)) + 5 * 16,
        );
        assert!(homes.contains(&scalar), "{abi:?}");
        assert!(homes.contains(&vector), "{abi:?}");
    }
}
