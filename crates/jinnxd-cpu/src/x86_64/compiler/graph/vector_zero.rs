//! Proven zero lanes remove upper-lane clears without evaluating floating point.
use super::super::{ir::Operation as Scalar, packed::Packed};
use super::ir::{Ir, Operation};
use crate::a64::Width;
use regalloc2::{Operand, OperandKind, RegClass, VReg};
use std::collections::VecDeque;

fn evaluate(operation: Scalar, operands: &[Operand], facts: &[u8]) -> u8 {
    let source = |index: usize| facts[operands[index].vreg().vreg()];
    match operation {
        Scalar::VectorZero { .. } => 15,
        Scalar::GuestAccess {
            vector: true,
            write: false,
            bytes: 4,
            ..
        } => 14,
        Scalar::GuestAccess {
            vector: true,
            write: false,
            bytes: 8,
            ..
        } => 12,
        Scalar::VectorFromInteger { width, .. } => match width {
            Width::W32 => 14,
            Width::X64 => 12,
        },
        Scalar::VectorPut { bytes, lane, .. } => {
            let first = bytes * lane / 4;
            let last = (bytes * (lane + 1) - 1) / 4;
            source(0) & !(((1 << (last - first + 1)) - 1) << first)
        }
        Scalar::VectorInsertLow { .. } => source(0) & 14,
        Scalar::VectorXor { .. } => {
            if operands[0].vreg() == operands[1].vreg() {
                15
            } else {
                source(0) & source(1)
            }
        }
        Scalar::FloatingMultiplyAdd {
            scalar: true,
            double,
            ..
        } => source(2) & if double { 12 } else { 14 },
        Scalar::Packed { kind, .. } => match kind {
            Packed::Movq => source(0) | 12,
            Packed::Clear32 => source(0) | 14,
            Packed::Pand => source(0) | source(1),
            Packed::Pandn => source(1),
            Packed::Por => source(0) & source(1),
            _ => kind.preserved_zero_lanes(source(0)),
        },
        _ => 0,
    }
}

enum Item {
    Scalar {
        instruction: usize,
        destination: VReg,
    },
    Parameter {
        destination: VReg,
        incoming: Vec<VReg>,
    },
}

fn analyze(ir: &Ir, mut budget: usize) -> Option<Vec<u8>> {
    let mut items = Vec::new();
    let mut parameters = Vec::with_capacity(ir.blocks.len());
    for block in &ir.blocks {
        let mut slots = Vec::with_capacity(block.params.len());
        for &destination in &block.params {
            slots.push(if destination.class() == RegClass::Float {
                let index = items.len();
                items.push(Item::Parameter {
                    destination,
                    incoming: Vec::new(),
                });
                Some(index)
            } else {
                None
            });
        }
        parameters.push(slots);
        for instruction in block.range.iter() {
            let node = &ir.nodes[instruction.index()];
            if !matches!(node.operation, Operation::Scalar(_)) {
                continue;
            }
            let mut definitions = node
                .operands
                .iter()
                .filter(|op| op.kind() == OperandKind::Def);
            let Some(destination) = definitions.next().map(|op| op.vreg()) else {
                continue;
            };
            if destination.class() == RegClass::Float && definitions.next().is_none() {
                items.push(Item::Scalar {
                    instruction: instruction.index(),
                    destination,
                });
            }
        }
    }
    // Follow each edge, rather than assuming a parameter corresponds to a home
    // or that a predecessor has only one edge to the destination block.
    for block in &ir.blocks {
        for (edge, target) in block.successors.iter().enumerate() {
            for (slot, item) in parameters[target.index()].iter().enumerate() {
                if let Some(item) = item {
                    let Item::Parameter { incoming, .. } = &mut items[*item] else {
                        unreachable!()
                    };
                    incoming.push(block.arguments[edge][slot]);
                }
            }
        }
    }
    let mut consumers = vec![Vec::new(); ir.values];
    for (index, item) in items.iter().enumerate() {
        match item {
            Item::Scalar { instruction, .. } => {
                for operand in &ir.nodes[*instruction].operands {
                    if operand.kind() == OperandKind::Use {
                        consumers[operand.vreg().vreg()].push(index);
                    }
                }
            }
            Item::Parameter { incoming, .. } => {
                for value in incoming {
                    consumers[value.vreg()].push(index);
                }
            }
        }
    }
    let mut facts = vec![0u8; ir.values];
    let mut pending: VecDeque<_> = (0..items.len()).collect();
    let mut queued = vec![true; items.len()];
    while let Some(index) = pending.pop_front() {
        budget = budget.checked_sub(1)?;
        queued[index] = false;
        let (destination, fact) = match &items[index] {
            Item::Scalar {
                instruction,
                destination,
            } => {
                let node = &ir.nodes[*instruction];
                let Operation::Scalar(operation) = node.operation else {
                    unreachable!()
                };
                (*destination, evaluate(operation, &node.operands, &facts))
            }
            Item::Parameter {
                destination,
                incoming,
            } => {
                let common = if incoming.is_empty() {
                    0
                } else {
                    incoming
                        .iter()
                        .fold(15, |common, value| common & facts[value.vreg()])
                };
                (*destination, common)
            }
        };
        if facts[destination.vreg()] != fact {
            facts[destination.vreg()] = fact;
            for &consumer in &consumers[destination.vreg()] {
                if !std::mem::replace(&mut queued[consumer], true) {
                    pending.push_back(consumer);
                }
            }
        }
    }
    Some(facts)
}

pub(super) fn run(ir: &mut Ir) {
    run_with_budget(ir, 250_000);
}

fn run_with_budget(ir: &mut Ir, budget: usize) {
    // No aliases are applied until the entire dependency worklist converges.
    let Some(facts) = analyze(ir, budget) else {
        return;
    };
    let mut aliases = vec![None; ir.values];
    for node in &ir.nodes {
        let required = match node.operation {
            Operation::Scalar(Scalar::Packed {
                kind: Packed::Movq, ..
            }) => 12,
            Operation::Scalar(Scalar::Packed {
                kind: Packed::Clear32,
                ..
            }) => 14,
            _ => continue,
        };
        let source = node.operands[0].vreg();
        if facts[source.vreg()] & required == required {
            aliases[node.operands.last().unwrap().vreg().vreg()] = Some(source);
        }
    }
    let resolve = |mut value: VReg| {
        while let Some(source) = aliases[value.vreg()] {
            value = source;
        }
        value
    };
    for node in &mut ir.nodes {
        for operand in &mut node.operands {
            if operand.kind() == OperandKind::Use {
                *operand = Operand::new(
                    resolve(operand.vreg()),
                    operand.constraint(),
                    operand.kind(),
                    operand.pos(),
                );
            }
        }
    }
    for block in &mut ir.blocks {
        for argument in block.arguments.iter_mut().flatten() {
            *argument = resolve(*argument);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CompiledGraph, emit::Allocated};
    use super::*;
    use crate::{
        guest::{ExecutionMode, GuestState, SemanticOptions},
        x86_64::{Abi, compiler::Optimization},
    };

    #[test]
    fn zero_facts_remove_clear_and_preserve_guest_lanes() {
        // MOVI D0,#0; ORR V1.8B,V0.8B,V0.8B; SVC #0.
        let bytes: Vec<_> = [0x2f00e400u32, 0x0ea01c01, 0xd4000001]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        for abi in [Abi::SystemV, Abi::Windows] {
            let mut counts = Vec::new();
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let clears = graph
                    .plan
                    .blocks
                    .iter()
                    .flatten()
                    .filter(|item| {
                        matches!(
                            item,
                            Allocated::Node {
                                operation: Operation::Scalar(Scalar::Packed {
                                    kind: Packed::Movq,
                                    ..
                                }),
                                ..
                            }
                        )
                    })
                    .count();
                counts.push(clears);
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.v[0] = [u64::MAX; 2];
                state.registers.v[1] = [u64::MAX; 2];
                graph.execute(&mut state).unwrap();

                assert_eq!(state.registers.v[0], [0; 2]);
                assert_eq!(state.registers.v[1], [0; 2]);
            }
            assert!(counts[0] > counts[1], "clear counts {counts:?}");
        }
    }
    #[test]
    fn zero_facts_intersect_unknown_predecessors() {
        // CBZ X0,unknown; MOVI D1,#0; B join; NOP;
        // unknown: ORR V1.16B,V2.16B,V2.16B; join: ORR V3.8B,V1.8B,V1.8B; SVC.
        let bytes: Vec<_> = [
            0xb4000080u32,
            0x2f00e401,
            0x14000003,
            0xd503201f,
            0x4ea21c41,
            0x0ea11c23,
            0xd4000001,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        for abi in [Abi::SystemV, Abi::Windows] {
            let graph = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                bytes.clone().into(),
                SemanticOptions::SSE2_FAST_FP,
                Optimization::Optimized,
                500,
                abi,
                false,
                None,
                None,
            )
            .unwrap();
            for input in [0, 1] {
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.x[0] = input;
                state.registers.v[2] = [u64::MAX; 2];
                state.registers.v[3] = [u64::MAX; 2];
                graph.execute(&mut state).unwrap();
                assert_eq!(
                    state.registers.v[3],
                    [if input == 0 { u64::MAX } else { 0 }, 0]
                );
            }
        }
    }
    // Entry reaches the last physical block, then visits blocks in reverse
    // order. Each edge forwards one vector parameter to the previous block.
    fn reverse_graph(unrelated: usize, depth: usize) -> (Ir, [usize; 2], usize) {
        use super::super::ir::{BasicBlock, Node};
        use regalloc2::{Block, Inst, InstRange, PRegSet};
        let vector = |index| VReg::new(index, RegClass::Float);
        let parameter = |block| vector(unrelated + block);
        let context = VReg::new(unrelated + depth + 3, RegClass::Int);
        let local_clear = vector(unrelated + depth + 2);
        let final_clear = vector(unrelated + depth + 1);
        let mut nodes = Vec::new();
        let mut push = |operation, operands| {
            nodes.push(Node {
                operation,
                operands,
                clobbers: PRegSet::empty(),
            })
        };
        push(
            Operation::Scalar(Scalar::ContextArgument),
            vec![Operand::reg_def(context)],
        );
        for index in 0..=unrelated {
            push(
                Operation::Scalar(Scalar::VectorZero { vex: false }),
                vec![Operand::reg_def(vector(index))],
            );
        }
        let clear = Operation::Scalar(Scalar::Packed {
            kind: Packed::Movq,
            vex: false,
            immediate: 0,
        });
        push(
            clear.clone(),
            vec![Operand::reg_use(vector(0)), Operand::reg_def(local_clear)],
        );
        push(
            Operation::Scalar(Scalar::StoreVector(0)),
            vec![Operand::reg_use(context), Operand::reg_use(local_clear)],
        );
        push(Operation::Jump, vec![]);
        let local_store = nodes.len() - 2;
        let mut blocks = vec![BasicBlock {
            range: InstRange::new(Inst::new(0), Inst::new(nodes.len())),
            params: vec![],
            successors: vec![Block::new(depth)],
            predecessors: vec![],
            arguments: vec![vec![vector(0)]],
        }];
        let mut final_store = 0;
        for block in 1..=depth {
            let start = nodes.len();
            if block == 1 {
                nodes.push(Node {
                    operation: clear.clone(),
                    operands: vec![
                        Operand::reg_use(parameter(block)),
                        Operand::reg_def(final_clear),
                    ],
                    clobbers: PRegSet::empty(),
                });
                final_store = nodes.len();
                nodes.push(Node {
                    operation: Operation::Scalar(Scalar::StoreVector(0)),
                    operands: vec![Operand::reg_use(context), Operand::reg_use(final_clear)],
                    clobbers: PRegSet::empty(),
                });
            }
            nodes.push(Node {
                operation: if block == 1 {
                    Operation::Transfer { targets: vec![] }
                } else {
                    Operation::Jump
                },
                operands: vec![],
                clobbers: PRegSet::empty(),
            });
            blocks.push(BasicBlock {
                range: InstRange::new(Inst::new(start), Inst::new(nodes.len())),
                params: vec![parameter(block)],
                successors: if block == 1 {
                    vec![]
                } else {
                    vec![Block::new(block - 1)]
                },
                predecessors: vec![Block::new(if block == depth { 0 } else { block + 1 })],
                arguments: if block == 1 {
                    vec![]
                } else {
                    vec![vec![parameter(block)]]
                },
            });
        }
        (
            Ir {
                entry: 0x1000,
                nodes,
                blocks,
                homes: vec![],
                mutable_homes: None,
                split_edges: Vec::new(),
                locals: None,
                values: unrelated + depth + 4,
                events: vec![],
                targets: vec![],
                linked: false,
                bounded: true,
                polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
                call_flags: Default::default(),
                native_memory: None,
            },
            [local_store, final_store],
            unrelated + depth + 3,
        )
    }

    #[test]
    fn zero_worklist_propagates_without_unrelated_rescans() {
        let (mut graph, stores, _) = reverse_graph(1000, 32);
        // One initial visit per definition plus affected chain visits fits;
        // repeated full-graph sweeps cannot converge within this budget.
        run_with_budget(&mut graph, 1100);
        assert_eq!(
            graph.nodes[stores[0]].operands[1].vreg(),
            VReg::new(0, RegClass::Float)
        );
        assert_eq!(
            graph.nodes[stores[1]].operands[1].vreg(),
            graph.blocks[1].params[0]
        );
    }

    #[test]
    fn exhausted_zero_worklist_keeps_even_proven_clears() {
        let (mut graph, stores, initial_visits) = reverse_graph(1000, 32);
        let before: Vec<_> = stores
            .iter()
            .map(|&index| graph.nodes[index].operands.clone())
            .collect();
        assert!(analyze(&graph, initial_visits).is_none());
        run_with_budget(&mut graph, initial_visits);
        for (index, before) in stores.into_iter().zip(before) {
            assert_eq!(graph.nodes[index].operands, before);
        }
    }

    #[test]
    fn zero_worklist_intersects_loop_backedges() {
        use regalloc2::Block;
        let (mut graph, stores, _) = reverse_graph(8, 4);
        let last = graph.blocks.len() - 1;
        graph.blocks[1].successors.push(Block::new(last));
        let argument = graph.blocks[1].params[0];
        graph.blocks[1].arguments.push(vec![argument]);
        graph.blocks[last].predecessors.push(Block::new(1));
        let terminal = graph.blocks[1].range.last().index();
        graph.nodes[terminal].operation = Operation::Jump;
        let before = graph.nodes[stores[1]].operands.clone();
        run_with_budget(&mut graph, 100);
        // The entry value alone cannot prove the cyclic parameter's lanes.
        assert_eq!(graph.nodes[stores[1]].operands, before);
    }
    #[test]
    fn zero_worklist_intersects_each_edge_from_the_same_predecessor() {
        use regalloc2::Block;
        let (mut graph, stores, _) = reverse_graph(8, 4);
        let context = VReg::new(graph.values - 1, RegClass::Int);
        let unknown = VReg::new(1, RegClass::Float);
        graph.nodes[2].operation = Operation::Scalar(Scalar::LoadVector(16));
        graph.nodes[2].operands = vec![Operand::reg_use(context), Operand::reg_def(unknown)];
        let last = graph.blocks.len() - 1;
        graph.blocks[0].successors.push(Block::new(last));
        graph.blocks[0].arguments.push(vec![unknown]);
        let terminal = graph.blocks[0].range.last().index();
        graph.nodes[terminal].operation = Operation::Transfer {
            targets: vec![(0x2000, Block::new(last)), (0x3000, Block::new(last))],
        };
        let before = graph.nodes[stores[1]].operands.clone();
        run_with_budget(&mut graph, 100);
        assert_eq!(graph.nodes[stores[1]].operands, before);
    }
}
