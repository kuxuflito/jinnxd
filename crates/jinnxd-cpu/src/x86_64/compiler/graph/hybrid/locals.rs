//! Copy coalescing uses immutable capture lifetimes, not Home identity alone.
use super::super::ir::{Ir, Operation};
use regalloc2::{OperandKind as Kind, OperandPos as Position};

pub(super) fn aliases(ir: &Ir) -> Vec<usize> {
    let mut aliases: Vec<_> = (0..ir.values).collect();
    let mut named = vec![false; ir.values];
    for (_, value) in &ir.locals.as_ref().unwrap().locals {
        named[value.vreg()] = true;
    }
    let mut first = vec![usize::MAX; ir.values];
    let mut last = vec![0; ir.values];
    let mut block_of = vec![usize::MAX; ir.values];
    let mut crosses = vec![false; ir.values];
    for (block_index, block) in ir.blocks.iter().enumerate() {
        for instruction in block.range.iter() {
            for operand in &ir.nodes[instruction.index()].operands {
                let value = operand.vreg().vreg();
                if first[value] == usize::MAX {
                    first[value] = instruction.index();
                    block_of[value] = block_index;
                }
                last[value] = instruction.index();
                crosses[value] |= block_of[value] != block_index;
            }
        }
    }
    let mut next_write = vec![usize::MAX; ir.values];
    for block in &ir.blocks {
        next_write.fill(usize::MAX);
        for instruction in block.range.iter().rev() {
            let node = &ir.nodes[instruction.index()];
            if matches!(node.operation, Operation::LocalCopy) {
                let from = node.operands[0].vreg().vreg();
                let to = node.operands[1].vreg().vreg();
                if named[from] && !named[to] && !crosses[to] && last[to] < next_write[from] {
                    aliases[to] = from;
                }
            }
            for operand in &node.operands {
                if operand.kind() == Kind::Def && named[operand.vreg().vreg()] {
                    next_write[operand.vreg().vreg()] = instruction.index();
                }
            }
        }
    }
    // Fold a result into its mutable destination only when no intervening use
    // needs that destination's previous generation and the result does not
    // survive its next assignment.
    for block in &ir.blocks {
        next_write.fill(usize::MAX);
        for instruction in block.range.iter().rev() {
            let point = instruction.index();
            let node = &ir.nodes[point];
            if matches!(node.operation, Operation::LocalCopy) {
                let from = node.operands[0].vreg().vreg();
                let to = node.operands[1].vreg().vreg();
                if !named[from]
                    && named[to]
                    && aliases[from] == from
                    && !crosses[from]
                    && first[from] < point
                    && last[from] < next_write[to]
                    && (first[from]..point).all(|index| {
                        ir.nodes[index].operands.iter().all(|operand| {
                            aliases[operand.vreg().vreg()] != to
                                || (index == first[from]
                                    && operand.kind() == Kind::Use
                                    && operand.pos() == Position::Early)
                        })
                    })
                {
                    aliases[from] = to;
                }
            }
            for operand in &node.operands {
                if operand.kind() == Kind::Def && named[operand.vreg().vreg()] {
                    next_write[operand.vreg().vreg()] = point;
                }
            }
        }
    }
    aliases
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;
    use crate::x86_64::{
        Abi,
        compiler::{
            environment,
            graph::{
                baseline::Program,
                baseline_check,
                ir::{BasicBlock, Node},
            },
            lower::Home,
        },
    };
    use regalloc2::{Block, Inst, InstRange, Operand, PRegSet, RegClass, VReg};

    #[test]
    fn captures_and_aliases_survive_mutable_home_overwrites() {
        for abi in [Abi::SystemV, Abi::Windows] {
            for class in [RegClass::Int, RegClass::Float] {
                for pressure in [false, true] {
                    let value = |index| VReg::new(index, class);
                    let node = |operation, operands| Node {
                        operation,
                        operands,
                        clobbers: PRegSet::empty(),
                    };
                    let home = if class == RegClass::Int {
                        Home::Scalar(0)
                    } else {
                        Home::Vector(0)
                    };
                    let alias = if class == RegClass::Int {
                        Home::Scalar(8)
                    } else {
                        Home::Vector(16)
                    };
                    let ir = Ir {
                        entry: 0,
                        homes: vec![],
                        mutable_homes: None,
                        split_edges: Vec::new(),
                        locals: Some(Program::allocated(vec![
                            (home, value(0)),
                            (alias, value(1)),
                        ])),
                        nodes: vec![
                            node(Operation::Jump, vec![Operand::reg_def(value(0))]),
                            node(Operation::Jump, vec![]),
                            node(
                                Operation::LocalCopy,
                                vec![Operand::any_use(value(0)), Operand::any_def(value(2))],
                            ),
                            node(
                                Operation::Jump,
                                vec![Operand::reg_use(value(0)), Operand::reg_def(value(3))],
                            ),
                            node(
                                Operation::LocalCopy,
                                vec![Operand::any_use(value(3)), Operand::any_def(value(0))],
                            ),
                            node(
                                Operation::LocalCopy,
                                vec![Operand::any_use(value(2)), Operand::any_def(value(1))],
                            ),
                            node(
                                Operation::Jump,
                                vec![
                                    Operand::reg_use_at_end(value(0)),
                                    Operand::reg_use_at_end(value(1)),
                                    Operand::reg_use_at_end(value(2)),
                                ],
                            ),
                        ],
                        blocks: vec![
                            BasicBlock {
                                range: InstRange::new(Inst::new(0), Inst::new(2)),
                                params: vec![],
                                successors: vec![Block::new(1)],
                                predecessors: vec![],
                                arguments: vec![],
                            },
                            BasicBlock {
                                range: InstRange::new(Inst::new(2), Inst::new(7)),
                                params: vec![],
                                successors: vec![],
                                predecessors: vec![Block::new(0)],
                                arguments: vec![],
                            },
                        ],
                        values: 4,
                        events: vec![],
                        targets: vec![],
                        linked: true,
                        bounded: false,
                        polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
                        call_flags: Default::default(),
                        native_memory: None,
                    };
                    let mut environment = environment(abi);
                    if pressure {
                        for class in 0..2 {
                            environment.preferred_regs_by_class[class] = environment
                                .preferred_regs_by_class[class]
                                .into_iter()
                                .take(4)
                                .collect();
                            environment.non_preferred_regs_by_class[class] = PRegSet::empty();
                        }
                    }
                    let output = super::super::run(&ir, &environment).unwrap();
                    baseline_check::check(&ir, &environment, &output).unwrap();
                    let mut stale = output.clone();
                    let terminal = stale.inst_alloc_offsets[6] as usize;
                    stale.allocs[terminal + 2] = stale.allocs[terminal];
                    assert!(baseline_check::check(&ir, &environment, &stale).is_err());
                    assert_ne!(
                        output.inst_allocs(Inst::new(6))[0],
                        output.inst_allocs(Inst::new(6))[2]
                    );
                    assert!(
                        ir.blocks
                            .iter()
                            .all(|block| block.params.is_empty() && block.arguments.is_empty())
                    );
                }
            }
        }
    }
}
