//! Debug-only SSA witness for the allocator's actual mutable-local output.
use super::ir::{BasicBlock, Ir, Node, Operation};
use crate::x86_64::CompileError;
use regalloc2::{Operand, OperandKind as Kind, VReg};

pub(super) fn check(
    ir: &Ir,
    environment: &regalloc2::MachineEnv,
    output: &regalloc2::Output,
) -> Result<(), CompileError> {
    let locals = &ir.locals.as_ref().unwrap().locals;
    let mut names = vec![None; ir.values];
    for (index, (_, value)) in locals.iter().enumerate() {
        names[value.vreg()] = Some(index);
    }
    let mut next = ir.values;
    let mut fresh = |class| {
        let value = VReg::new(next, class);
        next += 1;
        value
    };
    let mut parameters = vec![Vec::new(); ir.blocks.len()];
    for parameters in parameters.iter_mut().skip(1) {
        parameters.extend(locals.iter().map(|(_, value)| fresh(value.class())));
    }
    let mut symbols: Vec<_> = (0..ir.values)
        .map(|value| VReg::new(value, regalloc2::RegClass::Int))
        .collect();
    for node in &ir.nodes {
        for operand in &node.operands {
            let value = operand.vreg();
            if names[value.vreg()].is_none() {
                symbols[value.vreg()] = value;
            }
        }
    }
    let mut nodes = Vec::with_capacity(ir.nodes.len());
    let mut exits = vec![Vec::new(); ir.blocks.len()];
    for (block_index, block) in ir.blocks.iter().enumerate() {
        let mut current: Vec<_> = if block_index == 0 {
            locals.iter().map(|(_, value)| *value).collect()
        } else {
            parameters[block_index].clone()
        };
        for instruction in block.range.iter() {
            let node = &ir.nodes[instruction.index()];
            let source = |value: VReg, current: &[VReg], symbols: &[VReg]| {
                names[value.vreg()].map_or(symbols[value.vreg()], |index| current[index])
            };
            let operands = if matches!(node.operation, Operation::LocalCopy) {
                let from = source(node.operands[0].vreg(), &current, &symbols);
                let to = node.operands[1].vreg();
                if let Some(index) = names[to.vreg()] {
                    current[index] = from;
                } else {
                    symbols[to.vreg()] = from;
                }
                // The emitted edit must leave both endpoints holding this
                // exact generation. A capture is not an arbitrary new value.
                vec![Operand::any_use(from), Operand::any_use(from)]
            } else {
                let mut operands: Vec<_> = node
                    .operands
                    .iter()
                    .map(|operand| {
                        if operand.kind() == Kind::Use {
                            Operand::new(
                                source(operand.vreg(), &current, &symbols),
                                operand.constraint(),
                                operand.kind(),
                                operand.pos(),
                            )
                        } else {
                            *operand
                        }
                    })
                    .collect();
                for operand in &mut operands {
                    if operand.kind() == Kind::Def {
                        let old = operand.vreg();
                        let value = fresh(old.class());
                        if let Some(index) = names[old.vreg()] {
                            current[index] = value;
                        } else {
                            symbols[old.vreg()] = value;
                        }
                        *operand = Operand::new(
                            value,
                            operand.constraint(),
                            operand.kind(),
                            operand.pos(),
                        );
                    }
                }
                operands
            };
            nodes.push(Node {
                operation: node.operation.clone(),
                operands,
                clobbers: node.clobbers,
            });
        }
        exits[block_index] = current;
    }
    let witness = Ir {
        entry: ir.entry,
        nodes,
        blocks: ir
            .blocks
            .iter()
            .enumerate()
            .map(|(index, block)| BasicBlock {
                range: block.range,
                params: parameters[index].clone(),
                successors: block.successors.clone(),
                predecessors: block.predecessors.clone(),
                arguments: block
                    .successors
                    .iter()
                    .map(|_| exits[index].clone())
                    .collect(),
            })
            .collect(),
        homes: Vec::new(),
        mutable_homes: None,
        split_edges: Vec::new(),
        locals: None,
        values: next,
        events: Vec::new(),
        targets: Vec::new(),
        linked: ir.linked,
        bounded: ir.bounded,
        polls: ir.polls,
        call_flags: ir.call_flags,
        native_memory: None,
    };
    let mut checker = regalloc2::checker::Checker::new(&witness, environment);
    checker.prepare(output);
    checker.run().map_err(|error| {
        CompileError::Allocation(format!("mutable-local allocation checker: {error:?}"))
    })
}
