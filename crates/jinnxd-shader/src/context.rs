use super::cfg::{ControlFlowGraph, GraphError, Terminator};
use super::ir::{Opcode, Operation, Register, Value};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FunctionRegisters {
    pub(crate) inputs: Vec<Register>,
    pub(crate) outputs: Vec<Register>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AssembledFunction {
    pub(crate) graph: ControlFlowGraph,
    pub(crate) warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AssembledProgram {
    pub(crate) functions: Vec<AssembledFunction>,
    /// The entry function has no ordinary function arguments.
    pub(crate) registers: Vec<FunctionRegisters>,
}

/// Find the ordinary function's register arguments before SSA and call fixup.
/// A conditionally written output also needs an input to preserve its value on
/// return paths that do not write it.
pub(crate) fn register_context(graph: &ControlFlowGraph) -> Result<FunctionRegisters, GraphError> {
    let order = graph.order()?;
    let count = graph.blocks.len();
    let mut local_inputs = vec![BTreeSet::new(); count];
    let mut local_outputs = vec![BTreeSet::new(); count];
    for (index, block) in graph.blocks.iter().enumerate() {
        for operation in &block.operations {
            for source in operation.sources.iter() {
                if let Value::Register(register) = *source
                    && !local_outputs[index].contains(&register)
                {
                    local_inputs[index].insert(register);
                }
            }
            for destination in &operation.destinations {
                if let Value::Register(register) = *destination {
                    local_outputs[index].insert(register);
                }
            }
        }
        if let Terminator::Branch {
            condition: Value::Register(register),
            ..
        } = block.terminator
            && !local_outputs[index].contains(&register)
        {
            local_inputs[index].insert(register);
        }
    }
    let universe: BTreeSet<_> = local_inputs
        .iter()
        .chain(&local_outputs)
        .flatten()
        .copied()
        .collect();
    let mut common = vec![BTreeSet::<Register>::new(); count];
    let mut inputs = vec![BTreeSet::<Register>::new(); count];
    let mut outputs = vec![BTreeSet::<Register>::new(); count];
    let mut all_outputs = BTreeSet::new();
    let mut common_returns = universe;
    let mut first = true;
    loop {
        let mut changed = false;
        for &block in order.postorder.iter().rev() {
            let incoming = &order.predecessors[block];
            if let Some((&predecessor, rest)) = incoming.split_first() {
                let mut shared = union(&local_outputs[predecessor], &common[predecessor]);
                let mut written = outputs[predecessor].clone();
                for &predecessor in rest {
                    shared = intersection(
                        &shared,
                        &union(&local_outputs[predecessor], &common[predecessor]),
                    );
                    written.extend(&outputs[predecessor]);
                }
                inputs[block].extend(written.difference(&shared));
                if !first {
                    shared = intersection(&shared, &common[block]);
                }
                if block_returns(graph, block) {
                    common_returns =
                        intersection(&common_returns, &union(&shared, &local_outputs[block]));
                }
                changed |= replace(&mut common[block], shared);
                written.extend(&local_outputs[block]);
                written.extend(&outputs[block]);
                all_outputs.extend(&written);
                changed |= replace(&mut outputs[block], written);
            } else {
                all_outputs.extend(&local_outputs[block]);
                changed |= replace(&mut outputs[block], local_outputs[block].clone());
            }
        }
        for &block in &order.postorder {
            let mut required = local_inputs[block].clone();
            for successor in graph.blocks[block].terminator.successors() {
                required.extend(&inputs[successor]);
            }
            let mut required: BTreeSet<_> = required.difference(&common[block]).copied().collect();
            required.extend(&inputs[block]);
            changed |= replace(&mut inputs[block], required);
        }
        first = false;
        if !changed {
            break;
        }
    }
    // Arguments load only into entry blocks without predecessors.
    let mut arguments = BTreeSet::new();
    for (block, incoming) in order.predecessors.iter().enumerate() {
        if incoming.is_empty() {
            arguments.extend(&inputs[block]);
            arguments.extend(all_outputs.difference(&common_returns));
        }
    }
    Ok(FunctionRegisters {
        inputs: arguments.into_iter().collect(),
        // Output arguments exist only when the function has a Return to store them.
        outputs: if graph
            .blocks
            .iter()
            .any(|block| block.terminator == Terminator::Return)
        {
            all_outputs.into_iter().collect()
        } else {
            Vec::new()
        },
    })
}

/// Add ordinary function argument loads and stores before register SSA.
pub(crate) fn load_store_context(
    graph: &mut ControlFlowGraph,
    registers: &FunctionRegisters,
) -> Result<(), GraphError> {
    let order = graph.order()?;
    for (index, block) in graph.blocks.iter_mut().enumerate() {
        if order.predecessors[index].is_empty() {
            let loads = registers
                .inputs
                .iter()
                .enumerate()
                .map(|(index, &register)| {
                    Ok(Operation {
                        opcode: Opcode::Copy,
                        destinations: Box::new([Value::Register(register)]),
                        sources: Box::new([Value::Argument(
                            index.try_into().map_err(|_| GraphError::ValueLimit)?,
                        )]),
                    })
                });
            let mut operations = loads.collect::<Result<Vec<_>, GraphError>>()?;
            operations.append(&mut block.operations);
            block.operations = operations;
        }
        if block.terminator == Terminator::Return {
            for (index, &register) in registers.outputs.iter().enumerate() {
                block.operations.push(Operation {
                    opcode: Opcode::Copy,
                    destinations: Box::new([Value::Argument(
                        (registers.inputs.len() + index)
                            .try_into()
                            .map_err(|_| GraphError::ValueLimit)?,
                    )]),
                    sources: Box::new([Value::Register(register)]),
                });
            }
        }
    }
    Ok(())
}

fn block_returns(graph: &ControlFlowGraph, block: usize) -> bool {
    graph.blocks[block].terminator == Terminator::Return
}

fn union(a: &BTreeSet<Register>, b: &BTreeSet<Register>) -> BTreeSet<Register> {
    a.union(b).copied().collect()
}

fn intersection(a: &BTreeSet<Register>, b: &BTreeSet<Register>) -> BTreeSet<Register> {
    a.intersection(b).copied().collect()
}

fn replace(destination: &mut BTreeSet<Register>, value: BTreeSet<Register>) -> bool {
    if *destination == value {
        false
    } else {
        *destination = value;
        true
    }
}
