//! The native context pointer as an SSA value, and the compact frame that
//! keeps it in RDI instead.
use super::{
    super::ir::Operation as Scalar,
    ir::{Ir, Operation},
};
use regalloc2::{Operand, OperandConstraint, OperandKind, PReg, RegClass};

/// Which SSA values hold the native context pointer: the prologue's argument,
/// reloads, and block parameters every incoming edge passes such a value.
pub(super) fn context_values(ir: &Ir) -> Vec<bool> {
    let mut values = vec![Some(false); ir.values];
    for block in &ir.blocks {
        for parameter in &block.params {
            values[parameter.vreg()] = None;
        }
    }
    for node in &ir.nodes {
        if matches!(
            node.operation,
            Operation::Scalar(Scalar::ContextArgument | Scalar::ContextLoad)
        ) {
            for operand in &node.operands {
                if operand.kind() == OperandKind::Def {
                    values[operand.vreg().vreg()] = Some(true);
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for block in &ir.blocks {
            for (slot, parameter) in block.params.iter().enumerate() {
                let mut incoming = None;
                for predecessor in &block.predecessors {
                    let predecessor = &ir.blocks[predecessor.index()];
                    for (edge, successor) in predecessor.successors.iter().enumerate() {
                        if ir.blocks[successor.index()].params.get(slot) == Some(parameter)
                            && let Some(value) = values[predecessor.arguments[edge][slot].vreg()]
                        {
                            incoming = Some(incoming.unwrap_or(true) && value);
                        }
                    }
                }
                if values[parameter.vreg()] != incoming {
                    values[parameter.vreg()] = incoming;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    values
        .into_iter()
        .map(|value| value == Some(true))
        .collect()
}

impl Ir {
    /// Keeps the native context in the argument register through a whole function
    /// (`cmp dword [rdi+counter], 0`, `mov [rdi-0xb8], ...`). A compact frame runs no host code,
    /// and fast callees and the poll stub preserve RDI, so its body keeps the context there:
    /// context uses read RDI, and the context definitions and the parameters carrying the context
    /// between blocks disappear. Operations that address the register file through R11 copy RDI
    /// into it and clobber it.
    pub(super) fn keep_context_in_rdi(&mut self) {
        let context = context_values(self);
        let rdi = PReg::new(7, RegClass::Int);
        let r11 = PReg::new(11, RegClass::Int);
        for node in &mut self.nodes {
            if matches!(
                node.operation,
                Operation::Scalar(Scalar::ContextArgument | Scalar::ContextLoad)
            ) {
                node.operation = Operation::LocalCopy;
                node.operands.clear();
                node.clobbers = regalloc2::PRegSet::empty();
                continue;
            }
            for operand in &mut node.operands {
                if operand.kind() == OperandKind::Use && context[operand.vreg().vreg()] {
                    if operand.constraint() == OperandConstraint::FixedReg(r11) {
                        node.clobbers.add(r11);
                    }
                    *operand = Operand::fixed_nonallocatable(rdi);
                }
            }
        }
        for index in 0..self.blocks.len() {
            let slots: Vec<_> = self.blocks[index]
                .params
                .iter()
                .enumerate()
                .filter(|(_, parameter)| context[parameter.vreg()])
                .map(|(slot, _)| slot)
                .collect();
            if slots.is_empty() {
                continue;
            }
            let block = regalloc2::Block::new(index);
            for predecessor in self.blocks[index].predecessors.clone() {
                let predecessor = &mut self.blocks[predecessor.index()];
                for (edge, successor) in predecessor.successors.iter().enumerate() {
                    if *successor == block {
                        for slot in slots.iter().rev() {
                            predecessor.arguments[edge].remove(*slot);
                        }
                    }
                }
            }
            for slot in slots.iter().rev() {
                self.blocks[index].params.remove(*slot);
            }
        }
        debug_assert!(
            self.blocks
                .iter()
                .flat_map(|block| block.arguments.iter().flatten())
                .all(|argument| !context[argument.vreg()]),
            "a context value reaches a parameter that does not always hold the context"
        );
    }
}
