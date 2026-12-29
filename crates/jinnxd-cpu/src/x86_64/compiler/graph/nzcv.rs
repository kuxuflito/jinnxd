//! Packed NZCV values that already match context need no snapshot or store.
use super::super::{
    flags::{OFFSET, Packed},
    ir::Operation as Scalar,
    lower::Home,
};
use super::ir::{Ir, Operation};
use regalloc2::{Inst, InstRange, OperandKind};
use std::collections::HashSet;

impl Ir {
    pub(super) fn clean_nzcv(&mut self) {
        let Some(slot) = self.homes.iter().position(|home| *home == Home::Nzcv) else {
            return;
        };
        // A parameter is clean only when every incoming argument still equals
        // packed context. Starting true computes the conservative fixed point
        // through loops: any changed producer or context writer makes it false.
        let mut incoming = vec![true; self.blocks.len()];
        loop {
            let mut next = vec![true; self.blocks.len()];
            for (index, block) in self.blocks.iter().enumerate() {
                let mut clean = HashSet::new();
                if incoming[index]
                    && let Some(value) = block.params.get(slot)
                {
                    clean.insert(value.vreg());
                }
                for inst in block.range.iter() {
                    update_context(&self.nodes[inst.index()], &mut clean);
                }
                for (edge, target) in block.successors.iter().enumerate() {
                    next[target.index()] &= clean.contains(&block.arguments[edge][slot].vreg());
                }
            }
            if incoming == next {
                break;
            }
            incoming = next;
        }
        // Admission uses the same conservative template proof. Ordinary integer
        // definitions can be constant-folded NZCV values, so do not infer that
        // context is current from the absence of a packed arithmetic template.
        let mut current_in = vec![true; self.blocks.len()];
        loop {
            let mut next = vec![true; self.blocks.len()];
            for (index, block) in self.blocks.iter().enumerate() {
                let mut current = current_in[index];
                for inst in block.range.iter() {
                    context_current(&self.nodes[inst.index()].operation, &mut current);
                }
                for target in &block.successors {
                    next[target.index()] &= current;
                }
            }
            if current_in == next {
                break;
            }
            current_in = next;
        }
        let mut keep = vec![true; self.nodes.len()];
        for (index, block) in self.blocks.iter().enumerate() {
            let mut current = current_in[index];
            let mut clean = HashSet::new();
            if incoming[index]
                && let Some(value) = block.params.get(slot)
            {
                clean.insert(value.vreg());
            }
            for inst in block.range.iter() {
                let node = &mut self.nodes[inst.index()];
                if matches!(
                    node.operation,
                    Operation::Scalar(Scalar::PackedFlags(Packed::Store))
                ) && current
                    && clean.contains(&node.operands[1].vreg().vreg())
                {
                    keep[inst.index()] = false;
                }
                let prefix = node.operation.snapshot_prefix();
                if let Operation::Checkpoint { nzcv, .. }
                | Operation::BlockStart { nzcv, .. }
                | Operation::ExitCheck { nzcv, .. }
                | Operation::RouteBranch { nzcv, .. } = &mut node.operation
                    && current
                    && node
                        .operands
                        .get(prefix + slot)
                        .is_some_and(|operand| clean.contains(&operand.vreg().vreg()))
                {
                    *nzcv = false;
                    node.operands.remove(prefix + slot);
                }
                update_context(node, &mut clean);
                context_current(&node.operation, &mut current);
            }
        }
        // Only prune the NZCV parameter. Other guest-home propagation is not
        // part of this pass. Forwarding alone must not keep an old flag load.
        let mut needed = vec![false; self.blocks.len()];
        for (index, block) in self.blocks.iter().enumerate() {
            if let Some(parameter) = block.params.get(slot) {
                needed[index] = block.range.iter().any(|inst| {
                    keep[inst.index()]
                        && self.nodes[inst.index()].operands.iter().any(|operand| {
                            operand.kind() == OperandKind::Use && operand.vreg() == *parameter
                        })
                });
            }
        }
        loop {
            let mut changed = false;
            for (index, block) in self.blocks.iter().enumerate() {
                let Some(parameter) = block.params.get(slot) else {
                    continue;
                };
                if !needed[index]
                    && block.successors.iter().enumerate().any(|(edge, target)| {
                        needed[target.index()] && block.arguments[edge][slot] == *parameter
                    })
                {
                    needed[index] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for (index, block) in self.blocks.iter_mut().enumerate() {
            if !needed[index] && block.params.len() > slot {
                block.params.remove(slot);
            }
            for (edge, target) in block.successors.iter().enumerate() {
                if !needed[target.index()] {
                    block.arguments[edge].remove(slot);
                }
            }
        }
        let mut positions = vec![0];
        for retained in &keep {
            positions.push(positions.last().unwrap() + usize::from(*retained));
        }
        for block in &mut self.blocks {
            block.range = InstRange::new(
                Inst::new(positions[block.range.first().index()]),
                Inst::new(positions[block.range.last().index() + 1]),
            );
        }
        let mut index = 0;
        self.nodes.retain(|_| {
            let retained = keep[index];
            index += 1;
            retained
        });
    }
}

fn update_context(node: &super::ir::Node, clean: &mut HashSet<usize>) {
    match node.operation {
        Operation::Scalar(Scalar::Load32(OFFSET)) => {
            clean.insert(node.operands[1].vreg().vreg());
        }
        Operation::Scalar(Scalar::PackedFlags(Packed::Store)) => {
            let value = node.operands[1].vreg().vreg();
            if !clean.contains(&value) {
                clean.clear();
            }
            clean.insert(value);
        }
        Operation::Native { .. }
        | Operation::GuestCall { .. }
        | Operation::Scalar(Scalar::Inline { .. }) => clean.clear(),
        _ => {}
    }
}

// Native code consumes committed context; it cannot make an uncommitted SSA
// value current. Loads and pure vector/condition templates also preserve this
// fact. Other scalar results may represent a folded CCMP result, so conservatively
// require a packed store before permitting an omitted snapshot.
fn context_current(operation: &Operation, current: &mut bool) {
    match operation {
        Operation::Scalar(Scalar::PackedFlags(Packed::Store)) => *current = true,
        Operation::Scalar(
            Scalar::ContextArgument
            | Scalar::ContextLoad
            | Scalar::PinnedRead(_)
            | Scalar::PinnedWrite(_)
            | Scalar::Packed { .. }
            | Scalar::VectorPut { .. }
            | Scalar::VectorBlend { .. }
            | Scalar::Load(_)
            | Scalar::Load32(_)
            | Scalar::Load8(_)
            | Scalar::LoadVector(_)
            | Scalar::Store(_)
            | Scalar::Store32(_)
            | Scalar::Store8(_)
            | Scalar::StoreVector(_)
            | Scalar::VectorFromInteger { .. }
            | Scalar::VectorXor { .. }
            | Scalar::VectorZero { .. }
            | Scalar::VectorInsertLow { .. }
            | Scalar::VectorShift { .. }
            | Scalar::CarrylessMultiply { .. }
            | Scalar::PackedFlags(
                Packed::Condition(_)
                | Packed::Compare { .. }
                | Packed::Fp {
                    condition: Some(_), ..
                },
            ),
        ) => {}
        Operation::Scalar(_) => *current = false,
        _ => {}
    }
}

impl Ir {
    pub(super) fn clean_local_nzcv(&mut self) {
        let Some(slot) = self.homes.iter().position(|home| *home == Home::Nzcv) else {
            return;
        };
        let value = self
            .locals
            .as_ref()
            .unwrap()
            .locals
            .iter()
            .find(|(home, _)| *home == Home::Nzcv)
            .unwrap()
            .1
            .vreg();
        let mut incoming = vec![(true, true); self.blocks.len()];
        let mut clean = HashSet::new();
        loop {
            let mut next = vec![(true, true); self.blocks.len()];
            for (index, block) in self.blocks.iter().enumerate() {
                clean.clear();
                if incoming[index].0 {
                    clean.insert(value);
                }
                let mut current = incoming[index].1;
                for inst in block.range.iter() {
                    let node = &self.nodes[inst.index()];
                    update_local_context(node, &mut clean);
                    context_current(&node.operation, &mut current);
                }
                for target in &block.successors {
                    next[target.index()].0 &= clean.contains(&value);
                    next[target.index()].1 &= current;
                }
            }
            if next == incoming {
                break;
            }
            incoming = next;
        }
        let mut keep = vec![true; self.nodes.len()];
        for (index, block) in self.blocks.iter().enumerate() {
            clean.clear();
            if incoming[index].0 {
                clean.insert(value);
            }
            let mut current = incoming[index].1;
            for inst in block.range.iter() {
                let node = &mut self.nodes[inst.index()];
                if matches!(
                    node.operation,
                    Operation::Scalar(Scalar::PackedFlags(Packed::Store))
                ) && current
                    && clean.contains(&node.operands[1].vreg().vreg())
                {
                    keep[inst.index()] = false;
                }
                let prefix = node.operation.snapshot_prefix();
                if let Operation::Checkpoint { nzcv, .. }
                | Operation::BlockStart { nzcv, .. }
                | Operation::ExitCheck { nzcv, .. }
                | Operation::RouteBranch { nzcv, .. } = &mut node.operation
                    && current
                    && node
                        .operands
                        .get(prefix + slot)
                        .is_some_and(|operand| clean.contains(&operand.vreg().vreg()))
                {
                    *nzcv = false;
                    node.operands.remove(prefix + slot);
                }
                update_local_context(node, &mut clean);
                context_current(&node.operation, &mut current);
            }
        }
        let mut positions = vec![0];
        for retained in &keep {
            positions.push(positions.last().unwrap() + usize::from(*retained));
        }
        for block in &mut self.blocks {
            block.range = InstRange::new(
                Inst::new(positions[block.range.first().index()]),
                Inst::new(positions[block.range.last().index() + 1]),
            );
        }
        let mut index = 0;
        self.nodes.retain(|_| {
            let retained = keep[index];
            index += 1;
            retained
        });
    }
}

fn update_local_context(node: &super::ir::Node, clean: &mut HashSet<usize>) {
    let copy = matches!(node.operation, Operation::LocalCopy)
        && clean.contains(&node.operands[0].vreg().vreg());
    for operand in &node.operands {
        if operand.kind() == OperandKind::Def {
            clean.remove(&operand.vreg().vreg());
        }
    }
    if copy {
        clean.insert(node.operands[1].vreg().vreg());
    }
    update_context(node, clean);
}

#[cfg(test)]
mod tests {
    use super::super::{CompiledGraph, emit::Allocated};
    use super::*;
    use crate::{
        a64::Nzcv,
        guest::{ExecutionMode, FpException, GuestState, SemanticFault, SemanticOptions},
        x86_64::{
            Abi,
            compiler::{Optimization, flags},
        },
    };

    #[test]
    fn software_fp_trap_preserves_preceding_flags() {
        let options = SemanticOptions {
            fast_fp: false,
            ..SemanticOptions::SSE2_FAST_FP
        };
        // These cases enter the FP boundary with changed or constant
        // flags. A trap must expose that value, not the invocation's old NZCV.
        let cases: &[(&[u32], u32)] = &[
            (&[0x1e222020], 0xb0000000),
            (&[0xab020020, 0x14000001, 0x1e222020], 0x40000000),
            (&[0x1e222040, 0x14000001, 0x1e222020], 0x60000000),
            // ANDS clears C; CCMP.CS therefore selects constant NZCV=15.
            (&[0xea020020, 0xfa42202f, 0x1e222020], 0xf0000000),
        ];
        for &(words, old_flags) in cases {
            let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                for abi in [Abi::SystemV, Abi::Windows] {
                    for linked in [false, true] {
                        let graph = if linked {
                            CompiledGraph::compile_linked_for_abi(
                                0x1000,
                                0x1000,
                                ExecutionMode::A64,
                                bytes.clone().into(),
                                options,
                                tier,
                                500,
                                abi,
                            )
                            .unwrap()
                        } else {
                            CompiledGraph::compile_for_abi(
                                0x1000,
                                0x1000,
                                ExecutionMode::A64,
                                &bytes,
                                options,
                                tier,
                                abi,
                            )
                            .unwrap()
                        };
                        let mut initial = GuestState {
                            pc: 0x1000,
                            ..Default::default()
                        };
                        initial.registers.set_nzcv(Nzcv::from_bits(0xb0000000));
                        initial.registers.v[1][0] = 0x7f812345;
                        initial.registers.v[2][0] = 0x3f800000;
                        initial.registers.set_fpcr(1 << 8);
                        initial.registers.fpsr = 0x08000010;
                        let mut actual = initial.clone();
                        let mut expected = initial.clone();
                        expected.pc += (words.len() as u64 - 1) * 4;
                        expected.registers.set_nzcv(Nzcv::from_bits(old_flags));
                        let fault = graph.execute(&mut actual).unwrap_err();
                        assert!(
                            matches!(fault.fault, SemanticFault::UnsupportedFloatingPointTrap {
                        address, exception: FpException::InvalidOperation
                    } if address == expected.pc)
                        );
                        assert_eq!(actual, expected);
                        assert_eq!(actual.registers.packed_mode(), flags::enabled());
                    }
                }
            }
        }
    }
    #[test]
    fn allocated_compare_reads_fp_result_without_boundary() {
        // FADD S1,S1,S2; FCMP S1,S2. The comparison must use the new S1 value.
        let words: [u32; 2] = [0x1e222821, 0x1e222020];
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        for abi in [Abi::SystemV, Abi::Windows] {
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
                if flags::enabled() {
                    assert!(!graph.plan.blocks.iter().flatten().any(|item| matches!(
                        item,
                        Allocated::Node {
                            operation: Operation::Native { .. },
                            ..
                        }
                    )));
                }
                let mut initial = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                initial.registers.v[1] = [u64::from(1.0f32.to_bits()), u64::MAX];
                initial.registers.v[2] = [u64::from(2.0f32.to_bits()), 0x1234];
                initial.registers.fpsr = 0x08000010;
                let mut expected = initial.clone();
                expected.pc = 0x1008;
                expected.registers.v[1] = [u64::from(3.0f32.to_bits()), 0];
                expected
                    .registers
                    .set_nzcv(crate::a64::Nzcv::from_bits(0x20000000));
                let result = graph.execute(&mut initial).unwrap();
                assert_eq!(result.event, None);
                assert_eq!(initial, expected);
            }
        }
    }
}
