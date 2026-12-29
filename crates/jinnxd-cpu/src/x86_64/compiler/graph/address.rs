//! Fold pure address arithmetic into native memory operands.
use super::super::ir::{Binary, Operation as Scalar};
use super::ir::{Ir, Node, Operation};
use crate::{
    a64::{Shift, Width},
    x86_64::Abi,
};
use regalloc2::{Inst, InstRange, Operand, OperandKind, PRegSet, RegClass, VReg};

#[derive(Clone, Copy)]
enum Definition {
    Unknown,
    Constant(u64),
    Add(VReg, VReg),
    Offset(VReg, i32),
    Shift(VReg, u8),
    MemoryBase,
}

struct Address {
    base: VReg,
    index: Option<(VReg, u8)>,
    displacement: i32,
}

fn offset(value: VReg, definitions: &[Definition]) -> Option<(VReg, i32)> {
    match definitions[value.vreg()] {
        Definition::Offset(base, displacement) => Some((base, displacement)),
        Definition::Add(left, right) => {
            for (base, constant) in [(left, right), (right, left)] {
                if let Definition::Constant(value) = definitions[constant.vreg()]
                    && value == (i64::from(value as i32) as u64)
                {
                    return Some((base, value as i32));
                }
            }
            None
        }
        _ => None,
    }
}

fn decompose(value: VReg, definitions: &[Definition]) -> Address {
    let mut base = value;
    let mut displacement = 0i32;
    // A bounded walk covers nested pair/lane offsets without quadratic chains.
    for _ in 0..4 {
        let Some((input, next)) = offset(base, definitions) else {
            break;
        };
        let Some(sum) = displacement.checked_add(next) else {
            break;
        };
        base = input;
        displacement = sum;
    }
    let mut index = None;
    if let Definition::Add(left, right) = definitions[base.vreg()] {
        base = left;
        index = Some((right, 1));
        for (candidate, other) in [(right, left), (left, right)] {
            if let Definition::Shift(input, amount) = definitions[candidate.vreg()] {
                base = other;
                index = Some((input, 1 << amount));
                break;
            }
        }
        // x86 also accepts a displacement attached to the unscaled index.
        if let Some((input, 1)) = index
            && let Some((input, next)) = offset(input, definitions)
            && let Some(sum) = displacement.checked_add(next)
        {
            displacement = sum;
            index = Some((input, 1));
        }
    }
    Address {
        base,
        index,
        displacement,
    }
}

/// Gives the stores at `noticed`, guest PCs whose stores faulted on a write-notice page, the
/// noticed store form: they keep the guest address and take two scratch registers.
pub(super) fn notice_stores(ir: &mut Ir, noticed: &[u64]) {
    if ir.native_memory.is_none() || noticed.is_empty() {
        return;
    }
    for node in &mut ir.nodes {
        let Operation::Scalar(Scalar::GuestAccess {
            pc,
            write: true,
            noticed: form,
            ..
        }) = &mut node.operation
        else {
            continue;
        };
        if !noticed.contains(pc) {
            continue;
        }
        *form = true;
        for _ in 0..2 {
            node.operands
                .push(Operand::reg_temp(VReg::new(ir.values, RegClass::Int)));
            ir.values += 1;
        }
    }
}

pub(super) fn fold(ir: &mut Ir, abi: Abi) {
    if ir.native_memory.is_none() {
        return;
    }
    let mut definitions = vec![Definition::Unknown; ir.values];
    for node in &ir.nodes {
        let Operation::Scalar(operation) = node.operation else {
            continue;
        };
        let Some(destination) = node
            .operands
            .iter()
            .find(|op| op.kind() == OperandKind::Def)
        else {
            continue;
        };
        let input = |i: usize| node.operands[i].vreg();
        definitions[destination.vreg().vreg()] = match operation {
            Scalar::Constant(value) => Definition::Constant(value),
            Scalar::MemoryBase => Definition::MemoryBase,
            Scalar::Binary {
                operation: Binary::Add,
                width: Width::X64,
                flags: false,
            } => Definition::Add(input(0), input(1)),
            Scalar::BinaryImmediate {
                operation: Binary::Add,
                width: Width::X64,
                immediate,
            } => Definition::Offset(input(0), immediate),
            Scalar::Shift {
                shift: Shift::Left,
                amount: 0..=3,
                width: Width::X64,
            } => {
                let Scalar::Shift { amount, .. } = operation else {
                    unreachable!()
                };
                Definition::Shift(input(0), amount)
            }
            _ => Definition::Unknown,
        };
    }
    let old = std::mem::take(&mut ir.nodes);
    ir.nodes.reserve(old.len());
    let mut positions = Vec::with_capacity(old.len() + 1);
    for mut node in old {
        positions.push(ir.nodes.len());
        if let Operation::Scalar(Scalar::GuestAccess {
            displacement,
            scale,
            noticed: false,
            ..
        }) = &mut node.operation
        {
            let address = node.operands[0].vreg();
            let folded = decompose(address, &definitions);
            if folded.base != address {
                let pointer = if super::super::memory::uses_guest_segment(abi) {
                    Some(folded.base)
                } else if let Definition::Add(left, right) =
                    definitions[node.operands[1].vreg().vreg()]
                {
                    let memory_base = if left == address
                        && matches!(definitions[right.vreg()], Definition::MemoryBase)
                    {
                        Some(right)
                    } else if right == address
                        && matches!(definitions[left.vreg()], Definition::MemoryBase)
                    {
                        Some(left)
                    } else {
                        None
                    };
                    memory_base.map(|memory_base| {
                        let value = VReg::new(ir.values, RegClass::Int);
                        ir.values += 1;
                        ir.nodes.push(Node {
                            operation: Operation::Scalar(Scalar::Binary {
                                operation: Binary::Add,
                                width: Width::X64,
                                flags: false,
                            }),
                            operands: vec![
                                Operand::reg_use(folded.base),
                                Operand::reg_use(memory_base),
                                Operand::reg_reuse_def(value, 0),
                            ],
                            clobbers: PRegSet::empty(),
                        });
                        value
                    })
                } else {
                    None
                };
                if let Some(pointer) = pointer {
                    *displacement = folded.displacement;
                    node.operands[1] = Operand::reg_use_at_end(pointer);
                    if let Some((index, multiplier)) = folded.index {
                        *scale = multiplier;
                        node.operands.push(Operand::reg_use_at_end(index));
                    }
                }
            }
            // The guest address serves folding; native accesses use the pointer.
            node.operands.remove(0);
        }
        ir.nodes.push(node);
    }
    positions.push(ir.nodes.len());
    for block in &mut ir.blocks {
        block.range = InstRange::new(
            Inst::new(positions[block.range.first().index()]),
            Inst::new(positions[block.range.last().index() + 1]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CompiledGraph, emit::Allocated};
    use super::*;
    use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
    use crate::{
        guest::{ExecutionMode, GuestState, SemanticOptions},
        x86_64::compiler::Optimization,
    };
    use jinnxd_memory::{GuestBacking, MemoryTracker};
    use std::sync::{Arc, Mutex};

    #[test]
    fn folded_memory_operands_preserve_hot_reads_and_readback() {
        // Unfolded, immediate, negative, scaled and destination/base aliases,
        // each also run at addresses outside the view under both calling
        // conventions: the fault handler recovers the guest address from the
        // folded operand.
        for (word, displacement, scale) in [
            (0xf9400020u32, 0, 0),
            (0xf9400c20, 24, 0),
            (0xf85f8020, -8, 0),
            (0xf8627820, 0, 8),
            (0xf8627821, 0, 8),
            (0xf9000020, 0, 0),
            (0xf9000c20, 24, 0),
            (0xf81f8020, -8, 0),
            (0xf8227820, 0, 8),
        ] {
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let backing = GuestBacking::new(0x2000).unwrap();
                    let mut owner = native_memory::space(backing.clone(), 0x10000).unwrap();
                    owner.map(0x4000, 0, 0x2000).unwrap();
                    let tracker = MemoryTracker::new(0, 0x10000).unwrap();
                    tracker.notify_map(0x4000, 0x2000).unwrap();
                    let memory = Arc::new(
                        // SAFETY: this fixture retains the owner without replacing its storage;
                        // mapping transitions use the registration until all native views retire.
                        unsafe {
                            NativeMemory::register(tracker.clone(), Arc::new(Mutex::new(owner)))
                        }
                        .unwrap(),
                    );
                    let bytes: Arc<[u8]> = [word, 0xd4000001]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>()
                        .into();
                    let graph = CompiledGraph::compile_linked_owned(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        bytes,
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        500,
                        abi,
                        false,
                        None,
                        memory.native_view(),
                    )
                    .unwrap();
                    let shape: Vec<_> = graph
                        .plan
                        .blocks
                        .iter()
                        .flatten()
                        .filter_map(|node| match node {
                            Allocated::Node {
                                operation:
                                    Operation::Scalar(Scalar::GuestAccess {
                                        displacement,
                                        scale,
                                        ..
                                    }),
                                ..
                            } => Some((*displacement, *scale)),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(
                        shape,
                        [(displacement, scale)],
                        "{word:08x}/{abi:?}/{tier:?}"
                    );
                    let arithmetic = graph
                        .plan
                        .blocks
                        .iter()
                        .flatten()
                        .filter(|node| {
                            matches!(
                                node,
                                Allocated::Node {
                                    operation: Operation::Scalar(
                                        Scalar::Binary {
                                            operation: Binary::Add,
                                            ..
                                        } | Scalar::BinaryImmediate {
                                            operation: Binary::Add,
                                            ..
                                        } | Scalar::Shift { .. }
                                    ),
                                    ..
                                }
                            )
                        })
                        .count();
                    // Without the guest segment, the guest pointer adds the memory base; the
                    // segment addresses the guest address as it is.
                    let pointer_arithmetic = !super::super::super::memory::uses_guest_segment(abi);
                    assert_eq!(
                        arithmetic,
                        usize::from(pointer_arithmetic),
                        "hot address arithmetic {word:08x}/{abi:?}/{tier:?}"
                    );
                    let handle = tracker
                        .begin_tracking(0x4000, 0x1000, 0, jinnxd_memory::RegionFlags::NONE)
                        .unwrap();
                    handle
                        .register_action(Some(Arc::new({
                            let backing = backing.clone();
                            move |_, _| backing.write(0x100, &42u64.to_le_bytes()).unwrap()
                        })))
                        .unwrap();
                    for address in [0x4100u64, 0x4100] {
                        let mut state = GuestState {
                            pc: 0x1000,
                            ..Default::default()
                        };
                        state.registers.x[1] = address
                            .wrapping_sub_signed(i64::from(displacement))
                            .wrapping_sub(u64::from(scale) * 3);
                        state.registers.x[2] = 3;
                        let write = word & (1 << 22) == 0;
                        if write {
                            state.registers.x[0] = 123;
                        }
                        let before = state.clone();
                        graph
                            .execute_with_memory_and_system(
                                &mut state,
                                memory.as_ref(),
                                crate::guest::SystemRegisters::default(),
                            )
                            .unwrap();
                        if write {
                            let mut stored = [0; 8];
                            backing.read(0x100, &mut stored).unwrap();
                            assert_eq!(u64::from_le_bytes(stored), 123);
                            assert_eq!(state.registers.x[0], before.registers.x[0]);
                        } else {
                            assert_eq!(state.registers.x[(word & 31) as usize], 42);
                        }
                        if word & 31 != 1 {
                            assert_eq!(state.registers.x[1], before.registers.x[1]);
                        }
                        assert_eq!(state.registers.x[2], 3);
                    }
                    // An address that wraps into the guard below the view and
                    // one whose host address is non-canonical.
                    for outside in [0xffff_ffff_ffff_ff00u64, 0xd65f_03c0_9101_4458] {
                        let mut state = GuestState {
                            pc: 0x1000,
                            ..Default::default()
                        };
                        state.registers.x[1] = outside
                            .wrapping_sub_signed(i64::from(displacement))
                            .wrapping_sub(u64::from(scale) * 3);
                        state.registers.x[2] = 3;
                        let fault = graph
                            .execute_with_memory_and_system(
                                &mut state,
                                memory.as_ref(),
                                crate::guest::SystemRegisters::default(),
                            )
                            .unwrap_err()
                            .fault;
                        assert!(
                            matches!(
                                fault,
                                crate::guest::SemanticFault::MemoryAccess {
                                    address,
                                    error: jinnxd_memory::GuestMemoryError::OutOfRange,
                                    ..
                                } if address == outside
                            ) && state.pc == 0x1000,
                            "{word:08x}/{abi:?}/{tier:?}/{outside:#x}: {fault:?}"
                        );
                    }
                }
            }
        }
    }
}
