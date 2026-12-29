//! Baseline allocation by block-local use counts.
mod homes;
mod locals;
mod placement;
mod storage;
use super::{allocation_moves, ir::Ir};
use crate::x86_64::CompileError;
use homes::Homes;
use placement::Placement;
use regalloc2::{
    Allocation, MachineEnv, OperandConstraint as Constraint, OperandKind as Kind,
    OperandPos as Position, Output, PReg, ProgPoint, RegClass,
};

fn error(message: &str) -> CompileError {
    CompileError::Allocation(format!("hybrid allocator: {message}"))
}
fn index(register: PReg) -> usize {
    register.hw_enc() + register.class() as usize * 16
}
fn phase(kind: Kind, position: Position) -> usize {
    match (kind, position) {
        (Kind::Use, Position::Early) => 1,
        (Kind::Def, Position::Late) => 2,
        _ => 3,
    }
}
fn mask(register: PReg) -> u32 {
    1 << register.hw_enc()
}
fn free_scratch(
    available: [u32; 2],
    moves: &[(Allocation, Allocation, RegClass)],
    operands: &[Allocation],
) -> [Option<PReg>; 2] {
    let mut free = available;
    for location in moves
        .iter()
        .flat_map(|(from, to, _)| [*from, *to])
        .chain(operands.iter().copied())
    {
        if let Some(register) = location.as_reg() {
            free[register.class() as usize] &= !mask(register);
        }
    }
    std::array::from_fn(|class| {
        (free[class] != 0).then(|| {
            PReg::new(
                free[class].trailing_zeros() as usize,
                if class == 0 {
                    RegClass::Int
                } else {
                    RegClass::Float
                },
            )
        })
    })
}

fn transfer_edits(
    moves: &[(Allocation, Allocation, RegClass)],
    scratch: impl FnOnce() -> [Option<PReg>; 2],
    slots: &mut usize,
    mut emit: impl FnMut(regalloc2::Edit),
) {
    // Independent register transfers need no parallel-copy bookkeeping.
    // Dependent copies and stack-to-stack transfers retain the full resolver.
    if moves
        .iter()
        .any(|(from, to, _)| from.as_stack().is_some() && to.as_stack().is_some())
        || moves
            .iter()
            .any(|(_, to, _)| moves.iter().any(|(from, _, _)| from == to))
    {
        for edit in allocation_moves::resolve(moves, scratch(), slots) {
            emit(edit);
        }
        return;
    }
    for (index, &(from, to, _)) in moves.iter().enumerate() {
        if let Some(&(previous, _, _)) = moves[..index]
            .iter()
            .find(|(_, destination, _)| *destination == to)
        {
            assert_eq!(previous, from, "parallel copies disagree on destination");
        } else {
            emit(regalloc2::Edit::Move { from, to });
        }
    }
}
fn local_moves(
    moves: &[(Allocation, Allocation, RegClass)],
    scratch: impl FnOnce() -> [Option<PReg>; 2],
    point: ProgPoint,
    output: &mut Output,
) {
    transfer_edits(moves, scratch, &mut output.num_spillslots, |edit| {
        output.edits.push((point, edit));
    });
}

fn merge_edge_edits(
    local: &mut Vec<(ProgPoint, regalloc2::Edit)>,
    mut edges: Vec<(ProgPoint, u8, regalloc2::Edit)>,
) {
    // Graph blocks and local edits follow instruction order. Only edge copies
    // need sorting; incoming copies precede locals, outgoing copies follow them.
    debug_assert!(local.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    if edges.is_empty() {
        return;
    }
    edges.sort_by_key(|(point, stage, _)| (*point, *stage));
    let mut remaining = local.len();
    local.extend(edges.iter().map(|(point, _, edit)| (*point, edit.clone())));
    let mut edges = edges.into_iter().rev().peekable();
    for destination in (0..local.len()).rev() {
        let Some(&(point, stage, _)) = edges.peek() else {
            break;
        };
        if remaining != 0 && (local[remaining - 1].0, 1) > (point, stage) {
            remaining -= 1;
            local[destination] = local[remaining].clone();
        } else {
            let (point, _, edit) = edges.next().unwrap();
            local[destination] = (point, edit);
        }
    }
}

pub(super) fn run(ir: &Ir, environment: &MachineEnv) -> Result<Output, CompileError> {
    let mut output = Output::default();
    let mut values = homes::collect(ir, &mut output);
    let mut placement = Placement::new(ir, environment, output);
    for block in &ir.blocks {
        placement.place_block(ir, block, &mut values)?;
    }
    if !values.local_mode {
        emit_edge_moves(ir, &values, placement.preferred, &mut placement.output)?;
    }
    Ok(placement.output)
}

fn emit_edge_moves(
    ir: &Ir,
    values: &Homes,
    preferred: [u32; 2],
    output: &mut Output,
) -> Result<(), CompileError> {
    let mut edge_edits = Vec::new();
    // Phi temporaries are written on their own edge. Critical edges have
    // already been split by graph construction.
    for block in &ir.blocks {
        let last = block.range.last();
        let terminal_operands = !ir.nodes[last.index()].operands.is_empty();
        let start = output.inst_alloc_offsets[last.index()] as usize;
        let exit_operands = &output.allocs[start..start + ir.nodes[last.index()].operands.len()];
        let edge_moves: Vec<Vec<_>> = block
            .successors
            .iter()
            .zip(&block.arguments)
            .map(|(successor, arguments)| {
                arguments
                    .iter()
                    .zip(&ir.blocks[successor.index()].params)
                    .map(|(argument, parameter)| {
                        (
                            values.homes[values.id(*argument)],
                            values.incoming[values.id(*parameter)],
                            argument.class(),
                        )
                    })
                    .filter(|(from, to, _)| from != to)
                    .collect()
            })
            .collect();
        for (successor, moves) in block.successors.iter().zip(edge_moves) {
            let destination = &ir.blocks[successor.index()];
            let (point, stage, operands) = if block.successors.len() == 1 && !terminal_operands {
                (ProgPoint::before(block.range.last()), 2, exit_operands)
            } else {
                // A terminal still consumes its operands, including snapshot homes.
                // Its full parallel transfer belongs to the selected internal
                // destination, before that block loads its incoming locals.
                // Graph construction isolates destinations of operand-bearing terminals.
                if destination.predecessors.len() != 1 {
                    return Err(error("unsplit critical edge"));
                }
                (ProgPoint::before(destination.range.first()), 0, &[][..])
            };
            transfer_edits(
                &moves,
                || free_scratch(preferred, &moves, operands),
                &mut output.num_spillslots,
                |edit| edge_edits.push((point, stage, edit)),
            );
        }
    }
    merge_edge_edits(&mut output.edits, edge_edits);
    Ok(())
}

struct Occupied {
    owners: [[usize; 32]; 2],
    busy: [[u32; 2]; 2],
    shared: Vec<(usize, [u32; 2])>,
    sequence: usize,
}
impl Occupied {
    fn new(values: usize) -> Self {
        Self {
            owners: [[usize::MAX; 32]; 2],
            busy: [[0; 2]; 2],
            shared: vec![(usize::MAX, [0; 2]); values],
            sequence: 0,
        }
    }
    fn clear(&mut self) {
        self.busy = [[0; 2]; 2];
        self.sequence += 1;
    }
    fn clobber(&mut self, register: PReg) {
        self.owners[1][index(register)] = usize::MAX - 1;
        self.busy[1][register.class() as usize] |= mask(register);
    }
    fn free(&self, class: RegClass, timing: usize, value: usize) -> u32 {
        let class = class as usize;
        let (sequence, shared) = self.shared[value];
        let mut unavailable = 0;
        for (position, same) in shared.into_iter().enumerate() {
            if timing & (1 << position) != 0 {
                let same = if sequence == self.sequence { same } else { 0 };
                unavailable |= self.busy[position][class] & !same;
            }
        }
        !unavailable & 0xffff
    }
    fn assign(&mut self, register: PReg, timing: usize, value: usize) -> Result<(), CompileError> {
        let class = register.class() as usize;
        let (sequence, shared) = &mut self.shared[value];
        if *sequence != self.sequence {
            *sequence = self.sequence;
            *shared = [0; 2];
        }
        for (position, same) in shared.iter_mut().enumerate() {
            if timing & (1 << position) != 0 {
                let previous = self.owners[position][index(register)];
                if self.busy[position][class] & mask(register) != 0 && previous != value {
                    return Err(error("overlapping operand register constraints"));
                }
                self.owners[position][index(register)] = value;
                self.busy[position][class] |= mask(register);
                *same |= mask(register);
            }
        }
        Ok(())
    }
}
fn select_register(
    class: RegClass,
    timing: usize,
    value: usize,
    call_registers: [u32; 2],
    local_free: [u32; 2],
    temporary: [u32; 2],
    occupied: &Occupied,
) -> Result<PReg, CompileError> {
    let class_index = class as usize;
    let phase_free = occupied.free(class, timing, value);
    // Other local homes must survive even when this operation does not use
    // them. Prefer reserved temporaries and currently free local registers.
    let ordinary = phase_free & (temporary[class_index] | local_free[class_index]);
    // Typed macros can require more operands than a primitive operation.
    // Registers excluded from local homes by another instruction's fixed/call
    // contract are safe temporary storage while idle in this instruction.
    let free = if ordinary != 0 {
        ordinary
    } else {
        phase_free & call_registers[class_index]
    };
    if free == 0 {
        return Err(error("instruction exhausts spill temporaries"));
    }
    Ok(PReg::new(free.trailing_zeros() as usize, class))
}

#[cfg(test)]
mod tests {
    use super::super::super::{crc, ir::Operation as Scalar, lower, simd_features};
    use super::super::ir::{BasicBlock, Node, Operation};
    use super::*;
    use crate::{
        guest::{DecodedInstruction, ExecutionMode},
        x86_64::Abi,
    };
    use regalloc2::{Inst, InstRange, PRegSet};

    #[test]
    fn terminal_snapshots_survive_selected_parallel_edge_transfers() {
        use super::super::super::lower::Home;
        use super::super::ir::MutableHomes;
        use regalloc2::{Block, Operand, OperandConstraint, OperandKind, OperandPos, VReg};
        for (abi, internal_edges) in [
            (Abi::SystemV, 1),
            (Abi::SystemV, 2),
            (Abi::Windows, 1),
            (Abi::Windows, 2),
        ] {
            let value = |index| VReg::new(index, RegClass::Int);
            let late = |index| {
                Operand::new(
                    value(index),
                    OperandConstraint::Any,
                    OperandKind::Use,
                    OperandPos::Late,
                )
            };
            let node = |operation, operands| Node {
                operation,
                operands,
                clobbers: PRegSet::empty(),
            };
            let mut homes = MutableHomes::new();
            homes.bind(value(0), Home::Scalar(240));
            homes.bind(value(1), Home::Scalar(24));
            // The chosen edge requires simultaneous movement between reused
            // guest-home slots, while the terminal still consumes the old pair.
            for index in 0..internal_edges {
                homes.bind(value(2 + index * 6), Home::Scalar(24));
                homes.bind(value(3 + index * 6), Home::Scalar(240));
            }
            let mut nodes = vec![
                node(
                    Operation::Scalar(Scalar::ContextLoad),
                    vec![Operand::reg_def(value(7))],
                ),
                node(
                    Operation::Scalar(Scalar::Constant(111)),
                    vec![Operand::reg_def(value(4))],
                ),
                node(
                    Operation::Scalar(Scalar::Constant(222)),
                    vec![Operand::reg_def(value(5))],
                ),
                node(
                    Operation::Scalar(Scalar::Constant(1)),
                    vec![Operand::reg_def(value(6))],
                ),
                node(Operation::Jump, vec![]),
                node(
                    Operation::RouteBranch {
                        homes: vec![Home::Context, Home::Scalar(240), Home::Scalar(24)],
                        pc: 0x1000,
                        next: 0x1004,
                        mode: ExecutionMode::A64,
                        call: false,
                        returns: false,
                        branch: crate::a64::Branch::Conditional {
                            offset: 8,
                            condition: 0,
                        },
                        comparison: None,
                        nzcv: true,
                        targets: (0..internal_edges)
                            .map(|index| (0x1008 + index as u64 * 4, Block::new(2 + index)))
                            .collect(),
                    },
                    vec![
                        Operand::reg_use(value(6)),
                        Operand::reg_use_at_end(value(7)),
                        late(0),
                        late(1),
                    ],
                ),
            ];
            let mut blocks = vec![
                BasicBlock {
                    range: InstRange::new(Inst::new(0), Inst::new(5)),
                    params: vec![],
                    successors: vec![Block::new(1)],
                    predecessors: vec![],
                    arguments: vec![vec![value(4), value(5)]],
                },
                BasicBlock {
                    range: InstRange::new(Inst::new(5), Inst::new(6)),
                    params: vec![value(0), value(1)],
                    successors: (0..internal_edges)
                        .map(|index| Block::new(2 + index))
                        .collect(),
                    predecessors: vec![Block::new(0)],
                    arguments: vec![vec![value(0), value(1)]; internal_edges],
                },
            ];
            for index in 0..internal_edges {
                let instruction = nodes.len();
                nodes.push(node(
                    Operation::RouteBranch {
                        homes: vec![Home::Context, Home::Scalar(240), Home::Scalar(24)],
                        pc: 0x2000,
                        next: 0x2004,
                        mode: ExecutionMode::A64,
                        call: false,
                        returns: false,
                        branch: crate::a64::Branch::Direct {
                            offset: 4,
                            link: false,
                        },
                        comparison: None,
                        nzcv: true,
                        targets: vec![],
                    },
                    vec![
                        Operand::reg_use_at_end(value(7)),
                        late(2 + index * 6),
                        late(3 + index * 6),
                    ],
                ));
                blocks.push(BasicBlock {
                    range: InstRange::new(Inst::new(instruction), Inst::new(instruction + 1)),
                    params: vec![value(2 + index * 6), value(3 + index * 6)],
                    successors: vec![],
                    predecessors: vec![Block::new(1)],
                    arguments: vec![],
                });
            }
            let ir = Ir {
                entry: 0x1000,
                nodes,
                blocks,
                homes: vec![Home::Context, Home::Scalar(240), Home::Scalar(24)],
                mutable_homes: Some(homes),
                split_edges: Vec::new(),
                locals: None,
                values: 10,
                events: vec![],
                targets: vec![],
                linked: true,
                bounded: false,
                polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
                call_flags: Default::default(),
                native_memory: None,
            };
            let environment = crate::x86_64::compiler::environment(abi);
            let output = run(&ir, &environment).unwrap();
            // Check both the terminal's original values and each successor's
            // simultaneous assignments; no particular edit layout is required.
            let mut checker = regalloc2::checker::Checker::new(&ir, &environment);
            checker.prepare(&output);
            checker.run().unwrap();
        }
    }

    #[test]
    fn edge_merge_preserves_incoming_local_and_outgoing_copy_order() {
        let point = ProgPoint::before(Inst::new(1));
        let later = ProgPoint::after(Inst::new(1));
        let edit = |value| regalloc2::Edit::Move {
            from: Allocation::reg(PReg::new(value, RegClass::Int)),
            to: Allocation::reg(PReg::new(15, RegClass::Int)),
        };
        let mut local = vec![(point, edit(3)), (point, edit(4)), (later, edit(8))];
        merge_edge_edits(
            &mut local,
            vec![
                (later, 2, edit(9)),
                (point, 2, edit(5)),
                (point, 0, edit(1)),
                (point, 2, edit(6)),
                (point, 0, edit(2)),
            ],
        );
        let values: Vec<_> = local
            .into_iter()
            .map(|(_, edit)| match edit {
                regalloc2::Edit::Move { from, .. } => from.as_reg().unwrap().hw_enc(),
                regalloc2::Edit::Swap { .. } => unreachable!(),
            })
            .collect();
        assert_eq!(values, [1, 2, 3, 4, 5, 6, 8, 9]);
    }

    #[test]
    fn local_transfers_keep_dependencies_and_duplicate_fills() {
        for class in [RegClass::Int, RegClass::Float] {
            let a = Allocation::reg(PReg::new(0, class));
            let b = Allocation::reg(PReg::new(1, class));
            let mut slots = 0;
            let from = allocation_moves::slot(&mut slots, class);
            let to = allocation_moves::slot(&mut slots, class);
            for dependent in [false, true] {
                let mut locations =
                    std::collections::BTreeMap::from([(a, 11), (b, 22), (from, 33), (to, 44)]);
                let moves = if dependent {
                    vec![(a, b, class), (from, a, class), (b, to, class)]
                } else {
                    vec![(from, a, class), (b, to, class), (from, a, class)]
                };
                let old_slots = slots;
                let mut output = Output {
                    num_spillslots: slots,
                    ..Default::default()
                };
                let scratch_calls = std::cell::Cell::new(0);
                local_moves(
                    &moves,
                    || {
                        scratch_calls.set(scratch_calls.get() + 1);
                        [None; 2]
                    },
                    ProgPoint::before(Inst::new(0)),
                    &mut output,
                );
                assert_eq!(scratch_calls.get(), usize::from(dependent));
                if !dependent {
                    assert_eq!(output.edits.len(), 2);
                }
                for (_, edit) in output.edits {
                    match edit {
                        regalloc2::Edit::Move { from, to } => {
                            locations.insert(to, locations[&from]);
                        }
                        regalloc2::Edit::Swap { a, b } => {
                            let (a, b) = (Allocation::reg(a), Allocation::reg(b));
                            let (left, right) = (locations[&a], locations[&b]);
                            locations.insert(a, right);
                            locations.insert(b, left);
                        }
                    }
                }
                assert_eq!(locations[&a], 33);
                assert_eq!(locations[&b], if dependent { 11 } else { 22 });
                assert_eq!(locations[&to], 22);
                assert_eq!(output.num_spillslots, old_slots);
            }
        }
    }

    #[test]
    fn phase_masks_preserve_duplicate_values_and_late_clobbers() {
        for class in [RegClass::Int, RegClass::Float] {
            let first = PReg::new(0, class);
            let second = PReg::new(1, class);
            let mut occupied = Occupied::new(16);
            occupied.assign(first, 1, 7).unwrap();
            occupied.assign(first, 1, 7).unwrap();
            occupied.assign(second, 3, 7).unwrap();
            occupied.clobber(first);
            assert_eq!(occupied.free(class, 1, 7) & 3, 3);
            assert_eq!(occupied.free(class, 2, 7) & 3, 2);
            assert_eq!(occupied.free(class, 3, 8) & 3, 0);
            assert!(occupied.assign(second, 2, 8).is_err());
            occupied.clear();
            occupied.assign(first, 1, 7).unwrap();
            occupied.assign(first, 2, 8).unwrap();
            assert_eq!(occupied.free(class, 1, 7) & 1, 1);
            assert_eq!(occupied.free(class, 2, 7) & 1, 0);
        }
    }

    #[test]
    fn phase_masks_ignore_previous_instruction_owners() {
        for class in [RegClass::Int, RegClass::Float] {
            let register = PReg::new(0, class);
            let mut occupied = Occupied::new(3);
            occupied.assign(register, 3, 0).unwrap();
            occupied.clear();
            assert_eq!(occupied.free(class, 3, 1) & 1, 1);
            occupied.assign(register, 3, 1).unwrap();
            assert!(occupied.assign(register, 1, 0).is_err());
            occupied.clobber(register);
            assert!(occupied.assign(register, 2, 1).is_err());
            occupied.clear();
            occupied.assign(register, 3, 2).unwrap();
            assert_eq!(occupied.free(class, 3, 2) & 1, 1);
            assert_eq!(occupied.free(class, 3, 1) & 1, 0);
        }
    }

    #[test]
    fn table_macro_can_use_idle_call_registers_in_a_helper_block() {
        for abi in [Abi::SystemV, Abi::Windows] {
            let mut builder = lower::Builder::new_for_abi(abi);
            builder.simd_features = simd_features::Features::SSE2;
            let decoded = DecodedInstruction::decode(ExecutionMode::A64, 0x4e1f73ff).unwrap();
            assert!(builder.guest_instruction(decoded, 0x1000));
            assert!(
                builder
                    .ir
                    .nodes
                    .iter()
                    .any(|node| matches!(node.operation, Scalar::VectorTable { length: 4, .. }))
            );
            let crc = builder.ir.unary(Scalar::Constant(3), None);
            let data = builder.ir.unary(Scalar::Constant(7), None);
            builder
                .ir
                .crc(8, false, crc::Strategy::Software, crc, data, abi);
            let mut nodes: Vec<_> = builder
                .ir
                .nodes
                .into_iter()
                .map(|node| Node {
                    operation: Operation::Scalar(node.operation),
                    operands: node.operands,
                    clobbers: node.clobbers,
                })
                .collect();
            nodes.push(Node {
                operation: Operation::Transfer { targets: vec![] },
                operands: vec![],
                clobbers: PRegSet::empty(),
            });
            let end = nodes.len();
            let ir = Ir {
                entry: 0x1000,
                nodes,
                blocks: vec![BasicBlock {
                    range: InstRange::new(Inst::new(0), Inst::new(end)),
                    params: vec![],
                    successors: vec![],
                    predecessors: vec![],
                    arguments: vec![],
                }],
                homes: vec![],
                mutable_homes: None,
                split_edges: Vec::new(),
                locals: None,
                values: builder.ir.values,
                events: vec![],
                targets: vec![],
                linked: true,
                bounded: false,
                polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
                call_flags: Default::default(),
                native_memory: None,
            };
            let environment = super::super::super::environment(abi);
            let output = run(&ir, &environment).unwrap();
            let mut checker = regalloc2::checker::Checker::new(&ir, &environment);
            checker.prepare(&output);
            checker.run().unwrap();
        }
    }
}
