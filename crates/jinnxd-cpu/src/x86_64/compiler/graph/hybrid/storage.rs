//! Mutable home locations are reused only while no old value owns them.
use super::*;

/// Split edges contain only a jump. Their parameters are copies, not new
/// mutable storage; follow them to the block that actually consumes the value.
pub(super) fn incoming(ir: &Ir, global: &[bool]) -> Vec<usize> {
    let mut next: Vec<_> = (0..ir.values).collect();
    for block in &ir.blocks {
        if block.successors.len() == 1
            && block.range.iter().all(|inst| {
                matches!(
                    ir.nodes[inst.index()].operation,
                    super::super::ir::Operation::Jump
                )
            })
        {
            let target = &ir.blocks[block.successors[0].index()];
            for (argument, parameter) in block.arguments[0].iter().zip(&target.params) {
                if !global[argument.vreg()]
                    && !global[parameter.vreg()]
                    && block.params.contains(argument)
                {
                    next[argument.vreg()] = parameter.vreg();
                }
            }
        }
    }
    for value in 0..ir.values {
        let mut end = value;
        for _ in 0..ir.blocks.len() {
            if next[end] == end {
                break;
            }
            end = next[end];
        }
        // A pure jump cycle has no consuming block. Keep its original storage.
        if next[end] == end {
            next[value] = end;
        }
    }
    next
}

pub(super) fn assign(
    ir: &Ir,
    global: &[bool],
    incoming: &[usize],
    slots: &mut usize,
) -> Vec<Allocation> {
    let mut storage = vec![Allocation::none(); ir.values];
    let mut homes = vec![
        Allocation::none();
        ir.mutable_homes
            .as_ref()
            .map_or(0, |homes| homes.identities.len())
    ];
    for parameter in ir.blocks.iter().flat_map(|block| &block.params) {
        let value = incoming[parameter.vreg()];
        if !storage[value].is_none() {
            continue;
        }
        // Lowering already names mutable guest homes (`Ir::mutable_homes`). Preserve
        // those identities instead of inferring them from operation lifetimes.
        // A value used directly across blocks still needs its own old version.
        let home = (!global[value])
            .then(|| {
                ir.mutable_homes
                    .as_ref()
                    .and_then(|homes| homes.origin(regalloc2::VReg::new(value, parameter.class())))
            })
            .flatten();
        storage[value] = if let Some(home) = home {
            if homes[home].is_none() {
                homes[home] = allocation_moves::slot(slots, parameter.class());
            }
            homes[home]
        } else {
            allocation_moves::slot(slots, parameter.class())
        };
    }
    storage
}

pub(super) struct MutableLocals {
    places: Vec<(usize, Allocation)>,
    sequence: usize,
}
impl MutableLocals {
    pub(super) fn new(
        ir: &Ir,
        global: &[bool],
        incoming: &mut [Allocation],
        slots: &mut usize,
    ) -> Self {
        if ir.locals.is_some() {
            return Self {
                places: Vec::new(),
                sequence: 0,
            };
        }
        let count = ir
            .mutable_homes
            .as_ref()
            .map_or(0, |homes| homes.identities.len());
        let mut places = vec![(0, Allocation::none()); count];
        if let Some(homes) = &ir.mutable_homes {
            for value in ir.blocks.iter().flat_map(|block| &block.params) {
                let place = if !global[value.vreg()]
                    && let Some(home) = homes.origin(*value)
                {
                    if places[home].1.is_none() {
                        places[home].1 = allocation_moves::slot(slots, value.class());
                    }
                    places[home].1
                } else {
                    allocation_moves::slot(slots, value.class())
                };
                incoming[value.vreg()] = place;
            }
        } else {
            // IR without recorded identities keeps the ordinary split-edge
            // forwarding rule and gives each consuming parameter private storage.
            let canonical = self::incoming(ir, global);
            let storage = assign(ir, global, &canonical, slots);
            for value in ir.blocks.iter().flat_map(|block| &block.params) {
                incoming[value.vreg()] = storage[canonical[value.vreg()]];
            }
        }
        Self {
            places,
            sequence: 0,
        }
    }
    pub(super) fn begin_block(&mut self) {
        self.sequence += 1;
    }
    pub(super) fn places<'a>(
        &'a self,
        ir: &'a Ir,
        value: usize,
        class: RegClass,
    ) -> impl Iterator<Item = Allocation> + 'a {
        ir.mutable_homes
            .as_ref()
            .into_iter()
            .flat_map(move |homes| {
                homes
                    .candidates(value)
                    .filter(move |&home| homes.identities[home].class() == class)
            })
            .map(|home| self.places[home])
            .filter(|&(sequence, _)| sequence == self.sequence)
            .map(|(_, place)| place)
    }
    pub(super) fn assign(&mut self, ir: &Ir, value: usize, class: RegClass, place: Allocation) {
        if let Some(homes) = &ir.mutable_homes {
            for home in homes
                .candidates(value)
                .filter(|&home| homes.identities[home].class() == class)
            {
                self.places[home] = (self.sequence, place);
            }
        }
    }
}

/// Only values actually resident in a slot constrain a local overwrite.
#[derive(Default)]
pub(super) struct LiveSlots {
    owners: Vec<usize>,
}
impl LiveSlots {
    pub(super) fn clear(&mut self) {
        self.owners.fill(usize::MAX);
    }
    pub(super) fn available(&self, place: Allocation, class: RegClass) -> bool {
        place.as_stack().is_some_and(|slot| {
            (slot.index()..slot.index() + if class == RegClass::Float { 2 } else { 1 }).all(
                |index| {
                    self.owners
                        .get(index)
                        .is_none_or(|&owner| owner == usize::MAX)
                },
            )
        })
    }
    pub(super) fn assign(&mut self, value: usize, place: Allocation, class: RegClass) {
        if let Some(slot) = place.as_stack() {
            let end = slot.index() + if class == RegClass::Float { 2 } else { 1 };
            if self.owners.len() < end {
                self.owners.resize(end, usize::MAX);
            }
            for owner in &mut self.owners[slot.index()..end] {
                debug_assert!(
                    *owner == usize::MAX || *owner == value,
                    "slot {:?} {class:?}: value{value} overwrites value{owner}",
                    slot
                );
                *owner = value;
            }
        }
    }
    pub(super) fn release(&mut self, value: usize, place: Allocation, class: RegClass) {
        if let Some(slot) = place.as_stack() {
            let end = slot.index() + if class == RegClass::Float { 2 } else { 1 };
            for owner in &mut self.owners[slot.index()..end] {
                if *owner == value {
                    *owner = usize::MAX;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86_64::compiler::graph::ir::{BasicBlock, Node, Operation};
    use regalloc2::{Block, Inst, InstRange, Operand, PRegSet, VReg};

    #[test]
    fn mutable_storage_reuse_keeps_value_used_after_result() {
        for class in [RegClass::Int, RegClass::Float] {
            for keep_old in [false, true] {
                for (length, known_origin) in [(1, false), (3, false), (1, true), (3, true)] {
                    let home = if class == RegClass::Int {
                        crate::x86_64::compiler::lower::Home::Scalar(0)
                    } else {
                        crate::x86_64::compiler::lower::Home::Vector(0)
                    };
                    let value = |n| VReg::new(n, class);
                    let node = |operands| Node {
                        operation: Operation::Jump,
                        operands,
                        clobbers: PRegSet::empty(),
                    };
                    let mut nodes = vec![
                        node(vec![Operand::reg_def(value(length + 4))]),
                        node(vec![]),
                    ];
                    nodes.extend((0..length).map(|n| {
                        node(vec![
                            Operand::reg_use(value(n)),
                            Operand::reg_def(value(n + 1)),
                        ])
                    }));
                    nodes.push(node(if keep_old {
                        vec![Operand::reg_use(value(0))]
                    } else {
                        vec![]
                    }));
                    // This independent chain has no incoming storage web.
                    nodes.push(node(vec![Operand::reg_def(value(length + 2))]));
                    nodes.push(node(vec![
                        Operand::reg_use(value(length + 2)),
                        Operand::reg_def(value(length + 3)),
                    ]));
                    nodes.push(node(vec![]));
                    let boundary = nodes.len();
                    nodes.push(node(vec![Operand::reg_use(value(length + 1))]));
                    let ir = Ir {
                        entry: 0,
                        nodes,
                        blocks: vec![
                            BasicBlock {
                                range: InstRange::new(Inst::new(0), Inst::new(2)),
                                params: vec![],
                                successors: vec![Block::new(1)],
                                predecessors: vec![],
                                arguments: vec![vec![value(length + 4)]],
                            },
                            BasicBlock {
                                range: InstRange::new(Inst::new(2), Inst::new(boundary)),
                                params: vec![value(0)],
                                successors: vec![Block::new(2)],
                                predecessors: vec![Block::new(0)],
                                arguments: vec![vec![value(length)]],
                            },
                            BasicBlock {
                                range: InstRange::new(Inst::new(boundary), Inst::new(boundary + 1)),
                                params: vec![value(length + 1)],
                                successors: vec![],
                                predecessors: vec![Block::new(1)],
                                arguments: vec![],
                            },
                        ],
                        homes: vec![home],
                        split_edges: Vec::new(),
                        locals: None,
                        mutable_homes: known_origin.then(|| {
                            let mut homes = super::super::super::ir::MutableHomes::new();
                            homes.bind(value(0), home);
                            homes.bind(value(length + 1), home);
                            for index in 1..=length {
                                homes.bind(value(index), home);
                            }
                            // A later copy may bind an older value to another
                            // home without changing its original allocation.
                            homes.bind(
                                value(0),
                                if class == RegClass::Int {
                                    crate::x86_64::compiler::lower::Home::Scalar(8)
                                } else {
                                    crate::x86_64::compiler::lower::Home::Vector(16)
                                },
                            );
                            homes
                        }),
                        values: length + 5,
                        events: vec![],
                        targets: vec![],
                        linked: true,
                        bounded: false,
                        polls: crate::x86_64::compiler::graph::ir::PollPublication::Stored,
                        call_flags: Default::default(),
                        native_memory: None,
                    };
                    let mut slots = 0;
                    let incoming: Vec<_> = (0..ir.values).collect();
                    let storage = assign(&ir, &vec![false; ir.values], &incoming, &mut slots);
                    assert!(storage[length].is_none());
                    assert!(!storage[length + 1].is_none());
                    assert_eq!(storage[0] == storage[length + 1], known_origin);
                    assert!(storage[length + 2].is_none());
                    assert!(storage[length + 3].is_none());
                    let width = if class == RegClass::Int { 1 } else { 2 };
                    assert_eq!(slots, width * if known_origin { 1 } else { 2 });
                    let mut environment =
                        crate::x86_64::compiler::environment(crate::x86_64::Abi::SystemV);
                    for class in 0..2 {
                        environment.preferred_regs_by_class[class] = environment
                            .preferred_regs_by_class[class]
                            .into_iter()
                            .take(4)
                            .collect();
                        environment.non_preferred_regs_by_class[class] = PRegSet::empty();
                    }
                    let output = run(&ir, &environment).unwrap();
                    let mut checker = regalloc2::checker::Checker::new(&ir, &environment);
                    checker.prepare(&output);
                    checker.run().unwrap();
                    if length > 1 {
                        let input = output
                            .edits
                            .iter()
                            .find_map(|(point, edit)| match edit {
                                regalloc2::Edit::Move { from, .. }
                                    if *point == ProgPoint::before(Inst::new(2))
                                        && from.as_stack().is_some() =>
                                {
                                    Some(*from)
                                }
                                _ => None,
                            })
                            .unwrap();
                        let result = output
                            .edits
                            .iter()
                            .find_map(|(point, edit)| match edit {
                                regalloc2::Edit::Move { to, .. }
                                    if *point == ProgPoint::after(Inst::new(2))
                                        && to.as_stack().is_some() =>
                                {
                                    Some(*to)
                                }
                                _ => None,
                            })
                            .unwrap();
                        assert_eq!(input == result, !keep_old);
                    }
                }
            }
        }
    }
}
