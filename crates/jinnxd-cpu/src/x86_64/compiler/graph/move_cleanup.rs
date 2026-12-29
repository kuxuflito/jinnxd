//! Remove full-width allocation transfers proved redundant on every incoming path.
#[cfg(test)]
mod tests;

use super::super::backend::Place;
use super::{
    emit::{Allocated, Plan},
    equality::{Equality, Partitions},
    ir::{Ir, Operation},
};
use regalloc2::{Block, OperandKind, PReg, RegClass};
use std::collections::{BTreeMap, VecDeque};

const REGISTER_LOCATIONS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Slot {
    start: u32,
    size: u32,
}
impl Slot {
    fn of(place: Place) -> Option<Self> {
        match place {
            Place::Stack(start) => Some(Self { start, size: 1 }),
            Place::VectorStack(start) => Some(Self { start, size: 2 }),
            _ => None,
        }
    }
    fn overlaps(self, other: Self) -> bool {
        u64::from(self.start) < u64::from(other.start) + u64::from(other.size)
            && u64::from(other.start) < u64::from(self.start) + u64::from(self.size)
    }
}
struct Locations {
    slots: BTreeMap<Slot, usize>,
    overlaps: BTreeMap<Slot, Vec<usize>>,
}
impl Locations {
    fn new(blocks: &[Vec<Allocated>]) -> Self {
        let mut slots = BTreeMap::new();
        for item in blocks.iter().flatten() {
            let places: &[Place] = match item {
                Allocated::Move { from, to } => &[*from, *to],
                Allocated::Swap { a, b } => &[*a, *b],
                Allocated::Node { places, .. } => places,
            };
            for slot in places.iter().copied().filter_map(Slot::of) {
                let next = REGISTER_LOCATIONS + slots.len();
                slots.entry(slot).or_insert(next);
            }
        }
        Self {
            slots,
            overlaps: BTreeMap::new(),
        }
    }
    fn count(&self) -> usize {
        REGISTER_LOCATIONS + self.slots.len()
    }
    fn index(&self, place: Place) -> usize {
        match place {
            Place::Register(register) => usize::from(register),
            Place::VectorRegister(register) => 16 + usize::from(register),
            place => self.slots[&Slot::of(place).unwrap()],
        }
    }
    fn kills(&mut self, place: Place, kills: &mut Vec<usize>) {
        if let Some(written) = Slot::of(place) {
            let overlaps = self.overlaps.entry(written).or_insert_with(|| {
                self.slots
                    .iter()
                    .filter_map(|(slot, index)| written.overlaps(*slot).then_some(*index))
                    .collect()
            });
            kills.extend_from_slice(overlaps);
        } else {
            kills.push(self.index(place));
        }
    }
}
fn register_location(register: PReg) -> usize {
    register.hw_enc()
        + if register.class() == RegClass::Float {
            16
        } else {
            0
        }
}

enum Transfer {
    Move { from: usize, to: usize },
    Swap { a: usize, b: usize },
    None,
}
struct Step {
    transfer: Transfer,
    kills: Vec<usize>,
}
impl Step {
    fn apply(&self, facts: &mut Equality) -> bool {
        match self.transfer {
            Transfer::Move { from, to } => {
                if facts.equal(from, to) {
                    return true;
                }
                let value = facts.values[from];
                for location in &self.kills {
                    facts.forget(*location);
                }
                facts.values[to] = value;
            }
            Transfer::Swap { a, b } => facts.values.swap(a, b),
            Transfer::None => {
                for location in &self.kills {
                    facts.forget(*location);
                }
            }
        }
        false
    }
}

fn steps(ir: &Ir, blocks: &[Vec<Allocated>], locations: &mut Locations) -> Vec<Vec<Step>> {
    blocks
        .iter()
        .zip(&ir.blocks)
        .map(|(block, source)| {
            let mut nodes = source
                .range
                .iter()
                .map(|inst| &ir.nodes[inst.index()])
                .filter(|node| !matches!(node.operation, Operation::LocalCopy));
            block
                .iter()
                .map(|item| {
                    let mut kills = Vec::new();
                    let transfer = match item {
                        Allocated::Move { from, to } => {
                            locations.kills(*to, &mut kills);
                            Transfer::Move {
                                from: locations.index(*from),
                                to: locations.index(*to),
                            }
                        }
                        Allocated::Swap { a, b } => Transfer::Swap {
                            a: locations.index(*a),
                            b: locations.index(*b),
                        },
                        Allocated::Node { places, .. } => {
                            let node = nodes.next().expect("allocated node has legalized source");
                            for (operand, place) in node.operands.iter().zip(places) {
                                if operand.kind() == OperandKind::Def {
                                    locations.kills(*place, &mut kills);
                                }
                            }
                            kills.extend(node.clobbers.into_iter().map(register_location));
                            Transfer::None
                        }
                    };
                    Step { transfer, kills }
                })
                .collect()
        })
        .collect()
}

fn incoming(
    ir: &Ir,
    index: usize,
    outputs: &[Equality],
    count: usize,
    scratch: &mut Partitions,
) -> Equality {
    let block = &ir.blocks[index];
    if index == 0 || block.predecessors.is_empty() {
        return Equality::new(count);
    }
    let mut facts = outputs[block.predecessors[0].index()].clone();
    for predecessor in &block.predecessors[1..] {
        facts.intersect(&outputs[predecessor.index()], scratch);
    }
    facts
}

pub(super) fn run(ir: &Ir, blocks: &mut [Vec<Allocated>]) {
    let mut locations = Locations::new(blocks);
    let steps = steps(ir, blocks, &mut locations);
    let count = locations.count();
    let mut scratch = Partitions::new(count);
    // Descend from top to the greatest fixed point. Entry has no equalities;
    // loop backedges can only retain facts supported by every predecessor.
    let mut outputs = vec![Equality::top(count); blocks.len()];
    let mut pending: VecDeque<_> = (0..blocks.len()).collect();
    let mut queued = vec![true; blocks.len()];
    while let Some(index) = pending.pop_front() {
        queued[index] = false;
        let mut facts = incoming(ir, index, &outputs, count, &mut scratch);
        for step in &steps[index] {
            step.apply(&mut facts);
        }
        facts.normalize(&mut scratch);
        if facts == outputs[index] {
            continue;
        }
        outputs[index] = facts;
        for successor in &ir.blocks[index].successors {
            let successor = successor.index();
            if !queued[successor] {
                queued[successor] = true;
                pending.push_back(successor);
            }
        }
    }
    // Establish facts from the immutable allocated program before deleting moves.
    for (index, block) in blocks.iter_mut().enumerate() {
        let mut facts = incoming(ir, index, &outputs, count, &mut scratch);
        let mut steps = steps[index].iter();
        block.retain(|_| !steps.next().unwrap().apply(&mut facts));
    }
}

pub(super) fn empty_edges(ir: &Ir, blocks: &[Vec<Allocated>]) -> Vec<(usize, usize)> {
    ir.split_edges
        .iter()
        .filter_map(|edge| {
            let index = edge.index();
            matches!(blocks[index].as_slice(), [Allocated::Node {
            operation: Operation::Jump, places,
        }] if places.is_empty())
            .then(|| (index, ir.blocks[index].successors[0].index()))
        })
        .collect()
}

pub(super) fn prune_edges(plan: &mut Plan, edges: &[(usize, usize)]) {
    if edges.is_empty() {
        return;
    }
    let mut indices: Vec<_> = (0..plan.blocks.len()).map(Some).collect();
    for (edge, _) in edges {
        indices[*edge] = None;
    }
    let mut retained = 0;
    for index in &mut indices {
        if index.is_some() {
            *index = Some(retained);
            retained += 1;
        }
    }
    // Splitting creates edges to pre-existing blocks, never to another split.
    let mut redirects = indices.clone();
    for (edge, successor) in edges {
        redirects[*edge] = Some(indices[*successor].expect("split target is a retained block"));
    }
    for block in &mut plan.successors {
        for successor in block {
            *successor = redirects[*successor].unwrap();
        }
    }
    for item in plan.blocks.iter_mut().flatten() {
        if let Allocated::Node {
            operation: Operation::Transfer { targets } | Operation::RouteBranch { targets, .. },
            ..
        } = item
        {
            for (_, target) in targets {
                *target = Block::new(redirects[target.index()].unwrap());
            }
        }
    }
    retain_blocks(&mut plan.blocks, &indices);
    retain_blocks(&mut plan.successors, &indices);
}

fn retain_blocks<T>(blocks: &mut Vec<T>, indices: &[Option<usize>]) {
    let mut index = 0;
    blocks.retain(|_| {
        let keep = indices[index].is_some();
        index += 1;
        keep
    });
}
