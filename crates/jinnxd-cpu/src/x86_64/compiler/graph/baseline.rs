//! Baseline homes are mutable locals. Immutable lowering values capture reads.
use super::super::{
    ir::Operation as Scalar,
    lower::{
        Builder, Home,
        locals::{Invalidation, LocalEvent, LocalOperation},
    },
};
use super::ir::{Ir, Node, Operation};
use crate::a64::A64State;
use regalloc2::{Block, Inst, InstRange, Operand, PRegSet, VReg};
use std::collections::{BTreeSet, HashMap};

mod flow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LocalId(pub usize);

pub(super) enum Event {
    Read {
        local: LocalId,
        value: VReg,
        context: VReg,
    },
    Write {
        local: LocalId,
        value: VReg,
    },
    Known {
        local: LocalId,
        value: VReg,
    },
    Snapshot {
        context: VReg,
    },
    Invalidate(Invalidation),
    Synchronize {
        home: Option<Home>,
        context: VReg,
    },
    SynchronizeLocal {
        local: Option<LocalId>,
        context: VReg,
    },
    JoinLocals(Vec<LocalId>),
    Start,
    Initialize {
        context: VReg,
    },
    Fork,
    Restore,
    Join(Vec<Home>),
}

#[derive(Default)]
pub(super) struct Program {
    pub events: Vec<(usize, Event)>,
    pub locals: Vec<(Home, VReg)>,
    catalog: Vec<Home>,
    indices: HashMap<Home, LocalId>,
    published: BTreeSet<Home>,
    published_ids: Vec<LocalId>,
    aliases: Vec<[Option<usize>; 2]>,
}

impl Program {
    pub fn append(&mut self, start: usize, events: impl IntoIterator<Item = LocalEvent>) {
        for event in events {
            let operation = match event.operation {
                LocalOperation::Read {
                    home,
                    value,
                    context,
                } => Event::Read {
                    local: self.intern(home),
                    value,
                    context,
                },
                LocalOperation::Write { home, value } => {
                    self.published.insert(home);
                    Event::Write {
                        local: self.intern(home),
                        value,
                    }
                }
                LocalOperation::Known { home, value } => Event::Known {
                    local: self.intern(home),
                    value,
                },
                LocalOperation::Snapshot { context } => Event::Snapshot { context },
                LocalOperation::Synchronize { home, context } => {
                    Event::Synchronize { home, context }
                }
                LocalOperation::Invalidate(invalidation) => Event::Invalidate(invalidation),
            };
            self.events.push((start + event.point, operation));
        }
    }

    fn intern(&mut self, home: Home) -> LocalId {
        *self.indices.entry(home).or_insert_with(|| {
            let id = LocalId(self.catalog.len());
            self.catalog.push(home);
            id
        })
    }

    fn retain_reachable(&mut self, ir: &Ir, postorder: &[Block]) {
        if postorder.len() == ir.blocks.len() {
            return;
        }
        // Block IDs need not follow instruction order after guarded lowering.
        let mut ranges: Vec<_> = postorder
            .iter()
            .map(|block| ir.blocks[block.index()].range)
            .collect();
        ranges.sort_unstable_by_key(|range| range.first().index());
        let mut range = 0;
        let mut used = vec![false; self.catalog.len()];
        self.events.retain(|(point, event)| {
            while range < ranges.len() && ranges[range].last().index() < *point {
                range += 1;
            }
            if range == ranges.len() || *point < ranges[range].first().index() {
                return false;
            }
            if let Event::Read { local, .. }
            | Event::Write { local, .. }
            | Event::Known { local, .. } = event
            {
                used[local.0] = true;
            }
            true
        });
        let mut remap = vec![None; self.catalog.len()];
        let catalog = std::mem::take(&mut self.catalog);
        self.indices.clear();
        self.published.clear();
        for (index, home) in catalog.into_iter().enumerate() {
            if used[index] {
                remap[index] = Some(self.intern(home));
            }
        }
        for (_, event) in &mut self.events {
            match event {
                Event::Read { local, .. } | Event::Known { local, .. } => {
                    *local = remap[local.0].unwrap();
                }
                Event::Write { local, .. } => {
                    *local = remap[local.0].unwrap();
                    self.published.insert(self.catalog[local.0]);
                }
                _ => {}
            }
        }
    }

    // Deferred targets must see homes first encountered in later blocks.
    fn finish(&mut self) {
        self.events.retain_mut(|(_, event)| {
            match event {
                Event::Synchronize { home, context } => {
                    let local = match home {
                        Some(home) => match self.indices.get(home) {
                            Some(local) => Some(*local),
                            None => return false,
                        },
                        None => None,
                    };
                    *event = Event::SynchronizeLocal {
                        local,
                        context: *context,
                    };
                }
                Event::Join(changed) => {
                    *event = Event::JoinLocals(
                        changed
                            .iter()
                            .map(|home| {
                                let home = if *home == Home::Scalar(super::super::flags::OFFSET) {
                                    Home::Nzcv
                                } else {
                                    *home
                                };
                                self.indices[&home]
                            })
                            .collect(),
                    );
                }
                _ => {}
            }
            true
        });
        // PC and mode stores belong to control flow, rather than snapshot homes.
        self.published
            .remove(&Home::Scalar(super::super::a32::pc_offset()));
        self.published
            .remove(&Home::Scalar(super::super::a32::relative(
                std::mem::offset_of!(crate::guest::GuestState, mode),
            )));
        self.published_ids = self
            .published
            .iter()
            .map(|home| self.indices[home])
            .collect();
        self.aliases = self
            .catalog
            .iter()
            .map(|home| aliases(&self.indices, *home))
            .collect();
    }
    #[cfg(test)]
    pub fn allocated(locals: Vec<(Home, VReg)>) -> Self {
        Self {
            locals,
            ..Self::default()
        }
    }
}

#[derive(Clone)]
struct State {
    valid: Vec<bool>,
    dirty: Vec<bool>,
}

struct Materializer {
    homes: Vec<Home>,
    aliases: Vec<[Option<usize>; 2]>,
    values: Vec<VReg>,
    nodes: Vec<Node>,
    state: State,
}
impl Materializer {
    fn copy(&mut self, from: VReg, to: VReg) {
        if from != to {
            self.nodes.push(Node {
                operation: Operation::LocalCopy,
                operands: vec![Operand::any_use(from), Operand::any_def(to)],
                clobbers: PRegSet::empty(),
            });
        }
    }
    fn synchronize(&mut self, index: usize, context: VReg) {
        if !self.state.valid[index] || !self.state.dirty[index] {
            return;
        }
        let home = self.homes[index];
        let operation = match home {
            Home::Vector(offset) => Scalar::StoreVector(offset),
            Home::Nzcv => Scalar::PackedFlags(super::super::flags::Packed::Store),
            Home::Scalar(offset) if super::super::a32::status_byte(offset) => {
                Scalar::Store8(offset)
            }
            Home::Scalar(offset) if scalar32(offset) => Scalar::Store32(offset),
            Home::Scalar(offset) => Scalar::Store(offset),
            _ => unreachable!(),
        };
        self.nodes.push(Node {
            operation: Operation::Scalar(operation),
            operands: vec![
                Operand::reg_use(context),
                Operand::reg_use(self.values[index]),
            ],
            clobbers: if home == Home::Scalar(Builder::flags_offset()) {
                [regalloc2::PReg::new(10, regalloc2::RegClass::Int)]
                    .into_iter()
                    .collect()
            } else {
                PRegSet::empty()
            },
        });
        self.state.dirty[index] = false;
    }
    fn read(&mut self, index: usize, context: VReg) {
        if self.state.valid[index] {
            return;
        }
        let aliases = self.aliases[index];
        for alias in aliases.into_iter().flatten() {
            self.synchronize(alias, context);
        }
        self.load(index, context);
    }
    fn load(&mut self, index: usize, context: VReg) {
        let operation = match self.homes[index] {
            Home::Vector(offset) => Scalar::LoadVector(offset),
            Home::Nzcv => Scalar::Load32(super::super::flags::OFFSET),
            Home::Scalar(offset) if super::super::a32::status_byte(offset) => Scalar::Load8(offset),
            Home::Scalar(offset) if scalar32(offset) => Scalar::Load32(offset),
            Home::Scalar(offset) => Scalar::Load(offset),
            _ => unreachable!(),
        };
        self.nodes.push(Node {
            operation: Operation::Scalar(operation),
            operands: vec![
                Operand::reg_use(context),
                Operand::reg_def(self.values[index]),
            ],
            clobbers: PRegSet::empty(),
        });
        self.state.valid[index] = true;
        self.state.dirty[index] = false;
    }
    fn write(&mut self, index: usize, value: VReg) {
        self.copy(value, self.values[index]);
        let aliases = self.aliases[index];
        for alias in aliases.into_iter().flatten() {
            self.state.valid[alias] = false;
            self.state.dirty[alias] = false;
        }
        self.state.valid[index] = true;
        self.state.dirty[index] = true;
    }
}
fn aliases(indices: &HashMap<Home, LocalId>, home: Home) -> [Option<usize>; 2] {
    let scalar = |offset| indices.get(&Home::Scalar(offset)).map(|index| index.0);
    match home {
        Home::Vector(offset) => [scalar(offset), scalar(offset + 8)],
        Home::Scalar(offset) => {
            let start =
                crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, v));
            let vector = (start..start + 512)
                .contains(&offset)
                .then(|| {
                    indices
                        .get(&Home::Vector(start + (offset - start) / 16 * 16))
                        .map(|index| index.0)
                })
                .flatten();
            [vector, None]
        }
        _ => [None, None],
    }
}

// Ordinary jumps carry no snapshot operands. Normalizing their homes would
// publish dirty aliases before a later write or actual snapshot needs them.
fn consumes_snapshot(operation: &Operation) -> bool {
    !matches!(
        operation,
        Operation::Jump | Operation::BlockStart { poll: false, .. }
    )
}

fn scalar32(offset: i32) -> bool {
    offset == Builder::flags_offset()
        || offset
            == crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, fpsr))
        || offset == crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET)
        || offset == super::super::a32::fp_flags_offset()
}

pub(super) fn materialize(ir: &mut Ir) -> Vec<Block> {
    let mut program = ir.locals.take().unwrap();
    let postorder = flow::postorder(ir);
    program.retain_reachable(ir, &postorder);
    program.finish();
    let validity = flow::incoming(ir, &program, &postorder);
    let published_ids = std::mem::take(&mut program.published_ids);
    program.indices = HashMap::new();
    let starts: HashMap<_, _> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.range.first().index(), index))
        .collect();
    let homes = std::mem::take(&mut program.catalog);
    let values: Vec<_> = homes
        .iter()
        .map(|home| {
            let value = VReg::new(ir.values, home.class());
            ir.values += 1;
            value
        })
        .collect();
    program.locals = homes.iter().copied().zip(values.iter().copied()).collect();
    ir.homes.extend(std::mem::take(&mut program.published));
    let mut dirty = vec![false; homes.len()];
    for local in &published_ids {
        dirty[local.0] = true;
    }
    let mut materializer = Materializer {
        state: State {
            valid: vec![true; homes.len()],
            dirty: dirty.clone(),
        },
        homes,
        aliases: std::mem::take(&mut program.aliases),
        values,
        nodes: Vec::new(),
    };
    // A local that leaves a block valid but reaches a successor whose merged
    // input is invalid (for example the continuation of an in-unit guest call
    // joined with a branch) must be in the context: the successor reloads it.
    let words = materializer.homes.len().div_ceil(64);
    let leaving: HashMap<usize, Vec<bool>> = ir
        .blocks
        .iter()
        .filter(|block| !block.successors.is_empty())
        .map(|block| {
            let invalid = (0..materializer.homes.len())
                .map(|index| {
                    block.successors.iter().any(|successor| {
                        validity[successor.index() * words + index / 64] & (1 << (index % 64)) == 0
                    })
                })
                .collect();
            (block.range.last().index(), invalid)
        })
        .collect();
    let mut states = Vec::<(State, Option<State>)>::new();
    let mut events = std::mem::take(&mut program.events).into_iter().peekable();
    let nodes = std::mem::take(&mut ir.nodes);
    let mut positions = Vec::with_capacity(nodes.len() + 1);
    let mut initialization = None;
    for (point, mut node) in nodes.into_iter().enumerate() {
        positions.push(materializer.nodes.len());
        while events.peek().is_some_and(|(at, _)| *at == point) {
            let (_, event) = events.next().unwrap();
            match event {
                Event::Synchronize { .. } | Event::Join(_) => {
                    unreachable!("unresolved local event")
                }
                Event::Start => {
                    let words = materializer.homes.len().div_ceil(64);
                    let valid = &validity[starts[&point] * words..][..words];
                    for (index, state) in materializer.state.valid.iter_mut().enumerate() {
                        *state = valid[index / 64] & (1 << (index % 64)) != 0;
                    }
                    materializer.state.dirty.clone_from(&dirty);
                }
                Event::Initialize { context } => {
                    initialization = Some((materializer.nodes.len(), context));
                }
                Event::Fork => states.push((materializer.state.clone(), None)),
                Event::Restore => {
                    let (before, body) = states.last_mut().unwrap();
                    *body = Some(std::mem::replace(&mut materializer.state, before.clone()));
                }
                Event::JoinLocals(changed) => {
                    let (_, body) = states.pop().unwrap();
                    let body = body.unwrap();
                    for index in 0..materializer.homes.len() {
                        materializer.state.valid[index] &= body.valid[index];
                        materializer.state.dirty[index] = materializer.state.valid[index]
                            && (materializer.state.dirty[index] || body.dirty[index]);
                    }
                    for local in changed {
                        let index = local.0;
                        materializer.state.valid[index] = true;
                        materializer.state.dirty[index] = true;
                        let aliases = materializer.aliases[index];
                        for alias in aliases.into_iter().flatten() {
                            materializer.state.valid[alias] = false;
                            materializer.state.dirty[alias] = false;
                        }
                    }
                }
                Event::Snapshot { context } => {
                    if consumes_snapshot(&node.operation) {
                        // A linked exit keeps any return predicate after the
                        // published snapshot, which its context leads.
                        let trailing = match node.operation {
                            Operation::ExitCheck { returns, .. } if ir.linked => {
                                usize::from(returns)
                            }
                            _ => 0,
                        };
                        let trailing = node.operands.split_off(node.operands.len() - trailing);
                        // An exit that elides the call-boundary flags leaves
                        // NZCV out of its snapshot; emission zips the homes
                        // without NZCV against these operands.
                        let nzcv = node.operation.snapshot_nzcv();
                        for local in &published_ids {
                            let index = local.0;
                            if !nzcv && materializer.homes[index] == Home::Nzcv {
                                continue;
                            }
                            materializer.read(index, context);
                            node.operands.push(Operand::new(
                                materializer.values[index],
                                regalloc2::OperandConstraint::Any,
                                regalloc2::OperandKind::Use,
                                regalloc2::OperandPos::Late,
                            ));
                        }
                        node.operands.extend(trailing);
                    }
                }
                Event::Read {
                    local,
                    value,
                    context,
                } => {
                    let index = local.0;
                    materializer.read(index, context);
                    materializer.copy(materializer.values[index], value);
                }
                Event::Write { local, value } => {
                    let index = local.0;
                    materializer.write(index, value);
                }
                Event::SynchronizeLocal { local, context } => {
                    if let Some(local) = local {
                        materializer.synchronize(local.0, context);
                    } else {
                        for index in 0..materializer.homes.len() {
                            materializer.synchronize(index, context);
                        }
                    }
                }
                Event::Known { local, value } => {
                    let index = local.0;
                    materializer.copy(value, materializer.values[index]);
                    materializer.state.valid[index] = true;
                    materializer.state.dirty[index] = false;
                }
                Event::Invalidate(invalidation) => {
                    for (index, home) in materializer.homes.iter().enumerate() {
                        if invalidation.affects(*home) {
                            materializer.state.valid[index] = false;
                            materializer.state.dirty[index] = false;
                        }
                    }
                }
            }
        }
        if let Some(invalid) = leaving.get(&point) {
            let (_, context) = initialization.expect("entry context precedes every block exit");
            for (index, invalid) in invalid.iter().enumerate() {
                if *invalid {
                    materializer.synchronize(index, context);
                }
            }
        }
        materializer.nodes.push(node);
    }
    positions.push(materializer.nodes.len());
    assert!(
        events.next().is_none(),
        "local event without a following instruction"
    );
    for block in &mut ir.blocks {
        block.range = InstRange::new(
            Inst::new(positions[block.range.first().index()]),
            Inst::new(positions[block.range.last().index() + 1]),
        );
    }
    ir.nodes = std::mem::take(&mut materializer.nodes);
    let needed = live_entry_homes(ir, &materializer.values, &postorder);
    let (point, context) = initialization.unwrap();
    for (index, needed) in needed.into_iter().enumerate() {
        if needed {
            materializer.load(index, context);
        }
    }
    let added = materializer.nodes.len();
    ir.nodes.splice(point..point, materializer.nodes);
    for (index, block) in ir.blocks.iter_mut().enumerate() {
        block.range = InstRange::new(
            Inst::new(block.range.first().index() + if index == 0 { 0 } else { added }),
            Inst::new(block.range.last().index() + 1 + added),
        );
    }
    ir.locals = Some(program);
    postorder
}

/// Ordinary backwards liveness handles repeated definitions of named locals.
/// The SSA use-count pruning remains separate for the optimized graph.
pub(super) fn prune(ir: &mut Ir) {
    use regalloc2::OperandKind::{Def, Use};
    let mut uses = vec![0usize; ir.values];
    for node in &ir.nodes {
        for operand in &node.operands {
            if operand.kind() == Use {
                uses[operand.vreg().vreg()] += 1;
            }
        }
    }
    for node in &mut ir.nodes {
        if let Operation::Scalar(operation) = &mut node.operation {
            super::super::flags::discard_capture(operation, &mut node.operands, |value| {
                uses[value.vreg()] != 0
            });
        }
    }
    let words = ir.values.div_ceil(64);
    let mut incoming = vec![0u64; ir.blocks.len() * words];
    let mut live = vec![0u64; words];
    let mut keep = vec![true; ir.nodes.len()];
    loop {
        let mut changed = false;
        for (index, block) in ir.blocks.iter().enumerate().rev() {
            live.fill(0);
            for successor in &block.successors {
                for (live, input) in live
                    .iter_mut()
                    .zip(&incoming[successor.index() * words..][..words])
                {
                    *live |= *input;
                }
            }
            for instruction in block.range.iter().rev() {
                let node = &ir.nodes[instruction.index()];
                let retained = !node.pure()
                    || node.operands.iter().any(|operand| {
                        operand.kind() == Def
                            && (live[operand.vreg().vreg() / 64]
                                & (1 << (operand.vreg().vreg() % 64))
                                != 0)
                    });
                keep[instruction.index()] = retained;
                if !retained {
                    continue;
                }
                for operand in &node.operands {
                    if operand.kind() == Def {
                        live[operand.vreg().vreg() / 64] &= !(1 << (operand.vreg().vreg() % 64));
                    }
                }
                for operand in &node.operands {
                    if operand.kind() == Use {
                        live[operand.vreg().vreg() / 64] |= 1 << (operand.vreg().vreg() % 64);
                    }
                }
            }
            let input = &mut incoming[index * words..][..words];
            if input != live {
                input.copy_from_slice(&live);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut positions = vec![0];
    for keep in &keep {
        positions.push(positions.last().unwrap() + usize::from(*keep));
    }
    for block in &mut ir.blocks {
        block.range = InstRange::new(
            Inst::new(positions[block.range.first().index()]),
            Inst::new(positions[block.range.last().index() + 1]),
        );
    }
    let mut index = 0;
    ir.nodes.retain(|_| {
        let retained = keep[index];
        index += 1;
        retained
    });
}

fn live_entry_homes(ir: &Ir, locals: &[VReg], postorder: &[Block]) -> Vec<bool> {
    use regalloc2::OperandKind::{Def, Use};
    let words = locals.len().div_ceil(64);
    let mut inputs = vec![0u64; ir.blocks.len() * words];
    let mut definitions = vec![0u64; inputs.len()];
    let base = ir.values - locals.len();
    for block in postorder {
        let index = block.index();
        let block = &ir.blocks[index];
        let input = &mut inputs[index * words..][..words];
        let defined = &mut definitions[index * words..][..words];
        for instruction in block.range.iter() {
            for kind in [Use, Def] {
                for operand in &ir.nodes[instruction.index()].operands {
                    if operand.kind() != kind {
                        continue;
                    }
                    let Some(local) = operand.vreg().vreg().checked_sub(base) else {
                        continue;
                    };
                    let (word, bit) = (local / 64, 1u64 << (local % 64));
                    if kind == Use {
                        input[word] |= bit & !defined[word];
                    } else {
                        defined[word] |= bit;
                    }
                }
            }
        }
    }
    let mut live = inputs.clone();
    loop {
        let mut changed = false;
        for block in postorder {
            let index = block.index();
            let block = &ir.blocks[index];
            for word in 0..words {
                let mut output = 0;
                for successor in &block.successors {
                    output |= live[successor.index() * words + word];
                }
                let offset = index * words + word;
                let next = inputs[offset] | (output & !definitions[offset]);
                changed |= live[offset] != next;
                live[offset] = next;
            }
        }
        if !changed {
            break;
        }
    }
    (0..locals.len())
        .map(|local| live[local / 64] & (1 << (local % 64)) != 0)
        .collect()
}

#[cfg(test)]
mod tests;
