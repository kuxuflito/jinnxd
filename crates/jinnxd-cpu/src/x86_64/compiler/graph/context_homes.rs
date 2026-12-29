//! Reuse native-context copies instead of spilling and reloading identical values.
use super::super::{backend::Place, ir::Operation as Scalar, lower::Home};
use super::{
    emit::{Allocated, Plan},
    equality::{Equality, Partitions},
    ir::Operation,
};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, PartialEq, Eq)]
struct Facts {
    equality: Equality,
    widths: Vec<u8>,
}
impl Facts {
    fn new(count: usize) -> Self {
        Self {
            equality: Equality::new(count),
            widths: vec![0; count],
        }
    }
    fn forget(&mut self, location: usize) {
        self.equality.forget(location);
    }
    fn copy(&mut self, from: usize, to: usize) {
        self.equality.copy(from, to);
    }
    fn equal(&self, left: usize, right: usize) -> bool {
        self.equality.equal(left, right)
    }
    fn copy_from(&mut self, other: &Self) {
        self.equality.copy_from(&other.equality);
        self.widths.copy_from_slice(&other.widths);
    }
    fn normalize(&mut self, scratch: &mut Partitions) {
        self.equality.normalize(scratch);
    }
    fn intersect(&mut self, other: &Self, scratch: &mut Partitions) -> bool {
        let mut changed = self.equality.intersect(&other.equality, scratch);
        for (width, incoming) in self.widths.iter_mut().zip(&other.widths) {
            if *width != *incoming {
                changed |= *width != 0;
                *width = 0;
            }
        }
        changed
    }
}
fn location(place: Place) -> usize {
    match place {
        Place::Register(register) => register as usize,
        Place::VectorRegister(register) => 16 + register as usize,
        Place::Stack(slot) | Place::VectorStack(slot) => 32 + slot as usize,
    }
}
fn stack(place: Place) -> Option<u32> {
    match place {
        Place::Stack(slot) | Place::VectorStack(slot) => Some(slot),
        _ => None,
    }
}
fn places(item: &Allocated) -> impl Iterator<Item = Place> + '_ {
    let (pair, rest) = match item {
        Allocated::Swap { a, b } => ([Some(*a), Some(*b)], &[][..]),
        Allocated::Move { from, to } => ([Some(*from), Some(*to)], &[][..]),
        Allocated::Node { places, .. } => ([None, None], places.as_slice()),
    };
    pair.into_iter().flatten().chain(rest.iter().copied())
}
fn guest(offset: i32, vector: bool) -> Option<usize> {
    if vector {
        (0..32)
            .find(|index| super::super::super::fp::vector_offset(*index as u8) == offset)
            .map(|index| index + 32)
    } else if (0..256).contains(&(offset - X0)) && (offset - X0) % 8 == 0 {
        Some((offset - X0) as usize / 8)
    } else {
        None
    }
}
/// X0's displacement; SP follows X30 (slots 0 to 31).
const X0: i32 = super::super::layout::registers(std::mem::offset_of!(crate::a64::A64State, x));
const _: () = assert!(
    std::mem::offset_of!(crate::a64::A64State, sp)
        == std::mem::offset_of!(crate::a64::A64State, x) + 31 * 8
);
fn offset(home: usize) -> i32 {
    if home < 32 {
        X0 + home as i32 * 8
    } else {
        super::super::super::fp::vector_offset((home - 32) as u8)
    }
}
/// The guest register a snapshot home names, if any.
fn guest_home(home: Home) -> Option<usize> {
    match home {
        Home::Scalar(offset) => guest(offset, false),
        Home::Vector(offset) => guest(offset, true),
        _ => None,
    }
}
fn snapshot<'a>(
    operation: &'a Operation,
    places: &'a [Place],
) -> Option<impl Iterator<Item = (Home, Place)> + 'a> {
    if places.is_empty() {
        return None;
    }
    match operation {
        // A branch between blocks of the unit publishes and observes nothing.
        Operation::RouteBranch {
            pc,
            next,
            call: false,
            branch,
            targets,
            ..
        } if super::ir::internal_targets(*pc, *next, *branch, targets) => return None,
        _ => {}
    }
    let prefix = operation.snapshot_prefix();
    Some(
        operation
            .snapshot_homes()?
            .iter()
            .copied()
            .zip(places.iter().copied().skip(prefix)),
    )
}
struct Analysis {
    slots: usize,
    context: usize,
    pointer: usize,
    polls: super::ir::PollPublication,
    /// The body keeps the context pointer in RDI (`Ir::keep_context_in_rdi`);
    /// otherwise the allocator places the entry's argument copy.
    compact: bool,
}
impl Analysis {
    fn inputs(
        &self,
        plan: &Plan,
        starts: &[usize],
        redirected: &[Option<usize>],
        scratch: &mut Partitions,
    ) -> Vec<Option<Facts>> {
        let mut facts = Facts::new(self.pointer + 1);
        facts.copy(self.pointer, 7);
        let mut inputs = vec![None; plan.blocks.len()];
        inputs[0] = Some(facts.clone());
        let mut pending = Worklist::new(plan.blocks.len(), [0]);
        while let Some(index) = pending.pop_front() {
            facts.copy_from(inputs[index].as_ref().unwrap());
            for (position, item) in plan.blocks[index].iter().enumerate() {
                if let Allocated::Move { from, .. } = item
                    && let Some(Some(home)) = redirected.get(starts[index] + position)
                {
                    facts.copy(location(*from), self.context + *home);
                }
                self.transfer(&mut facts, item);
            }
            facts.normalize(scratch);
            for successor in &plan.successors[index] {
                let changed = if let Some(input) = &mut inputs[*successor] {
                    input.intersect(&facts, scratch)
                } else {
                    inputs[*successor] = Some(facts.clone());
                    true
                };
                if changed {
                    pending.push_back(*successor);
                }
            }
        }
        inputs
    }

    fn address(
        &self,
        facts: &Facts,
        item: &Allocated,
        live_after: u32,
        destination: Option<Place>,
    ) -> Option<Address> {
        if let Some(register) = (0..16).find(|register| facts.equal(*register, self.pointer)) {
            return Some(Address {
                register: register as u8,
                reload: None,
            });
        }
        let (uses, definitions) = register_access(item);
        // The allocator never assigns the reserved registers, so allocation
        // liveness cannot see them: RDI carries the chain pointer through a
        // compact frame and pinned hosts carry guest registers.
        let reserved = super::super::call_convention::CONVENTION.reserved();
        let busy = live_after | uses | definitions | reserved | (1 << 4);
        let scratch = match destination {
            Some(Place::Register(register)) => Some(register),
            _ => (0..16).find(|register| busy & (1 << register) == 0),
        }?;
        let slot = (0..self.slots)
            .find(|slot| facts.widths[32 + slot] == 1 && facts.equal(32 + slot, self.pointer))?
            as u32;
        Some(Address {
            register: scratch,
            reload: Some(slot),
        })
    }
    fn transfer(&self, facts: &mut Facts, item: &Allocated) {
        if self.compact
            && let Allocated::Node {
                operation: Operation::Native { .. } | Operation::Scalar(Scalar::Inline { .. }),
                ..
            } = item
        {
            // `emit::register_file` copies the context into R11 first.
            facts.copy(self.pointer, 11);
        }
        match item {
            Allocated::Swap { a, b } => facts.equality.values.swap(location(*a), location(*b)),
            Allocated::Move { from, to } => {
                let width = |place| {
                    if matches!(place, Place::VectorStack(_)) {
                        2
                    } else {
                        1
                    }
                };
                let source = location(*from);
                let value = if stack(*from).is_none() || facts.widths[source] == width(*from) {
                    Some(facts.equality.values[source])
                } else {
                    None
                };
                let destination = location(*to);
                if let Some(slot) = stack(*to) {
                    // A 128-bit stack write destroys both scalar slots; a scalar
                    // write can destroy a vector beginning in the preceding slot.
                    if slot > 0 && facts.widths[destination - 1] != 1 {
                        facts.forget(destination - 1);
                        facts.widths[destination - 1] = 0;
                    }
                    if width(*to) == 2 && slot as usize + 1 < self.slots {
                        facts.forget(destination + 1);
                        facts.widths[destination + 1] = 0;
                    }
                    facts.widths[destination] = width(*to);
                }
                if let Some(value) = value {
                    facts.equality.values[destination] = value;
                } else {
                    facts.forget(destination);
                }
            }
            Allocated::Node {
                operation: Operation::Scalar(operation),
                places,
            } => {
                match operation {
                    Scalar::ContextArgument | Scalar::ContextLoad => {
                        facts.copy(self.pointer, location(places[0]))
                    }
                    Scalar::Load(displacement) | Scalar::LoadVector(displacement) => {
                        let destination = location(places[1]);
                        if facts.equal(location(places[0]), self.pointer) {
                            if let Some(home) =
                                guest(*displacement, matches!(operation, Scalar::LoadVector(_)))
                            {
                                facts.copy(self.context + home, destination);
                            } else {
                                facts.forget(destination);
                            }
                        } else {
                            facts.forget(destination);
                        }
                    }
                    Scalar::Store(displacement) | Scalar::StoreVector(displacement) => {
                        if let Some(home) =
                            guest(*displacement, matches!(operation, Scalar::StoreVector(_)))
                        {
                            if facts.equal(location(places[0]), self.pointer) {
                                facts.copy(location(places[1]), self.context + home);
                            } else {
                                facts.forget(self.context + home);
                            }
                        } else {
                            // Partial vector stores can overlap a full-vector home.
                            for home in 32..64 {
                                if (*displacement - offset(home)).unsigned_abs() < 16 {
                                    facts.forget(self.context + home);
                                }
                            }
                        }
                    }
                    Scalar::MemoryFence
                    | Scalar::MonitorStore(_)
                    | Scalar::PackedFlags(super::super::flags::Packed::Store) => {}
                    Scalar::Store8(_) | Scalar::Store32(_) => {
                        // Narrow state stores do not define a register. Clear
                        // guest facts conservatively when their offset aliases.
                        if let Scalar::Store8(displacement) | Scalar::Store32(displacement) =
                            operation
                        {
                            for home in 0..64 {
                                let width = if home < 32 { 8 } else { 16 };
                                if (*displacement - offset(home)).unsigned_abs() < width {
                                    facts.forget(self.context + home);
                                }
                            }
                        }
                    }
                    _ => {
                        if let Some(effects) = scalar_effects(*operation, places.len()) {
                            for (index, place) in places.iter().enumerate() {
                                if effects.definitions & (1 << index) != 0 {
                                    facts.forget(location(*place));
                                }
                            }
                            if effects.writes_context {
                                for home in 0..64 {
                                    facts.forget(self.context + home);
                                }
                            }
                        } else {
                            for register in 0..32 {
                                facts.forget(register);
                            }
                            for home in 0..64 {
                                facts.forget(self.context + home);
                            }
                        }
                    }
                }
                if let Some(effects) = scalar_effects(*operation, places.len()) {
                    for register in 0..32 {
                        if effects.clobbers & (1 << register) != 0 {
                            facts.forget(register);
                        }
                    }
                }
            }
            Allocated::Node { operation, places } => match operation {
                Operation::Checkpoint { poll: false, .. }
                | Operation::BlockStart { poll: false, .. }
                | Operation::Jump
                | Operation::Predicate
                | Operation::BlockCommit { next: None, .. } => {}
                Operation::EntryPoll
                | Operation::Checkpoint { poll: true, .. }
                | Operation::BlockStart { poll: true, .. } => {
                    let effects = operation_effects(operation, 0).unwrap();
                    for register in 0..32 {
                        if effects.clobbers & (1 << register) != 0 {
                            facts.forget(register);
                        }
                    }
                    match self.polls {
                        // A firing poll stores the pinned registers and its
                        // snapshot; a snapshot home keeps its fact only if it
                        // already holds the stored value. A stopping poll
                        // leaves the frame.
                        super::ir::PollPublication::Stored => {
                            for (offset, _) in
                                super::super::call_convention::CONVENTION.pinned_homes()
                            {
                                if let Some(home) = guest(offset, false) {
                                    facts.forget(self.context + home);
                                }
                            }
                            for (home, place) in snapshot(operation, places).into_iter().flatten() {
                                if let Some(home) = guest_home(home)
                                    && !facts.equal(location(place), self.context + home)
                                {
                                    facts.forget(self.context + home);
                                }
                            }
                        }
                        super::ir::PollPublication::Debugger => {
                            for home in 0..64 {
                                facts.forget(self.context + home);
                            }
                        }
                    }
                }
                Operation::SystemRead { .. } | Operation::InvalidateCache | Operation::Heat => {
                    let effects = operation_effects(operation, 1).unwrap();
                    for register in 0..32 {
                        if effects.clobbers & (1 << register) != 0 {
                            facts.forget(register);
                        }
                    }
                    // Native callbacks may replace the volatile return register.
                    facts.forget(0);
                }
                Operation::GuestCall { .. } => {
                    for location in 0..facts.equality.values.len() {
                        facts.forget(location);
                    }
                    // Fast callees preserve RDI.
                    if self.compact {
                        facts.copy(self.pointer, 7);
                    }
                }
                Operation::Native { decoded, .. } => {
                    for register in
                        super::ir::native_clobbers(*decoded, crate::x86_64::Abi::SystemV, true)
                    {
                        facts.forget(
                            register.hw_enc()
                                + if register.class() == regalloc2::RegClass::Float {
                                    16
                                } else {
                                    0
                                },
                        );
                    }
                    // Every other native, a trap's kernel callback included,
                    // may write guest registers into their context homes.
                    if !matches!(
                        decoded.semantics(),
                        crate::guest::Semantics::Noop
                            | crate::guest::Semantics::Barrier
                            | crate::guest::Semantics::ClearExclusive
                    ) {
                        for home in 0..64 {
                            facts.forget(self.context + home);
                        }
                    }
                }
                _ => facts.forget(10),
            },
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Address {
    pub register: u8,
    // Reuse an allocator spill when no physical register holds the pointer.
    pub reload: Option<u32>,
}
#[derive(Clone, Default)]
pub(super) struct Homes {
    pub spill: bool,
    pub omit: bool,
    pub store: Option<(Address, i32)>,
    pub slots: BTreeMap<u32, i32>,
    pub loads: BTreeMap<usize, (Address, i32)>,
}
fn admission(blocks: &[Vec<Allocated>]) -> (usize, bool) {
    let mut count = 0;
    let mut has_spill = false;
    for item in blocks.iter().flatten() {
        count += 1;
        has_spill |= matches!(item, Allocated::Move { to, .. } if stack(*to).is_some());
    }
    (count, has_spill && count <= 60_000)
}
pub(super) fn analyze(plan: &Plan) -> Vec<Homes> {
    // No context homes pass runs in debugger mode.
    if plan.polls == super::ir::PollPublication::Debugger {
        return Vec::new();
    }
    let (_, admitted) = admission(&plan.blocks);
    if !admitted {
        return Vec::new();
    }
    let slots = plan
        .blocks
        .iter()
        .flatten()
        .flat_map(places)
        .filter_map(stack)
        .max()
        .map_or(0, |slot| slot as usize + 2);
    let analysis = Analysis {
        slots,
        context: 32 + slots,
        pointer: 32 + slots + 64,
        polls: plan.polls,
        compact: plan.layout == super::frame::Frame::Compact,
    };
    let mut starts = Vec::with_capacity(plan.blocks.len());
    let mut count = 0;
    for block in &plan.blocks {
        starts.push(count);
        count += block.len();
    }
    let mut canonical = Partitions::new(analysis.pointer + 1);
    let inputs = analysis.inputs(plan, &starts, &[], &mut canonical);
    let mut facts = Facts::new(analysis.pointer + 1);
    let webs = webs(plan, slots);
    let live = context_liveness(plan);
    let registers = register_liveness(plan);
    let definitions = feeding_definitions(plan);
    let mut context_loads = BTreeMap::new();
    let mut feasible = BTreeMap::<usize, u64>::new();
    let mut candidates = BTreeMap::<usize, u64>::new();
    let mut required = BTreeMap::<usize, u64>::new();
    let mut recipe = 0;
    for (index, block) in plan.blocks.iter().enumerate() {
        let Some(input) = &inputs[index] else {
            recipe += block.len();
            continue;
        };
        facts.copy_from(input);
        for item in block {
            if let Allocated::Node {
                operation:
                    Operation::Scalar(Scalar::Load(displacement) | Scalar::LoadVector(displacement)),
                places,
            } = item
                && facts.equal(location(places[0]), analysis.pointer)
                && let Some(home) =
                    guest(*displacement, matches!(places[1], Place::VectorRegister(_)))
            {
                context_loads.insert(recipe, home);
            }
            if let Allocated::Move { from, to } = item
                && let Some(web) = webs.writes[recipe]
            {
                let vector = matches!(to, Place::VectorStack(_));
                let mut allowed = 0;
                let can_store = from.is_register()
                    && analysis
                        .address(&facts, item, registers[recipe], None)
                        .is_some();
                for home in if vector { 32..64 } else { 0..32 } {
                    let equal = facts.equal(location(*from), analysis.context + home);
                    if equal {
                        *candidates.entry(web).or_default() |= 1u64 << home;
                    }
                    if equal || can_store && live[recipe] & (1u64 << home) == 0 {
                        allowed |= 1u64 << home;
                    }
                }
                *feasible.entry(web).or_insert(u64::MAX) &= allowed;
            }
            if let Allocated::Move { from, to } = item
                && let Some(slot) = stack(*from)
                && let Some(web) = webs.read(recipe, slot)
                && analysis
                    .address(&facts, item, registers[recipe], Some(*to))
                    .is_none()
            {
                feasible.insert(web, 0);
            }
            let mut observe = |place: Place, allowed: u64| {
                if let Some(slot) = stack(place)
                    && let Some(web) = webs.read(recipe, slot)
                {
                    *required.entry(web).or_insert(u64::MAX) &= allowed;
                    if allowed.count_ones() == 1 {
                        *candidates.entry(web).or_default() |= allowed;
                    }
                }
            };
            match item {
                Allocated::Swap { .. } => {}
                Allocated::Move { from, to } => {
                    observe(*from, if to.is_register() { u64::MAX } else { 0 })
                }
                Allocated::Node { operation, places } => {
                    if let Some(values) = snapshot(operation, places) {
                        for (home, place) in values {
                            observe(place, guest_home(home).map_or(0, |home| 1u64 << home));
                        }
                    } else {
                        for place in places {
                            observe(*place, 0);
                        }
                    }
                }
            }
            analysis.transfer(&mut facts, item);
            recipe += 1;
        }
    }
    for (web, mask) in &mut candidates {
        // Choose the first candidate that is feasible in the original program, before the separate
        // validity/profitability rejection loop.
        *mask &= required.get(web).copied().unwrap_or(0)
            & feasible.get(web).copied().unwrap_or(u64::MAX);
    }
    let mut invalid_slots = std::collections::BTreeSet::new();
    let mut widths = BTreeMap::<u32, usize>::new();
    for item in plan.blocks.iter().flatten() {
        for place in places(item) {
            if let Some(slot) = stack(place) {
                let width = if matches!(place, Place::VectorStack(_)) {
                    2
                } else {
                    1
                };
                let previous = widths.entry(slot).or_insert(width);
                if *previous != width {
                    invalid_slots.insert(slot);
                }
                *previous = (*previous).max(width);
            }
        }
    }
    for (slot, width) in &widths {
        if *width == 2 && widths.contains_key(&(slot + 1)) {
            invalid_slots.insert(*slot);
            invalid_slots.insert(slot + 1);
        }
    }
    for (slot, web) in &webs.reads {
        if invalid_slots.contains(slot) {
            candidates.insert(*web, 0);
        }
    }
    let mut homes: BTreeMap<_, _> = candidates
        .into_iter()
        .filter(|(_, mask)| *mask != 0)
        .map(|(web, mask)| (web, mask.trailing_zeros() as usize))
        .collect();
    let weights = loop_weights(plan);
    // Adding a context write can invalidate another web's available copy.
    // Recompute the must facts after each rejection, with the original stack
    // writes retained as proof-only locations.
    for _ in 0..8 {
        let transformed;
        let inputs = if homes.is_empty() {
            &inputs
        } else {
            let redirected: Vec<_> = webs
                .writes
                .iter()
                .map(|web| web.and_then(|web| homes.get(&web).copied()))
                .collect();
            transformed = analysis.inputs(plan, &starts, &redirected, &mut canonical);
            &transformed
        };
        let mut rejected = std::collections::BTreeSet::new();
        let mut gains = BTreeMap::<usize, i64>::new();
        let mut reloads = BTreeMap::<usize, i64>::new();
        let mut actions = vec![Homes::default(); count];
        for (index, block) in plan.blocks.iter().enumerate() {
            let Some(input) = &inputs[index] else {
                continue;
            };
            facts.copy_from(input);
            for (position, item) in block.iter().enumerate() {
                let recipe = starts[index] + position;
                let address =
                    |destination| analysis.address(&facts, item, registers[recipe], destination);
                for (slot, web) in webs.reads(recipe) {
                    if let Some(home) = homes.get(web) {
                        if !facts.equal(32 + *slot as usize, analysis.context + *home) {
                            rejected.insert(*web);
                        }
                        actions[recipe].slots.insert(*slot, offset(*home));
                        if let Allocated::Move { to, .. } = item {
                            if let Some(address) = address(Some(*to)) {
                                actions[recipe]
                                    .loads
                                    .insert(recipe, (address, offset(*home)));
                                if address.reload.is_some() {
                                    *reloads.entry(*web).or_default() += weights[index];
                                }
                            } else {
                                rejected.insert(*web);
                            }
                        }
                    }
                }
                if let Allocated::Move { from, .. } = item
                    && let Some(web) = webs.writes[recipe]
                    && let Some(home) = homes.get(&web)
                {
                    if facts.equal(location(*from), analysis.context + *home) {
                        actions[recipe].spill = true;
                        *gains.entry(web).or_default() += weights[index];
                        if let Some(definition) = definitions[recipe]
                            && context_loads.get(&definition) == Some(home)
                            && only_feeds(
                                plan, &registers, &starts, index, definition, recipe, *from,
                            )
                        {
                            actions[definition].omit = true;
                            *gains.entry(web).or_default() += weights[index];
                        }
                    } else {
                        if live[recipe] & (1u64 << home) != 0 || !from.is_register() {
                            rejected.insert(web);
                        } else if let Some(address) = address(None) {
                            actions[recipe].store = Some((address, offset(*home)));
                            if address.reload.is_some() {
                                *reloads.entry(web).or_default() += weights[index];
                            }
                        } else {
                            rejected.insert(web);
                        }
                        facts.copy(location(*from), analysis.context + *home);
                    }
                }
                if let Allocated::Node {
                    operation:
                        Operation::Scalar(
                            Scalar::Store(displacement) | Scalar::StoreVector(displacement),
                        ),
                    places,
                } = item
                    && let Some(home) = guest(
                        *displacement,
                        matches!(
                            item,
                            Allocated::Node {
                                operation: Operation::Scalar(Scalar::StoreVector(_)),
                                ..
                            }
                        ),
                    )
                    && facts.equal(location(places[0]), analysis.pointer)
                    && facts.equal(location(places[1]), analysis.context + home)
                {
                    // Cleanup is independent of home selection. Profit belongs
                    // only to the selected web whose fill supplies this store.
                    actions[recipe].omit = true;
                    if let Some(definition) = definitions[recipe]
                        && let Allocated::Move { from, .. } = block[definition - starts[index]]
                        && let Some(slot) = stack(from)
                    {
                        let credited = webs
                            .read(definition, slot)
                            .filter(|web| homes.get(web) == Some(&home));
                        if let Some(web) = credited {
                            *gains.entry(web).or_default() += weights[index];
                        }
                        if only_feeds(
                            plan, &registers, &starts, index, definition, recipe, places[1],
                        ) {
                            actions[definition].loads.remove(&definition);
                            actions[definition].omit = true;
                            if let Some(web) = credited {
                                *gains.entry(web).or_default() += weights[index];
                            }
                        }
                    }
                }
                analysis.transfer(&mut facts, item);
            }
        }
        for web in homes.keys() {
            if gains.get(web).copied().unwrap_or(0) <= 2 * reloads.get(web).copied().unwrap_or(0) {
                rejected.insert(*web);
            }
        }
        if rejected.is_empty() {
            return actions;
        }
        for web in rejected {
            homes.remove(&web);
        }
    }
    Vec::new()
}

struct Webs {
    writes: Vec<Option<usize>>,
    reads: Vec<(u32, usize)>,
    read_starts: Vec<usize>,
}
impl Webs {
    fn reads(&self, recipe: usize) -> &[(u32, usize)] {
        &self.reads[self.read_starts[recipe]..self.read_starts[recipe + 1]]
    }
    fn read(&self, recipe: usize, slot: u32) -> Option<usize> {
        self.reads(recipe)
            .iter()
            .find_map(|(read, web)| (*read == slot).then_some(*web))
    }
}
fn webs(plan: &Plan, slots: usize) -> Webs {
    let count = plan.blocks.iter().map(Vec::len).sum::<usize>();
    let mut starts = Vec::with_capacity(plan.blocks.len());
    let mut writes = vec![None; count];
    let mut slot_of = Vec::new();
    let mut recipe = 0;
    for block in &plan.blocks {
        starts.push(recipe);
        for item in block {
            if let Allocated::Move { to, .. } = item
                && let Some(slot) = stack(*to)
            {
                writes[recipe] = Some(slot_of.len());
                slot_of.push(slot as usize);
            }
            recipe += 1;
        }
    }
    // A bit per spill, plus one undefined entry value per slot. Keeping the
    // entry values prevents a spill on only one predecessor from proving a fill.
    let unknown = slot_of.len();
    let words = (unknown + slots).div_ceil(64);
    let mut masks = vec![vec![0u64; words]; slots];
    let mut state = vec![0u64; words];
    for (slot, mask) in masks.iter_mut().enumerate() {
        let bit = unknown + slot;
        mask[bit / 64] |= 1 << (bit % 64);
        state[bit / 64] |= 1 << (bit % 64);
    }
    for (definition, slot) in slot_of.iter().enumerate() {
        masks[*slot][definition / 64] |= 1 << (definition % 64);
    }
    let step = |state: &mut [u64], definition: usize| {
        for (word, killed) in state.iter_mut().zip(&masks[slot_of[definition]]) {
            *word &= !killed;
        }
        state[definition / 64] |= 1 << (definition % 64);
    };
    let mut inputs = vec![None; plan.blocks.len()];
    inputs[0] = Some(state.clone());
    let mut pending = Worklist::new(plan.blocks.len(), [0]);
    while let Some(index) = pending.pop_front() {
        state.copy_from_slice(inputs[index].as_ref().unwrap());
        for definition in writes[starts[index]..starts[index] + plan.blocks[index].len()]
            .iter()
            .flatten()
        {
            step(&mut state, *definition);
        }
        for successor in &plan.successors[index] {
            let changed = if let Some(input) = &mut inputs[*successor] {
                let mut changed = false;
                for (old, incoming) in input.iter_mut().zip(&state) {
                    let combined = *old | incoming;
                    changed |= combined != *old;
                    *old = combined;
                }
                changed
            } else {
                inputs[*successor] = Some(state.clone());
                true
            };
            if changed {
                pending.push_back(*successor);
            }
        }
    }
    let mut parents: Vec<_> = (0..=unknown).collect();
    fn root(parents: &mut [usize], mut item: usize) -> usize {
        while parents[item] != item {
            parents[item] = parents[parents[item]];
            item = parents[item];
        }
        item
    }
    let mut reads = Vec::new();
    let mut read_starts = vec![0; count + 1];
    for (index, block) in plan.blocks.iter().enumerate() {
        if let Some(input) = &inputs[index] {
            state.copy_from_slice(input);
        }
        for (position, item) in block.iter().enumerate() {
            let recipe = starts[index] + position;
            let start = reads.len();
            read_starts[recipe] = start;
            if inputs[index].is_none() {
                writes[recipe] = None;
                continue;
            }
            let mut observe = |place| {
                let Some(slot) = stack(place) else { return };
                if reads[start..].iter().any(|(read, _)| *read == slot) {
                    return;
                }
                let mut first = None;
                for (word, (current, mask)) in state.iter().zip(&masks[slot as usize]).enumerate() {
                    let mut bits = current & mask;
                    while bits != 0 {
                        let definition = (word * 64 + bits.trailing_zeros() as usize).min(unknown);
                        bits &= bits - 1;
                        if let Some(first) = first {
                            let left = root(&mut parents, first);
                            let right = root(&mut parents, definition);
                            parents[left] = right;
                        } else {
                            first = Some(definition);
                        }
                    }
                }
                reads.push((slot, first.unwrap()));
            };
            if let Allocated::Move { from, .. } = item {
                observe(*from);
            } else {
                for place in places(item) {
                    observe(place);
                }
            }
            reads[start..].sort_unstable_by_key(|(slot, _)| *slot);
            if let Some(definition) = writes[recipe] {
                step(&mut state, definition);
            }
        }
    }
    read_starts[count] = reads.len();
    let invalid = root(&mut parents, unknown);
    for value in writes.iter_mut().flatten() {
        *value = root(&mut parents, *value);
    }
    let mut retained = 0;
    for recipe in 0..count {
        let start = read_starts[recipe];
        let end = read_starts[recipe + 1];
        read_starts[recipe] = retained;
        for index in start..end {
            let (slot, definition) = reads[index];
            let web = root(&mut parents, definition);
            if web != invalid {
                reads[retained] = (slot, web);
                retained += 1;
            }
        }
    }
    read_starts[count] = retained;
    reads.truncate(retained);
    Webs {
        writes,
        reads,
        read_starts,
    }
}

fn context_liveness(plan: &Plan) -> Vec<u64> {
    let mut live_in = vec![0; plan.blocks.len()];
    let before = |item: &Allocated, mut live: u64, terminal: bool| {
        match item {
            Allocated::Node {
                operation: Operation::Scalar(operation),
                ..
            } => match operation {
                Scalar::Load(displacement)
                | Scalar::LoadVector(displacement)
                | Scalar::Load32(displacement)
                | Scalar::Load8(displacement) => {
                    let width = match operation {
                        Scalar::LoadVector(_) => 16,
                        Scalar::Load32(_) => 4,
                        Scalar::Load8(_) => 1,
                        _ => 8,
                    };
                    for home in 0..64 {
                        let start = offset(home);
                        let end = start + if home < 32 { 8 } else { 16 };
                        if *displacement < end && start < *displacement + width {
                            live |= 1 << home;
                        }
                    }
                }
                Scalar::Store(offset) | Scalar::StoreVector(offset) => {
                    if let Some(home) = guest(*offset, matches!(operation, Scalar::StoreVector(_)))
                    {
                        live &= !(1 << home);
                    }
                }
                _ if scalar_effects(*operation, 0)
                    .is_none_or(|effects| effects.observes_context) =>
                {
                    live = u64::MAX
                }
                _ => {}
            },
            Allocated::Node { operation, places } => {
                // A snapshot's reader, including a paused thread's context
                // read at a poll, reads every home the snapshot does not
                // store from the context.
                if let Some(values) = snapshot(operation, places) {
                    let written = values
                        .filter_map(|(home, _)| guest_home(home))
                        .fold(0, |mask, home| mask | (1u64 << home));
                    if terminal && matches!(operation, Operation::RouteBranch { .. }) {
                        live &= !written;
                    }
                    live |= !written;
                }
                // A guest callee reads every register the caller did not
                // store before the call from its context home.
                if matches!(
                    operation,
                    Operation::Native { .. } | Operation::GuestCall { .. }
                ) {
                    live = u64::MAX;
                }
            }
            _ => {}
        }
        live
    };
    let mut predecessors = vec![Vec::new(); plan.blocks.len()];
    for (block, successors) in plan.successors.iter().enumerate() {
        for next in successors {
            predecessors[*next].push(block);
        }
    }
    let mut pending = Worklist::new(plan.blocks.len(), (0..plan.blocks.len()).rev());
    while let Some(index) = pending.pop_front() {
        let terminal = plan.successors[index].is_empty();
        let mut live = if terminal {
            u64::MAX
        } else {
            plan.successors[index]
                .iter()
                .fold(0, |live, next| live | live_in[*next])
        };
        for item in plan.blocks[index].iter().rev() {
            live = before(item, live, terminal);
        }
        if live != live_in[index] {
            live_in[index] = live;
            for predecessor in &predecessors[index] {
                pending.push_back(*predecessor);
            }
        }
    }
    let mut result = Vec::new();
    for (index, block) in plan.blocks.iter().enumerate() {
        let terminal = plan.successors[index].is_empty();
        let mut live = if terminal {
            u64::MAX
        } else {
            plan.successors[index]
                .iter()
                .fold(0, |live, next| live | live_in[*next])
        };
        let start = result.len();
        result.resize(start + block.len(), 0);
        for (position, item) in block.iter().enumerate().rev() {
            result[start + position] = live;
            live = before(item, live, terminal);
        }
    }
    result
}

fn physical(place: Place) -> u32 {
    match place {
        Place::Register(register) => 1 << register,
        Place::VectorRegister(register) => 1 << (16 + register),
        _ => 0,
    }
}

// Uses and definitions share the same GPR/XMM numbering as value facts.
fn register_access(item: &Allocated) -> (u32, u32) {
    match item {
        Allocated::Swap { a, b } => {
            let both = physical(*a) | physical(*b);
            (both, both)
        }
        Allocated::Move { from, to } => (physical(*from), physical(*to)),
        Allocated::Node { operation, places } => {
            let Some(effects) = operation_effects(operation, places.len()) else {
                return (u32::MAX, u32::MAX);
            };
            let mut uses = 0;
            let mut definitions = effects.clobbers;
            for (index, place) in places.iter().enumerate() {
                if index < 64 && effects.definitions & (1 << index) != 0 {
                    definitions |= physical(*place);
                } else {
                    uses |= physical(*place);
                }
            }
            (uses, definitions)
        }
    }
}

fn feeding_definitions(plan: &Plan) -> Vec<Option<usize>> {
    let mut result = Vec::new();
    for block in &plan.blocks {
        let mut last = [None; 32];
        for item in block {
            let source = match item {
                Allocated::Move { from, to } if stack(*to).is_some() => physical(*from),
                Allocated::Node {
                    operation: Operation::Scalar(Scalar::Store(_) | Scalar::StoreVector(_)),
                    places,
                } => physical(places[1]),
                _ => 0,
            };
            let recipe = result.len();
            result.push(if source == 0 {
                None
            } else {
                last[source.trailing_zeros() as usize]
            });
            let (_, mut definitions) = register_access(item);
            while definitions != 0 {
                last[definitions.trailing_zeros() as usize] = Some(recipe);
                definitions &= definitions - 1;
            }
        }
    }
    result
}

fn only_feeds(
    plan: &Plan,
    live_after: &[u32],
    starts: &[usize],
    block: usize,
    definition: usize,
    user: usize,
    source: Place,
) -> bool {
    let register = physical(source);
    register != 0
        && live_after[user] & register == 0
        && plan.blocks[block][definition + 1 - starts[block]..user - starts[block]]
            .iter()
            .all(|item| {
                let (uses, definitions) = register_access(item);
                (uses | definitions) & register == 0
            })
}

// Physical liveness uses each template's definitions and ABI clobbers.
// Unknown templates retain their operands conservatively.
fn register_liveness(plan: &Plan) -> Vec<u32> {
    let before = |item: &Allocated, live: u32| {
        let (uses, definitions) = register_access(item);
        (live & !definitions) | uses
    };
    let mut predecessors = vec![Vec::new(); plan.blocks.len()];
    for (block, successors) in plan.successors.iter().enumerate() {
        for next in successors {
            predecessors[*next].push(block);
        }
    }
    let mut inputs = vec![0; plan.blocks.len()];
    let mut pending = Worklist::new(plan.blocks.len(), (0..plan.blocks.len()).rev());
    while let Some(index) = pending.pop_front() {
        let mut live = plan.successors[index]
            .iter()
            .fold(0, |live, next| live | inputs[*next]);
        for item in plan.blocks[index].iter().rev() {
            live = before(item, live);
        }
        if live != inputs[index] {
            inputs[index] = live;
            for predecessor in &predecessors[index] {
                pending.push_back(*predecessor);
            }
        }
    }
    let mut result = Vec::new();
    for (index, block) in plan.blocks.iter().enumerate() {
        let mut live = plan.successors[index]
            .iter()
            .fold(0, |live, next| live | inputs[*next]);
        let start = result.len();
        result.resize(start + block.len(), 0);
        for (position, item) in block.iter().enumerate().rev() {
            result[start + position] = live;
            live = before(item, live);
        }
    }
    result
}

fn single_result(operation: Scalar) -> bool {
    matches!(
        operation,
        Scalar::MemoryBase
            | Scalar::ContextArgument
            | Scalar::ContextLoad
            | Scalar::PinnedRead(_)
            | Scalar::Constant(_)
            | Scalar::Load(_)
            | Scalar::Load32(_)
            | Scalar::Load8(_)
            | Scalar::LoadVector(_)
            | Scalar::Multiply(_)
            | Scalar::MultiplyImmediate { .. }
            | Scalar::CompareSelect { .. }
            | Scalar::MultiplyHigh { .. }
            | Scalar::Divide { .. }
            | Scalar::VariableShift { .. }
            | Scalar::LeadingZeros(_)
            | Scalar::ByteSwap(_)
            | Scalar::Select
            | Scalar::Binary { flags: false, .. }
            | Scalar::BinaryImmediate { .. }
            | Scalar::Shift { .. }
            | Scalar::Extend { .. }
            | Scalar::VectorZero { .. }
            | Scalar::VectorFromInteger { .. }
            | Scalar::VectorGet { .. }
            | Scalar::VectorExtract32 { .. }
            | Scalar::VectorBlend { .. }
            | Scalar::LaneGreater { .. }
            | Scalar::VectorAny { .. }
            | Scalar::VectorPut { .. }
            | Scalar::Packed { .. }
            | Scalar::Crc32(_)
            | Scalar::VectorXor { .. }
            | Scalar::VectorInsertLow { .. }
            | Scalar::VectorShift { .. }
            | Scalar::CarrylessMultiply { .. }
    )
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::super::CompiledGraph;
    use super::*;
    use crate::{
        guest::{ExecutionMode, SemanticOptions},
        x86_64::{Abi, compiler::Optimization},
    };
    use std::sync::Arc;

    fn graph(words: Vec<u32>) -> CompiledGraph {
        let bytes: Arc<[u8]> = words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
            .into();
        CompiledGraph::compile_linked_owned(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            bytes,
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Optimized,
            128,
            Abi::SystemV,
            false,
            None,
            None,
        )
        .unwrap()
    }

    fn plan(blocks: Vec<Vec<Allocated>>, successors: Vec<Vec<usize>>) -> Plan {
        Plan {
            bindings: None,
            entry: 0x1000,
            frame: 64,
            layout: super::super::frame::Frame::Helper,
            native_memory: None,
            checked_memory: false,
            accesses: Vec::new(),
            successors,
            blocks,
            targets: Vec::new(),
            linked: true,
            bounded: false,
            polls: super::super::ir::PollPublication::Stored,
            context_homes: true,
            call_flags: Default::default(),
            static_limit: 0,
            epilogues: Vec::new(),
        }
    }
    fn scalar(operation: Scalar, places: &[Place]) -> Allocated {
        Allocated::Node {
            operation: Operation::Scalar(operation),
            places: places.to_vec(),
        }
    }

    #[test]
    fn joined_spills_cross_bitsets_and_keep_undefined_paths() {
        use Place::{Register as R, Stack as S};
        for undefined in [false, true] {
            let mut blocks = vec![vec![
                scalar(Scalar::Load(offset(0)), &[R(7), R(0)]),
                scalar(Scalar::Load(offset(1)), &[R(7), R(1)]),
            ]];
            let mut successors = vec![(1..=70).collect()];
            let mut spills = Vec::new();
            let mut recipe = 2;
            for arm in 0..70 {
                let mut block = Vec::new();
                if !undefined || arm != 0 {
                    block.push(Allocated::Move {
                        from: R(0),
                        to: S(0),
                    });
                    spills.push((recipe, !undefined));
                    recipe += 1;
                }
                block.push(Allocated::Move {
                    from: R(1),
                    to: S(1),
                });
                spills.push((recipe, true));
                recipe += 1;
                blocks.push(block);
                successors.push(vec![71]);
            }
            blocks.push(vec![
                Allocated::Move {
                    from: S(0),
                    to: R(2),
                },
                scalar(Scalar::Store(offset(0)), &[R(7), R(2)]),
                Allocated::Move {
                    from: S(1),
                    to: R(3),
                },
                scalar(Scalar::Store(offset(1)), &[R(7), R(3)]),
            ]);
            successors.push(Vec::new());
            let actions = analyze(&plan(blocks, successors));
            for (spill, removed) in spills {
                assert_eq!(actions[spill].spill, removed);
            }
            assert_eq!(actions[recipe].omit, !undefined);
            assert_eq!(actions[recipe + 1].omit, !undefined);
            assert!(actions[recipe + 2].omit && actions[recipe + 3].omit);
        }
    }

    #[test]
    fn spill_scratch_skips_chain_register_and_pinned_hosts() {
        use Place::{Register as R, Stack as S};
        // X1 holds the spilled value on the first path. The second path makes
        // the spill a context store after the pointer left RDI, with every
        // lower GPR live, so the store needs a scratch for the pointer reload.
        let live = [1, 2, 3, 5, 6];
        let mut pressure: Vec<_> = live
            .iter()
            .map(|register| scalar(Scalar::Constant(*register as u64), &[R(*register)]))
            .collect();
        pressure.extend([
            scalar(Scalar::Constant(9), &[R(7)]),
            scalar(Scalar::Constant(7), &[R(0)]),
            Allocated::Move {
                from: R(0),
                to: S(0),
            },
        ]);
        let mut join = vec![
            Allocated::Move {
                from: S(1),
                to: R(10),
            },
            Allocated::Move {
                from: S(0),
                to: R(8),
            },
            scalar(Scalar::Store(offset(1)), &[R(10), R(8)]),
        ];
        for (index, register) in live.into_iter().enumerate() {
            join.push(scalar(
                Scalar::Store(offset(2 + index)),
                &[R(10), R(register)],
            ));
        }
        let plan = plan(
            vec![
                vec![
                    Allocated::Move {
                        from: R(7),
                        to: S(1),
                    },
                    scalar(Scalar::Load(offset(0)), &[R(7), R(0)]),
                    scalar(Scalar::Store(offset(1)), &[R(7), R(0)]),
                ],
                vec![Allocated::Move {
                    from: R(0),
                    to: S(0),
                }],
                pressure,
                join,
            ],
            vec![vec![1, 2], vec![3], vec![3], vec![]],
        );
        let actions = analyze(&plan);
        let (address, displacement) = actions[11]
            .store
            .expect("the spill becomes a context store");
        assert_eq!((displacement, address.reload), (offset(1), Some(1)));
        // RSP and every lower GPR are busy. The next allocation register would
        // be RDI, which holds the chain in a compact frame.
        let reserved = super::super::super::call_convention::CONVENTION.reserved();
        assert_eq!(reserved & (1 << 7), 1 << 7);
        assert_eq!(reserved & (1 << address.register), 0);
    }

    #[test]
    fn candidate_selection_skips_live_home_before_profitability() {
        use Place::{Register as R, Stack as S};
        let plan = plan(
            vec![
                vec![
                    scalar(Scalar::Load(offset(0)), &[R(7), R(0)]),
                    scalar(Scalar::Store(offset(1)), &[R(7), R(0)]),
                ],
                vec![Allocated::Move {
                    from: R(0),
                    to: S(0),
                }],
                vec![
                    scalar(Scalar::Constant(7), &[R(0)]),
                    Allocated::Move {
                        from: R(0),
                        to: S(0),
                    },
                ],
                vec![
                    Allocated::Move {
                        from: S(0),
                        to: R(2),
                    },
                    scalar(Scalar::Store(offset(1)), &[R(7), R(2)]),
                ],
            ],
            vec![vec![1, 2], vec![3], vec![3], vec![]],
        );
        let actions = analyze(&plan);
        // Both X0/X1 are original equal candidates. The second branch must
        // preserve live X0; X1 can hold the spill until its final publication.
        assert!(actions[2].spill);
        assert_eq!(
            actions[4].store.map(|(_, displacement)| displacement),
            Some(offset(1))
        );
        assert!(actions[5].omit && actions[6].omit);
    }

    #[test]
    fn guest_call_reads_unmodified_homes() {
        use Place::{Register as R, Stack as S};
        let call = Allocated::Node {
            operation: Operation::GuestCall {
                pc: 0x1100,
                next: 0x1104,
                mode: ExecutionMode::A64,
                branch: crate::a64::Branch::Direct {
                    offset: 0x100,
                    link: true,
                },
            },
            places: Vec::new(),
        };
        let plan = plan(
            vec![
                vec![
                    scalar(Scalar::Load(offset(1)), &[R(7), R(0)]),
                    Allocated::Move {
                        from: R(0),
                        to: S(0),
                    },
                ],
                vec![
                    Allocated::Move {
                        from: S(0),
                        to: R(2),
                    },
                    scalar(Scalar::Constant(7), &[R(2)]),
                    Allocated::Move {
                        from: R(2),
                        to: S(0),
                    },
                ],
                vec![call],
                vec![
                    scalar(Scalar::Constant(9), &[R(3)]),
                    scalar(Scalar::Store(offset(1)), &[R(7), R(3)]),
                ],
            ],
            vec![vec![1], vec![1, 2], vec![3], vec![]],
        );
        let actions = analyze(&plan);
        // The callee reads X1 from the context, so the loop's spill of a
        // different value must not be redirected into X1's slot.
        assert!(actions.get(4).is_none_or(|homes| homes.store.is_none()));
    }

    #[test]
    fn separated_scalar_and_vector_feeds_require_exclusive_dead_use() {
        for vector in [false, true] {
            let (source, fill, slot, home, load, store) = if vector {
                let home = offset(32);
                (
                    Place::VectorRegister(0),
                    Place::VectorRegister(2),
                    Place::VectorStack(0),
                    home,
                    Scalar::LoadVector(home),
                    Scalar::StoreVector(home),
                )
            } else {
                (
                    Place::Register(0),
                    Place::Register(2),
                    Place::Stack(0),
                    offset(0),
                    Scalar::Load(offset(0)),
                    Scalar::Store(offset(0)),
                )
            };
            let mut plan = plan(
                vec![vec![
                    scalar(load, &[Place::Register(7), source]),
                    scalar(Scalar::Constant(3), &[Place::Register(3)]),
                    Allocated::Move {
                        from: source,
                        to: slot,
                    },
                    Allocated::Move {
                        from: slot,
                        to: fill,
                    },
                    scalar(Scalar::Constant(4), &[Place::Register(4)]),
                    scalar(store, &[Place::Register(7), fill]),
                ]],
                vec![vec![]],
            );
            let actions = analyze(&plan);
            assert!(actions[0].omit && actions[2].spill && actions[3].omit && actions[5].omit);
            // A second consumer prevents deleting the feeding load, even when
            // the original spill and the later redundant store can disappear.
            plan.blocks[0][1] = scalar(store, &[Place::Register(7), source]);
            let actions = analyze(&plan);
            assert!(!actions[0].omit);
            assert!(actions[2].spill);
            // A live successor use likewise keeps the fill.
            plan.blocks.push(vec![scalar(
                if vector {
                    Scalar::StoreVector(home + 16)
                } else {
                    Scalar::Store(offset(1))
                },
                &[Place::Register(7), fill],
            )]);
            plan.successors = vec![vec![1], vec![]];
            let actions = analyze(&plan);
            assert!(!actions[3].omit);
        }
    }

    #[test]
    fn redundant_store_cleanup_does_not_require_an_eligible_home() {
        use Place::{Register as R, Stack as S};
        let plan = plan(
            vec![vec![
                scalar(Scalar::Constant(7), &[R(0)]),
                Allocated::Move {
                    from: R(0),
                    to: S(0),
                },
                Allocated::Move {
                    from: S(0),
                    to: R(2),
                },
                scalar(Scalar::Store(offset(0)), &[R(7), R(2)]),
                Allocated::Move {
                    from: S(0),
                    to: R(3),
                },
                scalar(Scalar::Constant(8), &[R(4)]),
                scalar(Scalar::Store(offset(0)), &[R(7), R(3)]),
            ]],
            vec![vec![]],
        );
        let actions = analyze(&plan);
        assert!(
            actions
                .iter()
                .all(|action| !action.spill && action.store.is_none() && action.slots.is_empty())
        );
        assert!(!actions[3].omit);
        assert!(actions[4].omit && actions[6].omit);
    }

    #[test]
    fn helper_clobbers_break_scalar_and_vector_feeding_definitions() {
        for source in [Place::Register(0), Place::VectorRegister(0)] {
            let load = if matches!(source, Place::VectorRegister(_)) {
                Scalar::LoadVector(offset(32))
            } else {
                Scalar::Load(offset(0))
            };
            let helper = scalar(
                Scalar::FpMathCall {
                    mode: 0,
                    double: false,
                    bits: 0,
                    signed: false,
                    abi: Abi::SystemV,
                },
                &[Place::VectorRegister(1), Place::VectorRegister(1)],
            );
            let plan = plan(
                vec![vec![
                    scalar(load, &[Place::Register(7), source]),
                    helper,
                    Allocated::Move {
                        from: source,
                        to: if matches!(source, Place::VectorRegister(_)) {
                            Place::VectorStack(0)
                        } else {
                            Place::Stack(0)
                        },
                    },
                ]],
                vec![vec![]],
            );
            let definitions = feeding_definitions(&plan);
            assert_eq!(definitions[2], Some(1));
            assert!(!only_feeds(
                &plan,
                &register_liveness(&plan),
                &[0],
                0,
                0,
                2,
                source
            ));
        }
    }

    #[test]
    fn vector_spill_and_scalar_pointer_overlaps_invalidate() {
        let analysis = Analysis {
            slots: 8,
            context: 40,
            pointer: 104,
            polls: super::super::ir::PollPublication::Debugger,
            compact: false,
        };
        let mut facts = Facts::new(105);
        facts.copy(analysis.pointer, 7);
        analysis.transfer(
            &mut facts,
            &Allocated::Move {
                from: Place::Register(7),
                to: Place::Stack(5),
            },
        );
        assert!(facts.equal(37, analysis.pointer));
        analysis.transfer(
            &mut facts,
            &Allocated::Move {
                from: Place::VectorRegister(0),
                to: Place::VectorStack(4),
            },
        );
        assert!(!facts.equal(37, analysis.pointer));
        assert_eq!(facts.widths[37], 0);
        analysis.transfer(
            &mut facts,
            &Allocated::Move {
                from: Place::Stack(5),
                to: Place::Register(1),
            },
        );
        assert!(!facts.equal(1, analysis.pointer));
        assert!(facts.equal(36, 16));
        analysis.transfer(
            &mut facts,
            &Allocated::Move {
                from: Place::Register(7),
                to: Place::Stack(5),
            },
        );
        assert!(!facts.equal(36, 16));
        assert_eq!(facts.widths[36], 0);
        analysis.transfer(
            &mut facts,
            &Allocated::Move {
                from: Place::VectorStack(4),
                to: Place::VectorRegister(1),
            },
        );
        assert!(!facts.equal(17, 16));
    }

    #[test]
    fn loop_poll_preserves_all_guest_registers() {
        let mut words = vec![0xd2800040]; // MOV X0, #2.
        for register in 1..31 {
            words.push(0x91000400 | register << 5 | register);
        }
        words.push(0xf1000400); // SUBS X0, X0, #1.
        words.push(0x54000001 | (((-31i32 as u32) & 0x7ffff) << 5));
        words.push(0xd4200000);
        let graph = graph(words);
        let mut state = crate::guest::GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        for register in 1..31 {
            state.registers.x[register] = register as u64;
        }
        let result = graph
            .execute_with_system(&mut state, crate::guest::SystemRegisters::default())
            .unwrap();
        assert!(result.event.is_some());
        assert_eq!(state.registers.x[0], 0);
        for register in 1..31 {
            assert_eq!(state.registers.x[register], register as u64 + 2);
        }
    }

    #[test]
    fn vector_spill_homes_preserve_all_lanes_in_count_free_code() {
        let mut words = Vec::new();
        for register in 0..31 {
            words.push(0x4e208400 | (31 << 16) | (register << 5) | register);
        }
        words.push(0xd4200000);
        let graph = graph(words);
        let actions = analyze(&graph.plan);
        assert!(actions.iter().any(|action| action.spill));
        let deleted_vector_loads = graph
            .plan
            .blocks
            .iter()
            .flatten()
            .zip(&actions)
            .filter(|(item, action)| {
                action.omit
                    && matches!(
                        item,
                        Allocated::Node {
                            operation: Operation::Scalar(Scalar::LoadVector(_)),
                            ..
                        }
                    )
            })
            .count();
        assert!(deleted_vector_loads > 0);
        let mut plain = graph.plan.clone();
        plain.context_homes = false;
        let (without, _) = super::super::emit::tests::encode_with_epilogues(
            &plain,
            Abi::SystemV,
            ExecutionMode::A64,
        )
        .unwrap();
        let (with, _) = super::super::emit::tests::encode_with_epilogues(
            &graph.plan,
            Abi::SystemV,
            ExecutionMode::A64,
        )
        .unwrap();
        assert!(with.len() < without.len());
        eprintln!(
            "vector context homes: {} -> {} bytes, {} deleted vector loads",
            without.len(),
            with.len(),
            deleted_vector_loads
        );
        let mut state = crate::guest::GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        for register in 0..32 {
            state.registers.v[register] = [u64::from_le_bytes([register as u8; 8]); 2];
        }
        let result = graph
            .execute_with_system(&mut state, crate::guest::SystemRegisters::default())
            .unwrap();
        assert!(result.event.is_some());
        for register in 0..31 {
            assert_eq!(
                state.registers.v[register],
                [u64::from_le_bytes([register as u8 + 31; 8]); 2]
            );
        }
        assert_eq!(state.registers.v[31], [u64::from_le_bytes([31; 8]); 2]);
    }

    #[test]
    fn admission_requires_an_actual_scalar_or_vector_spill() {
        for (register, slot) in [
            (Place::Register(0), Place::Stack(0)),
            (Place::VectorRegister(0), Place::VectorStack(0)),
        ] {
            let fill = Allocated::Move {
                from: slot,
                to: register,
            };
            assert_eq!(admission(&[vec![fill]]), (1, false));
            let spill = Allocated::Move {
                from: register,
                to: slot,
            };
            assert_eq!(admission(&[vec![spill]]), (1, true));
        }
    }

    #[test]
    fn spill_free_functions_keep_frame_size_without_home_actions() {
        let graph = graph(vec![0x91000400, 0xd4200000]);
        assert!(!admission(&graph.plan.blocks).1);
        let actions = analyze(&graph.plan);
        assert_eq!(actions.capacity(), 0);
        let mut plain = graph.plan.clone();
        plain.context_homes = false;
        let (without, _) = super::super::emit::tests::encode_with_epilogues(
            &plain,
            Abi::SystemV,
            ExecutionMode::A64,
        )
        .unwrap();
        let (with, _) = super::super::emit::tests::encode_with_epilogues(
            &graph.plan,
            Abi::SystemV,
            ExecutionMode::A64,
        )
        .unwrap();
        // The flag also selects the fast convention, whose poll calls the
        // register-preserving stub; the frame allocation is unchanged.
        let frame = |code: &[u8]| code[..4].to_vec();
        assert_eq!(&without[..3], [0x48, 0x83, 0xec]); // SUB RSP, imm8
        assert_eq!(frame(&with), frame(&without));
    }
}

struct Worklist {
    pending: VecDeque<usize>,
    queued: Vec<bool>,
}
impl Worklist {
    fn new(count: usize, initial: impl IntoIterator<Item = usize>) -> Self {
        let mut result = Self {
            pending: VecDeque::new(),
            queued: vec![false; count],
        };
        for index in initial {
            result.push_back(index);
        }
        result
    }
    fn push_back(&mut self, index: usize) {
        if !self.queued[index] {
            self.queued[index] = true;
            self.pending.push_back(index);
        }
    }
    fn pop_front(&mut self) -> Option<usize> {
        let index = self.pending.pop_front()?;
        self.queued[index] = false;
        Some(index)
    }
}

// Loop nesting from retreating edges, weighted 8^depth with the depth capped at 4.
fn loop_weights(plan: &Plan) -> Vec<i64> {
    let count = plan.blocks.len();
    let mut states = vec![0; count];
    let mut stack = vec![(0, 0)];
    states[0] = 1;
    let mut tails = BTreeMap::<usize, Vec<usize>>::new();
    let mut predecessors = vec![Vec::new(); count];
    for (block, successors) in plan.successors.iter().enumerate() {
        for next in successors {
            predecessors[*next].push(block);
        }
    }
    while let Some((block, next)) = stack.pop() {
        if let Some(successor) = plan.successors[block].get(next).copied() {
            stack.push((block, next + 1));
            if states[successor] == 0 {
                states[successor] = 1;
                stack.push((successor, 0));
            } else if states[successor] == 1 {
                tails.entry(successor).or_default().push(block);
            }
        } else {
            states[block] = 2;
        }
    }
    let mut depths = vec![0u32; count];
    for (header, tails) in tails {
        let mut members = vec![false; count];
        members[header] = true;
        let mut pending = Vec::new();
        for tail in tails {
            if !members[tail] {
                members[tail] = true;
                pending.push(tail);
            }
        }
        while let Some(block) = pending.pop() {
            for predecessor in &predecessors[block] {
                if !members[*predecessor] {
                    members[*predecessor] = true;
                    pending.push(*predecessor);
                }
            }
        }
        for (depth, member) in depths.iter_mut().zip(members) {
            if member {
                *depth += 1;
            }
        }
    }
    depths
        .into_iter()
        .map(|depth| 1 << (3 * depth.min(4)))
        .collect()
}

// Shared by must-equality and physical liveness. Typed helper integrations add
// their result positions and ABI clobbers here; passing guest values to a pure
// helper does not imply that it observes or mutates the guest context.
struct Effects {
    definitions: u64,
    clobbers: u32,
    observes_context: bool,
    writes_context: bool,
}
fn operation_effects(operation: &Operation, count: usize) -> Option<Effects> {
    match operation {
        Operation::Scalar(operation) => scalar_effects(*operation, count),
        // Context homes are admitted only for unbounded SystemV production bodies.
        Operation::SystemRead { .. } | Operation::InvalidateCache | Operation::Heat => {
            Some(Effects {
                definitions: u64::from(matches!(operation, Operation::SystemRead { .. })),
                clobbers: u32::from(super::super::crc::integer_clobbers(
                    crate::x86_64::Abi::SystemV,
                )) | 0xffff0000,
                observes_context: false,
                writes_context: false,
            })
        }
        Operation::EntryPoll
        | Operation::Checkpoint { poll: true, .. }
        | Operation::BlockStart { poll: true, .. } => Some(Effects {
            definitions: 0,
            clobbers: if super::super::call_convention::CONVENTION
                .poll_stub(crate::x86_64::Abi::SystemV)
            {
                1
            } else {
                u32::from(super::super::crc::integer_clobbers(
                    crate::x86_64::Abi::SystemV,
                )) | 0xffff0000
            },
            observes_context: true,
            writes_context: true,
        }),
        operation => {
            let clobbers = match operation {
                Operation::GuestCall { .. } => u32::MAX,
                Operation::Native { decoded, .. } => {
                    super::ir::native_clobbers(*decoded, crate::x86_64::Abi::SystemV, true)
                        .into_iter()
                        .fold(0, |mask, register| {
                            mask | 1
                                << (register.hw_enc()
                                    + if register.class() == regalloc2::RegClass::Float {
                                        16
                                    } else {
                                        0
                                    })
                        })
                }
                Operation::Jump
                | Operation::Predicate
                | Operation::BlockCommit { next: None, .. }
                | Operation::Complete { next: None } => 0,
                Operation::Checkpoint { poll: false, .. }
                | Operation::BlockStart { poll: false, .. }
                | Operation::BlockCommit { next: Some(_), .. }
                | Operation::Complete { next: Some(_) }
                | Operation::Branch { .. }
                | Operation::RouteBranch { .. }
                | Operation::ExitCheck { .. }
                | Operation::Transfer { .. } => 1 << 10,
                Operation::Scalar(_)
                | Operation::EntryPoll
                | Operation::Checkpoint { poll: true, .. }
                | Operation::BlockStart { poll: true, .. }
                | Operation::SystemRead { .. }
                | Operation::Heat
                | Operation::InvalidateCache
                | Operation::LocalCopy => {
                    unreachable!()
                }
            };
            Some(Effects {
                definitions: 0,
                clobbers,
                observes_context: true,
                writes_context: true,
            })
        }
    }
}
fn scalar_effects(operation: Scalar, count: usize) -> Option<Effects> {
    let last = || if count == 0 { 0 } else { 1u64 << (count - 1) };
    let from = |start: usize| {
        if count == 0 {
            0
        } else {
            ((1u64 << count) - 1) & !((1u64 << start) - 1)
        }
    };
    let mut effects = Effects {
        definitions: 0,
        clobbers: u32::from(operation.integer_clobbers()),
        observes_context: false,
        writes_context: false,
    };
    effects.definitions = match operation {
        operation if single_result(operation) => last(),
        Scalar::Carry { .. }
        | Scalar::ArithmeticFlags { .. }
        | Scalar::ShiftA32(_)
        | Scalar::Condition(_)
        | Scalar::ThumbCondition(_)
        | Scalar::Binary { .. }
        | Scalar::IntegerCompare { .. }
        | Scalar::IntegerToFloat { .. }
        | Scalar::FloatToInteger { .. }
        | Scalar::FloatingMultiplyAdd { .. }
        | Scalar::Sha256 { .. } => last(),
        Scalar::Store(_)
        | Scalar::PinnedWrite(_)
        | Scalar::StoreVector(_)
        | Scalar::Store8(_)
        | Scalar::Store32(_)
        | Scalar::MemoryFence
        | Scalar::FpControl
        | Scalar::MonitorStore(_)
        | Scalar::AdvanceIt
        | Scalar::PackedFlags(super::super::flags::Packed::Store) => 0,
        Scalar::PackedFlags(super::super::flags::Packed::Alu { capture: true, .. }) => {
            if count == 0 { 0 } else { from(count - 2) }
        }
        Scalar::PackedFlags(_) => last(),
        Scalar::VectorTable { length, .. } => from(usize::from(length) + 2),
        Scalar::LaneShift { saturating, .. } => from(if saturating { 3 } else { 2 }),
        // Guest memory accesses observe no context slot: the observers are context loads, calls
        // other than the poll, returns and tail calls. A faulting access reaches only the
        // invalid-access diagnostics, which read the context.
        Scalar::GuestAccess { write, .. } => {
            if write {
                0
            } else {
                1 << 1
            }
        }
        Scalar::GuestAtomicRmw { result, .. } => {
            if result {
                last()
            } else {
                0
            }
        }
        Scalar::GuestExclusiveStore { predicated, .. } => {
            if count == 0 {
                0
            } else {
                1 << (count - 1 - usize::from(predicated))
            }
        }
        Scalar::CryptoCall { abi, .. } => {
            effects.clobbers |= if matches!(abi, crate::x86_64::Abi::SystemV) {
                0xffff0000
            } else {
                0x003f0000
            };
            if matches!(abi, crate::x86_64::Abi::SystemV) {
                if count == 0 { 0 } else { from(count - 2) }
            } else {
                last()
            }
        }
        Scalar::FpMathCall { abi, .. } | Scalar::CrcCall { abi, .. } => {
            effects.clobbers |= if matches!(abi, crate::x86_64::Abi::SystemV) {
                0xffff0000
            } else {
                0x003f0000
            };
            last()
        }
        Scalar::Inline { instruction, .. } => {
            effects.clobbers |=
                u32::from(super::super::ir::inline_vector_clobbers(instruction)) << 16;
            effects.observes_context = true;
            effects.writes_context = true;
            0
        }
        _ => return None,
    };
    Some(effects)
}
