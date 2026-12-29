//! Keeps exited invocations at the workgroup barriers that follow their exit.
//!
//! On the console an invocation that has run `EXIT` counts as arrived at every
//! later `BAR.SYNC` of its workgroup, so the others pass those barriers
//! without it. Vulkan requires every invocation of the workgroup to execute
//! each workgroup barrier, and a host may wait for an exited one forever. An
//! exit of the entry function that a workgroup barrier can follow therefore
//! sets a done flag instead of returning. A task or mesh entry function ends
//! at a workgroup barrier, so each of its returns but the last is such an
//! exit.
//!
//! An exit inside loops leaves them, unless one of them holds a workgroup
//! barrier and the invocations may disagree on the exit
//! ([`super::workgroup_uniformity`]). Where they agree, done invocations take
//! the exit with the live ones, so all leave the loops together. Where they
//! may disagree, each loop around the exit that holds a barrier starts every
//! iteration with an exit vote: the invocations read the workgroup's count of
//! exited invocations between two workgroup barriers and leave the loop
//! together once it equals the workgroup's size. Such an exit counts the
//! invocation and leaves only the loops inside the innermost voting loop,
//! which hold no barrier. Every iteration, continued or not, starts at the
//! vote, so continues need no change.
//!
//! From then on the invocation runs only the barrier skeleton of the rest of
//! the function: the workgroup barriers, the loops and selections that hold
//! them, the breaks and continues of those loops, and the work their
//! conditions read. Everything else runs under `if (!done)`. That skips the
//! work whose effects others observe (stores, atomics, subgroup exchanges,
//! vertex and primitive output) together with the arithmetic only that work
//! uses. The invocation returns at the function's end.
//!
//! A load through a translated address that the skeleton reads faults the
//! channel for an unmapped address, which a done invocation's address may be.
//! A done invocation therefore reads it through a translation that reads zero
//! there without recording the fault; a live one keeps the faulting load.
//! Where the address is the same for the workgroup, the done invocation reads
//! what the live ones read.
//!
//! Limits, where the console's exited invocation would follow the others:
//! - A condition of the skeleton that reads an atomic or a subgroup exchange
//!   reads a stale value in a done invocation. No such condition reads one in
//!   the Ocarina of Time or Mario Kart World caches.
//! - A called function that holds a workgroup barrier runs in full, its effects
//!   included. The Ocarina of Time and Mario Kart World caches hold no such
//!   function.
//!
//! Derivatives and fragment interlock run in the fragment stage, which has no
//! workgroup barrier, so they need no rule here.
use super::super::ir::{MemorySpace, Opcode, TextureKind, Value};
use super::aggregate_type::AggregateType;
use super::structured_program::*;
use crate::{IrFunction, Stage};
use rspirv::spirv::Scope;
use std::collections::BTreeSet;

/// What a function contains, including what the functions it calls contain.
#[derive(Clone, Copy, Default)]
struct Contents {
    barrier: bool,
    effects: bool,
}

/// Per node: the role it has for done invocations.
struct Roles {
    /// Part of the barrier skeleton, which done invocations run.
    skeleton: Vec<bool>,
    /// Holds a converted exit, so the rest of its block needs a new check.
    exit_path: Vec<bool>,
    /// Exit handling done invocations must run: the flag stores, the breaks
    /// out of the loops around an exit, and the returns no barrier follows.
    exit_handling: Vec<bool>,
    /// Translated-address loads a skeleton condition reads, which a done
    /// invocation performs without recording a fault.
    probes: Vec<usize>,
}

/// What the pass needs of the program's workgroup.
#[derive(Clone, Copy)]
pub(super) struct Workgroup {
    pub(super) stage: Stage,
    /// The invocations of a workgroup, which the exit vote compares its
    /// count with; `None` in a stage without workgroup barriers.
    pub(super) invocations: Option<u32>,
}

/// The nodes and flags the exit conversion adds.
struct Conversion {
    done: usize,
    /// Set while an invocation leaves the loops around its exit, when an exit
    /// leaves more than one loop. Unlike the done flag it is clear again
    /// after the loops, so an invocation done earlier does not leave an
    /// inner loop's outer loop when the inner one ends.
    leaving: Option<usize>,
    /// Whether exits count themselves for an exit vote.
    counted: bool,
    /// Exit handling that done invocations must run.
    handling: Vec<usize>,
    /// Exits that done invocations take with the live ones.
    uniform_exits: Vec<usize>,
    /// Loops an exit leaves that are inside another loop it leaves.
    inner_loops: BTreeSet<usize>,
    /// The outermost loop each exit leaves.
    outermost_loops: BTreeSet<usize>,
}

/// The returns of the entry function that a workgroup barrier can follow,
/// and the loops that hold a workgroup barrier.
struct Exits {
    exits: Vec<usize>,
    barrier_loops: BTreeSet<usize>,
}

impl StructuredFunction {
    /// Rewrites the entry function's exits that a workgroup barrier can follow
    /// into a done flag; see the module documentation.
    pub(super) fn keep_exited_invocations_at_barriers(
        &mut self,
        functions: &[IrFunction],
        workgroup: Workgroup,
    ) -> Option<()> {
        let contents = function_contents(functions);
        let Exits {
            exits,
            barrier_loops,
        } = self.exits_before_barriers(&contents, workgroup.stage);
        if exits.is_empty() {
            return Some(());
        }
        let divergent = self.divergent_control();
        let invocations = workgroup.invocations;
        let voting: BTreeSet<usize> = exits
            .iter()
            .filter(|&&exit| invocations.is_some() && divergent[exit])
            .flat_map(|&exit| self.enclosing_loops(exit))
            .filter(|block| barrier_loops.contains(block))
            .collect();
        // The loops each exit leaves: those inside the innermost voting loop.
        let left_loops: Vec<Vec<usize>> = exits
            .iter()
            .map(|&exit| {
                self.enclosing_loops(exit)
                    .into_iter()
                    .take_while(|block| !voting.contains(block))
                    .collect()
            })
            .collect();
        let flag = self.new_flag()?;
        let leaving = match left_loops.iter().any(|loops| loops.len() > 1) {
            true => Some(self.new_flag()?),
            false => None,
        };
        let counted = invocations.filter(|_| !voting.is_empty());
        let mut conversion = Conversion {
            done: flag,
            leaving,
            counted: counted.is_some(),
            handling: Vec::new(),
            uniform_exits: Vec::new(),
            inner_loops: BTreeSet::new(),
            outermost_loops: BTreeSet::new(),
        };
        for reset in [Some(flag), leaving].into_iter().flatten() {
            let value = self.expr(Expr::Constant(false));
            let reset = self.node(Kind::Assign { flag: reset, value });
            self.add_first(MAIN, reset);
            conversion.handling.push(reset);
        }
        if counted.is_some() {
            let reset = self.statement(AstOpcode::ResetExitCount, Vec::new());
            self.add_first(MAIN, reset);
            conversion.handling.push(reset);
        }
        for (exit, loops) in exits.into_iter().zip(left_loops) {
            let uniform =
                !divergent[exit] && loops.iter().any(|block| barrier_loops.contains(block));
            self.convert_exit(&mut conversion, exit, &loops, uniform)?;
        }
        self.leave_inner_loops(&mut conversion)?;
        if let Some(invocations) = counted {
            for body in voting {
                let vote = self.vote(body, invocations)?;
                conversion.handling.extend(vote);
            }
        }
        let mut roles = self.roles(
            flag,
            &conversion.handling,
            &conversion.uniform_exits,
            &contents,
        );
        let done = self.flags[flag].0;
        self.probe_when_done(done, &mut roles)?;
        self.guard_block(MAIN, done, &roles)
    }

    /// Turns an exit into the done flag's store, counted for the exit vote
    /// when there is one, followed by a break out of `loops`.
    fn convert_exit(
        &mut self,
        conversion: &mut Conversion,
        exit: usize,
        loops: &[usize],
        uniform: bool,
    ) -> Option<()> {
        let done = self.flags[conversion.done].0;
        if conversion.counted {
            // A done invocation reaches the exit when the exit is uniform or
            // shares a selection with a barrier; it has counted.
            let not_done = self.not(done);
            let check = self.new_block(BlockKind::If, Some(not_done));
            let count = self.statement(AstOpcode::CountExit, Vec::new());
            self.add(check, count);
            self.add_before(exit, check)?;
            conversion.handling.extend([check, count]);
        }
        if uniform {
            conversion.uniform_exits.push(exit);
        }
        let value = self.expr(Expr::Constant(true));
        self.nodes[exit].kind = Kind::Assign {
            flag: conversion.done,
            value,
        };
        conversion.handling.push(exit);
        let Some((&outermost, inner)) = loops.split_last() else {
            return Some(());
        };
        let mut last = exit;
        if let Some(leaving) = conversion.leaving {
            let value = self.expr(Expr::Constant(true));
            last = self.node(Kind::Assign {
                flag: leaving,
                value,
            });
            self.add_after(exit, last)?;
            conversion.handling.push(last);
        }
        let leave = self.node(Kind::Break);
        self.add_after(last, leave)?;
        conversion.handling.push(leave);
        conversion.inner_loops.extend(inner.iter().copied());
        conversion.outermost_loops.insert(outermost);
        Some(())
    }

    /// Follows each inner loop an exit leaves with a break of the loop around
    /// it while leaving, and clears the leaving flag after the outermost.
    fn leave_inner_loops(&mut self, conversion: &mut Conversion) -> Option<()> {
        let Some(leaving) = conversion.leaving else {
            return Some(());
        };
        let leaving_expression = self.flags[leaving].0;
        for &inner in &conversion.inner_loops {
            let check = self.new_block(BlockKind::If, Some(leaving_expression));
            let leave = self.node(Kind::Break);
            self.add(check, leave);
            self.add_after(inner, check)?;
            conversion.handling.extend([check, leave]);
        }
        for &outermost in &conversion.outermost_loops {
            let value = self.expr(Expr::Constant(false));
            let reset = self.node(Kind::Assign {
                flag: leaving,
                value,
            });
            self.add_after(outermost, reset)?;
            conversion.handling.push(reset);
        }
        Some(())
    }

    /// An operation of the conversion's own, which reads no sources.
    fn statement(&mut self, opcode: AstOpcode, destinations: Vec<Value>) -> usize {
        let index = self.push_operation(
            opcode,
            destinations,
            Vec::new(),
            AggregateType::BOOL,
            Vec::new(),
        );
        self.node(Kind::Operation(index))
    }

    /// Starts each iteration of a loop with the exit vote: every invocation
    /// leaves the loop once all have exited. Returns the nodes it adds.
    fn vote(&mut self, body: usize, invocations: u32) -> Option<[usize; 3]> {
        let all = self.new_temp(AggregateType::BOOL)?;
        let vote = self.statement(AstOpcode::AllExited { invocations }, vec![all]);
        let condition = self.expr(Expr::Value(all));
        let check = self.new_block(BlockKind::If, Some(condition));
        let leave = self.node(Kind::Break);
        self.add(check, leave);
        self.add_first(body, check);
        self.add_first(body, vote);
        Some([vote, check, leave])
    }

    /// Returns of the entry function that a workgroup barrier can follow: one
    /// later in tree order, one in a loop around the return, or, in a task or
    /// mesh program, the barrier that ends the function.
    fn exits_before_barriers(&self, contents: &[Contents], stage: Stage) -> Exits {
        let ends_at_barrier = matches!(stage, Stage::Task | Stage::Mesh);
        let last = self
            .main_ends_with_terminator()
            .then(|| self.last(MAIN))
            .flatten();
        let mut loops: Vec<usize> = Vec::new();
        let mut barrier_loops = BTreeSet::new();
        let mut returns: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut last_barrier = None;
        self.walk(|event| match event {
            Event::Enter(block) if self.is_block(block, BlockKind::DoWhile) => loops.push(block),
            Event::Leave(block) if self.is_block(block, BlockKind::DoWhile) => {
                loops.pop();
            }
            Event::Visit(node) => match self.nodes[node].kind {
                Kind::Return => returns.push((node, loops.clone())),
                Kind::Operation(index) if self.is_barrier(index, contents) => {
                    last_barrier = Some(returns.len());
                    barrier_loops.extend(loops.iter().copied());
                }
                _ => {}
            },
            _ => {}
        });
        let exits = returns
            .into_iter()
            .enumerate()
            .filter(|(position, (node, loops))| {
                (ends_at_barrier && Some(*node) != last)
                    || last_barrier.is_some_and(|last| *position < last)
                    || loops.iter().any(|block| barrier_loops.contains(block))
            })
            .map(|(_, (node, _))| node)
            .collect();
        Exits {
            exits,
            barrier_loops,
        }
    }

    /// The loops around a node, innermost first.
    pub(super) fn enclosing_loops(&self, node: usize) -> Vec<usize> {
        let mut loops = Vec::new();
        let mut current = self.parent(node);
        while let Some(block) = current {
            if self.is_block(block, BlockKind::DoWhile) {
                loops.push(block);
            }
            current = self.parent(block);
        }
        loops
    }

    fn is_barrier(&self, index: usize, contents: &[Contents]) -> bool {
        match self.operations[index].opcode {
            AstOpcode::Instruction(opcode) => {
                is_workgroup_barrier(opcode)
                    || call_target(opcode).is_some_and(|target| contents[target].barrier)
            }
            _ => false,
        }
    }

    /// Marks the skeleton: the barriers and the blocks around them, then, to a
    /// fixed point, the work without effects that the conditions of those
    /// blocks read, the breaks and continues of every loop in it, and the
    /// local-memory stores once it reads local memory.
    fn roles(
        &self,
        done: usize,
        handling: &[usize],
        uniform_exits: &[usize],
        contents: &[Contents],
    ) -> Roles {
        let count = self.nodes.len();
        let mut nodes = Vec::new();
        self.walk(|event| match event {
            Event::Enter(node) | Event::Visit(node) => nodes.push(node),
            Event::Leave(_) => {}
        });
        let mut roles = Roles {
            skeleton: vec![false; count],
            exit_path: vec![false; count],
            exit_handling: vec![false; count],
            probes: Vec::new(),
        };
        let returns = nodes
            .iter()
            .filter(|&&node| matches!(self.nodes[node].kind, Kind::Return));
        for &node in handling.iter().chain(returns) {
            roles.exit_handling[node] = true;
            if let Kind::Assign { flag, .. } = self.nodes[node].kind
                && flag == done
            {
                self.mark_ancestors(node, &mut roles.exit_path);
            }
        }
        for &node in &nodes {
            if let Kind::Operation(index) = self.nodes[node].kind
                && self.is_barrier(index, contents)
            {
                self.mark_skeleton(node, &mut roles.skeleton);
            }
        }
        // Done invocations take a uniform exit with the others, so that all
        // leave its loops together.
        for &exit in uniform_exits {
            self.mark_skeleton(exit, &mut roles.skeleton);
        }
        let mut locals = BTreeSet::new();
        let mut flags = BTreeSet::new();
        let mut local_memory = false;
        loop {
            for &node in &nodes {
                if roles.skeleton[node]
                    && let Some(condition) = self.condition(node)
                {
                    self.read_expression(condition, &mut locals, &mut flags);
                }
            }
            let mut changed = false;
            for &node in &nodes {
                if roles.skeleton[node] {
                    continue;
                }
                let read = match self.nodes[node].kind {
                    // A loop in the skeleton keeps its exits.
                    Kind::Break | Kind::Continue => self
                        .enclosing_loops(node)
                        .first()
                        .is_some_and(|&target| roles.skeleton[target])
                        .then_some(()),
                    Kind::Operation(index) => {
                        let operation = &self.operations[index];
                        // Local memory is the invocation's own, so a skeleton
                        // read of it keeps every store to it.
                        let writes =
                            operation.destinations.iter().any(
                                |value| matches!(value, Value::Local(l) if locals.contains(l)),
                            ) || (local_memory && stores_local_memory(operation.opcode));
                        local_memory |= writes && reads_local_memory(operation.opcode);
                        let probe = is_address_load(operation.opcode);
                        if writes && probe {
                            roles.probes.push(node);
                        }
                        (writes && (probe || runs_when_done(operation.opcode, contents))).then(
                            || {
                                for value in &operation.sources {
                                    if let Value::Local(local) = value {
                                        locals.insert(*local);
                                    }
                                }
                            },
                        )
                    }
                    Kind::Assign { flag, value } if flag != done && flags.contains(&flag) => {
                        self.read_expression(value, &mut locals, &mut flags);
                        Some(())
                    }
                    _ => None,
                };
                if read.is_some() {
                    self.mark_skeleton(node, &mut roles.skeleton);
                    changed = true;
                }
            }
            if !changed {
                return roles;
            }
        }
    }

    /// Turns each load in `roles.probes` into `if (!done) load else probe`:
    /// a live invocation keeps the load, which faults the channel for an
    /// unmapped address, and a done invocation reads the same address without
    /// recording a fault, zero where it is unmapped.
    fn probe_when_done(&mut self, done: usize, roles: &mut Roles) -> Option<()> {
        for &load in &roles.probes {
            let Kind::Operation(index) = self.nodes[load].kind else {
                continue;
            };
            let AstOpcode::Instruction(opcode) = self.operations[index].opcode else {
                continue;
            };
            let operation = &self.operations[index];
            let probe = AstOperation {
                opcode: AstOpcode::AddressProbe(opcode),
                destinations: operation.destinations.clone(),
                sources: operation.sources.clone(),
                payload: operation.payload,
                source_types: operation.source_types.clone(),
            };
            self.operations.push(probe);
            let probe = self.node(Kind::Operation(self.operations.len() - 1));
            let not_done = self.not(done);
            let live = self.new_block(BlockKind::If, Some(not_done));
            let exited = self.new_block(BlockKind::Else, None);
            self.add_before(load, live)?;
            self.remove(load)?;
            self.add(live, load);
            self.add_after(live, exited)?;
            self.add(exited, probe);
        }
        let count = self.nodes.len();
        for marks in [
            &mut roles.skeleton,
            &mut roles.exit_path,
            &mut roles.exit_handling,
        ] {
            marks.resize(count, false);
        }
        for &load in &roles.probes {
            let exited = self.parent(load).and_then(|live| self.next(live))?;
            let probe = self.first(exited)?;
            self.mark_skeleton(probe, &mut roles.skeleton);
            self.mark_skeleton(load, &mut roles.skeleton);
        }
        Some(())
    }

    fn mark_ancestors(&self, node: usize, marks: &mut [bool]) {
        let mut current = Some(node);
        while let Some(node) = current.filter(|&node| !marks[node]) {
            marks[node] = true;
            current = self.parent(node);
        }
    }

    /// Marks a node and the blocks around it, keeping each `if` and its `else`
    /// together.
    fn mark_skeleton(&self, node: usize, skeleton: &mut [bool]) {
        let mut pending = vec![node];
        while let Some(node) = pending.pop() {
            if skeleton[node] {
                continue;
            }
            skeleton[node] = true;
            pending.extend(self.parent(node));
            match self.block_kind(node) {
                Some(BlockKind::If) => pending.extend(
                    self.next(node)
                        .filter(|&next| self.is_block(next, BlockKind::Else)),
                ),
                Some(BlockKind::Else) => pending.extend(self.previous(node)),
                _ => {}
            }
        }
    }

    /// The locals and flags an expression reads.
    fn read_expression(
        &self,
        expr: usize,
        locals: &mut BTreeSet<u32>,
        flags: &mut BTreeSet<usize>,
    ) {
        let mut pending = vec![expr];
        while let Some(expr) = pending.pop() {
            match self.exprs[expr] {
                Expr::Value(Value::Local(local)) => {
                    locals.insert(local);
                }
                Expr::Flag(flag) => {
                    flags.insert(flag);
                }
                Expr::Not(a) => pending.push(a),
                Expr::And(a, b) | Expr::Or(a, b) => pending.extend([a, b]),
                _ => {}
            }
        }
    }

    /// Puts the block's statements outside the skeleton under `if (!done)`,
    /// one check per run and a new check after each statement that can set
    /// the flag.
    fn guard_block(&mut self, block: usize, done: usize, roles: &Roles) -> Option<()> {
        let mut run = Vec::new();
        let mut child = self.first(block);
        while let Some(first) = child {
            let unit = match self.next(first) {
                Some(next)
                    if self.is_block(first, BlockKind::If)
                        && self.is_block(next, BlockKind::Else) =>
                {
                    vec![first, next]
                }
                _ => vec![first],
            };
            child = self.next(*unit.last()?);
            let kept = unit
                .iter()
                .any(|&node| roles.skeleton[node] || roles.exit_handling[node]);
            let exit_path = unit.iter().any(|&node| roles.exit_path[node]);
            if !kept && !exit_path {
                run.extend(unit);
                continue;
            }
            self.guard_run(std::mem::take(&mut run), done)?;
            for &node in &unit {
                if self.block_kind(node).is_some() {
                    self.guard_block(node, done, roles)?;
                }
            }
            if !kept {
                self.guard_run(unit, done)?;
            }
        }
        self.guard_run(run, done)
    }

    fn guard_run(&mut self, run: Vec<usize>, done: usize) -> Option<()> {
        let Some(&first) = run.first() else {
            return Some(());
        };
        let not_done = self.not(done);
        let guard = self.new_block(BlockKind::If, Some(not_done));
        self.add_before(first, guard)?;
        for node in run {
            self.remove(node)?;
            self.add(guard, node);
        }
        Some(())
    }
}

pub(super) fn is_workgroup_barrier(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Synchronize {
            execution_scope: Some(Scope::Workgroup),
            ..
        }
    )
}

fn call_target(opcode: Opcode) -> Option<usize> {
    match opcode {
        Opcode::Call(target) => Some(target as usize),
        _ => None,
    }
}

/// Work whose effect other invocations or the host observe, or whose address
/// is only valid for an invocation that has not exited.
fn has_effect(opcode: Opcode) -> bool {
    use Opcode::*;
    match opcode {
        Texture(texture) => matches!(texture.kind, TextureKind::Store | TextureKind::Atomic(_)),
        StoreMemory { space, .. }
        | AtomicMemory { space, .. }
        | CompareExchangeMemory { space, .. } => !matches!(space, MemorySpace::Local(_)),
        StoreShadingRateIndex
        | EmitVertex
        | EndPrimitive
        | StoreVertexAttribute { .. }
        | StoreIndexedAttribute { .. }
        | StoreAttribute { .. }
        | StoreGlobal { .. }
        | AtomicGlobal { .. }
        | CompareExchangeGlobal
        | LoadAddress { .. }
        | StoreAddress { .. }
        | AtomicAddress { .. }
        | CompareExchangeAddress
        | AtomicStorage { .. }
        | CompareExchangeStorage { .. }
        | StoreStorage { .. }
        | StoreMeshOutput { .. }
        | Shuffle
        | WarpShuffle { .. }
        | ShuffleXor { .. }
        | WarpReduce(_)
        | SwizzleAdd
        | Ballot { .. }
        | VoteAll
        | VoteAny
        | VoteAllEqual => true,
        _ => false,
    }
}

fn reads_local_memory(opcode: AstOpcode) -> bool {
    matches!(
        opcode,
        AstOpcode::Instruction(Opcode::LoadMemory {
            space: MemorySpace::Local(_)
        })
    )
}

fn stores_local_memory(opcode: AstOpcode) -> bool {
    matches!(
        opcode,
        AstOpcode::Instruction(
            Opcode::StoreMemory {
                space: MemorySpace::Local(_),
                ..
            } | Opcode::AtomicMemory {
                space: MemorySpace::Local(_),
                ..
            } | Opcode::CompareExchangeMemory {
                space: MemorySpace::Local(_),
                ..
            }
        )
    )
}

fn is_address_load(opcode: AstOpcode) -> bool {
    matches!(opcode, AstOpcode::Instruction(Opcode::LoadAddress { .. }))
}

/// Whether a done invocation may run the operation to compute a condition of
/// the skeleton.
fn runs_when_done(opcode: AstOpcode, contents: &[Contents]) -> bool {
    let AstOpcode::Instruction(opcode) = opcode else {
        return true;
    };
    match call_target(opcode) {
        Some(target) => !contents[target].effects && !contents[target].barrier,
        None => !has_effect(opcode),
    }
}

/// The contents of every function, following calls to a fixed point.
fn function_contents(functions: &[IrFunction]) -> Vec<Contents> {
    let opcodes = |function: &IrFunction| {
        function
            .graph
            .graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .map(|operation| operation.opcode)
            .collect::<Vec<_>>()
    };
    let opcodes: Vec<Vec<Opcode>> = functions.iter().map(opcodes).collect();
    let mut contents: Vec<Contents> = opcodes
        .iter()
        .map(|list| Contents {
            barrier: list.iter().any(|&opcode| is_workgroup_barrier(opcode)),
            effects: list.iter().any(|&opcode| has_effect(opcode)),
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for (function, list) in opcodes.iter().enumerate() {
            for target in list.iter().filter_map(|&opcode| call_target(opcode)) {
                let callee = contents[target];
                let caller = &mut contents[function];
                if (callee.barrier && !caller.barrier) || (callee.effects && !caller.effects) {
                    caller.barrier |= callee.barrier;
                    caller.effects |= callee.effects;
                    changed = true;
                }
            }
        }
    }
    contents
}
