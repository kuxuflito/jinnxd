//! The structured AST: owned operations and expressions for every function.
use super::super::cfg::{ControlFlowGraph, Terminator};
use super::super::ir::{Opcode, Value};
use super::super::ssa::SsaGraph;
use super::aggregate_type::AggregateType;
use std::collections::BTreeMap;

pub(super) const MAIN: usize = 0;

pub(super) const FUNC_PARAMETER_TYPE: AggregateType = AggregateType::S32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockKind {
    Main,
    If,
    Else,
    DoWhile,
}

#[derive(Clone, Copy)]
pub(super) enum Expr {
    Value(Value),
    Constant(bool),
    /// A goto flag: a boolean local set by a goto and tested at its target.
    Flag(usize),
    Not(usize),
    And(usize, usize),
    Or(usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Block {
        kind: BlockKind,
        condition: Option<usize>,
        first: Option<usize>,
        last: Option<usize>,
    },
    /// An AST assignment or effect, including copies introduced by phi removal.
    Operation(usize),
    Assign {
        flag: usize,
        value: usize,
    },
    Goto,
    Break,
    Continue,
    Return,
    ReturnValue(Value),
    Discard,
}

#[derive(Clone, Copy)]
pub(super) struct Node {
    pub(super) parent: Option<usize>,
    pub(super) previous: Option<usize>,
    pub(super) next: Option<usize>,
    pub(super) kind: Kind,
}

pub(super) struct StructuredFunction {
    pub(super) nodes: Vec<Node>,
    pub(super) exprs: Vec<Expr>,
    /// The expression of each goto flag; conditions compare expressions by
    /// identity, so each flag has one.
    pub(super) flags: Vec<(usize, u32)>,
    pub(super) operations: Vec<AstOperation>,
    pub(super) locals: BTreeMap<u32, AggregateType>,
    pub(super) local_order: Vec<u32>,
    next_local: u32,
    encountered: std::collections::BTreeSet<u32>,
    /// Input arguments, passed by value; output arguments follow them.
    pub(super) inputs: usize,
    /// Output arguments, returned to the caller.
    pub(super) outputs: usize,
}

#[derive(Clone, Copy)]
enum Branch {
    Always,
    IfTrue(Value),
    IfFalse(Value),
}

/// One IR block as structuring sees it: its code, terminal node and branch.
struct Source {
    code: Option<usize>,
    terminal: Option<Kind>,
    branch: Option<(Branch, usize)>,
}

pub(super) struct Goto {
    pub(super) goto: usize,
    /// The reset of the goto flag at the target.
    pub(super) label: usize,
    /// The goto flag's expression, the goto's condition.
    pub(super) condition: usize,
    pub(super) is_loop: bool,
    pub(super) unconditional: bool,
}

/// Constructs every function in block order, eliminates gotos, then optimizes the AST.
pub(super) fn structure(
    ssa: &SsaGraph,
    mut locals: BTreeMap<u32, AggregateType>,
    functions: &[super::super::IrFunction],
    function: usize,
    workgroup: super::exited_invocations::Workgroup,
) -> Option<StructuredFunction> {
    let graph = &ssa.graph;
    super::ast_types::assign(ssa, &mut locals);
    let next_local = locals
        .keys()
        .next_back()
        .map_or(Some(0), |local| local.checked_add(1))?;
    let mut tree = StructuredFunction {
        nodes: vec![Node {
            parent: None,
            previous: None,
            next: None,
            kind: Kind::Block {
                kind: BlockKind::Main,
                condition: None,
                first: None,
                last: None,
            },
        }],
        exprs: Vec::new(),
        flags: Vec::new(),
        operations: Vec::new(),
        locals,
        local_order: Vec::new(),
        next_local,
        encountered: Default::default(),
        inputs: functions[function].registers.inputs.len(),
        outputs: functions[function].registers.outputs.len(),
    };
    let sources = sources(graph)?;
    let blocks = tree.remove_phis(ssa)?;
    let gotos = tree.build(&sources, &blocks)?;
    tree.eliminate(gotos)?;
    tree.optimize()?;
    if function == 0 {
        tree.keep_exited_invocations_at_barriers(functions, workgroup)?;
    }
    Some(tree)
}

/// The IR block array is in emission order with an explicit conditional fallthrough.
fn sources(graph: &ControlFlowGraph) -> Option<Vec<Source>> {
    graph
        .blocks
        .iter()
        .enumerate()
        .map(|(block, body)| {
            let next = block + 1;
            let mut source = Source {
                code: Some(block),
                terminal: None,
                branch: None,
            };
            let jump = |target| (target != next).then_some((Branch::Always, target));
            match body.terminator {
                Terminator::Return => source.terminal = Some(Kind::Return),
                Terminator::ReturnValue(value) => source.terminal = Some(Kind::ReturnValue(value)),
                Terminator::Discard => source.terminal = Some(Kind::Discard),
                Terminator::Jump(target) => source.branch = jump(target),
                Terminator::Branch {
                    when_true,
                    when_false,
                    ..
                } if when_true == when_false => source.branch = jump(when_true),
                Terminator::Branch {
                    condition,
                    when_true,
                    when_false,
                } if when_false == next => {
                    source.branch = Some((Branch::IfTrue(condition), when_true));
                }
                Terminator::Branch {
                    condition,
                    when_true,
                    when_false,
                } if when_true == next => {
                    source.branch = Some((Branch::IfFalse(condition), when_false));
                }
                Terminator::Branch { .. } => return None,
            }
            Some(source)
        })
        .collect()
}

impl StructuredFunction {
    pub(super) fn expr(&mut self, expr: Expr) -> usize {
        self.exprs.push(expr);
        self.exprs.len() - 1
    }

    pub(super) fn not(&mut self, condition: usize) -> usize {
        self.expr(Expr::Not(condition))
    }

    pub(super) fn node(&mut self, kind: Kind) -> usize {
        self.nodes.push(Node {
            parent: None,
            previous: None,
            next: None,
            kind,
        });
        self.nodes.len() - 1
    }

    pub(super) fn new_block(&mut self, kind: BlockKind, condition: Option<usize>) -> usize {
        self.node(Kind::Block {
            kind,
            condition,
            first: None,
            last: None,
        })
    }

    /// One more than the highest local index, the length of a table indexed
    /// by local.
    pub(super) fn local_count(&self) -> usize {
        self.locals
            .keys()
            .next_back()
            .map_or(0, |&local| local as usize + 1)
    }

    /// Whether the function's top-level block ends with a return or discard;
    /// otherwise the emitter adds the function's return after it.
    pub(super) fn main_ends_with_terminator(&self) -> bool {
        self.last(MAIN).is_some_and(|last| {
            matches!(
                self.nodes[last].kind,
                Kind::Return | Kind::ReturnValue(_) | Kind::Discard
            )
        })
    }

    pub(super) fn parent(&self, node: usize) -> Option<usize> {
        self.nodes[node].parent
    }

    pub(super) fn next(&self, node: usize) -> Option<usize> {
        self.nodes[node].next
    }

    pub(super) fn previous(&self, node: usize) -> Option<usize> {
        self.nodes[node].previous
    }

    pub(super) fn block_kind(&self, node: usize) -> Option<BlockKind> {
        match self.nodes[node].kind {
            Kind::Block { kind, .. } => Some(kind),
            _ => None,
        }
    }

    pub(super) fn is_block(&self, node: usize, kind: BlockKind) -> bool {
        self.block_kind(node) == Some(kind)
    }

    pub(super) fn condition(&self, block: usize) -> Option<usize> {
        match self.nodes[block].kind {
            Kind::Block { condition, .. } => condition,
            _ => None,
        }
    }

    pub(super) fn set_condition(&mut self, block: usize, value: Option<usize>) {
        if let Kind::Block { condition, .. } = &mut self.nodes[block].kind {
            *condition = value;
        }
    }

    pub(super) fn first(&self, block: usize) -> Option<usize> {
        match self.nodes[block].kind {
            Kind::Block { first, .. } => first,
            _ => None,
        }
    }

    pub(super) fn last(&self, block: usize) -> Option<usize> {
        match self.nodes[block].kind {
            Kind::Block { last, .. } => last,
            _ => None,
        }
    }

    /// Updates the block's first and last links.
    fn set_links(
        &mut self,
        block: usize,
        first_link: Option<Option<usize>>,
        last_link: Option<Option<usize>>,
    ) {
        if let Kind::Block { first, last, .. } = &mut self.nodes[block].kind {
            if let Some(value) = first_link {
                *first = value;
            }
            if let Some(value) = last_link {
                *last = value;
            }
        }
    }

    fn insert(&mut self, block: usize, node: usize, previous: Option<usize>, next: Option<usize>) {
        self.nodes[node].parent = Some(block);
        self.nodes[node].previous = previous;
        self.nodes[node].next = next;
        match previous {
            Some(previous) => self.nodes[previous].next = Some(node),
            None => self.set_links(block, Some(Some(node)), None),
        }
        match next {
            Some(next) => self.nodes[next].previous = Some(node),
            None => self.set_links(block, None, Some(Some(node))),
        }
    }

    pub(super) fn add(&mut self, block: usize, node: usize) {
        let last = self.last(block);
        self.insert(block, node, last, None);
    }

    pub(super) fn add_first(&mut self, block: usize, node: usize) {
        let first = self.first(block);
        self.insert(block, node, None, first);
    }

    pub(super) fn add_before(&mut self, next: usize, node: usize) -> Option<()> {
        let block = self.parent(next)?;
        let previous = self.previous(next);
        self.insert(block, node, previous, Some(next));
        Some(())
    }

    pub(super) fn add_after(&mut self, previous: usize, node: usize) -> Option<()> {
        let block = self.parent(previous)?;
        let next = self.next(previous);
        self.insert(block, node, Some(previous), next);
        Some(())
    }

    pub(super) fn remove(&mut self, node: usize) -> Option<()> {
        let block = self.parent(node)?;
        let Node { previous, next, .. } = self.nodes[node];
        match previous {
            Some(previous) => self.nodes[previous].next = next,
            None => self.set_links(block, Some(next), None),
        }
        match next {
            Some(next) => self.nodes[next].previous = previous,
            None => self.set_links(block, None, Some(previous)),
        }
        self.nodes[node].parent = None;
        self.nodes[node].previous = None;
        self.nodes[node].next = None;
        Some(())
    }

    /// Enters each IR block in order and opens the do-while and if statements its
    /// branches form.
    fn build(
        &mut self,
        sources: &[Source],
        blocks: &[Vec<super::ir::Operation>],
    ) -> Option<Vec<Goto>> {
        let count = sources.len();
        let mut back_edges = vec![Vec::new(); count];
        for (index, source) in sources.iter().enumerate() {
            if let Some((_, target)) = source.branch
                && target <= index
            {
                back_edges[target].push(index);
            }
        }
        let mut stack: Vec<(usize, usize, usize)> = Vec::new();
        let (mut current, mut current_end, mut loop_end) = (MAIN, count, count);
        let mut loop_tails = vec![false; count];
        let mut labels: Vec<Option<usize>> = vec![None; count];
        let mut gotos = Vec::new();
        for (index, source) in sources.iter().enumerate() {
            while current_end == index {
                (current, current_end, loop_end) = stack.pop()?;
            }
            if let Some(label) = labels[index] {
                self.add_goto_flag_reset(index, label, current);
            }
            let mut done = false;
            for &predecessor in back_edges[index].iter().rev() {
                if predecessor < current_end && !done {
                    let (branch, _) = sources[predecessor].branch?;
                    let condition = self.branch_condition(BlockKind::DoWhile, branch);
                    let block = self.new_block(BlockKind::DoWhile, Some(condition));
                    self.add(current, block);
                    stack.push((current, current_end, loop_end));
                    (current, current_end, loop_end) = (block, predecessor + 1, predecessor + 1);
                    loop_tails[predecessor] = true;
                    done = true;
                } else {
                    let label = self.goto_flag(&mut labels, index)?;
                    self.add_goto_flag_reset(index, label, current);
                    break;
                }
            }
            if let Some(block) = source.code {
                for operation in &blocks[block] {
                    for operation in self.operation(operation)? {
                        let node = self.node(Kind::Operation(operation));
                        self.add(current, node);
                    }
                }
            }
            if let Some(kind) = source.terminal {
                if let Kind::ReturnValue(value) = kind {
                    self.encounter(value);
                }
                let node = self.node(kind);
                self.add(current, node);
            }
            let Some((branch, target)) = source.branch else {
                continue;
            };
            let in_range = target < current_end || (target == current_end && target < loop_end);
            let is_loop = target <= index;
            if in_range && !is_loop {
                let condition = self.branch_condition(BlockKind::If, branch);
                let block = self.new_block(BlockKind::If, Some(condition));
                self.add(current, block);
                stack.push((current, current_end, loop_end));
                (current, current_end) = (block, target);
            } else if !loop_tails[index] {
                let label = self.goto_flag(&mut labels, target)?;
                let Kind::Assign { flag, .. } = self.nodes[label].kind else {
                    return None;
                };
                let value = self.branch_condition(BlockKind::DoWhile, branch);
                let assign = self.node(Kind::Assign { flag, value });
                self.add(current, assign);
                let goto = self.node(Kind::Goto);
                self.add(current, goto);
                gotos.push(Goto {
                    goto,
                    label,
                    condition: self.flags[flag].0,
                    is_loop,
                    unconditional: matches!(branch, Branch::Always),
                });
            }
        }
        Some(gotos)
    }

    /// An `if` runs when its branch is not taken; a do-while repeats when its branch is taken.
    fn branch_condition(&mut self, kind: BlockKind, branch: Branch) -> usize {
        let (value, inverted) = match branch {
            Branch::Always => return self.expr(Expr::Constant(kind != BlockKind::If)),
            Branch::IfTrue(value) => (value, kind == BlockKind::If),
            Branch::IfFalse(value) => (value, kind != BlockKind::If),
        };
        self.encounter(value);
        let value = self.expr(Expr::Value(value));
        if inverted { self.not(value) } else { value }
    }

    /// A new boolean flag local; returns its index in `flags`.
    pub(super) fn new_flag(&mut self) -> Option<usize> {
        let flag = self.flags.len();
        let canonical = self.expr(Expr::Flag(flag));
        let Value::Local(local) = self.new_temp(AggregateType::BOOL)? else {
            unreachable!()
        };
        self.flags.push((canonical, local));
        Some(flag)
    }

    /// One goto flag per target, reset to false at the target.
    fn goto_flag(&mut self, labels: &mut [Option<usize>], target: usize) -> Option<usize> {
        if let Some(label) = labels[target] {
            return Some(label);
        }
        let flag = self.new_flag()?;
        let value = self.expr(Expr::Constant(false));
        let label = self.node(Kind::Assign { flag, value });
        labels[target] = Some(label);
        Some(label)
    }

    /// Places the label once, plus an initial reset at the start of the function for targets other
    /// than the entry.
    fn add_goto_flag_reset(&mut self, index: usize, label: usize, current: usize) {
        if self.parent(label).is_some() {
            return;
        }
        self.add(current, label);
        if index != 0 {
            let Kind::Assign { flag, .. } = self.nodes[label].kind else {
                return;
            };
            let value = self.expr(Expr::Constant(false));
            let reset = self.node(Kind::Assign { flag, value });
            self.add_first(MAIN, reset);
        }
    }

    /// Visits every node depth first, in tree order: `enter` and `leave` for blocks other than
    /// Main, `visit` for the other nodes.
    pub(super) fn walk(&self, mut visitor: impl FnMut(Event)) {
        let mut current = MAIN;
        let mut node = self.first(MAIN);
        while node.is_some() {
            while let Some(child) = node.filter(|&n| self.block_kind(n).is_some()) {
                current = child;
                node = self.first(child);
                visitor(Event::Enter(child));
            }
            if let Some(leaf) = node {
                node = self.next(leaf);
                visitor(Event::Visit(leaf));
            }
            while node.is_none() && current != MAIN {
                visitor(Event::Leave(current));
                node = self.next(current);
                current = self.parent(current).unwrap_or(MAIN);
            }
        }
    }
}

pub(super) enum Event {
    Enter(usize),
    Leave(usize),
    Visit(usize),
}

#[derive(Clone, Copy)]
pub(super) enum AstOpcode {
    Instruction(Opcode),
    /// A translated-address load of an exited invocation: it reads zero for
    /// an unmapped address without recording the channel's fault.
    AddressProbe(Opcode),
    /// Clears the workgroup's count of exited invocations and waits at a
    /// workgroup barrier.
    ResetExitCount,
    /// Adds the invocation to the workgroup's count of exited invocations.
    CountExit,
    /// Whether all `invocations` of the workgroup have exited, read between
    /// two workgroup barriers.
    AllExited {
        invocations: u32,
    },
    Logical(Opcode),
    VectorExtract(u32),
}

pub(super) struct AstOperation {
    pub opcode: AstOpcode,
    pub destinations: Vec<Value>,
    pub sources: Vec<Value>,
    pub payload: AggregateType,
    pub source_types: Vec<AggregateType>,
}

impl StructuredFunction {
    fn encounter(&mut self, value: Value) {
        if let Value::Local(local) = value
            && self.encountered.insert(local)
        {
            self.local_order.push(local);
        }
    }
    pub(super) fn new_temp(&mut self, ty: AggregateType) -> Option<Value> {
        let local = self.next_local;
        self.next_local = self.next_local.checked_add(1)?;
        self.locals.insert(local, ty);
        self.encounter(Value::Local(local));
        Some(Value::Local(local))
    }
    pub(super) fn push_operation(
        &mut self,
        opcode: AstOpcode,
        destinations: Vec<Value>,
        sources: Vec<Value>,
        payload: AggregateType,
        source_types: Vec<AggregateType>,
    ) -> usize {
        let index = self.operations.len();
        self.operations.push(AstOperation {
            opcode,
            destinations,
            sources,
            payload,
            source_types,
        });
        index
    }
    fn operation(&mut self, operation: &super::ir::Operation) -> Option<Vec<usize>> {
        let mut nodes = Vec::new();
        let sources = operation.sources.to_vec();
        let mut payload = operation
            .destinations
            .first()
            .and_then(|value| match value {
                Value::Local(local) => self.locals.get(local).copied(),
                _ => None,
            })
            .unwrap_or(AggregateType::S32);
        if let Opcode::Call(_) = operation.opcode {
            for value in sources.iter().chain(&operation.destinations) {
                self.encounter(*value);
            }
            for destination in &operation.destinations {
                if let Value::Local(local) = destination {
                    self.locals.insert(*local, FUNC_PARAMETER_TYPE);
                }
            }
            let types = vec![FUNC_PARAMETER_TYPE; sources.len()];
            nodes.push(self.push_operation(
                AstOpcode::Instruction(operation.opcode),
                operation.destinations.to_vec(),
                sources,
                FUNC_PARAMETER_TYPE,
                types,
            ));
            return Some(nodes);
        }
        for &source in &sources {
            self.encounter(source);
        }
        let logical = matches!(operation.opcode, Opcode::BitwiseAnd | Opcode::BitwiseOr | Opcode::BitwiseExclusiveOr | Opcode::BitwiseNot)
            && sources.iter().all(|value| matches!(value, Value::Local(local) if self.locals.get(local) == Some(&AggregateType::BOOL)));
        if logical {
            payload = AggregateType::BOOL;
            for &destination in &operation.destinations {
                if let Value::Local(local) = destination {
                    self.locals.insert(local, payload);
                }
            }
        }
        let opcode = if logical {
            AstOpcode::Logical(operation.opcode)
        } else {
            AstOpcode::Instruction(operation.opcode)
        };
        let source_types = sources
            .iter()
            .enumerate()
            .map(|(index, _)| {
                if logical {
                    AggregateType::BOOL
                } else {
                    super::ast_types::source(operation.opcode, index, payload)
                }
            })
            .collect();
        if matches!(operation.opcode, Opcode::Texture(texture) if matches!(texture.kind, super::super::ir::TextureKind::Sample | super::super::ir::TextureKind::Fetch | super::super::ir::TextureKind::Gather { .. } | super::super::ir::TextureKind::Load))
            && operation.destinations.len() > 1
        {
            let vector = self.new_temp(payload.vector(operation.destinations.len()))?;
            nodes.push(self.push_operation(
                opcode,
                vec![vector],
                sources,
                payload.vector(operation.destinations.len()),
                source_types,
            ));
            for (index, &destination) in operation.destinations.iter().enumerate() {
                self.encounter(destination);
                nodes.push(self.push_operation(
                    AstOpcode::VectorExtract(index as u32),
                    vec![destination],
                    vec![vector],
                    payload,
                    vec![payload.vector(operation.destinations.len())],
                ));
            }
        } else {
            for &destination in &operation.destinations {
                self.encounter(destination);
            }
            nodes.push(self.push_operation(
                opcode,
                operation.destinations.to_vec(),
                sources,
                payload,
                source_types,
            ));
        }
        Some(nodes)
    }

    /// Removes phis: predecessor copies write one temporary per phi.
    fn remove_phis(&mut self, graph: &SsaGraph) -> Option<Vec<Vec<super::ir::Operation>>> {
        let mut prefix = vec![Vec::new(); graph.graph.blocks.len()];
        let mut suffix = prefix.clone();
        let copy = |destination, source| super::ir::Operation {
            opcode: Opcode::Copy,
            destinations: Box::new([destination]),
            sources: Box::new([source]),
        };
        for (block, phis) in graph.phis.iter().enumerate() {
            for phi in phis {
                let local = self.next_local;
                self.next_local = local.checked_add(1)?;
                let temporary = Value::Local(local);
                self.locals.insert(local, self.locals[&phi.destination]);
                for &(predecessor, value) in &phi.incoming {
                    suffix[predecessor].push(copy(temporary, value));
                }
                prefix[block].push(copy(Value::Local(phi.destination), temporary));
            }
        }
        Some(
            graph
                .graph
                .blocks
                .iter()
                .enumerate()
                .map(|(block, body)| {
                    let mut operations = std::mem::take(&mut prefix[block]);
                    operations.extend(body.operations.iter().cloned());
                    operations.append(&mut suffix[block]);
                    operations
                })
                .collect(),
        )
    }
}
