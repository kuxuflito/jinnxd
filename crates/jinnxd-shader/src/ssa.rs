use super::cfg::{ControlFlowGraph, Dominance, GraphError, Terminator, dominance};
use super::ir::{Register, Value};
use super::local_table::LocalTable;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Phi {
    pub(crate) destination: u32,
    /// Incoming values are associated with actual CFG predecessor edges.
    pub(crate) incoming: Vec<(usize, Value)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SsaGraph {
    pub(crate) graph: ControlFlowGraph,
    pub(crate) phis: Vec<Vec<Phi>>,
}

impl SsaGraph {
    /// The first local after every definition, including unused phis that
    /// remain in the graph until dead definitions are removed.
    pub(crate) fn next_local(&self) -> Option<u32> {
        next_local(&self.graph, &self.phis)
    }
}

fn next_local(graph: &ControlFlowGraph, phis: &[Vec<Phi>]) -> Option<u32> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .flat_map(|op| op.destinations.iter().chain(op.sources.iter()))
        .filter_map(|value| match value {
            Value::Local(index) => Some(*index),
            _ => None,
        })
        .chain(phis.iter().flatten().map(|phi| phi.destination))
        .max()
        .map_or(Some(0), |index| index.checked_add(1))
}

/// Rename logical register definitions, preserving undefined entry words until
/// target emission. Vulkan lowers undefined words to zero.
/// Entry arguments cannot alias logical registers or locals defined in this
/// graph. Entry phis require a separate first-invocation edge and are rejected
/// until that context has been established.
pub(crate) fn rename(
    mut graph: ControlFlowGraph,
    arguments: &BTreeMap<Register, Value>,
) -> Result<SsaGraph, GraphError> {
    let order = graph.order()?;
    for (&register, value) in arguments {
        if matches!(value, Value::Register(_) | Value::Local(_)) {
            return Err(GraphError::InvalidArgument(register));
        }
    }
    let dominance = dominance(&order);
    let mut next_local = next_local(&graph, &[]).ok_or(GraphError::ValueLimit)?;
    let mut definitions = vec![BTreeMap::new(); graph.blocks.len()];
    let mut phi_sites = vec![BTreeSet::new(); graph.blocks.len()];
    for (index, block) in graph.blocks.iter_mut().enumerate() {
        let local = &mut definitions[index];
        for operation in &mut block.operations {
            for source in &mut operation.sources {
                if let Value::Register(register) = *source
                    && let Some(&definition) = local.get(&register)
                {
                    *source = definition;
                }
            }
            for destination in &mut operation.destinations {
                if let Value::Register(register) = *destination {
                    let value = Value::Local(next_local);
                    next_local = next_local.checked_add(1).ok_or(GraphError::ValueLimit)?;
                    local.insert(register, value);
                    *destination = value;
                }
            }
        }
        if let Terminator::Branch { condition, .. } | Terminator::ReturnValue(condition) =
            &mut block.terminator
            && let Value::Register(register) = *condition
            && let Some(&definition) = local.get(&register)
        {
            *condition = definition;
        }
        for &register in local.keys() {
            let mut pending = VecDeque::from([index]);
            while let Some(definition) = pending.pop_front() {
                for &frontier in &dominance.frontiers[definition] {
                    if phi_sites[frontier].insert(register) {
                        pending.push_back(frontier);
                    }
                }
            }
        }
    }
    let mut renamer = Renamer {
        definitions,
        phi_sites,
        phi_values: vec![BTreeMap::new(); graph.blocks.len()],
        phis: vec![Vec::new(); graph.blocks.len()],
        dominance,
        predecessors: order.predecessors,
        next_local,
        pending_phis: Vec::new(),
        arguments,
    };
    for (index, block) in graph.blocks.iter_mut().enumerate() {
        for operation in &mut block.operations {
            for source in &mut operation.sources {
                if let Value::Register(register) = *source {
                    *source = renamer.before(index, register)?;
                }
            }
        }
        if let Terminator::Branch { condition, .. } | Terminator::ReturnValue(condition) =
            &mut block.terminator
            && let Value::Register(register) = *condition
        {
            *condition = renamer.before(index, register)?;
        }
    }
    renamer.complete_phis()?;
    Ok(SsaGraph {
        graph,
        phis: renamer.phis,
    })
}

struct Renamer<'a> {
    definitions: Vec<BTreeMap<Register, Value>>,
    phi_sites: Vec<BTreeSet<Register>>,
    phi_values: Vec<BTreeMap<Register, Value>>,
    phis: Vec<Vec<Phi>>,
    dominance: Dominance,
    predecessors: Vec<Vec<usize>>,
    next_local: u32,
    pending_phis: Vec<(usize, usize, Register)>,
    arguments: &'a BTreeMap<Register, Value>,
}

impl Renamer<'_> {
    fn before(&mut self, block: usize, register: Register) -> Result<Value, GraphError> {
        if self.phi_sites[block].contains(&register) {
            return self.phi(block, register);
        }
        let dominator = self.dominance.immediate[block];
        if dominator == block {
            Ok(self.entry(register))
        } else {
            self.after(dominator, register)
        }
    }

    fn after(&mut self, mut block: usize, register: Register) -> Result<Value, GraphError> {
        loop {
            if let Some(&value) = self.definitions[block].get(&register) {
                return Ok(value);
            }
            if self.phi_sites[block].contains(&register) {
                return self.phi(block, register);
            }
            let dominator = self.dominance.immediate[block];
            if dominator == block {
                return Ok(self.entry(register));
            }
            block = dominator;
        }
    }

    fn entry(&self, register: Register) -> Value {
        self.arguments
            .get(&register)
            .copied()
            .unwrap_or(Value::Undefined)
    }

    fn phi(&mut self, block: usize, register: Register) -> Result<Value, GraphError> {
        if block == 0 {
            return Err(GraphError::EntryPhi);
        }
        if let Some(&value) = self.phi_values[block].get(&register) {
            return Ok(value);
        }
        let destination = self.next_local;
        self.next_local = self
            .next_local
            .checked_add(1)
            .ok_or(GraphError::ValueLimit)?;
        let value = Value::Local(destination);
        self.phi_values[block].insert(register, value);
        // Reserve the value before walking predecessors, including backedges.
        let index = self.phis[block].len();
        self.phis[block].push(Phi {
            destination,
            incoming: Vec::new(),
        });
        self.pending_phis.push((block, index, register));
        Ok(value)
    }

    fn complete_phis(&mut self) -> Result<(), GraphError> {
        while let Some((block, index, register)) = self.pending_phis.pop() {
            let mut incoming = Vec::with_capacity(self.predecessors[block].len());
            for predecessor in self.predecessors[block].clone() {
                incoming.push((predecessor, self.after(predecessor, register)?));
            }
            self.phis[block][index].incoming = incoming;
        }
        Ok(())
    }
}

/// Where each local is defined. Searches that look through phis, such as the
/// global memory base and indexed texture handle searches, can find a value
/// whose definition does not dominate the operation that uses it.
pub(super) struct Availability {
    predecessors: Vec<Vec<usize>>,
    successors: Vec<Vec<usize>>,
    immediate: Vec<usize>,
    /// By block, its position in a postorder of the graph.
    postorder_index: Vec<usize>,
    /// Block and position; phis are at position 0, operation `i` at `i + 1`.
    definitions: LocalTable<(usize, usize)>,
    /// Blocks reachable from the end of a definition block, by block.
    reached: BTreeMap<usize, Vec<bool>>,
    /// Values carried to the start of a block, keyed by local and block.
    carried: BTreeMap<(u32, usize), Value>,
    added: Vec<Vec<Phi>>,
}

impl Availability {
    pub(super) fn new(graph: &SsaGraph) -> Result<Self, GraphError> {
        let order = graph.graph.order()?;
        let mut definitions = LocalTable::for_graph(graph);
        for (block, body) in graph.graph.blocks.iter().enumerate() {
            for phi in &graph.phis[block] {
                definitions.insert(phi.destination, (block, 0));
            }
            for (index, operation) in body.operations.iter().enumerate() {
                for &destination in &operation.destinations {
                    if let Value::Local(local) = destination {
                        definitions.insert(local, (block, index + 1));
                    }
                }
            }
        }
        Ok(Self {
            immediate: dominance(&order).immediate,
            successors: graph
                .graph
                .blocks
                .iter()
                .map(|block| block.terminator.successors())
                .collect(),
            predecessors: order.predecessors,
            postorder_index: order.postorder_index,
            definitions,
            reached: BTreeMap::new(),
            carried: BTreeMap::new(),
            added: vec![Vec::new(); graph.graph.blocks.len()],
        })
    }

    /// The blocks with an edge into `block`.
    pub(super) fn predecessors(&self, block: usize) -> &[usize] {
        &self.predecessors[block]
    }

    /// The immediate dominator of each block; the entry block's is itself.
    pub(super) fn immediate_dominators(&self) -> &[usize] {
        &self.immediate
    }

    /// By block, its position in a postorder of the graph.
    pub(super) fn postorder_index(&self) -> &[usize] {
        &self.postorder_index
    }

    /// Whether `value` is defined before operation `index` of `block` on every
    /// path to it.
    pub(super) fn available(&self, value: Value, block: usize, index: usize) -> bool {
        let Value::Local(local) = value else {
            return true;
        };
        match self.definitions.get(local) {
            Some((definition, position)) if definition == block => position <= index,
            Some((definition, _)) => self.strictly_dominates(definition, block),
            None => false,
        }
    }

    /// `value` at operation `index` of `block`. When its definition does not
    /// dominate that point, phis carry it there; they are undefined on paths
    /// where the definition has not run. `append_phis` adds the new phis.
    pub(super) fn carry(
        &mut self,
        value: Value,
        block: usize,
        index: usize,
        next_local: &mut u32,
    ) -> Result<Value, GraphError> {
        if self.available(value, block, index) {
            return Ok(value);
        }
        let Value::Local(local) = value else {
            return Ok(value);
        };
        let Some((definition, _)) = self.definitions.get(local) else {
            return Ok(value);
        };
        self.reach(definition);
        let mut pending = Vec::new();
        let result = self.before(local, definition, block, next_local, &mut pending)?;
        // Phi inputs are filled from a list rather than by recursion, so the
        // depth does not grow with the graph.
        while let Some((block, phi)) = pending.pop() {
            for predecessor in self.predecessors[block].clone() {
                let input = self.after(local, definition, predecessor, next_local, &mut pending)?;
                self.added[block][phi].incoming.push((predecessor, input));
            }
        }
        Ok(result)
    }

    /// Adds the phis created by `carry` to the graph the table was built from.
    pub(super) fn append_phis(self, phis: &mut [Vec<Phi>]) {
        for (phis, added) in phis.iter_mut().zip(self.added) {
            phis.extend(added);
        }
    }

    fn strictly_dominates(&self, definition: usize, block: usize) -> bool {
        let mut current = block;
        while self.immediate[current] != current {
            current = self.immediate[current];
            if current == definition {
                return true;
            }
        }
        false
    }

    /// Records the blocks reachable from the end of `definition`.
    fn reach(&mut self, definition: usize) {
        if self.reached.contains_key(&definition) {
            return;
        }
        let mut reached = vec![false; self.successors.len()];
        let mut stack = self.successors[definition].clone();
        while let Some(block) = stack.pop() {
            if !std::mem::replace(&mut reached[block], true) {
                stack.extend(&self.successors[block]);
            }
        }
        self.reached.insert(definition, reached);
    }

    /// The carried value at the start of `block`. A join reserves a phi and
    /// queues it in `pending` for its inputs.
    fn before(
        &mut self,
        local: u32,
        definition: usize,
        block: usize,
        next_local: &mut u32,
        pending: &mut Vec<(usize, usize)>,
    ) -> Result<Value, GraphError> {
        let mut path = Vec::new();
        let mut current = block;
        let value = loop {
            if self.strictly_dominates(definition, current) {
                break Value::Local(local);
            }
            if !self.reached[&definition][current] {
                break Value::Undefined;
            }
            if let Some(&value) = self.carried.get(&(local, current)) {
                break value;
            }
            match self.predecessors[current][..] {
                [] => break Value::Undefined,
                [predecessor] if predecessor == definition => break Value::Local(local),
                [predecessor] => {
                    path.push(current);
                    current = predecessor;
                }
                _ => {
                    let destination = *next_local;
                    *next_local = destination.checked_add(1).ok_or(GraphError::ValueLimit)?;
                    let value = Value::Local(destination);
                    self.carried.insert((local, current), value);
                    pending.push((current, self.added[current].len()));
                    self.added[current].push(Phi {
                        destination,
                        incoming: Vec::new(),
                    });
                    break value;
                }
            }
        };
        for block in path {
            self.carried.insert((local, block), value);
        }
        Ok(value)
    }

    /// The carried value at the end of `block`.
    fn after(
        &mut self,
        local: u32,
        definition: usize,
        block: usize,
        next_local: &mut u32,
        pending: &mut Vec<(usize, usize)>,
    ) -> Result<Value, GraphError> {
        if block == definition {
            Ok(Value::Local(local))
        } else {
            self.before(local, definition, block, next_local, pending)
        }
    }
}
