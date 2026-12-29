//! The source a phi holds in a block that only one outcome of its merged branch reaches.
//!
//! Guest compilers put a texture handle or buffer address in a register under the predicate of
//! the instruction that uses it. The register then reaches that instruction through a phi of
//! the loaded value and whatever the register held before, and only the predicate tells which.
//!
//! A value a loop carries around belongs to the iteration before, which other outcomes led
//! through, so only a word that is the same in every iteration is followed there.
use super::Definitions;
use crate::cfg::{ControlFlowGraph, Terminator};
use crate::ir::{Opcode, Value};
use crate::ssa::{Availability, Phi};

/// How many operations of a condition are looked through for one a branch tested.
const CONDITION_DEPTH: u32 = 8;

/// A phi and the block it is in.
#[derive(Clone, Copy)]
pub(crate) struct PlacedPhi<'a> {
    block: usize,
    phi: &'a Phi,
}

impl<'a> PlacedPhi<'a> {
    pub(crate) fn new(block: usize, phi: &'a Phi) -> Self {
        Self { block, phi }
    }

    /// The blocks that enter the phi's block and the value it has from each.
    pub(super) fn incoming(&self) -> &'a [(usize, Value)] {
        &self.phi.incoming
    }
}

/// The branch edge that alone enters a block.
#[derive(Clone, Copy)]
struct EntryEdge {
    /// The block whose branch the edge leaves.
    branch: usize,
    condition: Value,
    /// The outcome of the condition that takes the edge.
    outcome: bool,
}

/// The branch outcomes that lead to each block.
pub(super) struct BranchOutcomes {
    /// By block; none for the entry block and for a block that other edges enter too.
    entry_edges: Vec<Option<EntryEdge>>,
    /// The immediate dominator of each block; the entry block's is itself.
    dominators: Vec<usize>,
    /// By block, its position in a postorder of the graph.
    postorder_index: Vec<usize>,
}

impl BranchOutcomes {
    pub(super) fn new(graph: &ControlFlowGraph, availability: &Availability) -> Self {
        let entry_edge = |block: usize| {
            let &[branch] = availability.predecessors(block) else {
                return None;
            };
            let Terminator::Branch {
                condition,
                when_true,
                when_false,
            } = graph.blocks[branch].terminator
            else {
                return None;
            };
            (block != 0 && when_true != when_false).then_some(EntryEdge {
                branch,
                condition,
                outcome: when_true == block,
            })
        };
        Self {
            entry_edges: (0..graph.blocks.len()).map(entry_edge).collect(),
            dominators: availability.immediate_dominators().to_vec(),
            postorder_index: availability.postorder_index().to_vec(),
        }
    }

    /// Whether the edge from `predecessor` to `block` stays in one iteration of every loop.
    /// The edges that go down in the postorder form a graph without cycles; each loop, also one
    /// with several entries, has an edge that does not. A phi reached from a use over such edges
    /// alone, and each condition that dominates it, last ran before every phi passed on the way.
    fn stays_in_iteration(&self, predecessor: usize, block: usize) -> bool {
        self.postorder_index[predecessor] > self.postorder_index[block]
    }
}

impl Definitions<'_> {
    /// The value `value` holds in `block`: a phi gives the source its merged branch selects
    /// there, or its one defined source.
    pub(crate) fn value_in(&self, value: Value, block: usize) -> Value {
        let mut value = self.copy_source(value);
        while let Value::Local(local) = value
            && let Some(&phi) = self.phis.get(&local)
            && let Some(source) = self
                .selected_source(phi, block)
                .or_else(|| self.only_defined_source(phi))
        {
            value = self.copy_source(source);
        }
        value
    }

    /// The one source of `phi` that is defined, where it is the value of this iteration or a
    /// word every iteration has.
    fn only_defined_source(&self, phi: PlacedPhi<'_>) -> Option<Value> {
        let mut defined = phi
            .incoming()
            .iter()
            .map(|&(predecessor, source)| (predecessor, self.copy_source(source)))
            .filter(|&(_, source)| source != Value::Undefined);
        let (predecessor, source) = defined.next().filter(|_| defined.next().is_none())?;
        (matches!(source, Value::Constant(_) | Value::ConstantBuffer { .. })
            || self.outcomes.stays_in_iteration(predecessor, phi.block))
        .then_some(source)
    }

    /// The source of `phi` in `block`, where the phi merges the two ways out of one branch and
    /// the way to `block` settles the branch's condition.
    fn selected_source(&self, phi: PlacedPhi<'_>, block: usize) -> Option<Value> {
        let &[first, second] = phi.incoming() else {
            return None;
        };
        let in_iteration = |predecessor| self.outcomes.stays_in_iteration(predecessor, phi.block);
        if !in_iteration(first.0) || !in_iteration(second.0) {
            return None;
        }
        let edge = |block: usize| self.outcomes.entry_edges[block];
        let (arm, taken, other) =
            [(first, second), (second, first)]
                .into_iter()
                .find_map(|(taken, other)| {
                    let arm = edge(taken.0)?;
                    (arm.branch == other.0
                        || edge(other.0).is_some_and(|other| other.branch == arm.branch))
                    .then_some((arm, taken.1, other.1))
                })?;
        let outcome = self.settled(arm.condition, block, CONDITION_DEPTH)?;
        Some(if outcome == arm.outcome { taken } else { other })
    }

    /// The outcome of `condition` in `block`, where the branches on the way to it settle it.
    /// Each of them dominates the block, so its condition still has the value it tested.
    /// Conditions are predicates, all of whose bits are equal.
    fn settled(&self, condition: Value, block: usize, depth: u32) -> Option<bool> {
        let condition = self.simplify(condition);
        if let Some(outcome) = self.tested(condition, block) {
            return Some(outcome);
        }
        let operation = self.operation(condition)?;
        let depth = depth.checked_sub(1)?;
        let source = |index: usize| self.settled(operation.sources[index], block, depth);
        match operation.opcode {
            Opcode::BitwiseNot => source(0).map(|outcome| !outcome),
            Opcode::BitwiseAnd | Opcode::BitwiseOr => {
                // The outcome of either operand that decides the result alone.
                let deciding = operation.opcode == Opcode::BitwiseOr;
                match (source(0), source(1)) {
                    (Some(outcome), _) | (_, Some(outcome)) if outcome == deciding => {
                        Some(deciding)
                    }
                    (Some(_), Some(_)) => Some(!deciding),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The outcome of `condition` that a branch on the way to `block` took.
    fn tested(&self, condition: Value, mut block: usize) -> Option<bool> {
        loop {
            if let Some(edge) = self.outcomes.entry_edges[block] {
                let mut tested = self.simplify(edge.condition);
                let mut outcome = edge.outcome;
                loop {
                    if self.same_condition(tested, condition) {
                        return Some(outcome);
                    }
                    let Some(operation) = self
                        .operation(tested)
                        .filter(|operation| operation.opcode == Opcode::BitwiseNot)
                    else {
                        break;
                    };
                    tested = self.simplify(operation.sources[0]);
                    outcome = !outcome;
                }
            }
            let dominator = self.outcomes.dominators[block];
            if dominator == block {
                return None;
            }
            block = dominator;
        }
    }

    /// Whether two conditions are one value, or the same operation on the same values.
    fn same_condition(&self, first: Value, second: Value) -> bool {
        first == second
            || match (self.operation(first), self.operation(second)) {
                (Some(first), Some(second)) => {
                    first.opcode == second.opcode && first.sources == second.sources
                }
                _ => false,
            }
    }
}
