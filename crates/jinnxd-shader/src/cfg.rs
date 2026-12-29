use super::ir::{Operation, Register, Value};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Terminator {
    Jump(usize),
    Branch {
        condition: Value,
        when_true: usize,
        when_false: usize,
    },
    Return,
    /// Scalar result of a compiler-generated helper.
    ReturnValue(Value),
    Discard,
}

impl Terminator {
    pub(crate) fn successors(&self) -> Vec<usize> {
        match *self {
            Self::Jump(target) => vec![target],
            Self::Branch {
                when_true,
                when_false,
                ..
            } => {
                if when_true == when_false {
                    vec![when_false]
                } else {
                    vec![when_false, when_true]
                }
            }
            Self::Return | Self::ReturnValue(_) | Self::Discard => Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub(crate) operations: Vec<Operation>,
    pub(crate) terminator: Terminator,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ControlFlowGraph {
    /// Block zero is the entry. Every block must be reachable from it.
    pub(crate) blocks: Vec<Block>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    Empty,
    FunctionCount,
    ValueLimit,
    MissingTarget { block: usize, target: usize },
    Unreachable(usize),
    EntryPhi,
    InvalidArgument(Register),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid shader control flow: {self:?}")
    }
}
impl std::error::Error for GraphError {}

pub(crate) struct GraphOrder {
    pub(crate) predecessors: Vec<Vec<usize>>,
    pub(crate) postorder: Vec<usize>,
    pub(crate) postorder_index: Vec<usize>,
}

impl ControlFlowGraph {
    pub(crate) fn order(&self) -> Result<GraphOrder, GraphError> {
        if self.blocks.is_empty() {
            return Err(GraphError::Empty);
        }
        let mut predecessors = vec![Vec::new(); self.blocks.len()];
        for (index, block) in self.blocks.iter().enumerate() {
            for target in block.terminator.successors() {
                let incoming = predecessors
                    .get_mut(target)
                    .ok_or(GraphError::MissingTarget {
                        block: index,
                        target,
                    })?;
                incoming.push(index);
            }
        }
        let mut visited = BTreeSet::from([0]);
        let mut stack = vec![(0, 0)];
        let mut postorder = Vec::with_capacity(self.blocks.len());
        while let Some((index, edge)) = stack.pop() {
            let successors = self.blocks[index].terminator.successors();
            if let Some(&next) = successors.get(edge) {
                stack.push((index, edge + 1));
                if visited.insert(next) {
                    stack.push((next, 0));
                }
            } else {
                postorder.push(index);
            }
        }
        if let Some(index) = (0..self.blocks.len()).find(|i| !visited.contains(i)) {
            return Err(GraphError::Unreachable(index));
        }
        let mut postorder_index = vec![0; self.blocks.len()];
        for (index, &block) in postorder.iter().enumerate() {
            postorder_index[block] = index;
        }
        Ok(GraphOrder {
            predecessors,
            postorder,
            postorder_index,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dominance {
    pub(crate) immediate: Vec<usize>,
    pub(crate) frontiers: Vec<BTreeSet<usize>>,
}

pub(crate) fn dominance(order: &GraphOrder) -> Dominance {
    let count = order.predecessors.len();
    let mut immediate = vec![None; count];
    immediate[0] = Some(0);
    loop {
        let mut changed = false;
        for &block in order.postorder.iter().rev().skip(1) {
            let mut defined = order.predecessors[block]
                .iter()
                .copied()
                .filter(|&p| immediate[p].is_some());
            let Some(mut dominator) = defined.next() else {
                continue;
            };
            for mut predecessor in defined {
                while dominator != predecessor {
                    while order.postorder_index[dominator] < order.postorder_index[predecessor] {
                        dominator = immediate[dominator].unwrap();
                    }
                    while order.postorder_index[predecessor] < order.postorder_index[dominator] {
                        predecessor = immediate[predecessor].unwrap();
                    }
                }
            }
            if immediate[block] != Some(dominator) {
                immediate[block] = Some(dominator);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let immediate: Vec<_> = immediate.into_iter().map(Option::unwrap).collect();
    let mut frontiers = vec![BTreeSet::new(); count];
    for (block, incoming) in order.predecessors.iter().enumerate() {
        if incoming.len() < 2 {
            continue;
        }
        for &predecessor in incoming {
            let mut runner = predecessor;
            while runner != immediate[block] {
                frontiers[runner].insert(block);
                runner = immediate[runner];
            }
        }
    }
    Dominance {
        immediate,
        frontiers,
    }
}
