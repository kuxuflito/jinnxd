//! Per-local values for one pass over a graph.
use super::ssa::SsaGraph;
use std::collections::BTreeMap;

/// Values keyed by local number. IR building and SSA renaming allocate locals
/// sequentially, so numbers below a limit derived from the graph size are
/// stored densely. Larger numbers are kept in a map, so an unusual local
/// number cannot force a large allocation.
pub(super) struct LocalTable<T> {
    dense: Vec<Option<T>>,
    limit: usize,
    sparse: BTreeMap<u32, T>,
    len: usize,
}

impl<T: Copy> LocalTable<T> {
    pub(super) fn for_graph(graph: &SsaGraph) -> Self {
        Self::for_size(
            graph
                .graph
                .blocks
                .iter()
                .map(|block| block.operations.len())
                .sum::<usize>()
                + graph.phis.iter().map(Vec::len).sum::<usize>(),
        )
    }
    /// A table for locals defined by `size` operations and phis.
    pub(super) fn for_size(size: usize) -> Self {
        Self::with_limit(size.saturating_mul(8).saturating_add(1024))
    }
    pub(super) fn with_limit(limit: usize) -> Self {
        Self {
            dense: Vec::new(),
            limit,
            sparse: BTreeMap::new(),
            len: 0,
        }
    }
    /// Local numbers below this limit are stored densely.
    pub(super) fn limit(&self) -> usize {
        self.limit
    }
    /// Number of stored locals.
    pub(super) fn len(&self) -> usize {
        self.len
    }
    /// Stored locals and values in increasing local order.
    pub(super) fn iter(&self) -> impl Iterator<Item = (u32, T)> + '_ {
        self.dense
            .iter()
            .enumerate()
            .filter_map(|(local, value)| Some((local as u32, (*value)?)))
            .chain(self.sparse.iter().map(|(&local, &value)| (local, value)))
    }
    pub(super) fn get(&self, local: u32) -> Option<T> {
        let index = local as usize;
        if index < self.limit {
            self.dense.get(index).copied().flatten()
        } else {
            self.sparse.get(&local).copied()
        }
    }
    pub(super) fn contains(&self, local: u32) -> bool {
        self.get(local).is_some()
    }
    /// Stores `value` and returns the previous value.
    pub(super) fn insert(&mut self, local: u32, value: T) -> Option<T> {
        let index = local as usize;
        let previous = if index < self.limit {
            if index >= self.dense.len() {
                // Grow geometrically: locals are mostly inserted in increasing order.
                let len = (index + 1).max(self.dense.len() * 2).min(self.limit);
                self.dense.resize(len, None);
            }
            self.dense[index].replace(value)
        } else {
            self.sparse.insert(local, value)
        };
        self.len += usize::from(previous.is_none());
        previous
    }
}
