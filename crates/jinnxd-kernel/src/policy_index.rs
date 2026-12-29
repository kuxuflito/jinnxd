use std::collections::TryReserveError;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NodeId(usize);
impl NodeId {
    pub(crate) fn slot(self) -> usize {
        self.0
    }
}

#[derive(Clone, Debug)]
struct Node {
    range: Range<u64>,
    parent: Option<NodeId>,
    left: Option<NodeId>,
    right: Option<NodeId>,
    previous: Option<NodeId>,
    next: Option<NodeId>,
    black: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(index: &mut PolicyIndex, id: NodeId, address: u64) -> NodeId {
        let old = index.nodes[id.0].range.clone();
        let left_size = address.wrapping_sub(old.start) & !0xfff;
        let remaining = old.end.wrapping_sub(old.start).wrapping_sub(left_size);
        index.try_reserve(1).unwrap();
        index.update_range(id, address..address.wrapping_add(remaining));
        index.insert_before(id, old.start..old.start.wrapping_add(left_size))
    }

    fn heap_layout() -> (PolicyIndex, NodeId, NodeId, NodeId) {
        let mut index = PolicyIndex::new();
        index.try_reserve(1).unwrap();
        let trailing = index.insert_initial(0..0x10000);
        let prefix = split(&mut index, trailing, 0x2000);
        let heap = split(&mut index, trailing, 0x6000);
        (index, prefix, heap, trailing)
    }

    fn query_range(index: &PolicyIndex, address: u64) -> Option<Range<u64>> {
        index
            .find(address)
            .map(|id| index.nodes[id.0].range.clone())
    }

    fn ranges(index: &PolicyIndex) -> Vec<Range<u64>> {
        let mut result = Vec::new();
        let mut current = index.first();
        while let Some(id) = current {
            result.push(index.nodes[id.0].range.clone());
            current = index.successor(id);
        }
        result
    }

    // Borrowing a one-byte IPC buffer at address 1 splits the prefix twice without
    // a complete page. A query at address 0 sees the zero-page block, but other
    // addresses still resolve to the shifted prefix, heap and trailing block.
    #[test]
    fn zero_base_prefix_does_not_shadow_other_blocks() {
        let (mut index, prefix, heap, trailing) = heap_layout();
        let zero = split(&mut index, prefix, 1);
        let borrowed = split(&mut index, prefix, 1);
        assert_eq!(
            ranges(&index),
            [0..0, 1..1, 1..0x2001, 0x2000..0x6000, 0x6000..0x10000]
        );
        assert_eq!(index.find(0), Some(zero));
        assert_eq!(index.find(1), Some(prefix));
        assert_eq!(index.find(0x1fff), Some(prefix));
        assert_eq!(index.find(0x2000), Some(heap));
        assert_eq!(index.find(0x6000), Some(trailing));
        assert_ne!(index.find(1), Some(borrowed));
        assert_eq!(index.find(0x10000), None);
    }

    // The recorded subpage and page cases retain their overlapping right block
    // at address 0x6000, including histories with later code mappings.
    #[test]
    fn unaligned_borrow_lookup_retains_split_history() {
        for extra in [0, 1, 3] {
            for borrowed_size in [0, 0x1000] {
                let (mut index, _, heap, trailing) = heap_layout();
                for address in [0xa000, 0xc000, 0xe000].into_iter().take(extra) {
                    let right = index.find(address).unwrap();
                    split(&mut index, right, address);
                    split(&mut index, right, address + 0x1000);
                }
                let zero = split(&mut index, heap, 0x2001);
                let borrowed = split(&mut index, heap, 0x2001 + borrowed_size);
                assert_eq!(query_range(&index, 0), Some(0..0x2000));
                assert_eq!(index.find(0x2000), None);
                assert_ne!(index.find(0x2000), Some(zero));
                let expected = if borrowed_size == 0 { heap } else { borrowed };
                assert_eq!(index.find(0x2001), Some(expected));
                assert_eq!(index.find(0x3000), Some(expected));
                assert_eq!(index.find(0x3001), Some(heap));
                assert_eq!(index.find(0x6000), Some(heap));
                if extra == 0 {
                    assert_eq!(index.find(0x6001), Some(trailing));
                } else {
                    assert_eq!(query_range(&index, 0x6001), Some(0x6000..0xa000));
                }
            }
        }
    }

    #[test]
    fn ipc_restore_merges_both_neighbors_and_reuses_removed_slots() {
        let (mut index, prefix, heap, trailing) = heap_layout();
        let previous = split(&mut index, heap, 0x2001);
        let borrowed = split(&mut index, heap, 0x3001);
        index.remove(borrowed);
        index.update_range(previous, 0x2000..0x3000);
        index.remove(heap);
        index.update_range(previous, 0x2000..0x6000);
        assert_eq!(ranges(&index), [0..0x2000, 0x2000..0x6000, 0x6000..0x10000]);
        assert_eq!(index.successor(prefix), Some(previous));
        assert_eq!(index.predecessor(trailing), Some(previous));
        assert_eq!(index.last(), Some(trailing));
        for address in [0x2000, 0x2001, 0x3000, 0x3001, 0x5fff] {
            assert_eq!(index.find(address), Some(previous));
        }
        assert_eq!(index.find(0x6000), Some(trailing));

        let mapped = split(&mut index, trailing, 0xa000);
        assert_eq!(mapped, heap);
        assert_eq!(query_range(&index, 0x6000), Some(0x6000..0xa000));
        assert_eq!(index.predecessor(mapped), Some(previous));
        assert_eq!(index.successor(mapped), Some(trailing));
    }

    #[test]
    fn removing_final_block_allows_new_initial_range() {
        let mut index = PolicyIndex::new();
        index.try_reserve(1).unwrap();
        let id = index.insert_initial(0..0x1000);
        index.remove(id);
        assert_eq!(index.find(0), None);
        assert_eq!(index.first(), None);
        assert_eq!(index.last(), None);
        index.try_reserve(1).unwrap();
        let replacement = index.insert_initial(0x2000..0x3000);
        assert_eq!(replacement, id);
        assert_eq!(index.find(0x2000), Some(replacement));
        assert_eq!(index.find(0), None);
    }
}

/// Lookup order for kernel policy blocks, including overlapping raw splits.
/// Hinted insertions and removal balancing determine which block wins a
/// lookup; rebuilding from sorted ranges would change that behaviour.
#[derive(Debug, Default)]
pub(crate) struct PolicyIndex {
    nodes: Vec<Node>,
    root: Option<NodeId>,
    free: Option<NodeId>,
    free_count: usize,
}

impl PolicyIndex {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn len(&self) -> usize {
        self.nodes.len() - self.free_count
    }

    pub(crate) fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.nodes
            .try_reserve(additional.saturating_sub(self.free_count))
    }

    /// Nodes available to insertions without allocating.
    pub(crate) fn spare_nodes(&self) -> usize {
        self.free_count + (self.nodes.capacity() - self.nodes.len())
    }

    /// Callers reserve before changing payloads; an insertion beyond the
    /// reservation grows the node vector instead of failing. IDs remain valid
    /// until removal; a removed ID can be reused by the next insertion.
    fn allocate(&mut self, range: Range<u64>) -> NodeId {
        let node = Node {
            range,
            parent: None,
            left: None,
            right: None,
            previous: None,
            next: None,
            black: false,
        };
        if let Some(id) = self.free {
            self.free = self.nodes[id.0].next;
            self.free_count -= 1;
            self.nodes[id.0] = node;
            id
        } else {
            debug_assert!(self.nodes.len() < self.nodes.capacity());
            let id = NodeId(self.nodes.len());
            self.nodes.push(node);
            id
        }
    }

    pub(crate) fn insert_initial(&mut self, range: Range<u64>) -> NodeId {
        assert!(self.root.is_none());
        let id = self.allocate(range);
        self.nodes[id.0].black = true;
        self.root = Some(id);
        id
    }

    /// Insert the left block produced by splitting `existing`, after updating
    /// the existing block to its right-hand range.
    pub(crate) fn insert_before(&mut self, existing: NodeId, range: Range<u64>) -> NodeId {
        let parent = if self.nodes[existing.0].left.is_none() {
            existing
        } else {
            self.predecessor(existing).expect("split predecessor")
        };
        let id = self.allocate(range);
        self.nodes[id.0].parent = Some(parent);
        if self.nodes[id.0].range.start < self.nodes[parent.0].range.start {
            debug_assert!(self.nodes[parent.0].left.is_none());
            self.nodes[parent.0].left = Some(id);
            let previous = self.nodes[parent.0].previous;
            self.nodes[id.0].previous = previous;
            self.nodes[id.0].next = Some(parent);
            if let Some(previous) = previous {
                self.nodes[previous.0].next = Some(id);
            }
            self.nodes[parent.0].previous = Some(id);
        } else {
            debug_assert!(self.nodes[parent.0].right.is_none());
            self.nodes[parent.0].right = Some(id);
            let next = self.nodes[parent.0].next;
            self.nodes[id.0].previous = Some(parent);
            self.nodes[id.0].next = next;
            if let Some(next) = next {
                self.nodes[next.0].previous = Some(id);
            }
            self.nodes[parent.0].next = Some(id);
        }
        self.balance_insertion(id);
        id
    }

    pub(crate) fn update_range(&mut self, id: NodeId, range: Range<u64>) {
        self.nodes[id.0].range = range;
    }

    pub(crate) fn find(&self, address: u64) -> Option<NodeId> {
        let mut current = self.root;
        while let Some(id) = current {
            let node = &self.nodes[id.0];
            if address < node.range.start {
                current = node.left;
            } else if address <= node.range.end.wrapping_sub(1) {
                return Some(id);
            } else {
                current = node.right;
            }
        }
        None
    }

    /// First block not wholly before an access-publication range. Unlike
    /// `find`, this includes a block after a raw split's gap and preserves the
    /// ordered traversal when zero-page or overlapping blocks are present.
    #[cfg(test)]
    pub(crate) fn first_ending_after(&self, address: u64) -> Option<NodeId> {
        let mut current = self.root;
        let mut first = None;
        while let Some(id) = current {
            let node = &self.nodes[id.0];
            if node.range.end != 0 && node.range.end <= address {
                current = node.right;
            } else {
                first = Some(id);
                current = node.left;
            }
        }
        first
    }

    pub(crate) fn predecessor(&self, id: NodeId) -> Option<NodeId> {
        self.nodes[id.0].previous
    }

    pub(crate) fn successor(&self, id: NodeId) -> Option<NodeId> {
        self.nodes[id.0].next
    }

    #[cfg(test)]
    pub(crate) fn first(&self) -> Option<NodeId> {
        let mut id = self.root?;
        while let Some(left) = self.nodes[id.0].left {
            id = left;
        }
        Some(id)
    }

    #[cfg(test)]
    pub(crate) fn last(&self) -> Option<NodeId> {
        let mut id = self.root?;
        while let Some(right) = self.nodes[id.0].right {
            id = right;
        }
        Some(id)
    }

    pub(crate) fn remove(&mut self, id: NodeId) {
        let left = self.nodes[id.0].left;
        let right = self.nodes[id.0].right;
        if left.is_some() && right.is_some() {
            let replacement = self.successor(id).expect("right subtree successor");
            let child = self.nodes[replacement.0].right;
            let parent = self.nodes[replacement.0].parent;
            let black = self.nodes[replacement.0].black;
            self.replace_child(parent, replacement, child);

            // Detaching the immediate successor can change the old right child.
            let old = self.nodes[id.0].clone();
            self.nodes[replacement.0].black = old.black;
            self.nodes[replacement.0].left = old.left;
            self.nodes[replacement.0].right = old.right;
            self.nodes[replacement.0].previous = old.previous;
            if let Some(previous) = old.previous {
                self.nodes[previous.0].next = Some(replacement);
            }
            self.replace_child(old.parent, id, Some(replacement));
            if let Some(left) = old.left {
                self.nodes[left.0].parent = Some(replacement);
            }
            if let Some(right) = old.right {
                self.nodes[right.0].parent = Some(replacement);
            }
            if black && let Some(child) = child {
                self.balance_removal(child);
            }
        } else {
            let child = left.or(right);
            let parent = self.nodes[id.0].parent;
            let black = self.nodes[id.0].black;
            self.replace_child(parent, id, child);
            // A removed node with no replacement child is not rebalanced; lookups
            // of overlapping raw splits depend on this tree shape.
            if black && let Some(child) = child {
                self.balance_removal(child);
            }
            let previous = self.nodes[id.0].previous;
            let next = self.nodes[id.0].next;
            if let Some(next) = next {
                self.nodes[next.0].previous = previous;
            }
            if let Some(previous) = previous {
                self.nodes[previous.0].next = next;
            }
        }
        self.nodes[id.0].next = self.free;
        self.free = Some(id);
        self.free_count += 1;
    }

    fn replace_child(&mut self, parent: Option<NodeId>, old: NodeId, new: Option<NodeId>) {
        if let Some(parent) = parent {
            if self.nodes[parent.0].left == Some(old) {
                self.nodes[parent.0].left = new;
            } else {
                self.nodes[parent.0].right = new;
            }
        } else {
            self.root = new;
        }
        if let Some(new) = new {
            self.nodes[new.0].parent = parent;
        }
    }

    fn is_black(&self, id: Option<NodeId>) -> bool {
        id.is_none_or(|id| self.nodes[id.0].black)
    }

    fn set_black(&mut self, id: Option<NodeId>, black: bool) {
        if let Some(id) = id {
            self.nodes[id.0].black = black;
        }
    }

    fn child(&self, id: Option<NodeId>, left: bool) -> Option<NodeId> {
        id.and_then(|id| {
            if left {
                self.nodes[id.0].left
            } else {
                self.nodes[id.0].right
            }
        })
    }

    fn rotate(&mut self, id: NodeId, left: bool) {
        let pivot = self.child(Some(id), !left).expect("rotation child");
        let middle = self.child(Some(pivot), left);
        if left {
            self.nodes[id.0].right = middle;
        } else {
            self.nodes[id.0].left = middle;
        }
        if let Some(middle) = middle {
            self.nodes[middle.0].parent = Some(id);
        }
        let parent = self.nodes[id.0].parent;
        self.replace_child(parent, id, Some(pivot));
        if left {
            self.nodes[pivot.0].left = Some(id);
        } else {
            self.nodes[pivot.0].right = Some(id);
        }
        self.nodes[id.0].parent = Some(pivot);
    }

    fn balance_insertion(&mut self, mut id: NodeId) {
        while Some(id) != self.root && !self.is_black(self.nodes[id.0].parent) {
            let parent = self.nodes[id.0].parent.expect("red parent");
            let grandparent = self.nodes[parent.0].parent.expect("red parent ancestor");
            let parent_left = self.nodes[grandparent.0].left == Some(parent);
            let sibling = self.child(Some(grandparent), !parent_left);
            if !self.is_black(sibling) {
                self.set_black(Some(parent), true);
                self.set_black(sibling, true);
                self.set_black(Some(grandparent), false);
                id = grandparent;
            } else {
                if self.child(Some(parent), !parent_left) == Some(id) {
                    id = parent;
                    self.rotate(id, parent_left);
                }
                let parent = self.nodes[id.0].parent.expect("insertion parent");
                let grandparent = self.nodes[parent.0].parent.expect("insertion ancestor");
                self.set_black(Some(parent), true);
                self.set_black(Some(grandparent), false);
                self.rotate(grandparent, !parent_left);
            }
        }
        self.set_black(self.root, true);
    }

    fn balance_removal(&mut self, mut id: NodeId) {
        while Some(id) != self.root && self.is_black(Some(id)) {
            let parent = self.nodes[id.0].parent.expect("removal parent");
            let id_left = self.nodes[parent.0].left == Some(id);
            let mut sibling = self.child(Some(parent), !id_left);
            if !self.is_black(sibling) {
                self.set_black(sibling, true);
                self.set_black(Some(parent), false);
                self.rotate(parent, id_left);
                sibling = self.child(Some(parent), !id_left);
            }
            if self.is_black(self.child(sibling, true)) && self.is_black(self.child(sibling, false))
            {
                self.set_black(sibling, false);
                id = parent;
            } else {
                if self.is_black(self.child(sibling, !id_left)) {
                    self.set_black(self.child(sibling, id_left), true);
                    self.set_black(sibling, false);
                    self.rotate(sibling.expect("removal sibling"), !id_left);
                    sibling = self.child(Some(parent), !id_left);
                }
                self.set_black(sibling, self.is_black(Some(parent)));
                self.set_black(Some(parent), true);
                self.set_black(self.child(sibling, !id_left), true);
                self.rotate(parent, id_left);
                id = self.root.expect("balanced root");
            }
        }
        self.set_black(Some(id), true);
    }
}
