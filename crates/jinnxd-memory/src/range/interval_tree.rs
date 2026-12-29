use std::sync::Arc;

/// Half-open intervals keyed by their start, each with any number of values,
/// augmented with the greatest end of every subtree. A treap over an arena
/// keeps the tree balanced in expectation.
pub(super) struct IntervalTree<T> {
    nodes: Vec<Node<T>>,
    free: Vec<usize>,
    root: Option<usize>,
    seed: u64,
}

struct Node<T> {
    start: u64,
    /// The greatest end of this node's values.
    end: u64,
    /// The greatest end in this subtree.
    max: u64,
    priority: u64,
    left: Option<usize>,
    right: Option<usize>,
    values: Vec<(u64, Arc<T>)>,
}

impl<T> Default for IntervalTree<T> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            root: None,
            seed: 0x9e37_79b9_7f4a_7c15,
        }
    }
}

impl<T> IntervalTree<T> {
    fn next_priority(&mut self) -> u64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed
    }

    fn update(&mut self, index: usize) {
        let node = &self.nodes[index];
        let mut max = node.end;
        for child in [node.left, node.right].into_iter().flatten() {
            max = max.max(self.nodes[child].max);
        }
        self.nodes[index].max = max;
    }

    /// Splits `tree` into the nodes with start below `key` and the rest.
    fn split(&mut self, tree: Option<usize>, key: u64) -> (Option<usize>, Option<usize>) {
        let Some(index) = tree else {
            return (None, None);
        };
        if self.nodes[index].start < key {
            let (left, right) = self.split(self.nodes[index].right, key);
            self.nodes[index].right = left;
            self.update(index);
            (Some(index), right)
        } else {
            let (left, right) = self.split(self.nodes[index].left, key);
            self.nodes[index].left = right;
            self.update(index);
            (left, Some(index))
        }
    }

    /// Joins two trees where every start in `left` is below every start in `right`.
    fn merge(&mut self, left: Option<usize>, right: Option<usize>) -> Option<usize> {
        match (left, right) {
            (None, tree) | (tree, None) => tree,
            (Some(left), Some(right)) => {
                if self.nodes[left].priority > self.nodes[right].priority {
                    let merged = self.merge(self.nodes[left].right, Some(right));
                    self.nodes[left].right = merged;
                    self.update(left);
                    Some(left)
                } else {
                    let merged = self.merge(Some(left), self.nodes[right].left);
                    self.nodes[right].left = merged;
                    self.update(right);
                    Some(right)
                }
            }
        }
    }

    fn find(&self, start: u64) -> Option<usize> {
        let mut current = self.root;
        while let Some(index) = current {
            let node = &self.nodes[index];
            current = match start.cmp(&node.start) {
                std::cmp::Ordering::Less => node.left,
                std::cmp::Ordering::Greater => node.right,
                std::cmp::Ordering::Equal => return Some(index),
            };
        }
        None
    }

    /// Updates the cached ends on the path from the root to `start`.
    fn refresh_path(&mut self, start: u64) {
        let mut path = Vec::new();
        let mut current = self.root;
        while let Some(index) = current {
            path.push(index);
            let node = &self.nodes[index];
            current = match start.cmp(&node.start) {
                std::cmp::Ordering::Less => node.left,
                std::cmp::Ordering::Greater => node.right,
                std::cmp::Ordering::Equal => None,
            };
        }
        for index in path.into_iter().rev() {
            self.update(index);
        }
    }

    pub(super) fn add(&mut self, start: u64, end: u64, value: Arc<T>) {
        if let Some(index) = self.find(start) {
            let node = &mut self.nodes[index];
            node.values.push((end, value));
            node.end = node.end.max(end);
            self.refresh_path(start);
            return;
        }
        let node = Node {
            start,
            end,
            max: end,
            priority: self.next_priority(),
            left: None,
            right: None,
            values: vec![(end, value)],
        };
        let index = match self.free.pop() {
            Some(index) => {
                self.nodes[index] = node;
                index
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        };
        let (left, right) = self.split(self.root, start);
        let left = self.merge(left, Some(index));
        self.root = self.merge(left, right);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    /// Removes every interval of `value` that starts at `start` and returns
    /// how many were removed.
    pub(super) fn remove(&mut self, start: u64, value: &Arc<T>) -> usize {
        let Some(index) = self.find(start) else {
            return 0;
        };
        let node = &mut self.nodes[index];
        let before = node.values.len();
        node.values.retain(|(_, item)| !Arc::ptr_eq(item, value));
        let removed = before - node.values.len();
        if removed == 0 {
            return 0;
        }
        if node.values.is_empty() {
            let (left, rest) = self.split(self.root, start);
            let (middle, right) = match start.checked_add(1) {
                Some(next) => self.split(rest, next),
                None => (rest, None),
            };
            debug_assert_eq!(middle, Some(index));
            self.nodes[index].left = None;
            self.nodes[index].right = None;
            self.free.push(index);
            self.root = self.merge(left, right);
        } else {
            node.end = node.values.iter().map(|(end, _)| *end).max().unwrap();
            self.refresh_path(start);
        }
        removed
    }

    /// Appends the values of every interval overlapping `start..end`, in start
    /// order and, for one start, in insertion order.
    pub(super) fn overlaps(&self, start: u64, end: u64, output: &mut Vec<Arc<T>>) {
        if let Some(root) = self.root {
            self.subtree_overlaps(root, start, end, output);
        }
    }

    /// `overlaps` within the subtree at `index`. The recursion depth is the
    /// treap's height.
    fn subtree_overlaps(&self, index: usize, start: u64, end: u64, output: &mut Vec<Arc<T>>) {
        let node = &self.nodes[index];
        if start >= node.max {
            return;
        }
        if let Some(left) = node.left {
            self.subtree_overlaps(left, start, end, output);
        }
        if end > node.start {
            if start < node.end {
                output.extend(
                    node.values
                        .iter()
                        .filter(|(value_end, _)| start < *value_end)
                        .map(|(_, value)| value.clone()),
                );
            }
            if let Some(right) = node.right {
                self.subtree_overlaps(right, start, end, output);
            }
        }
    }

    /// The values of the intervals that start exactly at `start`, in
    /// insertion order.
    pub(super) fn starting_at(&self, start: u64) -> impl Iterator<Item = &Arc<T>> {
        self.find(start)
            .into_iter()
            .flat_map(|index| self.nodes[index].values.iter().map(|(_, value)| value))
    }

    /// Every interval as `(start, value)`, in start order.
    pub(super) fn entries(&self) -> Vec<(u64, Arc<T>)> {
        let mut result = Vec::new();
        let mut stack = Vec::new();
        let mut current = self.root;
        while current.is_some() || !stack.is_empty() {
            while let Some(index) = current {
                stack.push(index);
                current = self.nodes[index].left;
            }
            let index = stack.pop().unwrap();
            let node = &self.nodes[index];
            result.extend(
                node.values
                    .iter()
                    .map(|(_, value)| (node.start, value.clone())),
            );
            current = node.right;
        }
        result
    }
}
