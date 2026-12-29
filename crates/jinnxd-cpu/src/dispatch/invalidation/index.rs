//! Coverage lookup and publication order, mutated under the engine state lock.
use super::super::lookup::{Key, mode_code};
use rustc_hash::FxHashMap;
use std::ops::Range;

#[derive(Default)]
pub(in crate::dispatch) struct CaptureIndex {
    root: Option<Box<Node>>,
}
impl CaptureIndex {
    pub(in crate::dispatch) fn insert(&mut self, owner: Key, range: Range<u64>) {
        self.root = Some(Node::insert(
            self.root.take(),
            Box::new(Node {
                key: (range.start, owner.0, mode_code(owner.1)),
                owner,
                end: range.end,
                max_end: range.end,
                height: 1,
                left: None,
                right: None,
            }),
        ));
    }
    pub(in crate::dispatch) fn remove(&mut self, owner: Key, start: u64) {
        self.root = Node::remove(self.root.take(), (start, owner.0, mode_code(owner.1)));
    }
    pub(in crate::dispatch) fn clear(&mut self) {
        self.root = None;
    }
    pub(in crate::dispatch) fn overlapping(&self, range: &Range<u64>) -> Vec<Key> {
        self.overlapping_with_max_end(range, |node| node.max_end)
    }
    fn overlapping_with_max_end(
        &self,
        range: &Range<u64>,
        mut max_end: impl FnMut(&Node) -> u64,
    ) -> Vec<Key> {
        let mut owners = Vec::new();
        Node::collect(self.root.as_deref(), range, &mut owners, &mut max_end);
        owners
    }
}

type TreeKey = (u64, u64, u32);
struct Node {
    key: TreeKey,
    owner: Key,
    end: u64,
    max_end: u64,
    height: u8,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}
impl Node {
    fn height(node: &Option<Box<Self>>) -> u8 {
        node.as_ref().map_or(0, |node| node.height)
    }
    fn refresh(&mut self) {
        self.height = 1 + Self::height(&self.left).max(Self::height(&self.right));
        self.max_end = self
            .end
            .max(self.left.as_ref().map_or(0, |node| node.max_end))
            .max(self.right.as_ref().map_or(0, |node| node.max_end));
    }
    fn rotate_left(mut node: Box<Self>) -> Box<Self> {
        let mut root = node.right.take().unwrap();
        node.right = root.left.take();
        node.refresh();
        root.left = Some(node);
        root.refresh();
        root
    }
    fn rotate_right(mut node: Box<Self>) -> Box<Self> {
        let mut root = node.left.take().unwrap();
        node.left = root.right.take();
        node.refresh();
        root.right = Some(node);
        root.refresh();
        root
    }
    fn balance(mut node: Box<Self>) -> Box<Self> {
        node.refresh();
        let difference = i16::from(Self::height(&node.left)) - i16::from(Self::height(&node.right));
        if difference > 1 {
            let left = node.left.as_ref().unwrap();
            if Self::height(&left.left) < Self::height(&left.right) {
                node.left = node.left.take().map(Self::rotate_left);
            }
            Self::rotate_right(node)
        } else if difference < -1 {
            let right = node.right.as_ref().unwrap();
            if Self::height(&right.right) < Self::height(&right.left) {
                node.right = node.right.take().map(Self::rotate_right);
            }
            Self::rotate_left(node)
        } else {
            node
        }
    }
    fn insert(tree: Option<Box<Self>>, item: Box<Self>) -> Box<Self> {
        let Some(mut node) = tree else {
            return item;
        };
        match item.key.cmp(&node.key) {
            std::cmp::Ordering::Less => node.left = Some(Self::insert(node.left.take(), item)),
            std::cmp::Ordering::Greater => node.right = Some(Self::insert(node.right.take(), item)),
            std::cmp::Ordering::Equal => node.end = item.end,
        }
        Self::balance(node)
    }
    fn take_first(mut node: Box<Self>) -> (Box<Self>, Option<Box<Self>>) {
        let Some(left) = node.left.take() else {
            let right = node.right.take();
            return (node, right);
        };
        let (first, left) = Self::take_first(left);
        node.left = left;
        (first, Some(Self::balance(node)))
    }
    fn remove(tree: Option<Box<Self>>, key: TreeKey) -> Option<Box<Self>> {
        let mut node = tree?;
        match key.cmp(&node.key) {
            std::cmp::Ordering::Less => node.left = Self::remove(node.left.take(), key),
            std::cmp::Ordering::Greater => node.right = Self::remove(node.right.take(), key),
            std::cmp::Ordering::Equal => {
                let Some(right) = node.right.take() else {
                    return node.left.take();
                };
                let (mut next, right) = Self::take_first(right);
                next.left = node.left.take();
                next.right = right;
                node = next;
            }
        }
        Some(Self::balance(node))
    }
    fn collect(
        node: Option<&Self>,
        range: &Range<u64>,
        owners: &mut Vec<Key>,
        max_end: &mut impl FnMut(&Node) -> u64,
    ) {
        let Some(node) = node else {
            return;
        };
        if range.start >= max_end(node) {
            return;
        }
        Self::collect(node.left.as_deref(), range, owners, max_end);
        if node.key.0 < range.end {
            if range.start < node.end {
                owners.push(node.owner);
            }
            Self::collect(node.right.as_deref(), range, owners, max_end);
        }
    }
}

struct Links {
    previous: Option<Key>,
    next: Option<Key>,
}
/// Keeps original publication age across replacements and removes by key.
#[derive(Default)]
pub(in crate::dispatch) struct PublicationOrder {
    links: FxHashMap<Key, Links>,
    first: Option<Key>,
    last: Option<Key>,
}
impl PublicationOrder {
    pub(in crate::dispatch) fn push_back(&mut self, key: Key) {
        if let Some(last) = self.last {
            self.links.get_mut(&last).unwrap().next = Some(key);
        } else {
            self.first = Some(key);
        }
        self.links.insert(
            key,
            Links {
                previous: self.last,
                next: None,
            },
        );
        self.last = Some(key);
    }
    /// A mode-changing replacement keeps the address's original publication age.
    pub(in crate::dispatch) fn replace_key(&mut self, old: Key, new: Key) {
        if old == new {
            return;
        }
        assert!(
            !self.links.contains_key(&new),
            "replacement publication already ordered"
        );
        let links = self
            .links
            .remove(&old)
            .expect("published unit has an order entry");
        if let Some(previous) = links.previous {
            self.links.get_mut(&previous).unwrap().next = Some(new);
        } else {
            self.first = Some(new);
        }
        if let Some(next) = links.next {
            self.links.get_mut(&next).unwrap().previous = Some(new);
        } else {
            self.last = Some(new);
        }
        self.links.insert(new, links);
    }
    pub(in crate::dispatch) fn remove(&mut self, key: &Key) -> Option<Key> {
        let links = self.links.remove(key)?;
        if let Some(previous) = links.previous {
            self.links.get_mut(&previous).unwrap().next = links.next;
        } else {
            self.first = links.next;
        }
        if let Some(next) = links.next {
            self.links.get_mut(&next).unwrap().previous = links.previous;
        } else {
            self.last = links.previous;
        }
        Some(*key)
    }
    pub(in crate::dispatch) fn pop_front(&mut self) -> Option<Key> {
        self.remove(&self.first?)
    }
    pub(in crate::dispatch) fn clear(&mut self) {
        self.links.clear();
        self.first = None;
        self.last = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::ExecutionMode::{A64, Arm, Thumb};

    #[test]
    fn overlaps_find_earlier_starts_modes_and_changed_extents() {
        let mut index = CaptureIndex::default();
        for (key, range) in [
            ((20, A64), 10..40),
            ((20, Arm), 10..25),
            ((12, Thumb), 10..15),
        ] {
            index.insert(key, range);
        }
        assert_eq!(index.overlapping(&(25..26)), [(20, A64)]);
        assert_eq!(index.overlapping(&(15..16)), [(20, A64), (20, Arm)]);
        assert!(index.overlapping(&(40..41)).is_empty());
        index.remove((20, A64), 10);
        index.insert((20, A64), 20..22);
        assert!(index.overlapping(&(25..26)).is_empty());
        assert_eq!(index.overlapping(&(21..22)), [(20, Arm), (20, A64)]);
        index.insert((20, A64), 20..50);
        assert_eq!(index.overlapping(&(49..50)), [(20, A64)]);
        index.clear();
        assert!(index.overlapping(&(0..u64::MAX)).is_empty());
    }

    #[test]
    fn overlap_queries_prune_unrelated_captures_after_edits() {
        let mut index = CaptureIndex::default();
        for key in 0..512 {
            index.insert((key * 16, A64), key * 16..key * 16 + 4);
        }
        for key in (0..512).step_by(3) {
            index.remove((key * 16, A64), key * 16);
        }
        index.insert((8, Arm), 8..6000);
        let mut visited = 0;
        let overlaps = index.overlapping_with_max_end(&(4096..4097), |node| {
            visited += 1;
            node.max_end
        });
        assert_eq!(overlaps, [(8, Arm), (4096, A64)]);
        assert!(visited < 40, "visited {visited} nodes for two overlaps");
        eprintln!("overlap witness: 342 captures, 2 overlaps, {visited} visited nodes");
        index.remove((8, Arm), 8);
        assert!(index.overlapping(&(4096 + 4..4096 + 8)).is_empty());
        for key in (0..512).rev() {
            index.remove((key * 16, A64), key * 16);
        }
        assert!(index.overlapping(&(0..u64::MAX)).is_empty());
    }

    #[test]
    fn mode_replacement_preserves_publication_age_at_each_position() {
        for address in [12, 20, 40] {
            let mut order = PublicationOrder::default();
            for address in [12, 20, 40] {
                order.push_back((address, Arm));
            }
            order.replace_key((address, Arm), (address, Thumb));
            for expected in [12, 20, 40] {
                assert_eq!(
                    order.pop_front(),
                    Some((expected, if expected == address { Thumb } else { Arm }))
                );
            }
            assert_eq!(order.pop_front(), None);
        }
    }
}
