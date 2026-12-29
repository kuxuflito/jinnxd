use std::collections::HashMap;

struct Node {
    address: u64,
    previous: Option<usize>,
    next: Option<usize>,
}

enum Slot {
    Occupied(Node),
    Vacant(Option<usize>),
}

/// The insertion list has node identity independent of its address lookup.
/// A repeated address replaces the lookup entry without removing the older node.
pub(super) struct FreeOrder {
    nodes: Vec<Slot>,
    vacant: Option<usize>,
    indices: HashMap<u64, usize>,
    last: usize,
}
impl FreeOrder {
    pub(super) fn new(address: u64) -> Self {
        Self {
            nodes: vec![Slot::Occupied(Node {
                address,
                previous: None,
                next: None,
            })],
            vacant: None,
            indices: HashMap::from([(address, 0)]),
            last: 0,
        }
    }
    fn node(&self, index: usize) -> Option<&Node> {
        match self.nodes.get(index)? {
            Slot::Occupied(node) => Some(node),
            Slot::Vacant(_) => None,
        }
    }
    fn node_mut(&mut self, index: usize) -> Option<&mut Node> {
        match self.nodes.get_mut(index)? {
            Slot::Occupied(node) => Some(node),
            Slot::Vacant(_) => None,
        }
    }
    pub(super) fn index(&self, address: u64) -> Option<usize> {
        self.indices.get(&address).copied()
    }
    pub(super) fn address(&self, index: usize) -> Option<u64> {
        Some(self.node(index)?.address)
    }
    pub(super) fn last(&self) -> Option<u64> {
        self.address(self.last)
    }
    pub(super) fn previous(&self, index: usize) -> Option<usize> {
        self.node(index)?.previous
    }
    pub(super) fn next(&self, index: usize) -> Option<usize> {
        self.node(index)?.next
    }
    pub(super) fn insert_after(&mut self, previous: usize, address: u64) -> Option<()> {
        let next = self.node(previous)?.next;
        let node = Slot::Occupied(Node {
            address,
            previous: Some(previous),
            next,
        });
        let index = if let Some(index) = self.vacant {
            let Slot::Vacant(next) = std::mem::replace(&mut self.nodes[index], node) else {
                unreachable!("live node in NV free-node chain");
            };
            self.vacant = next;
            index
        } else {
            self.nodes.push(node);
            self.nodes.len() - 1
        };
        self.node_mut(previous)?.next = Some(index);
        if let Some(next) = next {
            self.node_mut(next)?.previous = Some(index);
        } else {
            self.last = index;
        }
        self.indices.insert(address, index);
        Some(())
    }
    pub(super) fn remove(&mut self, address: u64) -> Option<()> {
        let index = self.indices.remove(&address)?;
        let Slot::Occupied(node) =
            std::mem::replace(&mut self.nodes[index], Slot::Vacant(self.vacant))
        else {
            return None;
        };
        if let Some(previous) = node.previous {
            self.node_mut(previous)?.next = node.next;
        }
        if let Some(next) = node.next {
            self.node_mut(next)?.previous = node.previous;
        } else {
            self.last = node.previous.unwrap_or(index);
        }
        self.vacant = Some(index);
        Some(())
    }
}
