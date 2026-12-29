//! Equivalence partitions for physical-location must-equality analyses.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Equality {
    pub(super) values: Vec<usize>,
    next: usize,
}
impl Equality {
    pub(super) fn new(count: usize) -> Self {
        Self {
            values: (0..count).collect(),
            next: count,
        }
    }
    pub(super) fn top(count: usize) -> Self {
        Self {
            values: vec![0; count],
            next: count,
        }
    }
    pub(super) fn forget(&mut self, location: usize) {
        self.values[location] = self.next;
        self.next += 1;
    }
    pub(super) fn copy(&mut self, from: usize, to: usize) {
        self.values[to] = self.values[from];
    }
    pub(super) fn equal(&self, left: usize, right: usize) -> bool {
        self.values[left] == self.values[right]
    }
    pub(super) fn copy_from(&mut self, other: &Self) {
        self.values.copy_from_slice(&other.values);
        self.next = other.next;
    }
    pub(super) fn normalize(&mut self, scratch: &mut Partitions) {
        if scratch.symbols.len() < self.next {
            scratch.symbols.resize(self.next, 0);
            scratch.stamps.resize(self.next, 0);
        }
        scratch.stamp = scratch.stamp.wrapping_add(1);
        if scratch.stamp == 0 {
            scratch.stamps.fill(0);
            scratch.stamp = 1;
        }
        for (index, value) in self.values.iter_mut().enumerate() {
            let label = &mut scratch.symbols[*value];
            if scratch.stamps[*value] != scratch.stamp {
                scratch.stamps[*value] = scratch.stamp;
                *label = index;
            }
            *value = *label;
        }
        self.next = self.values.len();
    }
    pub(super) fn intersect(&mut self, other: &Self, scratch: &mut Partitions) -> bool {
        let mut entries = 0;
        let mut changed = false;
        for (index, (value, incoming)) in self.values.iter_mut().zip(&other.values).enumerate() {
            let mut entry = scratch.heads[*value];
            while entry != usize::MAX && scratch.incoming[entry] != *incoming {
                entry = scratch.next[entry];
            }
            let label = if entry == usize::MAX {
                scratch.incoming[entries] = *incoming;
                scratch.labels[entries] = index;
                scratch.next[entries] = scratch.heads[*value];
                scratch.heads[*value] = entries;
                entries += 1;
                index
            } else {
                scratch.labels[entry]
            };
            changed |= *value != label;
            *value = label;
        }
        scratch.heads.fill(usize::MAX);
        self.next = self.values.len();
        changed
    }
}

// Canonical labels are location indices. Transfer symbols are fresh indices
// above them, so both partition operations can reuse indexed scratch storage.
pub(super) struct Partitions {
    heads: Vec<usize>,
    incoming: Vec<usize>,
    labels: Vec<usize>,
    next: Vec<usize>,
    symbols: Vec<usize>,
    stamps: Vec<usize>,
    stamp: usize,
}
impl Partitions {
    pub(super) fn new(count: usize) -> Self {
        Self {
            heads: vec![usize::MAX; count],
            incoming: vec![0; count],
            labels: vec![0; count],
            next: vec![0; count],
            symbols: Vec::new(),
            stamps: Vec::new(),
            stamp: 0,
        }
    }
}
