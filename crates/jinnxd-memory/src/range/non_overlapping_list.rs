use std::{
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
};

/// An item covering one address range that no other item of its list
/// overlaps.
pub trait NonOverlappingRange {
    fn address(&self) -> u64;
    fn end_address(&self) -> u64;

    fn overlaps_with(&self, address: u64, end_address: u64) -> bool {
        self.address() < end_address && address < self.end_address()
    }
}

impl<T: NonOverlappingRange> NonOverlappingRange for std::sync::Arc<T> {
    fn address(&self) -> u64 {
        T::address(self)
    }
    fn end_address(&self) -> u64 {
        T::end_address(self)
    }
}

/// Non-overlapping items sorted by address, with overlap
/// queries by binary search. Queries return positions in [`Self::items`].
///
/// Each item's address and end address are also kept in `starts` and `ends`,
/// beside the items, so a search reads contiguous keys instead of following
/// a pointer per probe. Item ranges change only through [`Self::update`],
/// which refreshes the keys.
pub struct NonOverlappingRangeList<T> {
    items: Vec<T>,
    starts: Vec<u64>,
    ends: Vec<u64>,
    /// How many items have zero size. Such an item ends before a longer item
    /// at its address that precedes it, so ends are in address order only
    /// without them, and the binary searches can then miss an overlap a scan
    /// finds.
    zero_sized: usize,
    /// The left edge of the last search that found an overlap; consecutive
    /// lookups often hit the same item. Readers on other threads share it,
    /// so it is a relaxed atomic, stored only when it changes.
    last_hit: AtomicUsize,
}

impl<T> Default for NonOverlappingRangeList<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            starts: Vec::new(),
            ends: Vec::new(),
            zero_sized: 0,
            last_hit: AtomicUsize::new(0),
        }
    }
}

impl<T: NonOverlappingRange> NonOverlappingRangeList<T> {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn items(&self) -> &[T] {
        &self.items
    }

    /// Changes the item at `index`, which must keep the list's address order
    /// and not overlap another item.
    pub fn update<R>(&mut self, index: usize, change: impl FnOnce(&mut T) -> R) -> R {
        self.forget_keys(index);
        let item = &mut self.items[index];
        let result = change(item);
        let (start, end) = (item.address(), item.end_address());
        self.set_keys(index, start, end);
        result
    }

    fn set_keys(&mut self, index: usize, start: u64, end: u64) {
        self.starts[index] = start;
        self.ends[index] = end;
        self.zero_sized += usize::from(start == end);
    }

    fn forget_keys(&mut self, index: usize) {
        self.zero_sized -= usize::from(self.starts[index] == self.ends[index]);
    }

    /// Inserts an item that overlaps no other item.
    pub fn add(&mut self, item: T) {
        let (start, end) = (item.address(), item.end_address());
        let index = self.starts.partition_point(|&other| other < start);
        self.starts.insert(index, start);
        self.ends.insert(index, end);
        self.items.insert(index, item);
        self.zero_sized += usize::from(start == end);
    }

    pub fn remove_at(&mut self, index: usize) -> T {
        self.forget_keys(index);
        self.starts.remove(index);
        self.ends.remove(index);
        self.items.remove(index)
    }

    /// Removes the items at `positions`.
    pub fn remove_range(&mut self, positions: Range<usize>) -> Vec<T> {
        for index in positions.clone() {
            self.forget_keys(index);
        }
        self.starts.drain(positions.clone());
        self.ends.drain(positions.clone());
        self.items.drain(positions).collect()
    }

    pub fn clear(&mut self) -> Vec<T> {
        self.starts.clear();
        self.ends.clear();
        self.zero_sized = 0;
        std::mem::take(&mut self.items)
    }

    fn overlaps(&self, index: usize, address: u64, end_address: u64) -> bool {
        self.starts[index] < end_address && address < self.ends[index]
    }

    /// The leftmost overlap when it is the last hit: that item overlaps and
    /// the one before it ends at or below `address`. With ends in address
    /// order, no earlier item overlaps then, which is also what the binary
    /// searches find; with zero-size items the searches decide.
    #[inline]
    fn last_hit_edge(&self, address: u64, end_address: u64) -> Option<usize> {
        let index = self.last_hit.load(Ordering::Relaxed);
        if self.zero_sized != 0
            || index >= self.items.len()
            || !self.overlaps(index, address, end_address)
            || (index > 0 && self.ends[index - 1] > address)
        {
            return None;
        }
        Some(index)
    }

    fn remember_hit(&self, index: usize) {
        if self.last_hit.load(Ordering::Relaxed) != index {
            self.last_hit.store(index, Ordering::Relaxed);
        }
    }

    /// The positions of the items overlapping `address..address + size`, in
    /// address order; empty at the insertion position when none overlaps.
    #[inline]
    pub fn find_overlaps(&self, address: u64, size: u64) -> Range<usize> {
        let end_address = address.wrapping_add(size);
        if let Some(left_edge) = self.last_hit_edge(address, end_address) {
            let next = left_edge + 1;
            // Items after the next one start at or above its address.
            if next == self.items.len() || self.starts[next] >= end_address {
                return left_edge..next;
            }
        }
        let found = self.search_edges(address, end_address);
        if !found.is_empty() {
            self.remember_hit(found.start);
        }
        found
    }

    #[inline(never)]
    fn search_edges(&self, address: u64, end_address: u64) -> Range<usize> {
        let count = self.items.len();
        if count == 0 {
            return 0..0;
        }
        if count == 1 {
            return if self.overlaps(0, address, end_address) {
                0..1
            } else if address < self.starts[0] {
                0..0
            } else {
                1..1
            };
        }
        // Signed indices: `right` drops below `left` at the end.
        let mut left = 0isize;
        let mut right = count as isize - 1;
        let mut left_edge = None;
        let mut right_edge_match = None;
        let mut right_edge_no_match = None;
        while left <= right {
            let range = right - left;
            let middle = left + (range >> 1);
            let overlaps = self.overlaps(middle as usize, address, end_address);
            if range == 0 {
                if overlaps {
                    left_edge = Some(middle);
                    break;
                }
                let insertion = if address < self.starts[middle as usize] {
                    right
                } else {
                    right + 1
                } as usize;
                return insertion..insertion;
            }
            if overlaps {
                right = middle;
                right_edge_match.get_or_insert(middle);
            } else if address < self.starts[middle as usize] {
                right = middle - 1;
                right_edge_no_match = Some(middle);
            } else {
                left = middle + 1;
            }
        }
        let Some(left_edge) = left_edge else {
            let insertion = left as usize;
            return insertion..insertion;
        };
        let Some(right_edge_match) = right_edge_match else {
            return left_edge as usize..left_edge as usize + 1;
        };
        let mut left = right_edge_match;
        let mut right = right_edge_no_match
            .filter(|&index| index > 0)
            .unwrap_or(count as isize - 1);
        while left <= right {
            let range = right - left;
            let middle = right - (range >> 1);
            let overlaps = self.overlaps(middle as usize, address, end_address);
            if range == 0 {
                let end = middle as usize + usize::from(overlaps);
                return left_edge as usize..end;
            }
            if overlaps {
                left = middle;
            } else if address < self.starts[middle as usize] {
                right = middle - 1;
            } else {
                left = middle + 1;
            }
        }
        left_edge as usize..(right + 1) as usize
    }

    /// The leftmost item overlapping `address..address + size`.
    #[inline]
    pub fn find_overlap(&self, address: u64, size: u64) -> Option<usize> {
        let end_address = address.wrapping_add(size);
        self.last_hit_edge(address, end_address)
            .or_else(|| self.search_left_edge(address, end_address))
    }

    #[inline(never)]
    fn search_left_edge(&self, address: u64, end_address: u64) -> Option<usize> {
        let mut left = 0isize;
        let mut right = self.items.len() as isize - 1;
        while left <= right {
            let range = right - left;
            let middle = left + (range >> 1);
            let overlaps = self.overlaps(middle as usize, address, end_address);
            if range == 0 {
                let found = overlaps.then_some(middle as usize);
                if let Some(index) = found {
                    self.remember_hit(index);
                }
                return found;
            }
            if overlaps {
                right = middle;
            } else if address < self.starts[middle as usize] {
                right = middle - 1;
            } else {
                left = middle + 1;
            }
        }
        None
    }

    /// Any item overlapping `address..address + size`: the first one the
    /// binary search meets.
    pub fn find_overlap_fast(&self, address: u64, size: u64) -> Option<usize> {
        let end_address = address.wrapping_add(size);
        let mut left = 0isize;
        let mut right = self.items.len() as isize - 1;
        while left <= right {
            let middle = left + ((right - left) >> 1);
            if self.overlaps(middle as usize, address, end_address) {
                return Some(middle as usize);
            }
            if address < self.starts[middle as usize] {
                right = middle - 1;
            } else {
                left = middle + 1;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct Item(u64, u64);
    impl NonOverlappingRange for Item {
        fn address(&self) -> u64 {
            self.0
        }
        fn end_address(&self) -> u64 {
            self.0 + self.1
        }
    }

    #[test]
    fn cached_queries_follow_range_edits_and_removal() {
        let mut list = NonOverlappingRangeList::default();
        list.add(Item(0x100, 0x20));
        list.add(Item(0x200, 0x20));
        list.add(Item(0x300, 0x20));
        assert_eq!(list.find_overlap(0x208, 1), Some(1));
        list.update(1, |item| item.0 = 0x210);
        assert_eq!(list.find_overlap(0x208, 1), None);
        assert_eq!(list.find_overlap(0x228, 1), Some(1));
        list.remove_at(0);
        assert_eq!(list.find_overlaps(0x210, 0x100), 0..2);
        list.update(0, |item| item.1 = 0);
        assert_eq!(list.find_overlap(0x210, 1), None);
        list.update(0, |item| item.1 = 0x10);
        assert_eq!(list.find_overlap(0x210, 1), Some(0));
        list.remove_range(0..1);
        assert_eq!(list.find_overlap(0x308, 1), Some(0));
        list.clear();
        assert_eq!(list.find_overlaps(0x308, 1), 0..0);
        list.add(Item(0x400, 0x20));
        assert_eq!(list.find_overlap(0x408, 1), Some(0));
    }

    /// Lists built by insertions that overlap nothing, with zero-size items
    /// in some, and queries repeated around earlier hits so the last-hit path
    /// answers some of them. Every answer equals the binary searches'; without
    /// zero-size items, whose end breaks the address order of ends, it also
    /// equals a scan.
    #[test]
    fn overlap_queries_match_the_binary_searches() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for (count, zero_sizes) in [
            (0, false),
            (1, false),
            (2, false),
            (3, true),
            (64, false),
            (64, true),
        ] {
            let mut list = NonOverlappingRangeList::default();
            while (list.items().len() as u64) < count {
                let address = next(count * 48 + 64) & !3;
                let size = if zero_sizes && next(4) == 0 {
                    0
                } else {
                    1 + next(4) * 16
                };
                if list.items().iter().all(|item: &Item| {
                    !item.overlaps_with(address, address + size)
                        && !Item(address, size).overlaps_with(item.0, item.0 + item.1)
                }) {
                    list.add(Item(address, size));
                }
            }
            let mut start = 0;
            for query in 0..4000 {
                start = if query % 2 == 1 {
                    start + next(8)
                } else {
                    next(count * 48 + 128)
                };
                let size = next(96);
                let end = start + size;
                let found = list.find_overlaps(start, size);
                let leftmost = list.find_overlap(start, size);
                assert_eq!(found, list.search_edges(start, end), "{start:#x}+{size:#x}");
                assert_eq!(leftmost, list.search_left_edge(start, end));
                let expected: Vec<_> = (0..list.items().len())
                    .filter(|&index| list.items()[index].overlaps_with(start, end))
                    .collect();
                if zero_sizes {
                    continue;
                }
                assert_eq!(found.is_empty(), expected.is_empty());
                assert!(expected.is_empty() || found.eq(expected.iter().copied()));
                assert_eq!(leftmost, expected.first().copied());
                let any = list.find_overlap_fast(start, size);
                assert_eq!(any.is_some(), !expected.is_empty());
                assert!(any.is_none_or(|index| expected.contains(&index)));
            }
        }
    }
}
