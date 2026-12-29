use crate::{Error, Result};
use std::ops::Range;

pub(super) struct Ranges {
    free: Vec<Range<u64>>,
}
pub(super) struct Selection {
    index: usize,
    range: Range<u64>,
}
impl Ranges {
    pub(super) fn new(size: u64, live_capacity: usize) -> Result<Self> {
        let mut ranges = Self { free: Vec::new() };
        ranges.reserve(live_capacity)?;
        ranges.free.push(0..size);
        Ok(ranges)
    }
    pub(super) fn reserve(&mut self, live_capacity: usize) -> Result<()> {
        // n live slices leave at most n+1 holes; reserve before exposing a slice
        // so its eventual free cannot allocate in Drop.
        let needed = live_capacity
            .checked_add(1)
            .ok_or(Error::Unsupported("memory pool range capacity overflow"))?;
        self.free
            .try_reserve_exact(needed.saturating_sub(self.free.len()))
            .map_err(|_| Error::Unsupported("memory pool range allocation"))
    }
    pub(super) fn select(&self, size: u64, alignment: u64) -> Option<Selection> {
        let mask = alignment.checked_sub(1)?;
        self.free.iter().enumerate().find_map(|(index, range)| {
            let start = range.start.checked_add(mask)? & !mask;
            let end = start.checked_add(size)?;
            (end <= range.end).then_some(Selection {
                index,
                range: start..end,
            })
        })
    }
    pub(super) fn allocate_range_aligned(
        &mut self,
        size: u64,
        alignment: u64,
    ) -> std::result::Result<Range<u64>, ()> {
        let selected = self.select(size, alignment).ok_or(())?;
        Ok(self.allocate(selected))
    }
    pub(super) fn allocate(&mut self, selected: Selection) -> Range<u64> {
        let Selection {
            index,
            range: selected,
        } = selected;
        let range = self.free[index].clone();
        match (range.start < selected.start, selected.end < range.end) {
            (false, false) => {
                self.free.remove(index);
            }
            (false, true) => self.free[index].start = selected.end,
            (true, false) => self.free[index].end = selected.start,
            (true, true) => {
                debug_assert!(self.free.len() < self.free.capacity());
                self.free[index].end = selected.start;
                self.free.insert(index + 1, selected.end..range.end);
            }
        }
        selected
    }
    pub(super) fn free_range(&mut self, range: Range<u64>) {
        let index = self.free.partition_point(|free| free.start < range.start);
        debug_assert!(range.start < range.end);
        debug_assert!(index == 0 || self.free[index - 1].end <= range.start);
        debug_assert!(index == self.free.len() || range.end <= self.free[index].start);
        let left = index != 0 && self.free[index - 1].end == range.start;
        let right = index < self.free.len() && self.free[index].start == range.end;
        match (left, right) {
            (true, true) => {
                self.free[index - 1].end = self.free[index].end;
                self.free.remove(index);
            }
            (true, false) => self.free[index - 1].end = range.end,
            (false, true) => self.free[index].start = range.start,
            (false, false) => {
                debug_assert!(self.free.len() < self.free.capacity());
                self.free.insert(index, range);
            }
        }
    }
    pub(super) fn total_available(&self) -> u64 {
        self.free.iter().map(|range| range.end - range.start).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_fit_keeps_alignment_holes_and_coalesces_neighbours() {
        let mut ranges = Ranges::new(100, 6).unwrap();
        let a = ranges.allocate_range_aligned(10, 1).unwrap();
        let b = ranges.allocate_range_aligned(30, 1).unwrap();
        let c = ranges.allocate_range_aligned(10, 1).unwrap();
        let d = ranges.allocate_range_aligned(20, 1).unwrap();
        let e = ranges.allocate_range_aligned(10, 1).unwrap();
        ranges.free_range(b);
        ranges.free_range(d);
        let f = ranges.allocate_range_aligned(16, 4).unwrap();
        assert_eq!(f, 12..28);
        ranges.free_range(a);
        ranges.free_range(c);
        ranges.free_range(e);
        ranges.free_range(f);
        assert_eq!(ranges.total_available(), 100);
        assert_eq!(ranges.allocate_range_aligned(100, 1), Ok(0..100));
    }
}
