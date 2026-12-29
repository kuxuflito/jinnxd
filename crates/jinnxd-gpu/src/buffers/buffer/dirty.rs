//! Precise dirty interval of the GPU resource-write owner.
use std::cell::Cell;

const NOT_DIRTY: u64 = u64::MAX;
type Interval = Option<(u64, u64)>;

/// Only the private GPU owner and its precise resource callback access these
/// words. No interval borrow survives tracking, range or upload callbacks.
pub(super) struct DirtyRange {
    start: Cell<u64>,
    end: Cell<u64>,
}
impl DirtyRange {
    pub(super) fn new() -> Self {
        Self {
            start: Cell::new(NOT_DIRTY),
            end: Cell::new(0),
        }
    }
    #[inline]
    pub(super) fn set(&self, start: u64, end: u64) {
        self.start.set(start);
        self.end.set(end);
    }
    #[inline]
    pub(super) fn get(&self) -> Interval {
        let start = self.start.get();
        (start != NOT_DIRTY).then(|| (start, self.end.get()))
    }
    #[inline]
    pub(super) fn clear(&self) {
        self.start.set(NOT_DIRTY);
    }
    #[inline]
    pub(super) fn clear_overlapping(&self, address: u64, size: u64) {
        let start = self.start.get();
        if start == NOT_DIRTY {
            return;
        }
        let range_end = address + size;
        if range_end > start {
            let end = self.end.get();
            if address < end {
                if address <= start {
                    self.start.set(if range_end < end {
                        range_end
                    } else {
                        NOT_DIRTY
                    });
                } else if range_end >= end {
                    self.end.set(address);
                }
            }
        }
    }
    #[inline]
    pub(super) fn overlapping(&self, address: u64, size: u64) -> Interval {
        let start = self.start.get();
        if start == NOT_DIRTY || address + size <= start {
            return None;
        }
        let end = self.end.get();
        (address < end).then_some((start, end))
    }
}
