//! Address-and-size values for physical regions and unmapped holes.

use std::fmt;

mod interval_tree;
mod multi;
mod multi_list;
#[cfg(test)]
mod multi_list_tests;
mod non_overlapping_list;
pub use multi::MultiRange;
pub use multi_list::{MultiRangeItem, MultiRangeList};
pub use non_overlapping_list::{NonOverlappingRange, NonOverlappingRangeList};

pub const INVALID_ADDRESS: u64 = u64::MAX;
pub const EMPTY: MemoryRange = MemoryRange::new(0, 0);

/// Describes an address and size without validating access or host mappings.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MemoryRange {
    pub address: u64,
    pub size: u64,
}
impl MemoryRange {
    pub const fn new(address: u64, size: u64) -> Self {
        Self { address, size }
    }
    pub fn end_address(self) -> u64 {
        self.address.wrapping_add(self.size)
    }
    /// Whether the ranges intersect; a zero-size range strictly inside the
    /// other overlaps it, and a range whose end wraps overlaps nothing.
    pub fn overlaps(self, other: Self) -> bool {
        let end = self.end_address();
        let other_end = other.end_address();
        end >= self.address
            && other_end >= other.address
            && self.address < other_end
            && other.address < end
    }
    pub fn is_unmapped(self) -> bool {
        self.address == INVALID_ADDRESS
    }
}
impl fmt::Display for MemoryRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_unmapped() {
            write!(f, "[Unmapped 0x{:X}]", self.size)
        } else {
            write!(f, "[0x{:X}, 0x{:X})", self.address, self.end_address())
        }
    }
}
