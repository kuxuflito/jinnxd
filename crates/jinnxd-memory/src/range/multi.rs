use super::{INVALID_ADDRESS, MemoryRange};
use std::{fmt, sync::Arc};

/// A sequence of memory ranges that behaves as one contiguous range. Holes
/// are ranges at `INVALID_ADDRESS`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MultiRange(Ranges);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Ranges {
    Single(MemoryRange),
    Multiple(Arc<[MemoryRange]>),
}

impl MultiRange {
    pub fn new(address: u64, size: u64) -> Self {
        Self(Ranges::Single(MemoryRange::new(address, size)))
    }

    pub fn from_ranges(ranges: Vec<MemoryRange>) -> Self {
        if ranges.len() == 1 {
            Self(Ranges::Single(ranges[0]))
        } else {
            Self(Ranges::Multiple(ranges.into()))
        }
    }

    fn ranges(&self) -> &[MemoryRange] {
        match &self.0 {
            Ranges::Single(range) => std::slice::from_ref(range),
            Ranges::Multiple(ranges) => ranges,
        }
    }

    /// True for a single hole.
    pub fn is_unmapped(&self) -> bool {
        matches!(self.0, Ranges::Single(range) if range.is_unmapped())
    }

    pub fn count(&self) -> usize {
        self.ranges().len()
    }

    pub fn sub_range(&self, index: usize) -> MemoryRange {
        self.ranges()[index]
    }

    pub fn sub_ranges(&self) -> impl Iterator<Item = MemoryRange> + '_ {
        self.ranges().iter().copied()
    }

    /// The part of this range from `offset`, `size` bytes long.
    ///
    /// # Panics
    /// When a single range is sliced past its end.
    pub fn slice(&self, mut offset: u64, mut size: u64) -> Self {
        if let Ranges::Single(range) = self.0 {
            assert!(
                size <= range.size - offset,
                "multi-range slice out of range"
            );
            return Self::new(range.address.wrapping_add(offset), size);
        }
        let mut ranges = Vec::new();
        for range in self.ranges() {
            if offset == 0 {
                ranges.push(MemoryRange::new(range.address, size.min(range.size)));
                size = size.saturating_sub(range.size);
            } else if offset < range.size {
                let slice_size = size.min(range.size - offset);
                let address = if range.is_unmapped() {
                    range.address
                } else {
                    range.address + offset
                };
                ranges.push(MemoryRange::new(address, slice_size));
                size -= slice_size;
            }
            if size == 0 {
                break;
            }
            offset = offset.saturating_sub(range.size);
        }
        Self::from_ranges(ranges)
    }

    pub fn overlaps_with(&self, other: &Self) -> bool {
        self.ranges()
            .iter()
            .any(|range| other.ranges().iter().any(|other| range.overlaps(*other)))
    }

    pub fn contains(&self, other: &Self) -> bool {
        self.find_offset(other).is_some()
    }

    /// The byte offset of `other` inside this range, if this range contains it.
    pub fn find_offset(&self, other: &Self) -> Option<u64> {
        let this = self.ranges();
        let others = other.ranges();
        let (this_count, other_count) = (this.len(), others.len());
        if this_count == 1 && other_count == 1 {
            let (current, other) = (this[0], others[0]);
            return (other.address >= current.address
                && other.end_address() <= current.end_address())
            .then(|| other.address - current.address);
        }
        if this_count < other_count {
            return None;
        }
        let (other_first, other_last) = (others[0], others[other_count - 1]);
        let mut base = 0;
        for index in 0..=this_count - other_count {
            let (first, last) = (this[index], this[index + other_count - 1]);
            let found = if other_count > 1 {
                other_first.address >= first.address
                    && other_first.end_address() == first.end_address()
                    && other_last.address == last.address
                    && other_last.end_address() <= last.end_address()
                    && (1..other_count - 1).all(|inner| this[index + inner] == others[inner])
            } else {
                first.address <= other_first.address
                    && first.end_address() >= other_first.end_address()
            };
            if found {
                return Some(base + (other_first.address - first.address));
            }
            base += this[index].size;
        }
        None
    }

    pub fn size(&self) -> u64 {
        self.ranges().iter().map(|range| range.size).sum()
    }

    /// The address of the first mapped range, or `INVALID_ADDRESS`.
    pub fn base_address(&self) -> u64 {
        self.ranges()
            .iter()
            .find(|range| !range.is_unmapped())
            .map_or(INVALID_ADDRESS, |range| range.address)
    }
}

impl fmt::Display for MultiRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, range) in self.ranges().iter().enumerate() {
            if index != 0 {
                f.write_str(", ")?;
            }
            write!(f, "{range}")?;
        }
        Ok(())
    }
}
