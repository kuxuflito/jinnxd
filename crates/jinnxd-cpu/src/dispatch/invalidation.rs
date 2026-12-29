//! Bounded record of invalidated guest ranges. A compile notes the log's
//! sequence before it captures guest code and checks the newer entries before
//! it publishes, so an invalidation of other code never discards its work.
use super::provider::TranslationRequest;
use std::{collections::VecDeque, ops::Range};

mod index;
pub(super) use index::{CaptureIndex, PublicationOrder};

/// Enough for a guest JIT's maintenance of a few pages during one compile.
const CAPACITY: usize = 256;

pub(super) struct InvalidationLog {
    ranges: VecDeque<Range<u64>>,
    /// Sequence number of `ranges[0]`.
    first: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Since {
    Unchanged,
    Overlapped,
    /// Entries newer than the sequence were dropped; compare the code instead.
    Unknown,
}

impl InvalidationLog {
    /// Allocated once, so recording never allocates under the engine lock.
    pub fn new() -> Self {
        Self {
            ranges: VecDeque::with_capacity(CAPACITY),
            first: 0,
        }
    }
    /// Sequence the next invalidation receives.
    pub fn sequence(&self) -> u64 {
        self.first + self.ranges.len() as u64
    }
    pub fn record(&mut self, range: Range<u64>) {
        if self.ranges.len() == CAPACITY {
            self.ranges.pop_front();
            self.first += 1;
        }
        self.ranges.push_back(range);
    }
    /// Whether an invalidation recorded at or after `sequence` overlaps `coverage`.
    pub fn since(&self, sequence: u64, coverage: &Range<u64>) -> Since {
        let Some(skip) = sequence.checked_sub(self.first) else {
            return Since::Unknown;
        };
        if self
            .ranges
            .iter()
            .skip(skip as usize)
            .any(|range| overlaps(range, coverage))
        {
            Since::Overlapped
        } else {
            Since::Unchanged
        }
    }
}

/// Guest bytes a translation was compiled from.
pub(super) fn coverage(request: &TranslationRequest) -> Range<u64> {
    request.coverage_start
        ..request
            .coverage_start
            .saturating_add(request.bytes.len() as u64)
}
pub(super) fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}
