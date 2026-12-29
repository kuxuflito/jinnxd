//! `UpdateUniformBuffer` writes that wait for their write to pool storage, and the versions
//! that serve the draws in between.
//!
//! An update keeps its bytes here and in the kept uniform bytes; nothing is recorded for it.
//! A draw that binds a uniform range an update touched binds a version instead: the bytes its
//! program reads, in command order, written by the CPU into the upload ring. A program that reads
//! a large bank at computed offsets can read any byte of it: its version holds only the bytes
//! around the updates, the bank's update window, and the program reads the bytes outside it from
//! pool storage (`draw::resources::windows`). The updates reach
//! pool storage together, in command order, at a commit: at the epoch's end, before a queue
//! parks at a wait, before an event word the GPU writes and before a pool is added; and before
//! any other access to their bytes or GPU write over them. A commit records a transfer with its
//! own barriers, which costs the recording threads more than the versions it ends: commits wait
//! for the epoch's end, not for the game's barriers. A commit retires every version, so later
//! draws bind pool storage again.
//!
//! A version's base is guest memory overlaid with the kept bytes, which hold every update whose
//! completion has not retired. That is the range in command order unless a GPU write recorded
//! earlier, other than an update, has not finished: such a range has no version.
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::driver::{DriverRange, DriverRecorder};
use std::{collections::VecDeque, ops::Range};

/// One update: its address, its destination in pool storage and its bytes in `WaitingUpdates::bytes`.
struct Update {
    address: u64,
    destination: DriverRange,
    bytes: Range<usize>,
}
impl Update {
    fn end(&self) -> u64 {
        self.address + self.bytes.len() as u64
    }
}

/// The updates since the last commit and the versions made since.
#[derive(Default)]
pub(super) struct WaitingUpdates {
    /// In command order; the first is update number `first`.
    updates: Vec<Update>,
    bytes: Vec<u8>,
    first: u64,
    /// The address ranges the updates cover, sorted and merged.
    spans: Vec<Range<u64>>,
    /// The address ranges of the versions made since the last commit, sorted and merged.
    versions: Vec<Range<u64>>,
    /// Raised by a commit and by a GPU write over a version: a version made under an older
    /// generation is not bound again.
    generation: u64,
    /// A commit's order of the updates and the bytes of one write.
    order: Vec<usize>,
    merged: Vec<u8>,
}
impl WaitingUpdates {
    /// The number of updates so far.
    pub(super) fn sequence(&self) -> u64 {
        self.first + self.updates.len() as u64
    }
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }
    pub(super) fn push(&mut self, address: u64, destination: DriverRange, bytes: &[u8]) {
        let start = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        self.updates.push(Update {
            address,
            destination,
            bytes: start..self.bytes.len(),
        });
        insert_span(&mut self.spans, address..address + bytes.len() as u64);
    }
    /// Whether an update waiting for its commit writes a byte of `range`.
    pub(super) fn touches(&self, range: &Range<u64>) -> bool {
        holds_byte_of(&self.spans, range)
    }
    /// The bytes of `range` from the first to the last that an update waiting for its commit
    /// writes; none when no update writes a byte of it.
    pub(super) fn extent_within(&self, range: &Range<u64>) -> Option<Range<u64>> {
        let first = self.spans.partition_point(|span| span.end <= range.start);
        let after = self.spans.partition_point(|span| span.start < range.end);
        let touched = self.spans.get(first..after)?;
        let (first, last) = (touched.first()?, touched.last()?);
        Some(first.start.max(range.start)..last.end.min(range.end))
    }
    /// Exchanges the guest address ranges of the updates waiting for their commit with
    /// `spans`. The ranges are needed only until the commit, which does not read them.
    pub(super) fn swap_spans(&mut self, spans: &mut Vec<Range<u64>>) {
        std::mem::swap(&mut self.spans, spans);
    }
    /// Whether an update after the first `sequence` updates, waiting for its commit, writes a
    /// byte of `range`. Updates committed since wrote pool storage before what follows.
    pub(super) fn touched_since(&self, range: &Range<u64>, sequence: u64) -> bool {
        let newer = sequence.saturating_sub(self.first) as usize;
        self.updates
            .get(newer..)
            .unwrap_or_default()
            .iter()
            .any(|update| update.address < range.end && range.start < update.end())
    }
    /// A version of `range` was made.
    pub(super) fn versioned(&mut self, range: Range<u64>) {
        insert_span(&mut self.versions, range);
    }
    /// A GPU write covers `range`: a version over it no longer holds its bytes.
    pub(super) fn gpu_written(&mut self, range: &Range<u64>) {
        if holds_byte_of(&self.versions, range) {
            self.retire_versions();
        }
    }
    /// Writes the updates to pool storage in command order: updates that overlap or adjoin and
    /// share a destination buffer as one write of their final bytes.
    pub(super) fn commit(&mut self, recorder: &mut DriverRecorder) -> Result<(), HostDriverError> {
        if self.updates.is_empty() {
            return Ok(());
        }
        let Self {
            updates,
            bytes,
            order,
            merged,
            ..
        } = self;
        order.clear();
        order.extend(0..updates.len());
        // Stable: updates at one address stay in command order.
        order.sort_by_key(|&index| updates[index].address);
        let mut at = 0;
        while at < order.len() {
            let first = &updates[order[at]];
            let mut end = first.end();
            let mut next = at + 1;
            let mut shared = true;
            while let Some(update) = order.get(next).map(|&index| &updates[index])
                && update.address <= end
            {
                shared &= update.destination.buffer == first.destination.buffer
                    && update.destination.offset.wrapping_sub(update.address)
                        == first.destination.offset.wrapping_sub(first.address);
                end = end.max(update.end());
                next += 1;
            }
            let cluster = &mut order[at..next];
            cluster.sort_unstable();
            if shared {
                merged.clear();
                merged.resize((end - first.address) as usize, 0);
                for update in cluster.iter().map(|&index| &updates[index]) {
                    let offset = (update.address - first.address) as usize;
                    merged[offset..offset + update.bytes.len()]
                        .copy_from_slice(&bytes[update.bytes.clone()]);
                }
                let destination = DriverRange {
                    size: merged.len() as u64,
                    ..first.destination
                };
                recorder.write_buffer(&destination, merged)?;
            } else {
                write_in_order(cluster, updates, bytes, recorder)?;
            }
            at = next;
        }
        self.first += self.updates.len() as u64;
        self.updates.clear();
        self.bytes.clear();
        self.spans.clear();
        self.retire_versions();
        Ok(())
    }
    fn retire_versions(&mut self) {
        self.versions.clear();
        self.generation += 1;
    }
}

/// Writes the updates `cluster` names one by one in command order: they reach the same bytes
/// through different buffers, which import the same memory.
#[cold]
fn write_in_order(
    cluster: &[usize],
    updates: &[Update],
    bytes: &[u8],
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    for update in cluster.iter().map(|&index| &updates[index]) {
        recorder.write_buffer(&update.destination, &bytes[update.bytes.clone()])?;
    }
    Ok(())
}

/// Inserts `span` into the sorted, merged `spans`, merging it with those it overlaps or
/// adjoins.
fn insert_span(spans: &mut Vec<Range<u64>>, mut span: Range<u64>) {
    let first = spans.partition_point(|other| other.end < span.start);
    let last = first + spans[first..].partition_point(|other| other.start <= span.end);
    if first < last {
        span.start = span.start.min(spans[first].start);
        span.end = span.end.max(spans[last - 1].end);
    }
    spans.splice(first..last, [span]);
}
/// Whether the two ranges have a byte in common.
pub(super) fn intersect(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}
/// Whether a span of `spans`, sorted and merged, holds a byte of `range`.
pub(super) fn holds_byte_of(spans: &[Range<u64>], range: &Range<u64>) -> bool {
    let first = spans.partition_point(|span| span.end <= range.start);
    spans.get(first).is_some_and(|span| span.start < range.end)
}

/// The GPU writes recorded over pool storage that have not finished, other than updates: for
/// each completion in flight, oldest first, the address ranges its commands write. Recording
/// appends, so it pays no search. A check searches a completion's merged ranges by bisection
/// and the ranges appended since the merge one by one; it merges them once they outnumber the
/// merged ones, so checks that alternate with recording do not sort the completion's ranges
/// each time. A completion's ranges return to `spare` when it retires.
#[derive(Default)]
pub(super) struct GpuWrites {
    in_flight: VecDeque<Written>,
    spare: Vec<Vec<Range<u64>>>,
}
/// The ranges one completion writes; the first `merged` are sorted and merged.
struct Written {
    completion: u64,
    ranges: Vec<Range<u64>>,
    merged: usize,
}
impl Written {
    /// Whether a command of the completion writes a byte of `range`.
    fn writes(&mut self, range: &Range<u64>) -> bool {
        let (merged, appended) = self.ranges.split_at(self.merged);
        if holds_byte_of(merged, range) || appended.iter().any(|written| intersect(written, range))
        {
            return true;
        }
        if appended.len() > merged.len() {
            merge(&mut self.ranges);
            self.merged = self.ranges.len();
        }
        false
    }
}
impl GpuWrites {
    /// Commands of completion `completion` write `range`. A range inside the last one recorded
    /// for the completion, as each draw that writes the same storage buffer again records, adds
    /// nothing.
    pub(super) fn push(&mut self, range: Range<u64>, completion: u64) {
        if self
            .in_flight
            .back()
            .is_none_or(|written| written.completion != completion)
        {
            self.in_flight.push_back(Written {
                completion,
                ranges: self.spare.pop().unwrap_or_default(),
                merged: 0,
            });
        }
        let written = self.in_flight.back_mut().expect("pushed above");
        if written
            .ranges
            .last()
            .is_some_and(|last| last.start <= range.start && range.end <= last.end)
        {
            return;
        }
        written.ranges.push(range);
    }
    /// Forgets the writes completion `retired` covers.
    pub(super) fn retire(&mut self, retired: u64) {
        while self
            .in_flight
            .front()
            .is_some_and(|written| written.completion <= retired)
        {
            let mut written = self.in_flight.pop_front().expect("checked above");
            written.ranges.clear();
            self.spare.push(written.ranges);
        }
    }
    /// The in-flight ranges that hold a byte of `range`.
    pub(super) fn over(&self, range: &Range<u64>) -> Vec<Range<u64>> {
        self.in_flight
            .iter()
            .flat_map(|written| &written.ranges)
            .filter(|written| intersect(written, range))
            .cloned()
            .collect()
    }
    pub(super) fn touches(&mut self, range: &Range<u64>) -> bool {
        self.latest_completion(range) != 0
    }
    /// The latest in-flight completion that writes a byte of `range`, or zero when none does.
    pub(super) fn latest_completion(&mut self, range: &Range<u64>) -> u64 {
        self.in_flight
            .iter_mut()
            .rev()
            .find_map(|written| written.writes(range).then_some(written.completion))
            .unwrap_or(0)
    }
}

/// Sorts `ranges` and merges those that overlap or adjoin.
pub(super) fn merge(ranges: &mut Vec<Range<u64>>) {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut kept = 0;
    for index in 1..ranges.len() {
        if ranges[index].start <= ranges[kept].end {
            ranges[kept].end = ranges[kept].end.max(ranges[index].end);
        } else {
            kept += 1;
            ranges[kept] = ranges[index].clone();
        }
    }
    ranges.truncate(kept + 1);
}
