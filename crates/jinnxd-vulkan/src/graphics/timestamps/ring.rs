//! The render thread's reports in flight.
use super::{Clock, RING_SLOTS, ReportTimestamps, SEGMENT_SLOTS};
use crate::Result;
use ash::vk;
use std::{ops::Range, sync::Arc};

/// The driver's recorder thread's side of the report timestamps: the clock, the reports in
/// flight and the ring's resets.
pub(crate) struct DriverTimestamps {
    shared: Arc<ReportTimestamps>,
    clock: Clock,
    /// Each report in flight, by slot.
    records: Box<[Option<Entry>]>,
    /// Reports in flight by destination: the newest slot of each bucket, and from each
    /// report's slot the next older slot of its bucket within the open pass.
    buckets: Box<[u16]>,
    chains: Box<[u16]>,
    /// The next report.
    next: u64,
    /// Reports before this one are in a recorded report pass.
    published: u64,
    /// Slots of reports before this one are reset.
    reset_through: u64,
}
/// The 16 bytes of a report in flight. The report pass writes the ticks of every report, and
/// the total of a counter report with them; the value of any other report reaches its buffer
/// in command order.
///
/// The record names its buffer by handle: the report pass that writes it records in the part
/// that recorded the report, and the recorder's buffer table keeps every buffer a part uses
/// until the part completed.
#[derive(Clone, Copy)]
pub(crate) struct ReportRecord {
    pub(crate) buffer: vk::Buffer,
    /// The report's offset in `buffer`.
    pub(crate) offset: u64,
    /// The report's 64-bit destination device address when direct GPU writes are available and
    /// `offset` is 4-byte aligned, or zero to copy through the pass's output buffer.
    pub(crate) device_address: u64,
    /// The counter report number of a counter report.
    pub(crate) counter: Option<u64>,
}
/// A report in flight, its destination bucket, and whether a later report in flight writes the
/// same bytes.
struct Entry {
    record: ReportRecord,
    bucket: u16,
    superseded: bool,
}
/// Destination buckets: power of two sized to stay L1-resident while keeping open-pass chains short.
const BUCKETS: usize = 4096;
/// The end of a bucket chain.
const NO_SLOT: u16 = u16::MAX;
const _: () = assert!(RING_SLOTS <= NO_SLOT as u64);
const _: () = assert!(BUCKETS <= u16::MAX as usize);
/// Bytes of the destination slots buckets key on, the size of a report.
const SLOT_BYTES: u64 = 16;
/// The bucket of reports that begin in the 16-byte slot of `record`'s offset.
fn record_bucket(record: &ReportRecord) -> usize {
    // Fibonacci hashing of the buffer's handle and the slot.
    let key = ash::vk::Handle::as_raw(record.buffer) ^ (record.offset / SLOT_BYTES);
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - BUCKETS.trailing_zeros())) as usize
}
fn same_destination(a: &ReportRecord, b: &ReportRecord) -> bool {
    a.buffer == b.buffer && a.offset == b.offset
}
impl ReportRecord {
    /// The offset and size of the bytes the report pass writes: the total and the ticks, or
    /// the ticks.
    pub(crate) fn published(&self) -> (u64, u64) {
        let offset = if self.counter.is_some() { 0 } else { 8 };
        (self.offset + offset, 16 - offset)
    }
}
impl DriverTimestamps {
    pub(crate) fn new(shared: Arc<ReportTimestamps>, clock: Clock) -> Self {
        Self {
            shared,
            clock,
            records: std::iter::repeat_with(|| None)
                .take(RING_SLOTS as usize)
                .collect(),
            buckets: vec![NO_SLOT; BUCKETS].into_boxed_slice(),
            chains: vec![NO_SLOT; RING_SLOTS as usize].into_boxed_slice(),
            next: 0,
            published: 0,
            reset_through: RING_SLOTS,
        }
    }
    pub(crate) fn pool(&self) -> Option<vk::QueryPool> {
        self.shared.pool()
    }
    /// The flags that copy the reports' timestamp results at the clock's width.
    pub(crate) fn result_width(&self) -> vk::QueryResultFlags {
        self.clock.width.flags()
    }
    /// The clock for a report pass recorded now.
    pub(crate) fn clock(&mut self) -> Result<Clock> {
        self.shared.clock(&mut self.clock)
    }
    /// The ring position of the next report, if its slot is free.
    pub(crate) fn next_slot(&self) -> Option<u32> {
        let free = match self.pool() {
            Some(_) => self.next < self.reset_through,
            None => self.next < self.published + RING_SLOTS,
        };
        free.then_some((self.next % RING_SLOTS) as u32)
    }
    /// Records the next report, whose slot the caller wrote, and returns its number.
    pub(crate) fn record(&mut self, report: ReportRecord) -> u64 {
        let number = self.next;
        let bucket = record_bucket(&report);
        let mut older = self.buckets[bucket];
        while older != NO_SLOT {
            let older_slot = usize::from(older);
            if let Some(entry) = &mut self.records[older_slot]
                && same_destination(&entry.record, &report)
            {
                // Earlier reports to these bytes were marked when this one was recorded.
                entry.superseded = true;
                break;
            }
            older = self.chains[older_slot];
        }
        let slot = (number % RING_SLOTS) as usize;
        self.chains[slot] = self.buckets[bucket];
        self.buckets[bucket] = slot as u16;
        self.records[slot] = Some(Entry {
            record: report,
            bucket: bucket as u16,
            superseded: false,
        });
        self.next += 1;
        number
    }
    /// The reports not yet in a report pass.
    pub(crate) fn pending(&self) -> Range<u64> {
        self.published..self.next
    }
    /// Hands each report not yet in a report pass that no later one of them replaces to
    /// `each`, with its number, and marks them all as in the pass.
    pub(crate) fn take_pass(&mut self, mut each: impl FnMut(u64, ReportRecord)) {
        for report in self.published..self.next {
            let Some(entry) = self.records[(report % RING_SLOTS) as usize].take() else {
                continue;
            };
            self.buckets[usize::from(entry.bucket)] = NO_SLOT;
            if !entry.superseded {
                each(report, entry.record);
            }
        }
        self.published = self.next;
    }
    /// Whether the next ring segment is free: its earlier reports are in a report pass, and
    /// the reports up to a ring ahead use it.
    fn resets_due(&self) -> bool {
        self.pool().is_some()
            && self.reset_through + SEGMENT_SLOTS <= self.published + RING_SLOTS
            && self.reset_through < self.next + RING_SLOTS
    }
    /// The slots of the next free ring segment, which the caller resets.
    pub(crate) fn take_resets(&mut self) -> Option<Range<u32>> {
        if !self.resets_due() {
            return None;
        }
        let first = self.reset_through % RING_SLOTS;
        self.reset_through += SEGMENT_SLOTS;
        Some(first as u32..(first + SEGMENT_SLOTS) as u32)
    }
}
