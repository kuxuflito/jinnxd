//! Host-driver counter reports: samples passed, primitives generated and transform-feedback
//! primitives written, as totals since the counter's last reset.
//!
//! A counter counts in segments, one query each: a segment begins with each rendering
//! instance and ends with it, and a report or reset inside an instance ends the open segment
//! and begins the next. A report's total is the sum of the segments since its counter's
//! reset: the part the CPU has read, which conditions decide on, and the segments the report
//! pass sums on the GPU. Segment queries live in a ring per counter whose slots are reset at
//! submissions, outside rendering, once the CPU has read them.
use super::CounterKind;
use crate::{Device, Error, Result};
use ash::vk;
use std::{collections::VecDeque, sync::Arc};

mod segments;
mod sums;
pub(crate) use segments::{
    ConditionPredicate, DrawCapture, DriverSegments, InstanceSegments, PREDICATE_READERS,
    SegmentRange, SumOperand,
};
pub(crate) use sums::CounterSums;

/// The segments of one counter in flight at most: begun, and not yet read into reports.
pub(crate) const SEGMENT_SLOTS: u64 = 16384;
/// The slots one reset command makes writable again.
const RESET_SLOTS: u64 = 256;
/// Report totals kept after reading, by report number: the reports in flight.
const VALUE_SLOTS: u64 = super::timestamps::RING_SLOTS;
/// Query results one CPU read takes.
const READ_CHUNK: usize = 256;
/// The most 64-bit values one segment query writes: a transform-feedback stream query writes
/// the primitives written and the primitives needed. Every copy of segment results gives each
/// segment this many words, its count in the first.
pub(crate) const RESULT_WORDS: u64 = 2;
/// Free segment slots below which a submission reads completed segments to advance resets.
const LOW_ROOM_SLOTS: u64 = 2048;
/// Completed segments of an open counter interval accumulated before folding them on the CPU.
const MAX_OPEN_UNREAD_SEGMENTS: u64 = 256;
/// Words of one query's CPU read: its values and its availability.
const QUERY_READ_WORDS: usize = RESULT_WORDS as usize + 1;

/// The counters a host driver reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DriverCounter {
    SamplesPassed,
    PrimitivesGenerated,
    /// The primitives transform feedback wrote to the buffers of stream 0, which the console's
    /// streaming-primitives-succeeded report counts.
    TransformFeedbackPrimitivesWritten,
}
pub(crate) const COUNTERS: usize = 3;
impl DriverCounter {
    pub(crate) const ALL: [Self; COUNTERS] = [
        Self::SamplesPassed,
        Self::PrimitivesGenerated,
        Self::TransformFeedbackPrimitivesWritten,
    ];

    pub(crate) fn of(kind: CounterKind) -> Result<Self> {
        match kind {
            CounterKind::SamplesPassed => Ok(Self::SamplesPassed),
            CounterKind::PrimitivesGenerated => Ok(Self::PrimitivesGenerated),
            CounterKind::TransformFeedbackPrimitivesWritten => {
                Ok(Self::TransformFeedbackPrimitivesWritten)
            }
            CounterKind::StreamingByteCount { .. } => Err(unsupported_counter()),
        }
    }
    fn query_type(self) -> vk::QueryType {
        match self {
            Self::SamplesPassed => vk::QueryType::OCCLUSION,
            Self::PrimitivesGenerated => vk::QueryType::PRIMITIVES_GENERATED_EXT,
            Self::TransformFeedbackPrimitivesWritten => {
                vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT
            }
        }
    }
    /// The 64-bit values one query of this counter writes, the count first.
    fn result_values(self) -> usize {
        match self {
            Self::SamplesPassed | Self::PrimitivesGenerated => 1,
            Self::TransformFeedbackPrimitivesWritten => RESULT_WORDS as usize,
        }
    }
    pub(crate) fn supported(self, device: &Device) -> bool {
        let capabilities = device.capabilities();
        match self {
            Self::SamplesPassed => capabilities.precise_occlusion_queries,
            Self::PrimitivesGenerated => capabilities.primitives_generated_queries,
            Self::TransformFeedbackPrimitivesWritten => capabilities.transform_feedback_queries,
        }
    }
}
#[cold]
fn unsupported_counter() -> Error {
    Error::Unsupported("host-driver counter source")
}

/// A counter operation in command order, at the segment boundary where it took effect.
#[derive(Clone, Copy)]
pub(crate) struct Operation {
    counter: DriverCounter,
    /// The first segment after the operation.
    segment: u64,
    /// The timeline value of the part that recorded the operation.
    part: u64,
    action: Action,
}
#[derive(Clone, Copy)]
enum Action {
    Reset,
    /// The report with this number reads the counter's total.
    Report(u64),
    /// A submission ends: the segments before this point are read once their work has run,
    /// whether or not a report follows, so their slots become free.
    Fold,
}
/// A counter segment read that breaks the ledger's invariants.
#[derive(Debug)]
pub(crate) enum CounterLedgerError {
    /// A report total was asked for after the totals ring moved past it.
    TotalOverwritten,
}
impl std::fmt::Display for CounterLedgerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::TotalOverwritten => {
                "a counter report total read after the totals ring moved past it"
            }
        })
    }
}
impl std::error::Error for CounterLedgerError {}
#[cold]
fn ledger_error(error: CounterLedgerError) -> Error {
    Error::Session(Box::new(error))
}
/// What the CPU knows of a counter report's total: the sum of the segments it has read, and
/// the segments after them the GPU still holds, if any.
#[derive(Clone, Copy)]
pub(crate) struct PartialTotal {
    pub(crate) known: u64,
    pub(crate) unread: Option<SegmentRange>,
}

/// The counter queries of one producer, which every recording that writes them retains.
/// Report numbers are those of [`super::DriverTimestamps`].
pub(crate) struct ReportCounters {
    device: Arc<Device>,
    /// One ring of segment queries per counter the device supports.
    pools: [Option<vk::QueryPool>; COUNTERS],
}
/// The submitted counter operations not yet read and the totals read so far, which the render
/// thread owns.
pub(crate) struct CounterLedger {
    operations: [VecDeque<Operation>; COUNTERS],
    /// Per counter, the first segment of the current total and the sum before it.
    totals: [(u64, u64); COUNTERS],
    /// Per counter, the first segment of the current total's interval, its last reset.
    interval: [u64; COUNTERS],
    /// Per counter, the segments before this one are read or discarded.
    read: [u64; COUNTERS],
    /// Counter reports before this number completed and are never referenced by later
    /// conditions.
    retired_reports: u64,
    /// The report number and total of each report read, by report number.
    values: Box<[(u64, u64)]>,
}

impl ReportCounters {
    /// The ring pools of the supported counters, with every slot reset by `setup`, a
    /// submission the caller records and waits for.
    pub(crate) fn new(
        device: &Arc<Device>,
        setup: impl FnOnce(&[vk::QueryPool], u32) -> Result<()>,
    ) -> Result<Arc<Self>> {
        let mut pools = [None; COUNTERS];
        for (pool, counter) in pools.iter_mut().zip(DriverCounter::ALL) {
            if counter.supported(device) {
                // SAFETY: The pool belongs to this live device, which supports its query
                // type; `setup` resets every slot before any use.
                *pool = Some(unsafe {
                    device.raw.create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(counter.query_type())
                            .query_count(SEGMENT_SLOTS as u32),
                        None,
                    )?
                });
            }
        }
        let counters = Arc::new(Self {
            device: device.clone(),
            pools,
        });
        let created: smallvec::SmallVec<[vk::QueryPool; COUNTERS]> =
            counters.pools.iter().flatten().copied().collect();
        setup(&created, SEGMENT_SLOTS as u32)?;
        Ok(counters)
    }
    /// Whether the device measures `counter`.
    pub(crate) fn supports(&self, counter: DriverCounter) -> bool {
        self.pools[counter as usize].is_some()
    }
    pub(crate) fn pool(&self, counter: DriverCounter) -> vk::QueryPool {
        self.pools[counter as usize].expect("a reported counter has a pool")
    }
    /// Reads into `ledger` the segments whose work has run.
    pub(crate) fn read_ran(
        &self,
        ledger: &mut CounterLedger,
        part_ran: &impl Fn(u64) -> bool,
    ) -> Result<()> {
        for counter in DriverCounter::ALL {
            self.read_counter(ledger, counter, part_ran)?;
        }
        Ok(())
    }
    /// Appends a submission's operations to `ledger`, in command order, discards retired
    /// intervals, reads completed segments when ring room or the open interval requires it, and
    /// returns per counter the segments before which every slot is read or discarded.
    pub(super) fn submit(
        &self,
        ledger: &mut CounterLedger,
        operations: &[Operation],
        low_room: [bool; COUNTERS],
        part_ran: &impl Fn(u64) -> bool,
    ) -> Result<[u64; COUNTERS]> {
        for &operation in operations {
            ledger.operations[operation.counter as usize].push_back(operation);
        }
        ledger.discard_retired(part_ran);
        for counter in DriverCounter::ALL {
            let index = counter as usize;
            if low_room[index]
                || ledger.open_ran_segments(index, part_ran) >= MAX_OPEN_UNREAD_SEGMENTS
            {
                self.read_counter(ledger, counter, part_ran)?;
            }
        }
        Ok(ledger.read)
    }
    /// Reads completed segments of `counter` in batches, advancing `ledger`.
    fn read_counter(
        &self,
        ledger: &mut CounterLedger,
        counter: DriverCounter,
        part_ran: &impl Fn(u64) -> bool,
    ) -> Result<()> {
        let index = counter as usize;
        // Each element holds a query's values and, after them, its availability.
        let mut results = [[0u64; QUERY_READ_WORDS]; READ_CHUNK];
        let availability = counter.result_values();
        loop {
            ledger.discard_retired_counter(index, part_ran);
            let Some(&front) = ledger.operations[index].front() else {
                break;
            };
            if !part_ran(front.part) {
                break;
            }
            let batch_start = ledger.totals[index].0;
            debug_assert!(front.segment >= batch_start);
            let slot_start = batch_start % SEGMENT_SLOTS;
            let max_end = batch_start + (SEGMENT_SLOTS - slot_start).min(READ_CHUNK as u64);
            let mut batch_end = batch_start;
            for operation in &ledger.operations[index] {
                if !part_ran(operation.part) {
                    break;
                }
                if operation.segment > max_end {
                    if !matches!(operation.action, Action::Reset) {
                        batch_end = max_end;
                    }
                    break;
                }
                match operation.action {
                    Action::Reset if operation.segment > batch_end => break,
                    Action::Reset => {}
                    Action::Report(_) | Action::Fold => {
                        batch_end = operation.segment;
                    }
                }
            }
            if batch_end == batch_start {
                drain_zero_segment_ops(ledger, index, batch_start, part_ran);
                continue;
            }
            let count = (batch_end - batch_start) as usize;
            let pool = self.pool(counter);
            // SAFETY: The slots belong to this live pool and remain un-reset while unread.
            // Without WAIT the read returns each slot's availability.
            let read = unsafe {
                self.device.raw.get_query_pool_results(
                    pool,
                    slot_start as u32,
                    &mut results[..count],
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )
            };
            match read {
                Ok(()) | Err(vk::Result::NOT_READY) => {}
                Err(error) => return Err(error.into()),
            }
            let available = results[..count]
                .iter()
                .position(|result| result[availability] == 0)
                .unwrap_or(count);
            let progressed = apply_counter_batch(ledger, index, batch_start, &results[..available]);
            if available < count || !progressed {
                break;
            }
        }
        Ok(())
    }
}
fn drain_zero_segment_ops(
    ledger: &mut CounterLedger,
    index: usize,
    batch_start: u64,
    part_ran: &impl Fn(u64) -> bool,
) {
    while let Some(&operation) = ledger.operations[index].front() {
        if !part_ran(operation.part) || operation.segment != batch_start {
            break;
        }
        match operation.action {
            Action::Reset => {
                ledger.totals[index] = (operation.segment, 0);
                ledger.interval[index] = operation.segment;
            }
            Action::Report(report) => {
                let total = ledger.totals[index].1;
                ledger.values[(report % VALUE_SLOTS) as usize] = (report, total);
            }
            Action::Fold => {}
        }
        ledger.read[index] = operation.segment;
        ledger.operations[index].pop_front();
    }
}
fn apply_counter_batch(
    ledger: &mut CounterLedger,
    index: usize,
    batch_start: u64,
    ready: &[[u64; QUERY_READ_WORDS]],
) -> bool {
    let ready_end = batch_start + ready.len() as u64;
    let mut cursor = batch_start;
    let mut progressed = false;
    while let Some(&operation) = ledger.operations[index].front() {
        if operation.segment > ready_end {
            if ready_end > cursor && !matches!(operation.action, Action::Reset) {
                let sum = sum_slice(
                    ledger.totals[index].1,
                    &ready[(cursor - batch_start) as usize..],
                );
                ledger.totals[index] = (ready_end, sum);
                progressed = true;
            }
            break;
        }
        match operation.action {
            Action::Reset => {
                ledger.totals[index] = (operation.segment, 0);
                ledger.interval[index] = operation.segment;
                cursor = operation.segment;
            }
            Action::Report(report) => {
                let end = (operation.segment - batch_start) as usize;
                let sum = sum_slice(
                    ledger.totals[index].1,
                    &ready[(cursor - batch_start) as usize..end],
                );
                ledger.totals[index] = (operation.segment, sum);
                ledger.values[(report % VALUE_SLOTS) as usize] = (report, sum);
                cursor = operation.segment;
            }
            Action::Fold => {
                let end = (operation.segment - batch_start) as usize;
                let sum = sum_slice(
                    ledger.totals[index].1,
                    &ready[(cursor - batch_start) as usize..end],
                );
                ledger.totals[index] = (operation.segment, sum);
                cursor = operation.segment;
            }
        }
        ledger.read[index] = operation.segment;
        ledger.operations[index].pop_front();
        progressed = true;
    }
    progressed
}
fn sum_slice(mut total: u64, entries: &[[u64; QUERY_READ_WORDS]]) -> u64 {
    for entry in entries {
        total = total.wrapping_add(entry[0]);
    }
    total
}
impl CounterLedger {
    pub(crate) fn new() -> Self {
        Self {
            operations: std::array::from_fn(|_| VecDeque::new()),
            totals: [(0, 0); COUNTERS],
            interval: [0; COUNTERS],
            read: [0; COUNTERS],
            retired_reports: 0,
            values: vec![(u64::MAX, 0); VALUE_SLOTS as usize].into_boxed_slice(),
        }
    }
    /// Marks counter reports before `end` as retired: later conditions never reference them.
    pub(crate) fn retire_reports(&mut self, end: u64) {
        self.retired_reports = self.retired_reports.max(end);
    }
    /// Drops completed reset intervals whose recording parts ran on the GPU and whose reports are
    /// all retired, freeing their slots without reading query results on the CPU.
    fn discard_retired(&mut self, part_ran: &impl Fn(u64) -> bool) {
        for index in 0..COUNTERS {
            self.discard_retired_counter(index, part_ran);
        }
    }
    fn discard_retired_counter(&mut self, index: usize, part_ran: &impl Fn(u64) -> bool) {
        loop {
            let operations = &mut self.operations[index];
            let Some(&front) = operations.front() else {
                break;
            };
            if !part_ran(front.part) {
                break;
            }
            if matches!(front.action, Action::Reset) {
                self.totals[index] = (front.segment, 0);
                self.interval[index] = front.segment;
                self.read[index] = front.segment;
                operations.pop_front();
                continue;
            }
            let mut reset = None;
            for (pos, operation) in operations.iter().enumerate() {
                if !part_ran(operation.part) {
                    break;
                }
                match operation.action {
                    Action::Reset => {
                        reset = Some((pos, operation.segment));
                        break;
                    }
                    Action::Report(report) if report >= self.retired_reports => break,
                    Action::Report(_) | Action::Fold => {}
                }
            }
            let Some((pos, segment)) = reset else {
                break;
            };
            self.totals[index] = (segment, 0);
            self.interval[index] = segment;
            self.read[index] = segment;
            operations.drain(..=pos);
        }
    }
    /// Completed unread segments belonging to the open interval of counter `index`.
    fn open_ran_segments(&self, index: usize, part_ran: &impl Fn(u64) -> bool) -> u64 {
        let mut last = self.totals[index].0;
        for operation in &self.operations[index] {
            if !part_ran(operation.part) || matches!(operation.action, Action::Reset) {
                break;
            }
            last = operation.segment;
        }
        last.saturating_sub(self.totals[index].0)
    }
    /// Whether `range` contains segments whose recording part ran and that the CPU has not
    /// folded yet.
    fn has_ran_in(&self, range: SegmentRange, part_ran: &impl Fn(u64) -> bool) -> bool {
        let index = range.counter as usize;
        let start = range.first.max(self.totals[index].0);
        if start >= range.end {
            return false;
        }
        for operation in &self.operations[index] {
            if !part_ran(operation.part) {
                break;
            }
            if operation.segment > start {
                return true;
            }
        }
        false
    }
    /// What the CPU has read of counter report `report`'s total, which sums `segments`, the
    /// segments since its counter's reset, while the render thread still has them.
    pub(super) fn partial(
        &self,
        report: u64,
        segments: Option<SegmentRange>,
    ) -> Result<PartialTotal> {
        let (number, total) = self.values[(report % VALUE_SLOTS) as usize];
        if number == report {
            return Ok(PartialTotal {
                known: total,
                unread: None,
            });
        }
        let Some(SegmentRange {
            counter,
            first: reset_at,
            end,
        }) = segments
        else {
            return Err(ledger_error(CounterLedgerError::TotalOverwritten));
        };
        let index = counter as usize;
        let (first, known) = if self.interval[index] == reset_at {
            self.totals[index]
        } else if self.read[index] <= reset_at {
            (reset_at, 0)
        } else {
            // A later reset was read, and with it every report before it.
            return Err(ledger_error(CounterLedgerError::TotalOverwritten));
        };
        if first > end {
            return Err(ledger_error(CounterLedgerError::TotalOverwritten));
        }
        Ok(PartialTotal {
            known,
            unread: (first < end).then_some(SegmentRange {
                counter,
                first,
                end,
            }),
        })
    }
}
impl Drop for ReportCounters {
    fn drop(&mut self) {
        for pool in self.pools.iter().flatten() {
            // SAFETY: The render thread and every recording that uses the pool have
            // released it.
            unsafe { self.device.raw.destroy_query_pool(*pool, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(segment: u64, part: u64, action: Action) -> Operation {
        Operation {
            counter: DriverCounter::SamplesPassed,
            segment,
            part,
            action,
        }
    }

    #[test]
    fn discard_retired_drops_closed_retired_intervals_only() {
        let mut ledger = CounterLedger::new();
        let index = DriverCounter::SamplesPassed as usize;
        ledger.operations[index].extend([
            op(0, 1, Action::Reset),
            op(1, 1, Action::Report(0)),
            op(1, 1, Action::Reset),
            op(2, 1, Action::Report(1)),
            op(3, 2, Action::Report(2)),
            op(3, 2, Action::Reset),
            op(4, 2, Action::Report(3)),
        ]);

        // Unrun parts are never discarded, even when their reports are retired or start with Reset.
        ledger.retire_reports(1);
        ledger.discard_retired(&|_| false);
        assert_eq!(ledger.read[index], 0);
        assert_eq!(ledger.operations[index].len(), 7);

        // Retiring only report 0 discards the closed interval 0..1 once part 1 ran, preserves 1..3
        // because report 1 is live, and preserves the open interval 3..4.
        ledger.discard_retired(&|part| part <= 1);
        assert_eq!(ledger.read[index], 1);
        assert_eq!(ledger.interval[index], 1);
        assert_eq!(ledger.totals[index], (1, 0));
        assert_eq!(ledger.operations[index].len(), 4);

        // Retiring report 1 alone does not discard 1..3 while report 2 in the same interval is live.
        ledger.retire_reports(2);
        ledger.discard_retired(&|part| part <= 2);
        assert_eq!(ledger.read[index], 1);
        assert_eq!(ledger.operations[index].len(), 4);

        // Retiring report 2 does not discard 1..3 while part 2's closing Reset has not run yet.
        ledger.retire_reports(3);
        ledger.discard_retired(&|part| part <= 1);
        assert_eq!(ledger.read[index], 1);
        assert_eq!(ledger.operations[index].len(), 4);

        // Once part 2 runs, 1..3 discards and leaves only the open interval's report 3.
        ledger.discard_retired(&|part| part <= 2);
        assert_eq!(ledger.read[index], 3);
        assert_eq!(ledger.interval[index], 3);
        assert_eq!(ledger.totals[index], (3, 0));
        assert_eq!(ledger.operations[index].len(), 1);
    }

    #[test]
    fn has_ran_in_ignores_operations_before_range_start() {
        let mut ledger = CounterLedger::new();
        let index = DriverCounter::SamplesPassed as usize;
        ledger.operations[index].extend([
            op(1, 10, Action::Report(0)),
            op(1, 10, Action::Reset),
            op(2, 20, Action::Report(1)),
        ]);
        let ran = |part| part <= 10;
        let current_part = SegmentRange {
            counter: DriverCounter::SamplesPassed,
            first: 1,
            end: 2,
        };
        assert!(!ledger.has_ran_in(current_part, &ran));

        let spans_earlier = SegmentRange {
            counter: DriverCounter::SamplesPassed,
            first: 0,
            end: 2,
        };
        assert!(ledger.has_ran_in(spans_earlier, &ran));
    }
}
