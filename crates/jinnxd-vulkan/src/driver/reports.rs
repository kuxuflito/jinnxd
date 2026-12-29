//! Reports, counters and render conditions, recorded in the driver's command buffers.
//!
//! A counting counter has an occlusion or primitives query (a segment) open in every
//! rendering instance; a counter report or reset ends the open segment and begins the next.
//! A report's total sums the segments since its counter's reset. The GPU writes the reports'
//! totals and ticks in one report pass when a part ends, and a report value's word in
//! command order. A render condition on the difference of two reports one segment apart reads
//! that segment's predicate word, which the first condition on the segment copies the result
//! into. Other conditions sum their operands on the GPU.
use super::{DriverRange, Recorder};
use crate::{
    Device, Error, Result,
    graphics::{
        ConditionPredicate, CounterKind, CounterLedger, CounterSums, DrawCapture, DriverCounter,
        DriverSegments, DriverTimestamps, InstanceSegments, PREDICATE_READERS, PartialTotal,
        ReportCounters, ReportPass, ReportRecord, SegmentRange, SumOperand,
    },
};
use ash::vk;
use std::sync::Arc;

/// How a report value's word reaches memory in command order.
pub(super) enum ValueWrites {
    /// Two 32-bit buffer markers (`VK_AMD_buffer_marker`), which record inside rendering.
    Markers(ash::amd::buffer_marker::Device),
    /// A buffer update, a transfer that ends rendering.
    Transfer,
}
impl ValueWrites {
    pub(super) fn of(device: &Device) -> Self {
        device
            .buffer_marker
            .clone()
            .map_or(Self::Transfer, Self::Markers)
    }
    /// The stages, other than the graphics stages, in which commands inside rendering write
    /// memory: buffer marker writes synchronize as transfer-stage `TRANSFER_WRITE` accesses.
    pub(super) fn stages_inside_rendering(&self) -> vk::PipelineStageFlags {
        match self {
            Self::Markers(_) => vk::PipelineStageFlags::TRANSFER,
            Self::Transfer => vk::PipelineStageFlags::empty(),
        }
    }
}

/// The report objects the renderer creates for the driver once, before its first report.
pub(crate) struct ReportObjects {
    pub(crate) timestamps: DriverTimestamps,
    pub(crate) counters: Arc<ReportCounters>,
    pub(crate) pass: ReportPass,
    /// The summing helper, on a device with conditional rendering.
    pub(crate) sums: Option<CounterSums>,
}

/// How a render condition compares its two operands: draws follow when they compare so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverComparison {
    Equal,
    NotEqual,
}
/// The operands of a render condition that the GPU decides: the 64-bit words at an address and
/// 16 bytes after it, at least one of them a counter report in flight. Counter reports are
/// numbered from zero in the order the executor sends them (`DriverRecorder::report_counter`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverOperands {
    /// A counter report's total against a value the driver knows.
    Total { report: u64, value: u64 },
    /// The totals of two counter reports.
    Reports { first: u64, second: u64 },
}

/// A 64-bit operand word of a render condition: a word of a buffer, which the GPU reads where
/// the condition begins; a value the driver knows; or the total of a counter report, by
/// number.
#[derive(Clone)]
pub enum ConditionWord {
    Buffer(DriverRange, WordWriters),
    Value(u64),
    Counter(u64),
}
/// Which epochs hold the GPU writes recorded before a render condition into its buffer word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordWriters {
    /// The condition's epoch may hold some.
    ThisEpoch,
    /// Only earlier epochs: the word's bytes before the epoch's first command are those at
    /// the condition.
    EarlierEpochs,
}

/// How the draws and bound-target clears that follow record.
#[derive(Clone, Copy, Default)]
enum Condition {
    #[default]
    Draw,
    Skip,
    Predicate(ConditionPredicate),
}
impl Condition {
    fn decided(equal: bool, comparison: DriverComparison) -> Self {
        let draws = match comparison {
            DriverComparison::Equal => equal,
            DriverComparison::NotEqual => !equal,
        };
        if draws { Self::Draw } else { Self::Skip }
    }
}

pub(super) struct Reports {
    timestamps: DriverTimestamps,
    counters: Arc<ReportCounters>,
    ledger: CounterLedger,
    pass: ReportPass,
    sums: Option<CounterSums>,
    /// The counter segments, from the first counter operation.
    segments: Option<DriverSegments>,
    /// The segments and conditional scope of the open rendering instance.
    instance: InstanceSegments,
    condition: Condition,
}
impl Reports {
    fn new(objects: ReportObjects) -> Self {
        Self {
            timestamps: objects.timestamps,
            counters: objects.counters,
            ledger: CounterLedger::new(),
            pass: objects.pass,
            sums: objects.sums,
            segments: None,
            instance: InstanceSegments::default(),
            condition: Condition::Draw,
        }
    }
    fn segments(
        &mut self,
        device: &Arc<Device>,
        counter: DriverCounter,
    ) -> Result<&mut DriverSegments> {
        if self.segments.is_none() {
            self.segments = Some(DriverSegments::new(device, self.counters.clone())?);
        }
        let segments = self.segments.as_mut().unwrap();
        if !segments.supports(counter) {
            return Err(Error::Unsupported("host-driver counter source"));
        }
        if !segments.has_room() {
            return Err(Error::DeviceLimit("counter segments beyond the ring"));
        }
        Ok(segments)
    }
    /// Checks that a rendering instance about to begin finds free segment slots.
    pub(super) fn prepare_instance(&self) -> Result<()> {
        self.segments
            .as_ref()
            .map_or(Ok(()), DriverSegments::prepare_instance)
    }
    /// Begins the segments a guest draw counts in that are not open, before the draw.
    ///
    /// # Safety
    ///
    /// `command` records inside the open rendering instance, which `prepare_instance` checked,
    /// after the room check of the last counter operation.
    pub(super) unsafe fn begin_draw(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        capture: DrawCapture,
    ) {
        if let Some(segments) = &mut self.segments {
            // SAFETY: Forwarded from this function's contract.
            unsafe { segments.begin_draw(device, command, &mut self.instance, capture) };
        }
    }
    /// Ends the open segments and conditional scope, inside the instance.
    ///
    /// # Safety
    ///
    /// `command` records inside the rendering instance about to end.
    pub(super) unsafe fn end_instance(&mut self, device: &Device, command: vk::CommandBuffer) {
        // SAFETY: Forwarded from this function's contract.
        unsafe { self.instance.end(device, command) };
    }
    /// Whether the next draw or bound-target clear records; opens its conditional scope.
    ///
    /// # Safety
    ///
    /// `command` records inside a rendering instance, before the draw or clear.
    pub(super) unsafe fn select(&mut self, device: &Device, command: vk::CommandBuffer) {
        self.instance.wanted = self.predicate();
        // SAFETY: Forwarded from this function's contract.
        unsafe { self.instance.select_condition(device, command) };
    }
    pub(super) fn skips(&self) -> bool {
        matches!(self.condition, Condition::Skip)
    }
    /// The predicate the GPU reads to decide the next draw or bound-target clear, when the
    /// condition is not decided on the CPU.
    pub(super) fn predicate(&self) -> Option<ConditionPredicate> {
        match self.condition {
            Condition::Predicate(predicate) => Some(predicate),
            Condition::Draw | Condition::Skip => None,
        }
    }
}

impl Recorder {
    /// Starts reports with the renderer's report objects.
    pub(super) fn start_reports(&mut self, objects: ReportObjects) {
        self.reports = Some(Reports::new(objects));
    }
    fn reports(&mut self) -> &mut Reports {
        self.reports
            .as_mut()
            .expect("reports start before the first command")
    }
    /// Marks counter reports before `end` as retired: later conditions never reference them.
    pub(super) fn retire_counter_reports(&mut self, end: u64) {
        if let Some(reports) = &mut self.reports {
            reports.ledger.retire_reports(end);
        }
    }
    /// Starts a new total of `kind` in command order.
    pub(super) fn reset_counter(&mut self, kind: CounterKind) -> Result<()> {
        let counter = DriverCounter::of(kind)?;
        self.make_segment_room()?;
        let command = self.command()?;
        let rendering = self.targets.rendering;
        let device = &self.device;
        let reports = self
            .reports
            .as_mut()
            .expect("reports start before the first command");
        reports.segments(device, counter)?;
        let segments = reports.segments.as_mut().unwrap();
        let instance = rendering.then_some(&mut reports.instance);
        // SAFETY: The instance, when given, is the one open on this command buffer.
        unsafe { segments.reset(device, command, counter, instance) };
        Ok(())
    }
    /// Writes into `report` the total of `kind` since its reset and the time the GPU reaches
    /// this point, as counter report `number`, which conditions name it by. The executor numbers
    /// the counter reports in order from zero.
    pub(super) fn report_counter(
        &mut self,
        kind: CounterKind,
        report: &DriverRange,
        number: u64,
    ) -> Result<()> {
        let counter = DriverCounter::of(kind)?;
        self.make_segment_room()?;
        let command = self.command()?;
        let rendering = self.targets.rendering;
        let device = &self.device;
        let reports = self
            .reports
            .as_mut()
            .expect("reports start before the first command");
        reports.segments(device, counter)?;
        let segments = reports.segments.as_mut().unwrap();
        let instance = rendering.then_some(&mut reports.instance);
        // SAFETY: The instance, when given, is the one open on this command buffer.
        unsafe { segments.report(device, command, counter, number, instance) };
        self.timestamp(report, Some(number))
    }
    /// Writes `value` into bytes 0..8 of `report` in command order and the time the GPU
    /// reaches this point into bytes 8..16.
    ///
    /// With buffer markers the word lands when the GPU's earlier commands finish, as the
    /// console writes it, and rendering stays open. Earlier transfers into it are ordered
    /// first: the barrier that ends their run before rendering begins reaches the markers'
    /// transfer stage (`ValueWrites::stages_inside_rendering`), and outside rendering an open
    /// run ends here. Later readers: a transfer that reads a report in flight publishes the reports
    /// first, behind a full barrier; render conditions decide on the word the executor knows
    /// (`ReportWord::Known`) and read no memory; shaders read it after the game's barrier,
    /// which is a full barrier outside rendering. The game's CPU reads it when the GPU gets
    /// here. Shader writes to the word before it are ordered by the game's barriers alone.
    pub(super) fn report_value(&mut self, report: &DriverRange, value: u64) -> Result<()> {
        let word = DriverRange { size: 8, ..*report };
        match &self.value_writes {
            ValueWrites::Transfer => self.update_buffer(&word, &value.to_le_bytes())?,
            ValueWrites::Markers(markers) => {
                let write = markers.fp().cmd_write_buffer_marker_amd;
                let command = self.command()?;
                if !self.targets.rendering {
                    self.end_writes(command);
                }
                self.run.graphics_recorded();
                // The marker writes pool memory without ending rendering.
                self.mesh_counts.buffer_writes_follow();
                let handle = self.use_buffer(word.buffer).inner.handle;
                let halves = [value as u32, (value >> 32) as u32];
                for (offset, half) in [word.offset, word.offset + 4].into_iter().zip(halves) {
                    // SAFETY: `write` is the device's `vkCmdWriteBufferMarkerAMD`, loaded with
                    // the enabled extension, and `command` is recording. The word lies in a pool
                    // buffer with transfer-destination use, 4-byte aligned (reports are 16-byte
                    // aligned); markers record inside or outside rendering, and the table keeps
                    // the buffer until the part completes.
                    unsafe {
                        write(
                            command,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            handle,
                            offset,
                            half,
                        )
                    };
                }
            }
        }
        self.timestamp(report, None)
    }
    /// Records the next report's timestamp after the work before it.
    fn timestamp(&mut self, report: &DriverRange, counter: Option<u64>) -> Result<()> {
        let slot = match self.reports().timestamps.next_slot() {
            Some(slot) => slot,
            None => self.publish_for_slot()?,
        };
        let command = self.command()?;
        if let Some(pool) = self.reports().timestamps.pool() {
            // SAFETY: The slot was reset in queue order since the pass that read its last
            // report. Timestamp writes are valid inside rendering and conditional rendering.
            unsafe {
                self.device.raw.cmd_write_timestamp(
                    command,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    pool,
                    slot,
                );
            }
        }
        let buffer = self.use_buffer(report.buffer).inner.handle;
        let device_address =
            if self.device.has_host_driver_device_addresses() && report.offset.is_multiple_of(4) {
                let base = self
                    .buffers
                    .try_address_used(report.buffer.index(), self.epoch);
                if base != 0 { base + report.offset } else { 0 }
            } else {
                0
            };
        let reports = self.reports.as_mut().unwrap();
        reports.timestamps.record(ReportRecord {
            buffer,
            offset: report.offset,
            device_address,
            counter,
        });
        Ok(())
    }
    /// Frees a timestamp slot for the next report by writing the reports in flight.
    #[cold]
    fn publish_for_slot(&mut self) -> Result<u32> {
        self.publish_reports()?;
        self.reports()
            .timestamps
            .next_slot()
            .ok_or(Error::DeviceLimit("report timestamps beyond the ring"))
    }
    /// Writes the reports recorded so far, their totals and ticks, for the GPU readers after
    /// this point. Ends rendering when reports are pending.
    pub(super) fn publish_reports(&mut self) -> Result<()> {
        let Some(reports) = &self.reports else {
            return Ok(());
        };
        if reports.timestamps.pending().is_empty() {
            return Ok(());
        }
        self.end_rendering()?;
        let command = self.command()?;
        self.end_writes(command);
        let mut reports = self.reports.take().unwrap();
        let result = self.report_pass(&mut reports, command);
        self.reports = Some(reports);
        match result {
            Ok(true) => {
                // `ReportPass::stage` made every earlier write available and `ReportPass::write`
                // ended with a global barrier to `ALL_COMMANDS`.
                self.run.barrier_recorded();
                Ok(())
            }
            Ok(false) => Ok(()),
            Err(error) => Err(error),
        }
    }
    fn report_pass(&mut self, reports: &mut Reports, command: vk::CommandBuffer) -> Result<bool> {
        let counters = reports
            .segments
            .as_ref()
            .map(|segments| (segments, &mut reports.ledger));
        let device = self.device.clone();
        let progress = self.submitter.parts.progress_snapshot();
        // SAFETY: Rendering has ended, and with it every instance that held a segment of the
        // reports.
        let staged = unsafe {
            reports.pass.stage(
                &device,
                command,
                &mut reports.timestamps,
                counters,
                &|part| progress.part_ran(part),
                &mut |bytes| self.stage_buffer_offset(bytes),
            )?
        };
        let ran = staged.is_some();
        if let Some(dispatch) = staged {
            self.record_dispatch(command, dispatch)?;
            // SAFETY: The pass's dispatch is recorded before this, outside rendering. The
            // reports are those of the open part, which used their buffers (`timestamp`), so
            // the buffer table keeps them until the part completed.
            unsafe { reports.pass.write(&self.device, command) };
        }
        if let Some(pool) = reports.timestamps.pool() {
            while let Some(slots) = reports.timestamps.take_resets() {
                // SAFETY: Outside rendering; the pass's copies of these slots precede the
                // reset in queue order.
                unsafe {
                    self.device.raw.cmd_reset_query_pool(
                        command,
                        pool,
                        slots.start,
                        slots.len() as u32,
                    )
                };
            }
        }
        Ok(ran)
    }
    /// At a part's end, outside rendering: passes the counter operations to the ledger, which
    /// frees the slots read or discarded since, and writes the reports.
    pub(super) fn finish_reports(&mut self, command: vk::CommandBuffer, part: u64) -> Result<()> {
        let Some(mut reports) = self.reports.take() else {
            return Ok(());
        };
        let result = (|| {
            if let Some(segments) = &mut reports.segments {
                let progress = self.submitter.parts.progress_snapshot();
                // SAFETY: Rendering has ended on this command buffer.
                unsafe {
                    segments.submit(&mut reports.ledger, &self.device, command, part, &|value| {
                        progress.part_ran(value)
                    })?
                };
            }
            if reports.timestamps.pending().is_empty() {
                return Ok(());
            }
            self.end_writes(command);
            self.report_pass(&mut reports, command).map(|_| ())
        })();
        self.reports = Some(reports);
        result
    }

    /// Gates the following draws and bound-target clears on two counter operands: decided on
    /// the CPU when the operands' segments sum to nothing, on the result of their one segment
    /// while its slot holds it, and otherwise on their totals.
    pub(super) fn begin_condition(
        &mut self,
        operands: DriverOperands,
        comparison: DriverComparison,
    ) -> Result<()> {
        let reports = self.reports();
        let range = reports
            .segments
            .as_ref()
            .and_then(|segments| match operands {
                DriverOperands::Total { report, value: 0 } => segments.total(report),
                DriverOperands::Total { .. } => None,
                DriverOperands::Reports { first, second } => segments.difference(first, second),
            });
        let condition = match range {
            Some(range) if range.len() == 0 => Condition::decided(true, comparison),
            Some(range)
                if range.len() == 1
                    && (self.reports().segments.as_ref())
                        .is_some_and(|segments| segments.holds_results(range)) =>
            {
                self.decide_segment(range, comparison)?
            }
            _ => self.decide_from_totals(operands, comparison)?,
        };
        self.reports().condition = condition;
        Ok(())
    }
    /// Decides a condition on the result of the one segment of `range`, whose slot holds it,
    /// through its predicate word, which the first condition on the segment copies it into.
    ///
    /// The segment's query ended earlier in queue order: in this part's main command buffer
    /// or in an earlier part's. Slots are reset only at a part's start, before any condition
    /// of the part checks them, and at its end, after its conditions' copies, so the slot
    /// still holds the result where the copy waits for it.
    fn decide_segment(
        &mut self,
        range: SegmentRange,
        comparison: DriverComparison,
    ) -> Result<Condition> {
        let segments = self.reports().segments.as_ref().unwrap();
        if !segments.predicate_copied(range) {
            // The copy records outside rendering, after the segment's instance ended.
            self.end_rendering()?;
            let command = self.command()?;
            let segments = self.reports.as_mut().unwrap().segments.as_mut().unwrap();
            // SAFETY: Rendering has ended in the main command buffer, after the segment ended
            // in queue order, and its slot holds the result.
            unsafe { segments.copy_predicate(&self.device, command, range) };
        }
        let segments = self.reports().segments.as_ref().unwrap();
        let draws_on_zero = comparison == DriverComparison::Equal;
        Ok(Condition::Predicate(
            segments.predicate(range, draws_on_zero),
        ))
    }
    /// Gates the following draws and bound-target clears on two 64-bit words.
    #[cold]
    pub(super) fn begin_word_condition(
        &mut self,
        words: [ConditionWord; 2],
        comparison: DriverComparison,
    ) -> Result<()> {
        self.make_predicate_room()?;
        let [first, second] = words;
        let operands = [self.sum_operand(first)?, self.sum_operand(second)?];
        let condition = self.decide_operands(operands, comparison)?;
        self.reports().condition = condition;
        Ok(())
    }
    /// The open part ended: the next part's summing dispatches may write every predicate word.
    pub(super) fn end_predicate_words(&mut self) {
        if let Some(sums) = self
            .reports
            .as_mut()
            .and_then(|reports| reports.sums.as_mut())
        {
            sums.part_ended();
        }
    }
    /// Makes room in the counter segment ring for a command that may begin segments. A part
    /// resets only slots read when it starts, so a ring without room ends the open part, waits
    /// for it and the parts before it, and resets the slots of their segments at the next
    /// part's start.
    pub(super) fn make_segment_room(&mut self) -> Result<()> {
        let full = (self.reports.as_ref())
            .and_then(|reports| reports.segments.as_ref())
            .is_some_and(|segments| !segments.has_room());
        if full {
            self.reset_ran_segments()?;
        }
        Ok(())
    }
    #[cold]
    fn reset_ran_segments(&mut self) -> Result<()> {
        if self.open.is_some() {
            self.cut_full_part("counter segments of an epoch's last part")?;
        }
        self.submitter.parts.wait_through(self.cuts.last_handed())?;
        let command = self.command()?;
        let device = self.device.clone();
        let reports = self.reports();
        let segments = reports.segments.as_mut().expect("a full ring has segments");
        // SAFETY: The part began with this command buffer and recorded nothing yet.
        unsafe { segments.reset_ran(&mut reports.ledger, &device, command)? };
        Ok(())
    }
    /// Ends the open part where its summing dispatches wrote every predicate word, so the
    /// next dispatch writes none this part's scopes read.
    fn make_predicate_room(&mut self) -> Result<()> {
        let full = (self.reports.as_ref())
            .and_then(|reports| reports.sums.as_ref())
            .is_some_and(CounterSums::part_is_full);
        if full {
            self.cut_full_part("predicate words of an epoch's last part")?;
        }
        Ok(())
    }
    /// Ends the gated run: the following draws and clears record unconditionally.
    pub(super) fn end_condition(&mut self) {
        if let Some(reports) = &mut self.reports {
            reports.condition = Condition::Draw;
        }
    }
    #[cold]
    fn decide_from_totals(
        &mut self,
        operands: DriverOperands,
        comparison: DriverComparison,
    ) -> Result<Condition> {
        self.make_predicate_room()?;
        let progress = self.submitter.parts.progress_snapshot();
        let reports = self
            .reports
            .as_mut()
            .expect("reports start before the first command");
        let segments = reports.segments.as_ref().ok_or(Error::Unsupported(
            "a counter operand without counter segments",
        ))?;
        let operand_reports: [Option<u64>; 2] = match operands {
            DriverOperands::Total { report, .. } => [Some(report), None],
            DriverOperands::Reports { first, second } => [Some(first), Some(second)],
        };
        segments.read_if_needed(
            &mut reports.ledger,
            operand_reports.into_iter().flatten(),
            &|part| progress.part_ran(part),
        )?;
        let totals = match operands {
            DriverOperands::Total { report, value } => [
                segments.partial(&reports.ledger, report)?,
                PartialTotal {
                    known: value,
                    unread: None,
                },
            ],
            DriverOperands::Reports { first, second } => [
                segments.partial(&reports.ledger, first)?,
                segments.partial(&reports.ledger, second)?,
            ],
        };
        self.decide_operands(totals.map(SumOperand::Total), comparison)
    }
    #[cold]
    fn sum_operand(&mut self, word: ConditionWord) -> Result<SumOperand> {
        Ok(match word {
            ConditionWord::Buffer(range, writers) => {
                self.command()?;
                SumOperand::Word(self.native_range(&range), writers)
            }
            ConditionWord::Value(known) => SumOperand::Total(PartialTotal {
                known,
                unread: None,
            }),
            ConditionWord::Counter(report) => {
                let progress = self.submitter.parts.progress_snapshot();
                let reports = self
                    .reports
                    .as_mut()
                    .expect("reports start before the first command");
                let segments = reports.segments.as_ref().ok_or(Error::Unsupported(
                    "a counter operand without counter segments",
                ))?;
                segments.read_if_needed(&mut reports.ledger, [report], &|part| {
                    progress.part_ran(part)
                })?;
                SumOperand::Total(segments.partial(&reports.ledger, report)?)
            }
        })
    }
    /// Decides a condition on `operands`: on the CPU when it knows both; through the part's
    /// batch when earlier parts wrote them; and otherwise through a summing dispatch outside
    /// rendering.
    #[cold]
    fn decide_operands(
        &mut self,
        operands: [SumOperand; 2],
        comparison: DriverComparison,
    ) -> Result<Condition> {
        if let [SumOperand::Total(first), SumOperand::Total(second)] = &operands
            && first.unread.is_none()
            && second.unread.is_none()
        {
            return Ok(Condition::decided(first.known == second.known, comparison));
        }
        let draws_on_zero = comparison == DriverComparison::Equal;
        let reports = self.reports();
        let sums = reports
            .sums
            .as_mut()
            .ok_or(Error::Unsupported("host-driver conditional rendering"))?;
        let operands = match sums.batch(reports.segments.as_ref(), operands) {
            Ok(predicate) => {
                return Ok(Condition::Predicate(
                    sums.predicate(predicate, draws_on_zero),
                ));
            }
            Err(operands) => operands,
        };
        self.end_rendering()?;
        let command = self.command()?;
        self.end_writes(command);
        self.run.graphics_recorded();
        let followers = SumOperand::dispatch_followers(&operands);
        let mut reports = self.reports.take().unwrap();
        let result = (|| {
            let sums = reports.sums.as_mut().unwrap();
            // SAFETY: Rendering has ended, and with it every instance that held a segment of
            // the operands; the part keeps the words' buffers.
            let predicate = unsafe {
                sums.stage_in_place(reports.segments.as_ref(), &self.device, command, operands)?
            };
            self.record_dispatch(command, sums.dispatch(1))?;
            // SAFETY: Outside rendering, on a device with conditional rendering.
            unsafe { order_predicate_reads(&self.device, command, followers) };
            Ok(Condition::Predicate(
                sums.predicate(predicate, draws_on_zero),
            ))
        })();
        self.reports = Some(reports);
        result
    }
    /// At a part's end: evaluates the conditions of its batch in its upload command buffer,
    /// before its other commands.
    pub(super) fn finish_condition_batch(&mut self) -> Result<()> {
        let batched = (self.reports.as_ref())
            .and_then(|reports| reports.sums.as_ref())
            .is_some_and(CounterSums::has_batch);
        if !batched {
            return Ok(());
        }
        let command = self.upload_command()?;
        let device = self.device.clone();
        let mut reports = self.reports.take().unwrap();
        let result = (|| {
            let sums = reports.sums.as_mut().unwrap();
            // SAFETY: The upload command buffer records outside rendering, and the batch's
            // segments ended in earlier parts; the part keeps the words' buffers.
            let conditions = unsafe {
                sums.stage_batch(reports.segments.as_ref(), &device, command, &mut |bytes| {
                    self.stage_buffer_offset(bytes)
                })?
            };
            self.record_dispatch(command, sums.dispatch(conditions))
        })();
        self.reports = Some(reports);
        result
    }
    /// At a part's beginning, on a device with conditional rendering: orders the predicate
    /// words its upload command buffer's batch writes before the part's conditional scopes.
    ///
    /// The upload command buffer ends with a full barrier, which orders the writes before the
    /// scopes of the command buffers after it by the specification. RADV reads the predicate
    /// of task draws on a second command stream, which a barrier holds back only in its own
    /// command buffer, so the main command buffer records this one too.
    pub(super) fn order_batch_reads(&self, command: vk::CommandBuffer) {
        if (self.reports.as_ref()).is_some_and(|reports| reports.sums.is_some()) {
            // SAFETY: A part's main command buffer begins outside rendering, on a device with
            // conditional rendering, which the summing helper exists for.
            unsafe { order_predicate_reads(&self.device, command, PREDICATE_READERS) };
        }
    }
}

/// Orders the summing dispatches before the `followers` stages: their predicate word writes
/// before later conditional scopes, and their word reads before later writes of the words.
///
/// # Safety
///
/// `command` records outside rendering, on a device with conditional rendering.
unsafe fn order_predicate_reads(
    device: &Device,
    command: vk::CommandBuffer,
    followers: vk::PipelineStageFlags,
) {
    // SAFETY: Forwarded from this function's contract.
    unsafe {
        device.raw.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            followers,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT)],
            &[],
            &[],
        );
    }
}
