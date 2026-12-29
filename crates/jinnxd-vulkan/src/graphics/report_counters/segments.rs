//! The render thread's side of the counter reports: segment numbering, the queries of the
//! active rendering instance, the predicate words conditional rendering reads, and the
//! conditional scope inside an instance.
//!
//! A segment's result reaches its predicate word only when a condition reads it, copied in
//! the main command buffer where the condition begins.
//!
//! A segment is one host query over the guest draws between two counter operations (resets
//! and reports): it begins at the first guest draw after an operation or the instance's start,
//! and ends at the next operation or the instance's end. Operations with no guest draw between
//! them take the same segment number, so the stretch between them sums no segment and counts
//! zero by construction. Bound-target clears and helper draws count nothing: the clears are not
//! drawing commands for the host queries, and helper passes record in instances of their own,
//! where no segment begins.
use super::{
    Action, COUNTERS, CounterLedger, DriverCounter, LOW_ROOM_SLOTS, MAX_OPEN_UNREAD_SEGMENTS,
    Operation, PartialTotal, RESET_SLOTS, RESULT_WORDS, ReportCounters, SEGMENT_SLOTS, sums,
};
use crate::{Device, Error, Result, driver::WordWriters, graphics::NativeBuffer};
use ash::vk;
use std::sync::Arc;

/// Reports in flight at most, as [`super::super::timestamps::RING_SLOTS`] bounds them.
const REPORT_SLOTS: u64 = super::super::timestamps::RING_SLOTS;
/// Free segment slots a counter operation or a command that may begin rendering instances
/// needs. Each draw after one begins at most one segment per counter.
const COMMAND_SEGMENTS: u64 = 64;

/// Whether a guest draw writes transform feedback.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrawCapture {
    Captures,
    NoCapture,
}
impl DrawCapture {
    /// Whether a draw can change `counter`. Only a capturing draw writes the primitives that
    /// transform feedback counts, so other draws begin no segment of that counter, whose
    /// stream queries flush shader stages on some drivers. A segment a capture began stays
    /// open to the counter's next operation or the instance's end, as the other counters' do.
    fn counts(self, counter: DriverCounter) -> bool {
        counter != DriverCounter::TransformFeedbackPrimitivesWritten || self == Self::Captures
    }
}
/// Bytes from one predicate word to the next: a 32-bit copy of a segment writes up to
/// [`RESULT_WORDS`] values, of which the word is the first.
const PREDICATE_STRIDE: u64 = 4 * RESULT_WORDS;

/// Callback that stages raw bytes into a persistent host-mapped ring buffer.
pub(super) type StageBytesFn<'a> = &'a mut dyn FnMut(&[u8]) -> Result<(vk::Buffer, u64)>;

/// The segments of each counter and the counter reports in flight, which a recording's query
/// plan carries into the next one.
pub(crate) struct DriverSegments {
    shared: Arc<ReportCounters>,
    rings: [Ring; COUNTERS],
    /// The operations since the last submission.
    operations: Vec<Operation>,
    /// The segments each counter report in flight reads, by report number.
    reports: Box<[ReportSegments]>,
    /// One predicate word per segment slot of each counter, when the device has conditional
    /// rendering.
    predicates: Option<PredicateWords>,
    precise: bool,
}
#[derive(Clone, Copy, Default)]
struct Ring {
    /// The counter counts from its first reset or report on.
    enabled: bool,
    /// The next segment to begin.
    next: u64,
    /// Slots of segments before this one are reset.
    reset_through: u64,
    /// The first segment of the total since the counter's last reset.
    reset_at: u64,
    /// The segment of the counter's last operation.
    operated: u64,
    /// The first segment the open part may begin: the earlier ones ended in earlier parts.
    part_start: u64,
}
/// The predicate words of the segment slots and the segment whose result each word holds.
struct PredicateWords {
    buffer: Arc<NativeBuffer>,
    /// By word, the segment whose result was copied into it; segment numbers are unique, so a
    /// later segment of the slot never matches.
    copied: Box<[u64]>,
}
#[derive(Clone, Copy)]
struct ReportSegments {
    report: u64,
    counter: DriverCounter,
    reset_at: u64,
    /// The segments before this one count toward the report.
    end: u64,
}

/// The segments a counter's value or the difference of two of its reports sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SegmentRange {
    pub(crate) counter: DriverCounter,
    pub(crate) first: u64,
    pub(crate) end: u64,
}
impl SegmentRange {
    pub(crate) fn len(self) -> u64 {
        self.end - self.first
    }
}
/// The destination stages of the barrier after a predicate word's write. The scope's stage
/// orders the read by the specification. RADV runs task shaders on a second command stream,
/// which reads the word itself when it reaches a task draw. That stream waits for the
/// graphics stream's write only at a barrier whose destination holds a stage it reads in;
/// the indirect draw stage is one. The graphics stream waits for that stream only at the end
/// of a submission, so a barrier does not keep a later write of the same command buffer
/// behind the read: no part writes a predicate word a scope of that part read. A summing
/// dispatch takes a word of its own (`sums`), and a segment's word serves scopes only while
/// its slot is not reset for a later segment (`DriverSegments::holds_results`).
pub(crate) const PREDICATE_READERS: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT.as_raw()
        | vk::PipelineStageFlags::DRAW_INDIRECT.as_raw(),
);
/// The predicate word a conditional scope reads, and whether a zero word draws.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConditionPredicate {
    pub(super) buffer: vk::Buffer,
    pub(super) offset: u64,
    pub(super) draws_on_zero: bool,
}
impl ConditionPredicate {
    /// Opens a conditional scope that reads this predicate's word.
    ///
    /// # Safety
    ///
    /// `command` records on `device`, which has conditional rendering, with no scope open; the
    /// scope ends inside the rendering instance it began in, or outside rendering when it
    /// began there. The predicate words have CONDITIONAL_RENDERING usage and four-byte
    /// alignment, and a barrier after their last write orders the read.
    pub(crate) unsafe fn begin_scope(self, device: &Device, command: vk::CommandBuffer) {
        let flags = if self.draws_on_zero {
            vk::ConditionalRenderingFlagsEXT::INVERTED
        } else {
            vk::ConditionalRenderingFlagsEXT::empty()
        };
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            (conditional_api(device)
                .fp()
                .cmd_begin_conditional_rendering_ext)(
                command,
                &vk::ConditionalRenderingBeginInfoEXT::default()
                    .buffer(self.buffer)
                    .offset(self.offset)
                    .flags(flags),
            );
        }
    }
    /// Closes the conditional scope open on `command`.
    ///
    /// # Safety
    ///
    /// A scope is open on `command`, and this records where it may end: in the rendering
    /// instance it began in, or outside rendering when it began there.
    pub(crate) unsafe fn end_scope(device: &Device, command: vk::CommandBuffer) {
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            (conditional_api(device)
                .fp()
                .cmd_end_conditional_rendering_ext)(command)
        };
    }
}
fn conditional_api(device: &Device) -> &ash::ext::conditional_rendering::Device {
    device
        .driver_conditional
        .as_ref()
        .expect("conditional scopes need conditional rendering")
}

impl DriverSegments {
    /// Segments of every supported counter with all slots reset.
    pub(crate) fn new(device: &Arc<Device>, shared: Arc<ReportCounters>) -> Result<Self> {
        let words = COUNTERS as u64 * SEGMENT_SLOTS;
        let predicates = match device.driver_conditional {
            Some(_) => Some(PredicateWords {
                buffer: NativeBuffer::driver_predicate(device.clone(), words * PREDICATE_STRIDE)?,
                copied: vec![u64::MAX; words as usize].into_boxed_slice(),
            }),
            None => None,
        };
        let empty = ReportSegments {
            report: u64::MAX,
            counter: DriverCounter::SamplesPassed,
            reset_at: 0,
            end: 0,
        };
        Ok(Self {
            shared,
            rings: [Ring {
                reset_through: SEGMENT_SLOTS,
                ..Ring::default()
            }; COUNTERS],
            operations: Vec::new(),
            reports: vec![empty; REPORT_SLOTS as usize].into_boxed_slice(),
            predicates,
            precise: device.features().occlusion_query_precise != 0,
        })
    }
    pub(crate) fn shared(&self) -> &Arc<ReportCounters> {
        &self.shared
    }
    pub(crate) fn supports(&self, counter: DriverCounter) -> bool {
        self.shared.supports(counter)
    }
    /// Whether every counting counter has the free slots a command that may begin rendering
    /// instances needs.
    pub(crate) fn has_room(&self) -> bool {
        self.rings
            .iter()
            .all(|ring| !ring.enabled || ring.next + COMMAND_SEGMENTS <= ring.reset_through)
    }
    /// Checks that the first draw of the instance about to begin finds a reset slot for each
    /// counting counter.
    pub(crate) fn prepare_instance(&self) -> Result<()> {
        if self
            .rings
            .iter()
            .any(|ring| ring.enabled && ring.next >= ring.reset_through)
        {
            return Err(Error::DeviceLimit("counter segments beyond the ring"));
        }
        Ok(())
    }
    /// Begins a segment of each counting counter that has none open in `instance` and that
    /// the guest draw about to record can count.
    ///
    /// # Safety
    ///
    /// `command` records inside the rendering instance of `instance`, after
    /// `prepare_instance` succeeded at the instance's start and `has_room` held at the last
    /// counter operation.
    pub(crate) unsafe fn begin_draw(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        instance: &mut InstanceSegments,
        capture: DrawCapture,
    ) {
        for counter in DriverCounter::ALL {
            let open = instance.counters[counter as usize].is_some_and(|segments| segments.open);
            if self.rings[counter as usize].enabled && !open && capture.counts(counter) {
                // SAFETY: Forwarded from this function's contract.
                unsafe { self.begin_segment(device, command, counter, instance) };
            }
        }
    }
    /// # Safety
    ///
    /// `command` records inside the rendering instance of `instance`, and the counter's next
    /// slot is reset.
    unsafe fn begin_segment(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        counter: DriverCounter,
        instance: &mut InstanceSegments,
    ) {
        let ring = &mut self.rings[counter as usize];
        let pool = self.shared.pool(counter);
        let flags = if counter == DriverCounter::SamplesPassed && self.precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: Forwarded from this function's contract; one query of each type is active.
        unsafe {
            device
                .raw
                .cmd_begin_query(command, pool, (ring.next % SEGMENT_SLOTS) as u32, flags);
        }
        let segments = instance.counters[counter as usize].get_or_insert(InstanceCounter {
            pool,
            next: ring.next,
            open: false,
        });
        segments.next = ring.next + 1;
        segments.open = true;
        ring.next += 1;
    }
    /// Ends the counter's segment open in `instance`, if any; the next guest draw begins the
    /// next one.
    ///
    /// # Safety
    ///
    /// With `instance`, `command` records inside its rendering instance; the caller checked
    /// `has_room`.
    unsafe fn boundary(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        counter: DriverCounter,
        instance: Option<&mut InstanceSegments>,
        operation: impl FnOnce(&mut Self) -> Operation,
    ) {
        let ring = &mut self.rings[counter as usize];
        if !ring.enabled {
            ring.enabled = true;
            ring.reset_at = ring.next;
        }
        if let Some(instance) = instance {
            // SAFETY: Forwarded from this function's contract.
            unsafe { instance.end_segment(device, command, counter) };
        }
        let operation = operation(self);
        self.rings[counter as usize].operated = operation.segment;
        self.operations.push(operation);
    }
    /// Starts a new total of `counter`.
    ///
    /// # Safety
    ///
    /// As [`Self::boundary`].
    pub(crate) unsafe fn reset(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        counter: DriverCounter,
        instance: Option<&mut InstanceSegments>,
    ) {
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            self.boundary(device, command, counter, instance, |segments| {
                let ring = &mut segments.rings[counter as usize];
                ring.reset_at = ring.next;
                Operation {
                    counter,
                    segment: ring.next,
                    part: 0,
                    action: Action::Reset,
                }
            });
        }
    }
    /// Report `report` reads the total of `counter` at this point.
    ///
    /// # Safety
    ///
    /// As [`Self::boundary`].
    pub(crate) unsafe fn report(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        counter: DriverCounter,
        report: u64,
        instance: Option<&mut InstanceSegments>,
    ) {
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            self.boundary(device, command, counter, instance, |segments| {
                let ring = segments.rings[counter as usize];
                segments.reports[(report % REPORT_SLOTS) as usize] = ReportSegments {
                    report,
                    counter,
                    reset_at: ring.reset_at,
                    end: ring.next,
                };
                Operation {
                    counter,
                    segment: ring.next,
                    part: 0,
                    action: Action::Report(report),
                }
            });
        }
    }
    fn report_segments(&self, report: u64) -> Option<ReportSegments> {
        let segments = self.reports[(report % REPORT_SLOTS) as usize];
        (segments.report == report).then_some(segments)
    }
    /// The segments of counter report `report`'s total since its counter's reset.
    fn since_reset(&self, report: u64) -> Option<SegmentRange> {
        let segments = self.report_segments(report)?;
        Some(SegmentRange {
            counter: segments.counter,
            first: segments.reset_at,
            end: segments.end,
        })
    }
    /// Whether the slots of `range` still hold its segments: no later segment took one.
    fn in_slots(&self, range: SegmentRange) -> bool {
        self.rings[range.counter as usize].next <= range.first + SEGMENT_SLOTS
    }
    /// Whether the segments of `range` ended in parts before the open one.
    fn ended_before_part(&self, range: SegmentRange) -> bool {
        range.end <= self.rings[range.counter as usize].part_start
    }
    /// Whether the slots of `range` hold its results: none is reset, so no segment of the
    /// open part can take one and overwrite its result or predicate word. The CPU has read the
    /// segments of reset slots.
    pub(crate) fn holds_results(&self, range: SegmentRange) -> bool {
        self.rings[range.counter as usize].reset_through <= range.first + SEGMENT_SLOTS
    }
    /// The segments of counter report `report`'s total since its counter's reset, while
    /// their slots hold them.
    pub(crate) fn total(&self, report: u64) -> Option<SegmentRange> {
        self.since_reset(report)
            .filter(|&range| self.in_slots(range))
    }
    /// The segments between two reports of one counter's total, in either order, while
    /// their slots hold them.
    pub(crate) fn difference(&self, first: u64, second: u64) -> Option<SegmentRange> {
        let [a, b] = [first, second].map(|report| self.report_segments(report));
        let (a, b) = (a?, b?);
        (a.counter == b.counter && a.reset_at == b.reset_at)
            .then(|| SegmentRange {
                counter: a.counter,
                first: a.end.min(b.end),
                end: a.end.max(b.end),
            })
            .filter(|&range| self.in_slots(range))
    }
    /// What the CPU has read into `ledger` of counter report `report`'s total, and the
    /// segments of it the GPU still holds.
    pub(crate) fn partial(&self, ledger: &CounterLedger, report: u64) -> Result<PartialTotal> {
        ledger.partial(report, self.since_reset(report))
    }
    /// Discards retired reset intervals whose parts ran and reads completed segments into `ledger`
    /// only when one of `reports` has accumulated at least `MAX_OPEN_UNREAD_SEGMENTS` unread
    /// segments with completed work.
    pub(crate) fn read_if_needed(
        &self,
        ledger: &mut CounterLedger,
        reports: impl IntoIterator<Item = u64>,
        part_ran: &impl Fn(u64) -> bool,
    ) -> Result<()> {
        ledger.discard_retired(part_ran);
        let needs_read = reports.into_iter().any(|report| {
            self.since_reset(report).is_some_and(|range| {
                range.len() >= MAX_OPEN_UNREAD_SEGMENTS && ledger.has_ran_in(range, part_ran)
            })
        });
        if needs_read {
            self.shared.read_ran(ledger, part_ran)?;
        }
        Ok(())
    }
    /// The predicate word of the one segment of `range`, whose result is nonzero exactly when
    /// the range's sum is, once [`Self::copy_predicate`] copied it.
    pub(crate) fn predicate(&self, range: SegmentRange, draws_on_zero: bool) -> ConditionPredicate {
        debug_assert_eq!(range.len(), 1);
        ConditionPredicate {
            buffer: self.predicate_words().buffer.staging_buffer().handle,
            offset: predicate_word(range.counter, range.first) * PREDICATE_STRIDE,
            draws_on_zero,
        }
    }
    /// Whether the predicate word of the one segment of `range` holds its result.
    pub(crate) fn predicate_copied(&self, range: SegmentRange) -> bool {
        self.predicate_words().copied[predicate_word(range.counter, range.first) as usize]
            == range.first
    }
    /// Copies the result of the one segment of `range` into its predicate word and orders the
    /// copy before later conditional scopes.
    ///
    /// # Safety
    ///
    /// `command` is the open part's main command buffer, outside rendering, after the segment
    /// ended in queue order; its slot holds its result (`holds_results`).
    pub(crate) unsafe fn copy_predicate(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        range: SegmentRange,
    ) {
        debug_assert_eq!(range.len(), 1);
        let pool = self.shared.pool(range.counter);
        let word = predicate_word(range.counter, range.first);
        let words = self
            .predicates
            .as_mut()
            .expect("conditional rendering supported");
        // SAFETY: Forwarded from this function's contract; WAIT orders the copy after the
        // query's result, and the predicate buffer holds every slot's word.
        unsafe {
            device.raw.cmd_copy_query_pool_results(
                command,
                pool,
                (range.first % SEGMENT_SLOTS) as u32,
                1,
                words.buffer.staging_buffer().handle,
                word * PREDICATE_STRIDE,
                PREDICATE_STRIDE,
                vk::QueryResultFlags::WAIT,
            );
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                PREDICATE_READERS,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT)],
                &[],
                &[],
            );
        }
        words.copied[word as usize] = range.first;
    }
    fn predicate_words(&self) -> &PredicateWords {
        self.predicates
            .as_ref()
            .expect("conditional rendering supported")
    }
    /// At the end of a part: passes its operations to `ledger`, with a fold of each counting
    /// counter's segments, resets the slots the CPU has read or discarded since, and starts the
    /// next part's segments.
    ///
    /// # Safety
    ///
    /// `command` records outside rendering on the device of these pools.
    pub(crate) unsafe fn submit(
        &mut self,
        ledger: &mut CounterLedger,
        device: &Device,
        command: vk::CommandBuffer,
        part: u64,
        part_ran: &impl Fn(u64) -> bool,
    ) -> Result<()> {
        for counter in DriverCounter::ALL {
            let ring = &mut self.rings[counter as usize];
            if ring.enabled && ring.next > ring.operated {
                ring.operated = ring.next;
                self.operations.push(Operation {
                    counter,
                    segment: ring.next,
                    part,
                    action: Action::Fold,
                });
            }
        }
        for operation in &mut self.operations {
            operation.part = part;
        }
        let low_room = std::array::from_fn(|index| {
            let ring = self.rings[index];
            ring.enabled && ring.next + LOW_ROOM_SLOTS >= ring.reset_through
        });
        let read = self
            .shared
            .submit(ledger, &self.operations, low_room, part_ran);
        self.operations.clear();
        let read = read?;
        for ring in &mut self.rings {
            ring.part_start = ring.next;
        }
        // SAFETY: Forwarded from this function's contract.
        unsafe { self.reset_read(read, device, command) };
        Ok(())
    }
    /// At the start of a part, after the parts before it completed: reads their segments and
    /// resets the slots the CPU has read or discarded since.
    ///
    /// # Safety
    ///
    /// `command` is the new part's command buffer, outside rendering, before any command that
    /// begins a segment or opens a conditional scope.
    pub(crate) unsafe fn reset_ran(
        &mut self,
        ledger: &mut CounterLedger,
        device: &Device,
        command: vk::CommandBuffer,
    ) -> Result<()> {
        self.shared.read_ran(ledger, &|_| true)?;
        // SAFETY: Forwarded from this function's contract.
        unsafe { self.reset_read(ledger.read, device, command) };
        Ok(())
    }
    /// Resets the slots whose segments end before `read`, per counter, in groups.
    ///
    /// # Safety
    ///
    /// `command` records outside rendering on the device of these pools.
    unsafe fn reset_read(
        &mut self,
        read: [u64; COUNTERS],
        device: &Device,
        command: vk::CommandBuffer,
    ) {
        let mut ordered = false;
        for counter in DriverCounter::ALL {
            let ring = &mut self.rings[counter as usize];
            while ring.reset_through + RESET_SLOTS <= read[counter as usize] + SEGMENT_SLOTS {
                if !ordered && device.driver_conditional.is_some() {
                    // Conditional scopes earlier in queue order read the predicate words that
                    // copies of the slots' next segments overwrite.
                    // SAFETY: Outside rendering, with the conditional-rendering stage enabled.
                    unsafe {
                        device.raw.cmd_pipeline_barrier(
                            command,
                            vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[],
                        );
                    }
                    ordered = true;
                }
                // SAFETY: The slots' recording parts have run on the GPU and their results were
                // read or retired and discarded; reset and query commands execute in submission
                // order.
                unsafe {
                    device.raw.cmd_reset_query_pool(
                        command,
                        self.shared.pool(counter),
                        (ring.reset_through % SEGMENT_SLOTS) as u32,
                        RESET_SLOTS as u32,
                    );
                }
                ring.reset_through += RESET_SLOTS;
            }
        }
    }
    /// Stages comparisons of two operands each for the summing dispatch of [`super::sums`]:
    /// the headers, the results of the segments of each total the CPU has not read, from
    /// `segments`, and each buffer word. Header `n` describes `conditions[n]`; `headers` is the
    /// reused room for their bytes.
    ///
    /// # Safety
    ///
    /// `command` records outside rendering, after every rendering instance that holds a
    /// segment of the operands ended; `scratch` is the summing dispatch's scratch buffer, and
    /// the conditions' values fit its value region; each word's buffer outlives the recording.
    pub(super) unsafe fn stage_conditions(
        segments: Option<&Self>,
        device: &Device,
        command: vk::CommandBuffer,
        scratch: vk::Buffer,
        inputs: &mut sums::StagedInputs,
        conditions: &[sums::SummedCondition],
        stage_bytes: Option<StageBytesFn<'_>>,
    ) -> Result<()> {
        let sums::StagedInputs { headers, copies } = inputs;
        headers.clear();
        let first_word_value = copies.plan(conditions);
        let mut word_value = first_word_value;
        let mut words = false;
        for condition in conditions {
            let [first, second] = condition.operands.each_ref().map(SumOperand::values);
            let values = condition.operands.each_ref().map(|operand| match operand {
                SumOperand::Word(range, _) if !reads_in_place(range) => {
                    word_value += 1;
                    (word_value - 1) as u32
                }
                _ => (operand.unread()).map_or(0, |range| copies.value(range)) as u32,
            });
            let [first_known, second_known] = condition.operands.each_ref().map(SumOperand::known);
            let [first_address, second_address] = &condition.operands;
            headers.extend_from_slice(
                &sums::Header {
                    first: first as u32,
                    count: (first + second) as u32,
                    initial: first_known.wrapping_sub(second_known),
                    predicate: condition.predicate,
                    values,
                    addresses: [first_address.address()?, second_address.address()?],
                }
                .bytes(),
            );
            words |=
                (condition.operands.iter()).any(|operand| matches!(operand, SumOperand::Word(..)));
        }
        // The scratch words' earlier users: stages, summing dispatches and conditional scopes.
        let mut sources = vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT
            | vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER;
        let mut readers = vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE;
        if words {
            // A word's writers in flight: copies, fills, report writes and shader stores.
            sources |= WORD_WRITERS;
            readers |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ;
        }
        // SAFETY: Outside rendering. The barrier orders the earlier users of the scratch words
        // before this stage overwrites them, and the GPU's earlier writes of the words' buffers
        // before the copies and the dispatch read them.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                sources,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                    )
                    .dst_access_mask(readers)],
                &[],
                &[],
            );
        }
        if headers.len() >= crate::graphics::INLINE_UPDATE_LIMIT
            && let Some(stage_bytes) = stage_bytes
        {
            let (source, src_offset) = stage_bytes(headers)?;
            let region = vk::BufferCopy::default()
                .src_offset(src_offset)
                .dst_offset(0)
                .size(headers.len() as u64);
            // SAFETY: Outside rendering; the caller keeps the staged chunk until the part
            // completes, and the header region holds one header per predicate word.
            unsafe {
                device
                    .raw
                    .cmd_copy_buffer(command, source, scratch, &[region])
            };
        } else {
            for (offset, bytes) in (0..)
                .step_by(sums::UPDATE_BYTES)
                .zip(headers.chunks(sums::UPDATE_BYTES))
            {
                // SAFETY: Outside rendering; the header region holds a header per predicate word,
                // and a part stages at most one condition per word.
                unsafe {
                    device
                        .raw
                        .cmd_update_buffer(command, scratch, offset, bytes)
                };
            }
        }
        // SAFETY: Forwarded from this function's contract.
        unsafe { Self::copy_segments(segments, device, command, scratch, copies)? };
        // SAFETY: Forwarded from this function's contract.
        unsafe { Self::copy_words(device, command, scratch, conditions, first_word_value)? };
        // The dispatch, and for words their later writers, which follow the copies' reads.
        let followers = match words {
            true => vk::PipelineStageFlags::COMPUTE_SHADER | WORD_WRITERS,
            false => vk::PipelineStageFlags::COMPUTE_SHADER,
        };
        // SAFETY: Outside rendering. The dispatch reads the headers and values written above,
        // and the GPU's later writes of the words' buffers follow the copies.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                followers,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                &[],
                &[],
            );
        }
        Ok(())
    }
    /// Copies the results of the segments of `copies` into their scratch values.
    ///
    /// # Safety
    ///
    /// As [`Self::stage_conditions`].
    unsafe fn copy_segments(
        segments: Option<&Self>,
        device: &Device,
        command: vk::CommandBuffer,
        scratch: vk::Buffer,
        copies: &sums::SegmentCopies,
    ) -> Result<()> {
        for sums::SegmentCopy {
            segments: range,
            mut value,
        } in copies.iter()
        {
            let segments = segments.ok_or(Error::Unsupported(
                "a counter operand without counter segments",
            ))?;
            let pool = segments.shared.pool(range.counter);
            let mut segment = range.first;
            while segment < range.end {
                let slot = segment % SEGMENT_SLOTS;
                let count = (range.end - segment).min(SEGMENT_SLOTS - slot);
                // SAFETY: Outside rendering. The segments ended in earlier instances and their
                // slots hold them; WAIT orders the copy after their results. The scratch
                // buffer holds the values.
                unsafe {
                    device.raw.cmd_copy_query_pool_results(
                        command,
                        pool,
                        slot as u32,
                        count as u32,
                        scratch,
                        sums::value_offset(value),
                        sums::VALUE_STRIDE,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    );
                }
                value += count;
                segment += count;
            }
        }
        Ok(())
    }
    /// Copies the buffer words of `conditions` that the dispatch does not read in place into
    /// the scratch values from `value` on, in order.
    ///
    /// # Safety
    ///
    /// As [`Self::stage_conditions`].
    unsafe fn copy_words(
        device: &Device,
        command: vk::CommandBuffer,
        scratch: vk::Buffer,
        conditions: &[sums::SummedCondition],
        mut value: u64,
    ) -> Result<()> {
        for operand in conditions.iter().flat_map(|condition| &condition.operands) {
            let SumOperand::Word(range, _) = operand else {
                continue;
            };
            if reads_in_place(range) {
                continue;
            }
            range.buffer.range(range.offset, sums::VALUE_BYTES)?;
            range.buffer.require_ready()?;
            let copy = vk::BufferCopy::default()
                .src_offset(range.offset)
                .dst_offset(sums::value_offset(value))
                .size(sums::VALUE_BYTES);
            // SAFETY: Outside rendering; the range check keeps the copy inside the word's live
            // buffer, and the scratch buffer holds the values.
            unsafe {
                device
                    .raw
                    .cmd_copy_buffer(command, range.buffer.inner.handle, scratch, &[copy]);
            }
            value += 1;
        }
        Ok(())
    }
}

/// The stages that write pool memory a condition's word lies in: transfers (copies, fills and
/// report writes) and shader stores of every shader stage.
const WORD_WRITERS: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::TRANSFER.as_raw()
        | vk::PipelineStageFlags::VERTEX_SHADER.as_raw()
        | vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER.as_raw()
        | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER.as_raw()
        | vk::PipelineStageFlags::GEOMETRY_SHADER.as_raw()
        | vk::PipelineStageFlags::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags::COMPUTE_SHADER.as_raw(),
);

/// One operand of a summing comparison: a counter total, of which the CPU may know a part, or
/// the 64-bit word at a buffer range, which the GPU reads where the comparison is staged.
pub(crate) enum SumOperand {
    Total(PartialTotal),
    Word(super::super::BufferRange, WordWriters),
}
impl SumOperand {
    /// The values the operand stages.
    pub(super) fn values(&self) -> u64 {
        match self {
            Self::Total(total) => total.unread.map_or(0, SegmentRange::len),
            Self::Word(..) => 1,
        }
    }
    /// The segments the operand sums whose results the CPU has not read.
    pub(super) fn unread(&self) -> Option<SegmentRange> {
        match self {
            Self::Total(total) => total.unread,
            Self::Word(..) => None,
        }
    }
    /// The part of the operand the CPU knows.
    fn known(&self) -> u64 {
        match self {
            Self::Total(total) => total.known,
            Self::Word(..) => 0,
        }
    }
    /// The stages after a summing dispatch on `operands` that wait for it: the conditional
    /// scopes that read its predicate word and, where it reads words in place, their later
    /// writers.
    pub(crate) fn dispatch_followers(operands: &[Self; 2]) -> vk::PipelineStageFlags {
        let reads_words = operands
            .iter()
            .any(|operand| matches!(operand, Self::Word(range, _) if reads_in_place(range)));
        match reads_words {
            true => PREDICATE_READERS | WORD_WRITERS,
            false => PREDICATE_READERS,
        }
    }
    /// The device address of a word the summing dispatch reads in place, or zero for an
    /// operand whose values the stage copies into the scratch values.
    fn address(&self) -> Result<u64> {
        match self {
            Self::Word(range, _) if reads_in_place(range) => {
                range.buffer.range(range.offset, sums::VALUE_BYTES)?;
                range.buffer.require_ready()?;
                Ok(range.buffer.device_address()? + range.offset)
            }
            _ => Ok(0),
        }
    }
    /// Whether only parts before the open one write the operand: its segments ended in them,
    /// or the word's writers lie in earlier epochs, whose parts all precede the open one.
    pub(super) fn written_before_part(&self, segments: Option<&DriverSegments>) -> bool {
        match self {
            Self::Total(PartialTotal { unread: None, .. }) => true,
            Self::Total(PartialTotal {
                unread: Some(range),
                ..
            }) => segments.is_some_and(|segments| segments.ended_before_part(*range)),
            Self::Word(_, WordWriters::EarlierEpochs) => true,
            Self::Word(_, WordWriters::ThisEpoch) => false,
        }
    }
}
/// Whether the summing dispatch reads the word at `range` through its device address: its
/// buffer has one and the word is aligned to the dispatch's 32-bit loads. Words in buffers
/// without an address, such as sparse aliases, are copied.
fn reads_in_place(range: &super::super::BufferRange) -> bool {
    (range.buffer.staging_buffer().usage).contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        && range.offset.is_multiple_of(4)
}
/// The index of the predicate word of `counter`'s segment `segment`: one per slot.
fn predicate_word(counter: DriverCounter, segment: u64) -> u64 {
    (counter as u64) * SEGMENT_SLOTS + segment % SEGMENT_SLOTS
}

/// The counter segments and the conditional scope of the active rendering instance. A query
/// and a conditional scope that begin inside an instance end in it.
#[derive(Default)]
pub(crate) struct InstanceSegments {
    counters: [Option<InstanceCounter>; COUNTERS],
    /// The scope the next guest draw or clear records under.
    pub(crate) wanted: Option<ConditionPredicate>,
    open: Option<ConditionPredicate>,
}
#[derive(Clone, Copy)]
struct InstanceCounter {
    pool: vk::QueryPool,
    /// The segment after the last one this instance began.
    next: u64,
    open: bool,
}
impl InstanceSegments {
    /// # Safety
    ///
    /// `command` records inside this rendering instance.
    unsafe fn end_segment(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        counter: DriverCounter,
    ) {
        if let Some(segments) = &mut self.counters[counter as usize]
            && segments.open
        {
            // SAFETY: The query began in this instance on `command`.
            unsafe {
                device.raw.cmd_end_query(
                    command,
                    segments.pool,
                    ((segments.next - 1) % SEGMENT_SLOTS) as u32,
                );
            }
            segments.open = false;
        }
    }
    /// Opens the wanted conditional scope before a guest draw or clear, closing another.
    ///
    /// # Safety
    ///
    /// `command` records inside this rendering instance on `device`.
    pub(crate) unsafe fn select_condition(&mut self, device: &Device, command: vk::CommandBuffer) {
        if self.open == self.wanted {
            return;
        }
        // SAFETY: A scope that is open began in this instance, so it ends here and the wanted
        // one begins with none open; a barrier after the predicate word's write orders the read.
        unsafe {
            if self.open.take().is_some() {
                ConditionPredicate::end_scope(device, command);
            }
            if let Some(predicate) = self.wanted {
                predicate.begin_scope(device, command);
                self.open = Some(predicate);
            }
        }
    }
    /// Ends the open segments and conditional scope, inside the instance that began them.
    ///
    /// # Safety
    ///
    /// `command` records inside this rendering instance on `device`.
    pub(crate) unsafe fn end(&mut self, device: &Device, command: vk::CommandBuffer) {
        for counter in DriverCounter::ALL {
            // SAFETY: Forwarded from this function's contract.
            unsafe { self.end_segment(device, command, counter) };
            self.counters[counter as usize] = None;
        }
        if self.open.take().is_some() {
            // SAFETY: The scope began in this instance.
            unsafe { ConditionPredicate::end_scope(device, command) };
        }
    }
}
