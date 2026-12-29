//! The report pass: the GPU writes the ticks of the host driver's reports, and the totals of
//! its counter reports, into their buffers, in the recording that runs the reports.
//!
//! The pass copies the reports' timestamp queries and the counter segments the CPU has not
//! read into a scratch buffer, then one invocation per report converts its timestamp to the
//! producer's ticks and adds its segments to the part of its total the CPU knows. When host-driver
//! device addresses are available, each invocation writes directly to its report's destination
//! address; otherwise buffer copies move each report's bytes from the output region to its
//! destination.
//!
//! The scratch buffer holds 64-bit words. Input: a header (report count, the mask of a
//! timestamp's distance from the anchor, anchor timestamp, anchor ticks, anchor tick fraction,
//! scale), four words per report (its timestamp's index, its first segment's index and segment
//! count, the known part of its total, and its destination device address with bit 0 set for
//! counter reports or zero to stage through output), a ring of timestamps, of which a 32-bit
//! result fills the low half of its word, and the segments of each counter, [`RESULT_WORDS`]
//! words each with the segment's count in the first. Output: the total and the ticks of each
//! report that stages through output.
use super::{
    BufferRange, DescriptorBinding, DescriptorElement, Dispatch, DispatchCommand, DriverSegments,
    DriverTimestamps, NativeBuffer, ReportRecord, ShaderProgram,
    report_counters::{COUNTERS, CounterLedger, RESULT_WORDS, SEGMENT_SLOTS},
    timestamps::{FRACTION_BITS, RING_SLOTS},
};
use crate::{
    Device, Error, Result,
    compute::{
        BufferAccess, BufferDeclaration, BufferKind, ComputeCompiler, ComputeLayout,
        HostComputeSource, Priority, ShaderStatus,
    },
};
use ash::vk;
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::{self, StorageClass},
};
use std::sync::Arc;

const WORD_BYTES: u64 = 8;
const HEADER_WORDS: u64 = 8;
const ENTRY_WORDS: u64 = 4;
const TIMESTAMP_WORD: u64 = HEADER_WORDS + ENTRY_WORDS * RING_SLOTS;
const SEGMENT_WORD: u64 = TIMESTAMP_WORD + RING_SLOTS;
const INPUT_WORDS: u64 = SEGMENT_WORD + COUNTERS as u64 * SEGMENT_SLOTS * RESULT_WORDS;
/// The input region's size, rounded to a storage-buffer offset every device accepts.
const INPUT_BYTES: u64 = (INPUT_WORDS * WORD_BYTES).next_multiple_of(256);
/// The total and the ticks of each report.
const OUTPUT_WORDS_PER_REPORT: u64 = 2;
const OUTPUT_BYTES: u64 = OUTPUT_WORDS_PER_REPORT * WORD_BYTES * RING_SLOTS;
/// Payloads below this size record inline via `vkCmdUpdateBuffer`; larger payloads stage through
/// the persistent host-mapped staging ring to avoid per-command-buffer upload allocations.
pub(crate) const INLINE_UPDATE_LIMIT: usize = 1024;
/// The largest update one `vkCmdUpdateBuffer` takes.
const UPDATE_BYTES: usize = 65536;
const LOCAL_SIZE: u32 = 64;
/// Bytes of a report: its value or total, then its ticks.
const REPORT_BYTES: u64 = 16;
/// The low half of a 64-bit word.
const LOW_HALF: u64 = 0xffff_ffff;

/// A report of the pass being recorded.
struct Staged {
    record: ReportRecord,
    /// The report's position among the timestamps the pass copies.
    timestamp: u64,
    /// The part of a counter report's total the CPU knows.
    known: u64,
    /// A counter report's unread segments: the counter and the first and end segment.
    unread: Option<(usize, u64, u64)>,
}

/// The report pass's program, scratch buffer and the parts of the pass being recorded.
pub(crate) struct ReportPass {
    dispatch: Dispatch,
    scratch: Arc<NativeBuffer>,
    /// Whether the pass shader writes reports directly to 64-bit destination device addresses.
    direct_write: bool,
    /// Whether the pass being recorded includes any report staged through the output region.
    has_copied_reports: bool,
    /// The header and entries of the pass being recorded, as little-endian words.
    input: Vec<u8>,
    /// The reports of the pass being recorded, in entry order.
    reports: Vec<Staged>,
    /// The copies of one destination buffer.
    regions: Vec<vk::BufferCopy>,
}

impl ReportPass {
    #[cold]
    pub(crate) fn new(device: &Arc<Device>, compiler: &ComputeCompiler) -> Result<Self> {
        let direct_write = device.has_host_driver_device_addresses();
        let ticket = compiler
            .try_compile(source(direct_write), Priority::Demand)
            .map_err(|_| Error::Unsupported("report pass admission"))?;
        let program = match ticket.wait_shader() {
            ShaderStatus::Ready(shader) => ShaderProgram::from_compute_shader(shader),
            ShaderStatus::Failed(error) => return Err(Error::from(error)),
            _ => return Err(Error::Unsupported("report pass cancelled")),
        };
        let scratch = NativeBuffer::driver_predicate(device.clone(), INPUT_BYTES + OUTPUT_BYTES)?;
        let descriptors = [(0, INPUT_BYTES), (INPUT_BYTES, OUTPUT_BYTES)]
            .into_iter()
            .zip(0..)
            .map(|((offset, size), binding)| {
                Ok(DescriptorBinding {
                    set: 0,
                    binding,
                    elements: vec![DescriptorElement::Buffer(BufferRange::new(
                        scratch.clone(),
                        offset,
                        size,
                    )?)],
                })
            })
            .collect::<Result<Vec<_>>>()?
            .into();
        Ok(Self {
            dispatch: Dispatch {
                program,
                descriptors,
                push_constants: Vec::new(),
                command: DispatchCommand::Direct { groups: [1, 1, 1] },
            },
            scratch,
            direct_write,
            has_copied_reports: false,
            input: Vec::with_capacity(
                ((HEADER_WORDS + ENTRY_WORDS * RING_SLOTS) * WORD_BYTES) as usize,
            ),
            reports: Vec::with_capacity(RING_SLOTS as usize),
            regions: Vec::new(),
        })
    }
    fn scratch(&self) -> vk::Buffer {
        self.scratch.staging_buffer().handle
    }

    /// Takes the reports not yet in a pass and writes the pass's header and entries; returns
    /// per counter the first and end of the unread segments the pass reads.
    fn collect(
        &mut self,
        timestamps: &mut DriverTimestamps,
        counters: Option<(&DriverSegments, &mut CounterLedger)>,
        part_ran: &impl Fn(u64) -> bool,
    ) -> Result<[(u64, u64); COUNTERS]> {
        let clock = timestamps.clock()?;
        let first_report = timestamps.pending().start;
        self.reports.clear();
        let reports = &mut self.reports;
        timestamps.take_pass(|report, record| {
            reports.push(Staged {
                timestamp: report - first_report,
                known: 0,
                unread: None,
                record,
            });
        });
        // Fold completed earlier-part segments on the CPU only when a report's unread span reaches
        // the ledger threshold; shorter spans stay in their un-reset query slots for the GPU copy
        // and sum pass without per-query CPU reads.
        let counters = match counters {
            Some((segments, ledger)) => {
                segments.read_if_needed(
                    ledger,
                    self.reports
                        .iter()
                        .filter_map(|staged| staged.record.counter),
                    part_ran,
                )?;
                Some((segments, &*ledger))
            }
            None => None,
        };
        // Per counter, the first and end of the unread segments the pass reads.
        let mut spans = [(u64::MAX, 0u64); COUNTERS];
        for staged in &mut self.reports {
            if let Some(counter) = staged.record.counter {
                let partial = counters
                    .ok_or(Error::Unsupported("counter report without segments"))
                    .and_then(|(segments, ledger)| segments.partial(ledger, counter))?;
                staged.known = partial.known;
                staged.unread = partial.unread.map(|range| {
                    let index = range.counter as usize;
                    spans[index].0 = spans[index].0.min(range.first);
                    spans[index].1 = spans[index].1.max(range.end);
                    (index, range.first, range.end)
                });
            }
        }
        self.input.clear();
        push_words(
            &mut self.input,
            [
                self.reports.len() as u64,
                clock.distance_mask(),
                clock.anchor_gpu,
                (clock.anchor_ticks >> FRACTION_BITS) as u64,
                clock.anchor_ticks as u64 & LOW_HALF,
                clock.scale,
                0,
                0,
            ],
        );
        self.has_copied_reports = false;
        for staged in &self.reports {
            let segments = match staged.unread {
                Some((counter, first, end)) => {
                    let start = counter as u64 * SEGMENT_SLOTS + (first - spans[counter].0);
                    start | (end - first) << 32
                }
                None => 0,
            };
            let dst_word = if self.direct_write && staged.record.device_address != 0 {
                debug_assert_eq!(staged.record.device_address & 3, 0);
                staged.record.device_address | u64::from(staged.record.counter.is_some())
            } else {
                self.has_copied_reports = true;
                0
            };
            push_words(
                &mut self.input,
                [staged.timestamp, segments, staged.known, dst_word],
            );
        }
        Ok(spans)
    }

    /// Stages the reports not yet in a pass: their entries, their timestamps and the unread
    /// segments of the counter reports among them. Returns the dispatch, or none without
    /// reports.
    ///
    /// # Safety
    ///
    /// `command` records outside rendering, after every rendering instance that holds a
    /// segment of the reports ended.
    pub(crate) unsafe fn stage(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        timestamps: &mut DriverTimestamps,
        counters: Option<(&DriverSegments, &mut CounterLedger)>,
        part_ran: &impl Fn(u64) -> bool,
        stage_bytes: &mut impl FnMut(&[u8]) -> Result<(vk::Buffer, u64)>,
    ) -> Result<Option<&Dispatch>> {
        let pending = timestamps.pending();
        if pending.is_empty() {
            return Ok(None);
        }
        let segments = counters.as_ref().map(|(segments, _)| *segments);
        let spans = self.collect(timestamps, counters, part_ran)?;
        let count = self.reports.len() as u64;
        let scratch = self.scratch();
        let (dst_stage, dst_access) = if self.direct_write {
            (
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::SHADER_WRITE,
            )
        } else {
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            )
        };
        // SAFETY: Outside rendering. Earlier passes wrote the scratch words this pass
        // overwrites, and read them in their dispatches and copies; earlier commands accessed
        // the destinations that the dispatch or `write` updates, with only this pass's commands
        // between. The barrier is global for the reason `write` gives.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(dst_access)],
                &[],
                &[],
            );
        }
        if self.input.len() < INLINE_UPDATE_LIMIT {
            for (index, chunk) in self.input.chunks(UPDATE_BYTES).enumerate() {
                // SAFETY: The input region holds the header and a ring of entries; each chunk is
                // a multiple of four bytes within it.
                unsafe {
                    device.raw.cmd_update_buffer(
                        command,
                        scratch,
                        (index * UPDATE_BYTES) as u64,
                        chunk,
                    );
                }
            }
        } else {
            let (source, src_offset) = stage_bytes(&self.input)?;
            let region = vk::BufferCopy::default()
                .src_offset(src_offset)
                .dst_offset(0)
                .size(self.input.len() as u64);
            // SAFETY: Outside rendering; `stage_bytes` keeps the staging chunk until the part
            // completes, and `self.input` fits within the input region of `scratch`.
            unsafe {
                device
                    .raw
                    .cmd_copy_buffer(command, source, scratch, &[region])
            };
        }
        if let Some(pool) = timestamps.pool() {
            // SAFETY: The reports' slots were written in queue order before this command;
            // WAIT orders the copy after their results.
            unsafe {
                copy_ring(
                    device,
                    command,
                    pool,
                    pending,
                    RING_SLOTS,
                    scratch,
                    TIMESTAMP_WORD,
                    1,
                    timestamps.result_width() | vk::QueryResultFlags::WAIT,
                )
            };
        }
        if let Some(segments) = segments {
            for (counter, &(first, end)) in spans.iter().enumerate() {
                if first < end {
                    let pool = segments.shared().pool(super::DriverCounter::ALL[counter]);
                    let word = SEGMENT_WORD + counter as u64 * SEGMENT_SLOTS * RESULT_WORDS;
                    // SAFETY: The segments ended in rendering instances that ended, and their
                    // slots hold them until the CPU reads them; WAIT orders the copy after
                    // their results.
                    unsafe {
                        copy_ring(
                            device,
                            command,
                            pool,
                            first..end,
                            SEGMENT_SLOTS,
                            scratch,
                            word,
                            RESULT_WORDS,
                            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                        )
                    };
                }
            }
        }
        // SAFETY: Outside rendering; the dispatch reads the words written above.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[whole_buffer(
                    scratch,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                )],
                &[],
            );
        }
        self.dispatch.command = DispatchCommand::Direct {
            groups: [count.div_ceil(u64::from(LOCAL_SIZE)) as u32, 1, 1],
        };
        Ok(Some(&self.dispatch))
    }

    /// Completes the staged reports' writes after the dispatch and orders them before every
    /// later access of the destinations; the barrier of [`Self::stage`] orders the earlier ones.
    /// Reports written directly through device addresses need only the final barrier; reports
    /// staged through the output buffer are copied to their destinations first.
    ///
    /// The barriers around the destinations are global: a destination in imported guest memory
    /// is also reached through the other import windows over its pages, which a buffer barrier
    /// does not cover.
    ///
    /// # Safety
    ///
    /// `command` records outside rendering, after the dispatch of [`Self::stage`], and the
    /// staged reports' buffers live until it completed.
    pub(crate) unsafe fn write(&mut self, device: &Device, command: vk::CommandBuffer) {
        if !self.has_copied_reports {
            // SAFETY: Outside rendering; every report in this pass was written directly by the
            // compute dispatch through its device address.
            unsafe {
                device.raw.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        )],
                    &[],
                    &[],
                );
            }
            self.reports.clear();
            return;
        }
        let scratch = self.scratch();
        // SAFETY: Outside rendering; the copies read the dispatch's output.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[whole_buffer(
                    scratch,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )],
                &[],
            );
        }
        let mut index = 0;
        while index < self.reports.len() {
            if self.direct_write && self.reports[index].record.device_address != 0 {
                index += 1;
                continue;
            }
            let buffer = self.reports[index].record.buffer;
            self.regions.clear();
            while let Some(staged) = self.reports.get(index)
                && (!self.direct_write || staged.record.device_address == 0)
                && staged.record.buffer == buffer
            {
                let (offset, size) = staged.record.published();
                let output = INPUT_BYTES
                    + index as u64 * OUTPUT_WORDS_PER_REPORT * WORD_BYTES
                    + (REPORT_BYTES - size);
                if let Some(prev) = self.regions.last_mut()
                    && prev.src_offset + prev.size == output
                    && prev.dst_offset + prev.size == offset
                {
                    prev.size += size;
                } else {
                    self.regions.push(
                        vk::BufferCopy::default()
                            .src_offset(output)
                            .dst_offset(offset)
                            .size(size),
                    );
                }
                index += 1;
            }
            // SAFETY: The destinations are report ranges, which no two reports of a pass share,
            // of a transfer-destination buffer that lives until `command` completed (this
            // function's contract); the sources lie in the output region.
            unsafe {
                device
                    .raw
                    .cmd_copy_buffer(command, scratch, buffer, &self.regions);
            }
        }
        let (src_stage, src_access) = if self.direct_write {
            (
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            )
        } else {
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        };
        // SAFETY: Outside rendering.
        unsafe {
            device.raw.cmd_pipeline_barrier(
                command,
                src_stage,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)],
                &[],
                &[],
            );
        }
        self.reports.clear();
        self.has_copied_reports = false;
    }
}

/// A barrier over all of `buffer` from accesses `source` to accesses `destination`.
fn whole_buffer(
    buffer: vk::Buffer,
    source: vk::AccessFlags,
    destination: vk::AccessFlags,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier::default()
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE)
        .src_access_mask(source)
        .dst_access_mask(destination)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
}

fn push_words<const N: usize>(bytes: &mut Vec<u8>, words: [u64; N]) {
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
}

/// Copies the results of queries `queries` of a ring of `slots`, with `flags`, into scratch
/// words from `word` on, `stride_words` words per query.
///
/// # Safety
///
/// `command` records outside rendering; the queries ended in queue order before it.
#[expect(
    clippy::too_many_arguments,
    reason = "maps directly to the parameters of vkCmdCopyQueryPoolResults over a ring range"
)]
unsafe fn copy_ring(
    device: &Device,
    command: vk::CommandBuffer,
    pool: vk::QueryPool,
    queries: std::ops::Range<u64>,
    slots: u64,
    scratch: vk::Buffer,
    word: u64,
    stride_words: u64,
    flags: vk::QueryResultFlags,
) {
    let mut query = queries.start;
    while query < queries.end {
        let slot = query % slots;
        let count = (queries.end - query).min(slots - slot);
        // SAFETY: Forwarded from this function's contract; the scratch input region holds a
        // ring of `stride_words` words per query from `word` on.
        unsafe {
            device.raw.cmd_copy_query_pool_results(
                command,
                pool,
                slot as u32,
                count as u32,
                scratch,
                (word + (query - queries.start) * stride_words) * WORD_BYTES,
                stride_words * WORD_BYTES,
                flags,
            );
        }
        query += count;
    }
}

/// Types and constants for direct 64-bit physical-storage-buffer writes.
#[derive(Clone, Copy)]
struct DirectTypes {
    uvec2: u32,
    bda_pair_ptr: u32,
    long_eight: u32,
    long_addr_mask: u32,
}

/// The types, buffers and constants of the pass's module.
struct Module {
    uint: u32,
    ulong: u32,
    boolean: u32,
    zero: u32,
    one: u32,
    word_pointer: u32,
    input: u32,
    output: u32,
    invocation: u32,
    long_zero: u32,
    long_one: u32,
    long_half_shift: u32,
    long_low_half: u32,
    direct: Option<DirectTypes>,
}
impl Module {
    fn declare(b: &mut Builder, direct_write: bool) -> Self {
        let uint = b.type_int(32, 0);
        let ulong = b.type_int(64, 0);
        let boolean = b.type_bool();
        let uvec3 = b.type_vector(uint, 3);
        let array = b.type_runtime_array(ulong);
        b.decorate(
            array,
            spirv::Decoration::ArrayStride,
            [Operand::LiteralBit32(WORD_BYTES as u32)],
        );
        let block = b.type_struct([array]);
        b.decorate(block, spirv::Decoration::Block, []);
        b.member_decorate(
            block,
            0,
            spirv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        let block_pointer = b.type_pointer(None, StorageClass::StorageBuffer, block);
        let word_pointer = b.type_pointer(None, StorageClass::StorageBuffer, ulong);
        let invocation_pointer = b.type_pointer(None, StorageClass::Input, uvec3);
        let [input, output] = [0, 1].map(|binding| {
            let buffer = b.variable(block_pointer, None, StorageClass::StorageBuffer, None);
            b.decorate(
                buffer,
                spirv::Decoration::DescriptorSet,
                [Operand::LiteralBit32(0)],
            );
            b.decorate(
                buffer,
                spirv::Decoration::Binding,
                [Operand::LiteralBit32(binding)],
            );
            buffer
        });
        let invocation = b.variable(invocation_pointer, None, StorageClass::Input, None);
        b.decorate(
            invocation,
            spirv::Decoration::BuiltIn,
            [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
        );
        let [zero, one] = [0, 1].map(|value| b.constant_bit32(uint, value));
        let [long_zero, long_one, long_half_shift, long_low_half] =
            [0, 1, 32, LOW_HALF].map(|value| b.constant_bit64(ulong, value));
        let direct = direct_write.then(|| {
            let uvec2 = b.type_vector(uint, 2);
            let bda_pair_ptr = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uvec2);
            let long_eight = b.constant_bit64(ulong, WORD_BYTES);
            let long_addr_mask = b.constant_bit64(ulong, !1u64);
            DirectTypes {
                uvec2,
                bda_pair_ptr,
                long_eight,
                long_addr_mask,
            }
        });
        Self {
            uint,
            ulong,
            boolean,
            zero,
            one,
            word_pointer,
            input,
            output,
            invocation,
            long_zero,
            long_one,
            long_half_shift,
            long_low_half,
            direct,
        }
    }
    fn store_direct(&self, b: &mut Builder, address: u32, value: u32) {
        let direct = self.direct.expect("direct write types");
        let pair = b.bitcast(direct.uvec2, None, value).unwrap();
        let pointer = b
            .convert_u_to_ptr(direct.bda_pair_ptr, None, address)
            .unwrap();
        b.store(
            pointer,
            pair,
            Some(spirv::MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(4)],
        )
        .unwrap();
    }
    fn constant(&self, b: &mut Builder, value: u64) -> u32 {
        b.constant_bit32(self.uint, value as u32)
    }
    fn load(&self, b: &mut Builder, index: u32) -> u32 {
        let pointer = b
            .access_chain(self.word_pointer, None, self.input, [self.zero, index])
            .unwrap();
        b.load(self.ulong, None, pointer, None, []).unwrap()
    }
    fn load_at(&self, b: &mut Builder, word: u64) -> u32 {
        let index = self.constant(b, word);
        self.load(b, index)
    }
    fn store(&self, b: &mut Builder, index: u32, value: u32) {
        let pointer = b
            .access_chain(self.word_pointer, None, self.output, [self.zero, index])
            .unwrap();
        b.store(pointer, value, None, []).unwrap();
    }
    fn store_output_words(&self, b: &mut Builder, report: u32, total: u32, ticks: u32) {
        let output_at = b.i_add(self.uint, None, report, report).unwrap();
        self.store(b, output_at, total);
        let ticks_at = b.i_add(self.uint, None, output_at, self.one).unwrap();
        self.store(b, ticks_at, ticks);
    }
    fn high_and_low(&self, b: &mut Builder, value: u32) -> (u32, u32) {
        let high = b
            .shift_right_logical(self.ulong, None, value, self.long_half_shift)
            .unwrap();
        let low = b
            .bitwise_and(self.ulong, None, value, self.long_low_half)
            .unwrap();
        (high, low)
    }

    /// Computes the known part of the total in the entry's third word plus the entry's segments
    /// and stores it in `total_variable`.
    fn compute_total(&self, b: &mut Builder, entry: u32, total_variable: u32, index_variable: u32) {
        let (uint, ulong, one) = (self.uint, self.ulong, self.one);
        let segments_at = b.i_add(uint, None, entry, one).unwrap();
        let segments = self.load(b, segments_at);
        let (length, first) = self.high_and_low(b, segments);
        let first = b.u_convert(uint, None, first).unwrap();
        let length = b.u_convert(uint, None, length).unwrap();
        let known_at = b.i_add(uint, None, segments_at, one).unwrap();
        let known = self.load(b, known_at);
        b.store(total_variable, known, None, []).unwrap();
        b.store(index_variable, self.zero, None, []).unwrap();
        let [header, body, continuing, end] = [b.id(), b.id(), b.id(), b.id()];
        b.branch(header).unwrap();

        b.begin_block(Some(header)).unwrap();
        let index = b.load(uint, None, index_variable, None, []).unwrap();
        let more = b.u_less_than(self.boolean, None, index, length).unwrap();
        b.loop_merge(end, continuing, spirv::LoopControl::NONE, [])
            .unwrap();
        b.branch_conditional(more, body, end, []).unwrap();

        b.begin_block(Some(body)).unwrap();
        let segment = b.i_add(uint, None, first, index).unwrap();
        let result_words = self.constant(b, RESULT_WORDS);
        let segment_at = b.i_mul(uint, None, segment, result_words).unwrap();
        let segment_word = self.constant(b, SEGMENT_WORD);
        let segment_at = b.i_add(uint, None, segment_at, segment_word).unwrap();
        let segment = self.load(b, segment_at);
        let total = b.load(ulong, None, total_variable, None, []).unwrap();
        let total = b.i_add(ulong, None, total, segment).unwrap();
        b.store(total_variable, total, None, []).unwrap();
        b.branch(continuing).unwrap();

        b.begin_block(Some(continuing)).unwrap();
        let next = b.i_add(uint, None, index, one).unwrap();
        b.store(index_variable, next, None, []).unwrap();
        b.branch(header).unwrap();

        b.begin_block(Some(end)).unwrap();
    }

    /// The producer's ticks at GPU timestamp `timestamp`: the anchor's ticks plus the distance
    /// from the anchor's timestamp times the scale, a 32.32 product formed from 32-bit halves
    /// so that no partial product overflows. Timestamps before the anchor, within the
    /// calibration's uncertainty, take its ticks.
    fn ticks(&self, b: &mut Builder, timestamp: u32) -> u32 {
        let ulong = self.ulong;
        let [mask, anchor_gpu, anchor_int, anchor_fraction, scale] =
            [1, 2, 3, 4, 5].map(|word| self.load_at(b, word));
        let distance = b.i_sub(ulong, None, timestamp, anchor_gpu).unwrap();
        let distance = b.bitwise_and(ulong, None, distance, mask).unwrap();
        let half = b
            .shift_right_logical(ulong, None, mask, self.long_one)
            .unwrap();
        let before = b
            .u_greater_than(self.boolean, None, distance, half)
            .unwrap();
        let distance = b
            .select(ulong, None, before, self.long_zero, distance)
            .unwrap();
        let (distance_high, distance_low) = self.high_and_low(b, distance);
        let (scale_high, scale_low) = self.high_and_low(b, scale);
        let high_high = b.i_mul(ulong, None, distance_high, scale_high).unwrap();
        let high_high = b
            .shift_left_logical(ulong, None, high_high, self.long_half_shift)
            .unwrap();
        let high_low = b.i_mul(ulong, None, distance_high, scale_low).unwrap();
        let low_high = b.i_mul(ulong, None, distance_low, scale_high).unwrap();
        let low_low = b.i_mul(ulong, None, distance_low, scale_low).unwrap();
        let low_low = b.i_add(ulong, None, low_low, anchor_fraction).unwrap();
        let low_low = b
            .shift_right_logical(ulong, None, low_low, self.long_half_shift)
            .unwrap();
        [high_high, high_low, low_high, low_low]
            .into_iter()
            .fold(anchor_int, |sum, part| {
                b.i_add(ulong, None, sum, part).unwrap()
            })
    }

    /// Emits the conditional total sum and either direct device-address stores or output-buffer
    /// stores for a report entry when physical storage buffer addresses are enabled.
    fn emit_direct_or_copy_stores(
        &self,
        b: &mut Builder,
        direct: DirectTypes,
        (report, entry, ticks): (u32, u32, u32),
        (total_variable, index_variable): (u32, u32),
    ) {
        let (uint, ulong) = (self.uint, self.ulong);
        let three = self.constant(b, 3);
        let dst_at = b.i_add(uint, None, entry, three).unwrap();
        let dst_word = self.load(b, dst_at);
        let is_direct = b
            .i_not_equal(self.boolean, None, dst_word, self.long_zero)
            .unwrap();
        let dst_flag = b.bitwise_and(ulong, None, dst_word, self.long_one).unwrap();
        let write_total = b
            .i_not_equal(self.boolean, None, dst_flag, self.long_zero)
            .unwrap();
        let is_copy = b.logical_not(self.boolean, None, is_direct).unwrap();
        let need_total = b
            .logical_or(self.boolean, None, is_copy, write_total)
            .unwrap();
        let [sum_block, after_sum] = [b.id(), b.id()];
        b.selection_merge(after_sum, spirv::SelectionControl::NONE)
            .unwrap();
        b.branch_conditional(need_total, sum_block, after_sum, [])
            .unwrap();

        b.begin_block(Some(sum_block)).unwrap();
        self.compute_total(b, entry, total_variable, index_variable);
        b.branch(after_sum).unwrap();

        b.begin_block(Some(after_sum)).unwrap();
        let [direct_block, copy_block, store_merge] = [b.id(), b.id(), b.id()];
        b.selection_merge(store_merge, spirv::SelectionControl::NONE)
            .unwrap();
        b.branch_conditional(is_direct, direct_block, copy_block, [])
            .unwrap();

        b.begin_block(Some(direct_block)).unwrap();
        let dst_addr = b
            .bitwise_and(ulong, None, dst_word, direct.long_addr_mask)
            .unwrap();
        let [total_block, after_total] = [b.id(), b.id()];
        b.selection_merge(after_total, spirv::SelectionControl::NONE)
            .unwrap();
        b.branch_conditional(write_total, total_block, after_total, [])
            .unwrap();

        b.begin_block(Some(total_block)).unwrap();
        let total = b.load(ulong, None, total_variable, None, []).unwrap();
        self.store_direct(b, dst_addr, total);
        b.branch(after_total).unwrap();

        b.begin_block(Some(after_total)).unwrap();
        let ticks_addr = b.i_add(ulong, None, dst_addr, direct.long_eight).unwrap();
        self.store_direct(b, ticks_addr, ticks);
        b.branch(store_merge).unwrap();

        b.begin_block(Some(copy_block)).unwrap();
        let total = b.load(ulong, None, total_variable, None, []).unwrap();
        self.store_output_words(b, report, total, ticks);
        b.branch(store_merge).unwrap();

        b.begin_block(Some(store_merge)).unwrap();
    }
}

/// One invocation per report: below the header's report count, it writes the report's total
/// (when applicable) and ticks either directly to its 64-bit destination device address or to
/// its two output words.
fn source(direct_write: bool) -> HostComputeSource {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::Int64);
    if direct_write {
        b.capability(spirv::Capability::PhysicalStorageBufferAddresses);
        b.extension("SPV_KHR_physical_storage_buffer");
        b.memory_model(
            spirv::AddressingModel::PhysicalStorageBuffer64,
            spirv::MemoryModel::GLSL450,
        );
    } else {
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    }
    let module = Module::declare(&mut b, direct_write);
    let (uint, ulong) = (module.uint, module.ulong);
    let local_word = b.type_pointer(None, StorageClass::Function, ulong);
    let local_index = b.type_pointer(None, StorageClass::Function, uint);
    let uvec3 = b.type_vector(uint, 3);
    let void = b.type_void();
    let function_type = b.type_function(void, []);
    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, function_type)
        .unwrap();
    b.begin_block(None).unwrap();
    let total_variable = b.variable(local_word, None, StorageClass::Function, None);
    let index_variable = b.variable(local_index, None, StorageClass::Function, None);
    let id = b.load(uvec3, None, module.invocation, None, []).unwrap();
    let report = b.composite_extract(uint, None, id, [0]).unwrap();
    let count = module.load(&mut b, module.zero);
    let report_long = b.u_convert(ulong, None, report).unwrap();
    let inside = b
        .u_less_than(module.boolean, None, report_long, count)
        .unwrap();
    let [body, merge] = [b.id(), b.id()];
    b.selection_merge(merge, spirv::SelectionControl::NONE)
        .unwrap();
    b.branch_conditional(inside, body, merge, []).unwrap();

    b.begin_block(Some(body)).unwrap();
    let [entry_words, header_words, timestamp_word] =
        [ENTRY_WORDS, HEADER_WORDS, TIMESTAMP_WORD].map(|value| module.constant(&mut b, value));
    let entry = b.i_mul(uint, None, report, entry_words).unwrap();
    let entry = b.i_add(uint, None, entry, header_words).unwrap();
    let timestamp_index = module.load(&mut b, entry);
    let timestamp_index = b.u_convert(uint, None, timestamp_index).unwrap();
    let timestamp_at = b
        .i_add(uint, None, timestamp_index, timestamp_word)
        .unwrap();
    let timestamp = module.load(&mut b, timestamp_at);
    let ticks = module.ticks(&mut b, timestamp);
    if let Some(direct) = module.direct {
        module.emit_direct_or_copy_stores(
            &mut b,
            direct,
            (report, entry, ticks),
            (total_variable, index_variable),
        );
    } else {
        module.compute_total(&mut b, entry, total_variable, index_variable);
        let total = b.load(ulong, None, total_variable, None, []).unwrap();
        module.store_output_words(&mut b, report, total, ticks);
    }
    b.branch(merge).unwrap();

    b.begin_block(Some(merge)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        main,
        "main",
        [module.invocation],
    );
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [LOCAL_SIZE, 1, 1]);
    // SAFETY: The module uses 64-bit integer arithmetic, these two storage bindings, and (when
    // `direct_write` is true) 64-bit device addresses enabled by `has_host_driver_device_addresses`.
    // Invocations at or past the header's report count do nothing; the others read their entry, a
    // timestamp within the ring and segments within their counter's region, all staged within the
    // input region, and write either to the report's live, 4-byte-aligned destination address or
    // to their two output words within the output region.
    unsafe {
        HostComputeSource::new(
            b.module().assemble().into_boxed_slice(),
            [LOCAL_SIZE, 1, 1],
            layout(),
        )
    }
    .expect("fixed report pass module")
}

fn layout() -> ComputeLayout {
    ComputeLayout::new(vec![
        BufferDeclaration {
            set: 0,
            binding: 0,
            kind: BufferKind::Storage,
            access: BufferAccess::Read,
            min_size: INPUT_BYTES,
        },
        BufferDeclaration {
            set: 0,
            binding: 1,
            kind: BufferKind::Storage,
            access: BufferAccess::ReadWrite,
            min_size: OUTPUT_BYTES,
        },
    ])
    .expect("fixed report pass layout")
}
