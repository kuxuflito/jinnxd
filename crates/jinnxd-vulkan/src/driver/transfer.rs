//! Buffer transfers in command order: writes of the driver's data, fills and copies. A run of
//! transfers starts with a barrier from the commands before it; a transfer that reads bytes the
//! run wrote or writes bytes the run wrote or read, and the first command after the run that may
//! read them, wait for the run with another. Uploads from buffers into images join a run the same
//! way: one waits for the run when it writes an image subresource an earlier upload of the run
//! wrote or reads bytes the run wrote. Image memory never holds buffer bytes. Dispatches extend a
//! run: they may write any byte.
//! The barriers that wait for a run name only its writers' stages and accesses, and those before
//! transfers name only the transfer stage, so RADV skips the command-fetch wait for them.
use super::{
    BufferIndex, DriverRange, DriverRecorder, LoadOrder, Recorder, StagedBytes, TargetSet,
    TransferBytes,
    images::{Followers, TransferTarget},
    sparse,
};
use crate::{
    Error, Result,
    graphics::{self, BufferRange, ImageView},
};
use ash::vk;
use smallvec::SmallVec;
use std::sync::Arc;

/// The largest payload `vkCmdUpdateBuffer` records inline.
const INLINE_WRITE_BYTES: usize = 65536;
/// The copies `begin_copies` orders without allocating: one per mesh count slot.
const COPIES_IN_PLACE: usize = super::mesh_counts::SLOTS;

/// Whether `vkCmdUpdateBuffer` writes `bytes` bytes at `offset`.
pub(super) fn inline_write(offset: u64, bytes: usize) -> bool {
    offset.is_multiple_of(4) && bytes.is_multiple_of(4) && bytes <= INLINE_WRITE_BYTES
}

/// Bytes `start..end` of a buffer.
#[derive(Clone, Copy)]
pub(super) struct Span {
    buffer: BufferIndex,
    start: u64,
    end: u64,
    /// What memory the buffer holds, which decides what other buffers it shares bytes with.
    memory: SpanMemory,
}

/// The memory of a transfer's buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SpanMemory {
    /// Memory of its own: staging and driver data.
    Own,
    /// Pool memory that sparse buffers can show too: imported guest pages, or a resident
    /// chunk's sparse pool allocation, which address segment units show.
    Pool,
    /// Sparsely bound memory, which an address segment and a resident chunk can both show.
    Sparse,
    /// An address segment of the virtual pool window, whose units can show one physical page
    /// at several offsets.
    VirtualSegment,
}
/// The buffer ranges the transfers and dispatches since the last barrier wrote and read, and the
/// images its uploads wrote. A written span of every byte also stands for any image access.
///
/// It also tracks attachment writes against later texture reads. Draws name their textures
/// through heap indices the recorder does not see, so any draw may sample a target that was
/// written and is bound no longer: once the targets change, the next rendering instance begins
/// behind a barrier from those writes. A draw that samples a bound target says so
/// (`Recorder::set_target_reads`), and its instance begins behind the same barrier when the
/// target was written and the draw does not write it.
#[derive(Default)]
pub(super) struct Run {
    written: Vec<Span>,
    read: Vec<Span>,
    /// The destinations of the run's uploads.
    uploaded: Vec<Arc<ImageView>>,
    /// The kind of the commands that wrote `written`.
    writers: Writers,
    /// No command other than a dispatch follows the last barrier: a dispatch recorded here
    /// waits for every command of another kind before it.
    dispatch_ordered: bool,
    /// Non-transfer, non-dispatch commands (such as graphics draws, clears, or report passes)
    /// may have run since the last barrier to `COMPUTE_SHADER`.
    graphics_pending: bool,
    /// No GPU work has been recorded since the last global barrier to `ALL_COMMANDS`.
    full_barrier_current: bool,
    /// The bound targets written since the last barrier that orders attachment writes.
    targets_written: TargetSet,
    /// The next rendering instance begins behind a barrier from attachment writes.
    target_writes_precede: bool,
}
impl Run {
    /// Empties the run at a barrier from its `sources` or from every command. Either orders the
    /// attachment writes before it: a rendering instance takes the run's writes when it begins,
    /// so a run that follows one is empty and its `sources` name every command.
    pub(super) fn clear(&mut self) {
        self.clear_accesses();
        self.attachment_writes_ordered();
    }
    fn clear_accesses(&mut self) {
        self.written.clear();
        self.read.clear();
        self.uploaded.clear();
        self.dispatch_ordered = false;
        self.full_barrier_current = false;
    }
    /// After a barrier from the graphics stages' writes to every graphics stage.
    pub(super) fn attachment_writes_ordered(&mut self) {
        self.targets_written = TargetSet::default();
        self.target_writes_precede = false;
    }
    /// A draw or clear wrote the bound targets `targets`.
    pub(super) fn targets_written(&mut self, targets: TargetSet) {
        self.targets_written.insert(targets);
        self.full_barrier_current = false;
    }
    /// Whether one of the bound targets `targets` was written since the last barrier that
    /// orders attachment writes.
    pub(super) fn wrote_targets(&self, targets: TargetSet) -> bool {
        self.targets_written.intersects(targets)
    }
    /// The targets of the following draws change, or a draw reads a written target: later
    /// draws may read what was written, so the next rendering instance begins behind a barrier
    /// from attachment writes.
    pub(super) fn order_target_writes(&mut self) {
        self.target_writes_precede |= !std::mem::take(&mut self.targets_written).is_empty();
    }
    /// Takes whether the rendering instance that begins here follows attachment writes that
    /// later draws may read.
    fn take_target_writes_precede(&mut self) -> bool {
        std::mem::take(&mut self.target_writes_precede)
    }
    /// Whether a command of the run wrote bytes or texels.
    fn wrote(&self) -> bool {
        !self.written.is_empty() || !self.uploaded.is_empty()
    }
    /// Right after a full barrier, and at a part's start, which follows the end barrier of the
    /// part before it.
    pub(super) fn barrier_recorded(&mut self) {
        self.clear();
        self.dispatch_ordered = true;
        self.graphics_pending = false;
        self.full_barrier_current = true;
    }
    /// Whether a full global barrier is current with no GPU work recorded after it.
    pub(super) fn is_full_barrier_current(&self) -> bool {
        self.full_barrier_current
    }
    /// After opening rendering or running a non-transfer/non-dispatch GPU command.
    pub(super) fn graphics_recorded(&mut self) {
        self.dispatch_ordered = false;
        self.graphics_pending = true;
        self.full_barrier_current = false;
    }
    /// After an image transfer or helper, which may have written any byte.
    pub(super) fn wrote_everything(&mut self) {
        self.wrote_everything_by(Writers::Any);
        self.graphics_pending = true;
    }
    /// After transfers that may have written any byte.
    pub(super) fn transfers_wrote_everything(&mut self) {
        self.wrote_everything_by(Writers::Transfers);
    }
    fn wrote_everything_by(&mut self, writers: Writers) {
        self.clear();
        self.written.push(Span::ALL);
        self.writers = writers;
    }
    /// After a dispatch, which may have written any byte.
    pub(super) fn dispatched(&mut self) {
        self.wrote_everything_by(Writers::Dispatches);
        self.dispatch_ordered = true;
        self.graphics_pending = false;
    }
    /// The stages and accesses a barrier waits for before starting a dispatch. When no graphics
    /// work ran since the last full barrier or dispatch (e.g. `dispatch -> transfer -> dispatch`),
    /// only the current transfer/dispatch run's writes need to be awaited instead of `ALL_COMMANDS`.
    pub(super) fn dispatch_sources(&self) -> (vk::PipelineStageFlags, vk::AccessFlags) {
        if !self.graphics_pending && self.wrote() {
            self.sources()
        } else {
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
            )
        }
    }
    /// Takes the run's writer stages and accesses when the run recorded any writes, clearing it.
    pub(super) fn take_writes(&mut self) -> Option<(vk::PipelineStageFlags, vk::AccessFlags)> {
        let written = self.wrote();
        let sources = self.sources();
        self.clear_accesses();
        written.then_some(sources)
    }
    /// The stages and accesses a barrier waits for to order the run's writes, or every
    /// earlier command's before the run has begun.
    fn sources(&self) -> (vk::PipelineStageFlags, vk::AccessFlags) {
        if !self.wrote() {
            return (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
            );
        }
        match self.writers {
            Writers::Transfers => (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
            Writers::Dispatches => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
            ),
            Writers::Any => (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
            ),
        }
    }
    /// Whether a dispatch recorded here waits for every command of another kind before it.
    pub(super) fn orders_dispatch(&self) -> bool {
        self.dispatch_ordered
    }
    /// Whether a transfer reading `source` and writing `write` follows the run's transfers
    /// without a barrier: the run has begun and none of its accesses conflicts with these.
    fn orders(&self, source: Option<Span>, write: Span) -> bool {
        let touches = |spans: &[Span], span: Span| spans.iter().any(|&other| other.overlaps(span));
        self.wrote()
            && !touches(&self.written, write)
            && !touches(&self.read, write)
            && source.is_none_or(|source| !touches(&self.written, source))
    }
    /// Whether an upload reading `source` into `destination` follows the run's transfers without
    /// a barrier: the run has begun, accessed no image other than through its uploads, wrote
    /// none of `source`, and its uploads wrote no subresource `destination` may share.
    fn orders_upload(&self, source: Option<Span>, destination: &ImageView) -> bool {
        self.wrote()
            && !self
                .written
                .iter()
                .any(|span| span.buffer == BufferIndex::ALL)
            && source.is_none_or(|source| !self.written.iter().any(|span| span.overlaps(source)))
            && !self
                .uploaded
                .iter()
                .any(|earlier| uploads_overlap(earlier, destination))
    }
    /// Adds a transfer to the run, which `orders` it or a barrier begins.
    fn push(&mut self, source: Option<Span>, write: Span) {
        self.dispatch_ordered = false;
        self.full_barrier_current = false;
        self.writers = Writers::Transfers;
        self.written.push(write);
        self.read.extend(source);
    }
    /// Adds an upload to the run, which `orders_upload` it or a barrier begins.
    fn push_upload(&mut self, source: Option<Span>, destination: Arc<ImageView>) {
        self.dispatch_ordered = false;
        self.full_barrier_current = false;
        self.writers = Writers::Transfers;
        self.uploaded.push(destination);
        self.read.extend(source);
    }
}
/// Whether two uploads may write one texel: views of one memory with a subresource in common, or
/// images that can bind one shared tile.
fn uploads_overlap(a: &ImageView, b: &ImageView) -> bool {
    graphics::transfer_ranges_overlap(a, b) || sparse::may_share_tiles(&a.image, &b.image)
}
/// The commands that wrote a run's bytes. A run holds one kind: a command of another kind
/// conflicts with the whole run, whose barrier begins a new one.
#[derive(Clone, Copy, Default)]
enum Writers {
    Transfers,
    Dispatches,
    /// Image transfers and helpers, which may record in any stage.
    #[default]
    Any,
}
impl Span {
    /// Every byte of every buffer: what an image transfer or helper may have written.
    pub(super) const ALL: Self = Self {
        buffer: BufferIndex::ALL,
        start: 0,
        end: u64::MAX,
        memory: SpanMemory::Sparse,
    };
    fn of(range: &DriverRange, memory: SpanMemory) -> Self {
        Self {
            buffer: range.buffer,
            start: range.offset,
            end: range.offset + range.size,
            memory,
        }
    }
    fn overlaps(self, other: Self) -> bool {
        use SpanMemory::{Own, Sparse, VirtualSegment};
        if self.buffer == BufferIndex::ALL || other.buffer == BufferIndex::ALL {
            return true;
        }
        if self.buffer != other.buffer {
            // Pool memory shows through sparse buffers and imports, never through own memory.
            // Two imports of the same guest pages are not ordered, as spans do not carry guest
            // addresses; the pools reach one byte through two imports only when a buffer range
            // that crosses the end of its cell import takes a window, while the other uses of
            // those pages in the command name the cell import.
            return matches!(self.memory, Sparse | VirtualSegment) && other.memory != Own
                || matches!(other.memory, Sparse | VirtualSegment) && self.memory != Own;
        }
        self.memory == VirtualSegment || self.start < other.end && other.start < self.end
    }
}

impl DriverRecorder {
    /// Copies rows of opaque bytes with independent source and destination byte pitches.
    pub fn copy_buffer_rows(
        &mut self,
        (source, source_pitch): (impl Into<TransferBytes>, u64),
        (destination, destination_pitch): (DriverRange, u64),
        extent: [u32; 2],
    ) {
        let read = source.into();
        self.send(move |recorder| {
            let source = recorder.source_range(&read);
            let destination = recorder.native_range(&destination);
            let [row_bytes, rows] = extent.map(u64::from);
            let touched = |pitch: u64| {
                rows.checked_sub(1)?
                    .checked_mul(pitch)?
                    .checked_add(row_bytes)
            };
            let [Some(source_bytes), Some(destination_bytes)] =
                [source_pitch, destination_pitch].map(touched)
            else {
                return Err(Error::Unsupported("buffer copy row bounds"));
            };
            if row_bytes == 0
                || row_bytes > source_pitch.min(destination_pitch)
                || source_bytes > source.size
                || destination_bytes > destination.size
            {
                return Err(Error::Unsupported("buffer copy row bounds"));
            }
            source.buffer.range(source.offset, source.size)?;
            destination
                .buffer
                .range(destination.offset, destination.size)?;
            source
                .buffer
                .require_usage(vk::BufferUsageFlags::TRANSFER_SRC)?;
            destination
                .buffer
                .require_usage(vk::BufferUsageFlags::TRANSFER_DST)?;
            let mut regions: SmallVec<[vk::BufferCopy; 1]> = SmallVec::new();
            if source_pitch == row_bytes && destination_pitch == row_bytes {
                regions.push(vk::BufferCopy {
                    src_offset: source.offset,
                    dst_offset: destination.offset,
                    size: source_bytes,
                });
            } else {
                regions.extend((0..rows).map(|row| vk::BufferCopy {
                    src_offset: source.offset + row * source_pitch,
                    dst_offset: destination.offset + row * destination_pitch,
                    size: row_bytes,
                }));
            }
            check_copy_rows(
                &source,
                &destination,
                [source_bytes, destination_bytes],
                &regions,
            )?;
            let command = recorder.transfer_command_before(Followers::Transfers)?;
            // SAFETY: Each row lies in its transfer buffer, and read and written rows are
            // disjoint. The driver table keeps the destination and `keep_source` the source
            // through the part.
            unsafe {
                recorder.device.raw.cmd_copy_buffer(
                    command,
                    source.buffer.inner.handle,
                    destination.buffer.inner.handle,
                    &regions,
                );
            }
            recorder.keep_source(read);
            Ok(())
        });
    }
}

/// The bytes of `buffer` from the first to the last that `regions`, at least one, access at the
/// offsets `offset` gives.
fn bounds(
    buffer: BufferIndex,
    regions: &[vk::BufferCopy],
    offset: impl Fn(&vk::BufferCopy) -> u64,
) -> DriverRange {
    let (start, end) = regions.iter().fold((u64::MAX, 0), |(start, end), region| {
        let at = offset(region);
        (start.min(at), end.max(at + region.size))
    });
    DriverRange {
        buffer,
        offset: start,
        size: end - start,
    }
}

fn check_copy_rows(
    source: &BufferRange,
    destination: &BufferRange,
    [source_bytes, destination_bytes]: [u64; 2],
    regions: &[vk::BufferCopy],
) -> Result<()> {
    if !source.buffer.overlaps_ranges(
        source.offset,
        source_bytes,
        &destination.buffer,
        destination.offset,
        destination_bytes,
    ) {
        return Ok(());
    }
    if !Arc::ptr_eq(&source.buffer, &destination.buffer) || source.buffer.sparse.is_some() {
        return Err(Error::Unsupported("overlapping buffer copy storage"));
    }
    // Rows of the same ordinary buffer can be compared in logical offset order.
    let (mut read, mut write) = (0, 0);
    while read < regions.len() && write < regions.len() {
        let src = regions[read];
        let dst = regions[write];
        if src.src_offset < dst.dst_offset + dst.size && dst.dst_offset < src.src_offset + src.size
        {
            return Err(Error::Unsupported("overlapping buffer copy rows"));
        }
        if src.src_offset < dst.dst_offset {
            read += 1;
        } else {
            write += 1;
        }
    }
    Ok(())
}

impl Recorder {
    /// Writes `bytes` to `target`, of their size, in command order: commands recorded before read
    /// what the buffer held, commands recorded after read `bytes`. Small payloads record inline
    /// via `vkCmdUpdateBuffer`; larger payloads copy from the persistent staging ring to avoid
    /// per-command-buffer upload allocations.
    pub(super) fn update_buffer(&mut self, target: &DriverRange, bytes: &[u8]) -> Result<()> {
        let (command, _, handle) = self.begin_transfer(None, target)?;
        if bytes.len() < crate::graphics::INLINE_UPDATE_LIMIT {
            // SAFETY: Outside rendering, after the barrier `begin_transfer` orders; the table keeps
            // the buffer until the part completes. The executor sends only payloads
            // `vkCmdUpdateBuffer` takes (`inline_write`).
            unsafe {
                self.device
                    .raw
                    .cmd_update_buffer(command, handle, target.offset, bytes)
            };
        } else {
            let (source, src_offset) = self.stage_buffer_offset(bytes)?;
            let region = vk::BufferCopy {
                src_offset,
                dst_offset: target.offset,
                size: bytes.len() as u64,
            };
            // SAFETY: Outside rendering, after the barrier `begin_transfer` orders; the part keeps
            // the staging chunk and the table keeps `handle` until the part completes.
            unsafe {
                self.device
                    .raw
                    .cmd_copy_buffer(command, source, handle, &[region])
            };
        }
        Ok(())
    }
    /// Copies the staged `source` to `target`, of the same size, in command order.
    pub(super) fn copy_staged(&mut self, source: StagedBytes, target: &DriverRange) -> Result<()> {
        let region = vk::BufferCopy {
            src_offset: source.offset(),
            dst_offset: target.offset,
            size: target.size,
        };
        self.copy_staged_regions(source, target.buffer, &[region], LoadOrder::InCommandOrder)
    }
    /// Fills `destination` with the repeated 32-bit `value`; its offset and size are multiples
    /// of four.
    pub(super) fn fill_buffer(&mut self, destination: &DriverRange, value: u32) -> Result<()> {
        let (command, _, handle) = self.begin_transfer(None, destination)?;
        // SAFETY: As in `update_buffer`.
        unsafe {
            self.device.raw.cmd_fill_buffer(
                command,
                handle,
                destination.offset,
                destination.size,
                value,
            )
        };
        Ok(())
    }
    /// Writes `number` into the word `Parts::release_number` reads, before every later transfer.
    /// Two fills of different buffers have no order without a barrier.
    pub(super) fn write_release_number(&mut self, number: u32) -> Result<()> {
        self.end_rendering()?;
        let command = self.command()?;
        let (buffer, offset) = self.submitter.parts.release_number_word();
        let size = size_of_val(&number) as u64;
        // SAFETY: The word is a transfer destination that lives as long as the timeline, past
        // every part (`Parts`); the command records outside rendering, which ended above.
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(command, buffer, offset, size, number);
        }
        self.barrier_between(
            command,
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
            (
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST,
                vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::HOST_READ,
            ),
        );
        Ok(())
    }
    /// Copies `source` to `destination`; the ranges have the same size and do not overlap.
    pub(super) fn copy_buffer(
        &mut self,
        source: &DriverRange,
        destination: &DriverRange,
    ) -> Result<()> {
        let region = vk::BufferCopy {
            src_offset: source.offset,
            dst_offset: destination.offset,
            size: source.size.min(destination.size),
        };
        let (command, source_handle, destination_handle) =
            self.begin_transfer(Some(source), destination)?;
        // SAFETY: As in `update_buffer`; the table keeps the source until the part
        // completes too.
        unsafe {
            self.device.raw.cmd_copy_buffer(
                command,
                source_handle.expect("a buffer copy has a source"),
                destination_handle,
                &[region],
            );
        }
        Ok(())
    }
    /// Copies `regions` from `source` to `destination`; regions do not overlap.
    pub(super) fn copy_buffer_regions(
        &mut self,
        source: BufferIndex,
        destination: BufferIndex,
        regions: &[vk::BufferCopy],
    ) -> Result<()> {
        if regions.is_empty() {
            return Ok(());
        }
        let source_bounds = bounds(source, regions, |region| region.src_offset);
        let destination_bounds = bounds(destination, regions, |region| region.dst_offset);
        let (command, source_handle, destination_handle) =
            self.begin_transfer(Some(&source_bounds), &destination_bounds)?;
        // SAFETY: Each region lies inside its buffer and does not overlap; the table keeps both
        // buffers until the part completes.
        unsafe {
            self.device.raw.cmd_copy_buffer(
                command,
                source_handle.expect("a buffer copy has a source"),
                destination_handle,
                regions,
            );
        }
        Ok(())
    }
    /// Copies `regions`, at least one, of the chunk of `source` to `destination` in `order`. A
    /// copy before the part records in its upload command buffer without breaking rendering, and
    /// no other command there accesses its destination bytes.
    pub(super) fn copy_staged_regions(
        &mut self,
        source: StagedBytes,
        destination: BufferIndex,
        regions: &[vk::BufferCopy],
        order: LoadOrder,
    ) -> Result<()> {
        let source = TransferBytes::from(source);
        let source_handle = self.source_range(&source).buffer.inner.handle;
        let (command, destination_handle) = match order {
            LoadOrder::BeforePart => {
                let upload = self.upload_command()?;
                (upload, self.use_buffer(destination).inner.handle)
            }
            LoadOrder::InCommandOrder => {
                let written = bounds(destination, regions, |region| region.dst_offset);
                let (command, _, handle) = self.begin_transfer(None, &written)?;
                (command, handle)
            }
        };
        // SAFETY: Both command buffers record outside rendering. The upload one ends with a full
        // barrier before the part's main one runs, which has the barrier `begin_transfer` orders.
        // The table keeps the destination and `keep_source` the staging until the part completes.
        unsafe {
            self.device
                .raw
                .cmd_copy_buffer(command, source_handle, destination_handle, regions);
        }
        self.keep_source(source);
        Ok(())
    }
    /// Ends rendering for a transfer that reads `source` and writes `destination`, and records
    /// the barrier it needs: at the run's start, from every command before it; within the run,
    /// when it reads bytes the run wrote or writes bytes the run wrote or read.
    fn begin_transfer(
        &mut self,
        source: Option<&DriverRange>,
        destination: &DriverRange,
    ) -> Result<(vk::CommandBuffer, Option<vk::Buffer>, vk::Buffer)> {
        self.end_rendering()?;
        let command = self.command()?;
        let (write, destination_handle) = self.transfer_operand(destination);
        let (source, source_handle) = match source {
            Some(range) => {
                let (span, handle) = self.transfer_operand(range);
                (Some(span), Some(handle))
            }
            None => (None, None),
        };
        self.order_transfers(command, &[(source, write)]);
        Ok((command, source_handle, destination_handle))
    }
    /// Ends rendering for copies that each read their source and write their destination of
    /// `copies`, and records the barrier they need as `begin_transfer` does for one. No copy
    /// writes bytes another copy of them reads or writes.
    pub(super) fn begin_copies(
        &mut self,
        copies: &[(DriverRange, DriverRange)],
    ) -> Result<vk::CommandBuffer> {
        self.end_rendering()?;
        let command = self.command()?;
        let accesses: SmallVec<[(Option<Span>, Span); COPIES_IN_PLACE]> = copies
            .iter()
            .map(|(source, destination)| {
                (
                    Some(self.transfer_operand(source).0),
                    self.transfer_operand(destination).0,
                )
            })
            .collect();
        self.order_transfers(command, &accesses);
        Ok(command)
    }
    /// Adds transfers that read and write `accesses` to the run, after the barrier that begins a
    /// new run when the current one does not order one of them.
    fn order_transfers(&mut self, command: vk::CommandBuffer, accesses: &[(Option<Span>, Span)]) {
        if !accesses
            .iter()
            .all(|&(source, write)| self.run.orders(source, write))
        {
            self.begin_run(command);
        }
        for &(source, write) in accesses {
            self.run.push(source, write);
        }
    }
    /// The command buffer an upload into `destination` reading `source` records into, a driver
    /// buffer range or, when none, staging no transfer writes. In the main command buffer it ends
    /// rendering and records the barrier the upload needs as `begin_transfer` does; in the upload
    /// command buffer it follows a barrier from every command before it.
    pub(super) fn begin_upload(
        &mut self,
        source: Option<&DriverRange>,
        destination: Arc<ImageView>,
    ) -> Result<vk::CommandBuffer> {
        if self.transfers == TransferTarget::Upload {
            return self.transfer_command_before(Followers::Transfers);
        }
        self.end_rendering()?;
        let command = self.command()?;
        let source = source.map(|range| self.transfer_operand(range).0);
        if !self.run.orders_upload(source, &destination) {
            self.begin_run(command);
        }
        self.run.push_upload(source, destination);
        Ok(command)
    }
    /// Records the barrier that begins a run of transfers after the commands before it, waiting
    /// only for the current run's writers when one has begun.
    fn begin_run(&mut self, command: vk::CommandBuffer) {
        let sources = self.run.sources();
        self.run.clear();
        self.barrier_between(
            command,
            sources,
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            ),
        );
    }
    fn transfer_operand(&mut self, range: &DriverRange) -> (Span, vk::Buffer) {
        let buffer = self.use_buffer(range.buffer);
        let (alias_view, sparse, pool_memory, handle) = (
            buffer.sparse.is_some(),
            buffer.inner.memory == vk::DeviceMemory::null(),
            buffer.inner.holds_guest_pages() || buffer.segment_unit_memory,
            buffer.inner.handle,
        );
        // A sparse transfer can overlap an ordinary buffer under a different index.
        if alias_view {
            return (Span::ALL, handle);
        }
        let memory = if sparse {
            match self.virtual_segments.binary_search(&range.buffer) {
                Ok(_) => SpanMemory::VirtualSegment,
                Err(_) => SpanMemory::Sparse,
            }
        } else if pool_memory {
            SpanMemory::Pool
        } else {
            SpanMemory::Own
        };
        (Span::of(range, memory), handle)
    }
    /// Makes the run's writes visible to the commands that follow; call it outside rendering
    /// before a command that may read them.
    pub(super) fn end_writes(&mut self, command: vk::CommandBuffer) {
        if let Some(sources) = self.run.take_writes() {
            self.barrier_between(
                command,
                sources,
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                ),
            );
        }
    }
    /// Makes the run's writes visible to the rendering instance that follows, and ends the run.
    ///
    /// The barrier reaches the stages that record inside rendering: the graphics stages, which
    /// include conditional rendering, and the transfer stage of report values written by buffer
    /// markers. The other commands that may access the run's bytes record after rendering ends,
    /// behind barriers from every earlier command (the run is empty when they begin one, and the
    /// report passes record their own), so compute and other transfers do not wait here.
    pub(super) fn end_writes_for_graphics(&mut self, command: vk::CommandBuffer) {
        self.end_writes_before(command, vk::PipelineStageFlags::ALL_GRAPHICS);
    }
    /// Makes the run's writes visible to a task program run as compute and the draw that
    /// follows it, as `end_writes_for_graphics` does for a rendering instance, and ends the run.
    pub(super) fn end_writes_for_task_dispatch(&mut self, command: vk::CommandBuffer) {
        self.end_writes_before(
            command,
            vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::COMPUTE_SHADER,
        );
    }
    fn end_writes_before(&mut self, command: vk::CommandBuffer, stages: vk::PipelineStageFlags) {
        let run_writes = self.run.take_writes();
        let attachment_writes = self.run.take_target_writes_precede().then_some((
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ));
        let sources = match (run_writes, attachment_writes) {
            (Some((stages, accesses)), Some((attachment_stages, attachment_accesses))) => {
                Some((stages | attachment_stages, accesses | attachment_accesses))
            }
            (writes, attachments) => writes.or(attachments),
        };
        if let Some(sources) = sources {
            let stages = stages | self.value_writes.stages_inside_rendering();
            self.barrier_between(
                command,
                sources,
                (
                    stages,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                ),
            );
        }
        self.run.graphics_recorded();
    }
}
